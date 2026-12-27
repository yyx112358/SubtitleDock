"""End-to-end processing pipeline: media -> ASR -> cues -> translation -> SRT/MP4."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import shutil
import threading
import wave
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urlparse

from . import bandwidth
from .asr import transcribe_audio
from .config import Settings
from . import skipzh
from .errors import JobCancelled, JobRestart, PipelineError, ReplaceFallback, SourceLanguageSkipped
from .files import safe_output_stem
from .languages import base_language
from .simplified import to_simplified
from .media import (
    EmbedSubtitleTrack,
    expected_embedded_subtitle_count,
    extract_audio,
    mux_embedded_local,
    mux_subtitles_into_mp4,
    probe_media,
    publish_replaced_video,
    remuxed_verification_media,
    replace_subtitle_codec,
    verify_embedded_media,
)
from .languages import SUBTITLE_TRACK_TITLES
from .schemas import JobParams, Stage
from .subtitles import (
    SubtitleConfig,
    analyze_cues,
    build_cues,
    format_srt,
    wrap_cues,
)
from .translate import LLMTranslator
from .types import Artifact, PipelineResult, Segment, Transcript, Word

logger = logging.getLogger(__name__)

ReportFn = Callable[..., None]
CancelCheck = Callable[[], None]

# ASR is inherently serialized on the GPU. Other heavy stages have configurable
# per-stage concurrency (extraction, translation, local muxing): several jobs
# may overlap as long as their stage limit allows it. Jobs also overlap across
# different stages. Waiting is cooperative and reports `waiting_for`.
class _StageGate:
    """Counting gate with cooperative waiting and a per-call limit."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._active = 0

    def acquire(
        self,
        limit: int,
        cancel_check: CancelCheck,
        on_wait: Callable[[], None] | None,
    ) -> None:
        limit = max(1, int(limit))
        reported_wait = False
        while True:
            cancel_check()
            with self._cond:
                if self._active < limit:
                    self._active += 1
                    return
            if not reported_wait and on_wait is not None:
                reported_wait = True
                on_wait()
            with self._cond:
                if self._active < limit:
                    continue
                self._cond.wait(timeout=0.2)

    def release(self) -> None:
        with self._cond:
            if self._active > 0:
                self._active -= 1
            self._cond.notify_all()


_STAGE_GATES: dict[Stage, _StageGate] = {
    Stage.EXTRACTING: _StageGate(),
    Stage.TRANSCRIBING: _StageGate(),
    Stage.TRANSLATING: _StageGate(),
    Stage.MUXING: _StageGate(),
}


@contextmanager
def _exclusive_stage(
    stage: Stage,
    cancel_check: CancelCheck,
    on_wait: Callable[[], None] | None = None,
    *,
    limit: int = 1,
) -> Iterator[None]:
    gate = _STAGE_GATES[stage]
    gate.acquire(limit, cancel_check, on_wait)
    try:
        cancel_check()
        yield
    finally:
        gate.release()


_SOURCE_COPY_CHUNK = 4 * 1024 * 1024


def _cache_local_source(
    source: Path,
    destination: Path,
    total_size: int,
    progress_cb: Callable[[float], None],
    cancel_check: CancelCheck,
) -> None:
    """Copy the source video to a local temp path once (atomic on success).

    An interrupted copy leaves ``.part`` (and a tiny metadata file recording
    the source mtime/size); a later attempt resumes from it when the source is
    unchanged, so a container restart does not discard minutes of NAS reads.
    """
    partial = destination.with_name(destination.name + ".part")
    meta_path = destination.with_name(destination.name + ".part.json")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            source_stat = source.stat()
            source_mtime_ns = int(source_stat.st_mtime_ns)
        except OSError:
            source_mtime_ns = 0
        resume_from = 0
        if partial.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                size = partial.stat().st_size
                if (
                    isinstance(meta, dict)
                    and int(meta.get("mtime_ns", -1)) == source_mtime_ns
                    and int(meta.get("size", -1)) == total_size
                    and 0 < size <= total_size
                ):
                    resume_from = size
            except (OSError, ValueError, TypeError):
                resume_from = 0
        if resume_from <= 0:
            try:
                meta_path.write_text(
                    json.dumps({"mtime_ns": source_mtime_ns, "size": total_size}),
                    encoding="utf-8",
                )
            except OSError:
                pass
        if resume_from >= total_size > 0:
            if partial.stat().st_size == total_size:
                os.replace(partial, destination)
                try:
                    meta_path.unlink(missing_ok=True)
                except OSError:
                    pass
                progress_cb(1.0)
                return
            resume_from = 0
        done = resume_from
        last_reported = done / total_size if total_size > 0 else -1.0
        if resume_from > 0:
            logger.info(
                "resuming local source copy for %s at %.1f%%",
                source.name,
                100.0 * resume_from / max(1, total_size),
            )
            progress_cb(last_reported)
        with source.open("rb") as fin, partial.open(
            "ab" if resume_from > 0 else "wb"
        ) as fout:
            if resume_from > 0:
                fin.seek(resume_from)
            while True:
                cancel_check()
                chunk = fin.read(_SOURCE_COPY_CHUNK)
                if not chunk:
                    break
                fout.write(chunk)
                bandwidth.throttle(len(chunk), cancel_check)
                done += len(chunk)
                if total_size > 0:
                    fraction = min(1.0, done / total_size)
                    if fraction - last_reported >= 0.005 or done >= total_size:
                        last_reported = fraction
                        progress_cb(fraction)
            fout.flush()
            try:
                os.fsync(fout.fileno())
            except OSError:
                pass
        if done != total_size or partial.stat().st_size != total_size:
            raise PipelineError(
                f"本地缓存源视频大小不一致（{partial.stat().st_size} / {total_size} 字节）"
            )
        os.replace(partial, destination)
        try:
            meta_path.unlink(missing_ok=True)
        except OSError:
            pass
    except BaseException:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            meta_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _usage_details(translator: object | None) -> dict[str, int]:
    usage = getattr(translator, "usage", None)
    if not isinstance(usage, dict):
        return {}
    mapping = {
        "prompt_tokens": "llm_prompt_tokens",
        "completion_tokens": "llm_completion_tokens",
        "total_tokens": "llm_total_tokens",
        "cached_tokens": "llm_cached_tokens",
        "requests": "llm_requests",
    }
    details: dict[str, int] = {}
    for source, target in mapping.items():
        value = usage.get(source)
        if value is not None:
            details[target] = int(value)
    return details


def _sum_usage(*parts: dict[str, int]) -> dict[str, int]:
    keys = (
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "llm_total_tokens",
        "llm_cached_tokens",
        "llm_requests",
    )
    combined: dict[str, int] = {}
    for key in keys:
        if any(key in part for part in parts):
            combined[key] = sum(int(part.get(key, 0)) for part in parts)
    return combined


class _PreviewWorker:
    """Translate live-preview batches off the ASR thread.

    Recognition must never wait on the LLM: synchronous preview requests used
    to stall segment progress (distorting ETA) and block cancel/skip while an
    HTTP attempt was still in flight. Results are handed back through
    ``on_result`` on the worker thread; the pipeline merges them into the next
    transcription progress report.
    """

    def __init__(
        self,
        translator_factory: Callable[[], object],
        *,
        source_lang: str,
        target_lang: str,
        glossary: str,
        cancel_check: Callable[[], None],
        on_result: Callable[[str, float, float, dict[str, int]], None],
    ) -> None:
        self._factory = translator_factory
        self._source_lang = source_lang
        self._target_lang = target_lang
        self._glossary = glossary
        self._cancel_check = cancel_check
        self._on_result = on_result
        self._queue: queue.Queue[list[tuple[str, float, float]] | None] = queue.Queue()
        self._stop = threading.Event()
        self._broken = False
        self._thread = threading.Thread(
            target=self._run, name="preview-translation", daemon=True
        )
        self._thread.start()

    @property
    def broken(self) -> bool:
        return self._broken

    def submit(self, batch: list[tuple[str, float, float]]) -> None:
        if not batch or self._stop.is_set() or self._broken:
            return
        self._queue.put(batch)

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout=0.2)

    def _worker_cancel(self) -> None:
        if self._stop.is_set():
            raise JobCancelled()
        self._cancel_check()

    def _run(self) -> None:
        translator = None
        while not self._stop.is_set():
            try:
                batch = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if batch is None:
                break
            try:
                if translator is None:
                    translator = self._factory()
                text = translator.translate_block(  # type: ignore[attr-defined]
                    "\n".join(item[0] for item in batch),
                    source_lang=self._source_lang,
                    target_lang=self._target_lang,
                    glossary=self._glossary,
                    cancel_check=self._worker_cancel,
                )
            except (JobCancelled, JobRestart):
                break
            except Exception as exc:  # noqa: BLE001 - preview must never fail the job
                if not self._stop.is_set():
                    logger.info("live preview translation disabled: %s", exc)
                self._broken = True
                break
            if self._stop.is_set():
                break
            try:
                usage = _usage_details(translator)
                if text:
                    self._on_result(text, batch[0][1], batch[-1][2], usage)
            except Exception as exc:  # noqa: BLE001
                logger.warning("cannot record preview translation: %s", exc)


def _transcript_payload(
    input_name: str, model_name: str, transcript: Transcript, *, asr_signature: str = ""
) -> dict:
    payload = {
        "input": input_name,
        "model": model_name,
        "detected_language": transcript.language,
        "language_probability": transcript.language_probability,
        "duration": transcript.duration,
        "segments": [asdict(segment) for segment in transcript.segments],
    }
    if asr_signature:
        payload["asr_signature"] = asr_signature
    return payload


def _load_cached_transcript(
    path: Path, model_name: str, asr_signature: str, *, simplify_zh: bool = False
) -> Transcript | None:
    """Load the work-dir transcript written before translation started.

    A service restart or option edit between ASR and SRT generation reuses it
    instead of transcribing the whole video again; any change to ASR options
    changes the signature and forces a fresh transcription. Chinese caches
    written before traditional->simplified normalisation existed are also
    normalised on load so retried jobs do not keep Traditional characters.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("model") != model_name:
            return None
        if data.get("asr_signature") != asr_signature:
            return None
        detected_language = str(data.get("detected_language") or "unknown")
        do_simplify = simplify_zh and base_language(detected_language) == "zh"
        segments = [
            Segment(
                start=float(item["start"]),
                end=float(item["end"]),
                text=to_simplified(str(item["text"]))
                if do_simplify
                else str(item["text"]),
                words=[
                    Word(
                        start=float(word["start"]),
                        end=float(word["end"]),
                        word=to_simplified(str(word["word"]))
                        if do_simplify
                        else str(word["word"]),
                    )
                    for word in item.get("words", [])
                ],
            )
            for item in data.get("segments", [])
        ]
        if not segments:
            return None
        return Transcript(
            language=detected_language,
            language_probability=float(data.get("language_probability") or 0.0),
            duration=float(data.get("duration") or 0.0),
            segments=segments,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("ignoring unreadable transcript cache %s: %s", path, exc)
        return None


def _is_local_llm(base_url: str) -> bool:
    host = (urlparse((base_url or "").strip()).hostname or "").lower()
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}:
        return True
    if host.startswith("192.168.") or host.startswith("10.") or host.startswith("172."):
        return True
    # Bare hostnames are typically containers on a user-defined Docker network.
    return "." not in host


def _asr_signature(model_name: str, params: JobParams, settings: Settings) -> str:
    """Digest of every option that can change the recognized transcript."""
    asr = params.asr
    payload = {
        "model": model_name,
        "source": params.source_lang,
        "beam_size": settings.asr_beam_size,
        "vad_filter": settings.asr_vad_filter if params.vad_filter is None else bool(params.vad_filter),
        "language_detection_vad": settings.asr_language_detection_vad,
        "no_speech_threshold": asr.no_speech_threshold
        if asr.no_speech_threshold is not None
        else settings.asr_no_speech_threshold,
        "log_prob_threshold": asr.log_prob_threshold
        if asr.log_prob_threshold is not None
        else settings.asr_log_prob_threshold,
        "hallucination_silence_threshold": asr.hallucination_silence_threshold
        if asr.hallucination_silence_threshold is not None
        else settings.asr_hallucination_silence_threshold,
        "repetition_penalty": asr.repetition_penalty
        if asr.repetition_penalty is not None
        else settings.asr_repetition_penalty,
        "no_repeat_ngram_size": asr.no_repeat_ngram_size
        if asr.no_repeat_ngram_size is not None
        else settings.asr_no_repeat_ngram_size,
        "vad_threshold": asr.vad_threshold
        if asr.vad_threshold is not None
        else settings.asr_vad_threshold,
        "vad_min_silence_ms": asr.vad_min_silence_ms
        if asr.vad_min_silence_ms is not None
        else settings.asr_vad_min_silence_ms,
        "vad_speech_pad_ms": asr.vad_speech_pad_ms
        if asr.vad_speech_pad_ms is not None
        else settings.asr_vad_speech_pad_ms,
        "language_detection_segments": asr.language_detection_segments
        if asr.language_detection_segments is not None
        else settings.asr_language_detection_segments,
        "initial_prompt": (asr.initial_prompt or settings.asr_initial_prompt or "").strip(),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _audio_usable(path: Path, expected_duration: float) -> bool:
    """Whether an extracted 16 kHz mono PCM WAV from a previous attempt is valid."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size < 1000:
            return False
        with wave.open(str(path), "rb") as handle:
            if handle.getnchannels() != 1 or handle.getsampwidth() != 2 or handle.getframerate() != 16000:
                return False
            actual = handle.getnframes() / 16000.0
    except (OSError, EOFError, wave.Error):
        return False
    if expected_duration > 0 and abs(actual - expected_duration) > max(2.0, expected_duration * 0.02):
        return False
    return actual > 0


def _build_embed_tracks(
    srt_paths: dict[str, Path],
    source_lang: str,
    target_lang: str,
    translated: bool,
) -> list[EmbedSubtitleTrack]:
    source_label = SUBTITLE_TRACK_TITLES.get(base_language(source_lang), source_lang)
    target_label = SUBTITLE_TRACK_TITLES.get(target_lang, target_lang)
    if not translated:
        return [
            EmbedSubtitleTrack(
                srt_path=srt_paths["source"],
                language=target_lang,
                role="source",
                title=f"原文 · {target_label}",
                default=True,
            )
        ]
    return [
        EmbedSubtitleTrack(
            srt_path=srt_paths["source"],
            language=source_lang,
            role="source",
            title=f"原文 · {source_label}",
        ),
        EmbedSubtitleTrack(
            srt_path=srt_paths["translation"],
            language=target_lang,
            role="translation",
            title=f"译文 · {target_label}",
            default=True,
        ),
        EmbedSubtitleTrack(
            srt_path=srt_paths["bilingual"],
            language=target_lang,
            role="bilingual",
            title=f"双语 · {target_label} / {source_label}",
        ),
    ]


def _unique_remux_target(input_path: Path, target_lang: str) -> Path:
    """Pick a non-existing sibling MP4 name for a remuxed AVI/TS video."""
    candidate = input_path.with_suffix(".mp4")
    if not candidate.exists():
        return candidate
    stem = input_path.stem
    candidate = input_path.with_name(f"{stem}.{target_lang}.mp4")
    if not candidate.exists():
        return candidate
    for index in range(2, 1000):
        candidate = input_path.with_name(f"{stem}.{target_lang}.{index}.mp4")
        if not candidate.exists():
            return candidate
    raise PipelineError("无法为转封装 MP4 选择可用文件名")


def run_pipeline(
    input_path: Path,
    params: JobParams,
    settings: Settings,
    work_dir: Path,
    output_dir: Path,
    report: ReportFn,
    cancel_check: CancelCheck,
) -> PipelineResult:
    input_path = Path(input_path)
    work_dir = Path(work_dir)
    output_dir = Path(output_dir)
    warnings: list[str] = []

    def emit(stage: Stage, progress: float, **details: object) -> None:
        report(stage, max(0.0, min(100.0, float(progress))), **details)

    cancel_check()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = (params.model or settings.asr_model).strip()
    if not model_name:
        raise PipelineError("未配置语音识别模型（ASR_MODEL 或任务的 model 参数）。")
    source_setting = None if params.source_lang == "auto" else params.source_lang
    target_lang = params.target_lang
    output_mode = params.output_mode
    sidecar = output_mode == "sidecar"
    replace_mode = output_mode == "replace"
    should_mux = params.mux if output_mode is None else output_mode == "mp4"

    # Detect a reusable transcript before emitting low progress or extracting
    # audio: a retried job (or a restart between ASR and translation) jumps
    # straight to its saved transcript and only runs translation/rendering.
    asr_signature = _asr_signature(model_name, params, settings)
    cache_path = work_dir / "transcript.json"
    signature_path = work_dir / "transcript.signature"
    cached_signature = ""
    if signature_path.is_file():
        try:
            cached_signature = signature_path.read_text(encoding="utf-8").strip()
        except OSError:
            cached_signature = ""
    transcript = _load_cached_transcript(
        cache_path, model_name, asr_signature, simplify_zh=settings.asr_zh_simplified
    )
    if transcript is None and cached_signature and cached_signature != asr_signature:
        # ASR options changed: old partial recognition and translation
        # checkpoints belong to a different transcript.
        for stale in (
            cache_path,
            work_dir / "asr_checkpoint.jsonl",
            work_dir / "translate_checkpoint.json",
        ):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
    reused_transcript = transcript is not None
    if (
        reused_transcript
        and transcript is not None
        and params.source_lang == "auto"
        and skipzh.should_skip(transcript.language, transcript.language_probability)
    ):
        raise SourceLanguageSkipped(transcript.language, transcript.language_probability)

    if not reused_transcript:
        emit(Stage.PROBING, 1.0)
    media = probe_media(input_path)
    if not media.has_audio:
        raise PipelineError("该文件没有音频轨道，无法生成字幕。")
    if media.duration > 0 and not reused_transcript:
        emit(Stage.PROBING, 1.0, duration=float(media.duration))
    if media.duration <= 0:
        warnings.append("未能读取媒体时长，识别进度可能不准确。")

    cancel_check()
    audio_path = work_dir / "audio16k.wav"

    # For jobs that will mux/subtitle-embed, keep a local copy of the source if
    # possible: audio extraction and the local mux then read the local copy
    # instead of reading the same large video from a slow network share twice.
    mux_input_path = input_path
    source_cache: Path | None = None
    cache_candidate = work_dir / f"source{input_path.suffix.lower() or '.mp4'}"
    try:
        source_size = int(input_path.stat().st_size)
    except OSError:
        source_size = 0
    cache_source_wanted = (
        settings.cache_source_local and (replace_mode or should_mux)
    ) or bandwidth.enabled()
    if (
        cache_source_wanted
        and media.has_video
        and source_size > 0
        and cache_candidate.is_file()
    ):
        try:
            if cache_candidate.stat().st_size == source_size:
                source_cache = cache_candidate
                mux_input_path = cache_candidate
        except OSError:
            pass

    extraction_base = 2.0
    extraction_span = 10.0

    def on_extract_progress(fraction: float) -> None:
        emit(
            Stage.EXTRACTING,
            extraction_base + extraction_span * max(0.0, min(1.0, fraction)),
        )

    if not reused_transcript:
        if _audio_usable(audio_path, media.duration):
            emit(Stage.EXTRACTING, 12.0)
        else:
            with _exclusive_stage(
                Stage.EXTRACTING,
                cancel_check,
                lambda: emit(Stage.EXTRACTING, 2.0, waiting_for=Stage.EXTRACTING.value),
                limit=settings.extract_concurrency,
            ):
                emit(Stage.EXTRACTING, 2.0, waiting_for="")
                if (
                    cache_source_wanted
                    and media.has_video
                    and source_cache is None
                    and source_size > 0
                ):
                    try:
                        free = shutil.disk_usage(work_dir).free
                    except OSError:
                        free = 0
                    need = source_size * 2 + 256 * 1024 * 1024
                    if free >= need:
                        try:
                            _cache_local_source(
                                input_path,
                                cache_candidate,
                                source_size,
                                lambda fraction: emit(
                                    Stage.EXTRACTING,
                                    2.0 + 7.0 * max(0.0, min(1.0, fraction)),
                                ),
                                cancel_check,
                            )
                            source_cache = cache_candidate
                            mux_input_path = cache_candidate
                            extraction_base = 9.0
                            extraction_span = 3.0
                        except JobCancelled:
                            raise
                        except Exception as exc:  # noqa: BLE001 - fall back to shared path
                            logger.warning(
                                "cannot cache source %s locally (%s); reading from network share",
                                input_path.name,
                                exc,
                            )
                            source_cache = None
                            mux_input_path = input_path
                            try:
                                cache_candidate.unlink(missing_ok=True)
                            except OSError:
                                pass
                    else:
                        logger.warning(
                            "not enough local disk for source cache (%s); reading from network share",
                            input_path.name,
                        )
                        try:
                            cache_candidate.unlink(missing_ok=True)
                        except OSError:
                            pass
                extract_audio(
                    mux_input_path,
                    audio_path,
                    media.audio_stream_index,
                    duration=media.duration,
                    progress_cb=on_extract_progress,
                    cancel_check=cancel_check,
                )
            emit(Stage.EXTRACTING, 12.0)

    preview_enabled = (
        (settings.preview_translation if params.preview_translation is None else params.preview_translation)
        and bool((settings.llm_base_url or "").strip())
        and bool((settings.llm_model or "").strip())
        and (bool(settings.llm_api_key) or _is_local_llm(settings.llm_base_url))
    )
    preview_batch_size = max(1, int(settings.preview_translation_segments))
    preview_source_lang: str | None = (
        None if params.source_lang == "auto" else params.source_lang
    )
    preview_worker: _PreviewWorker | None = None
    preview_usage: dict[str, int] = {}
    preview_state: dict[str, object] = {}
    preview_lock = threading.Lock()
    preview_finished = False
    preview_buffer: list[tuple[str, float, float]] = []
    preview_last_key: tuple[float, float, str] | None = None
    preview_disabled = not preview_enabled

    def on_preview_result(
        translated: str, start: float, end: float, usage: dict[str, int]
    ) -> None:
        with preview_lock:
            if preview_finished:
                return
            preview_usage.clear()
            preview_usage.update(usage)
            preview_state["latest_translation_text"] = translated
            preview_state["latest_translation_start"] = start
            preview_state["latest_translation_end"] = end

    def on_asr_wait(waiting: bool) -> None:
        emit(
            Stage.TRANSCRIBING,
            12.0,
            waiting_for=Stage.TRANSCRIBING.value if waiting else "",
        )

    def on_asr_progress(
        fraction: float,
        latest_text: str | None = None,
        latest_start: float | None = None,
        latest_end: float | None = None,
        detected_language: str | None = None,
    ) -> None:
        nonlocal preview_source_lang, preview_worker, preview_last_key, preview_disabled
        details: dict[str, object] = {}
        if latest_text:
            details["latest_source_text"] = latest_text
        if latest_start is not None:
            details["latest_start"] = float(latest_start)
        if latest_end is not None:
            details["latest_end"] = float(latest_end)
        if preview_source_lang is None and detected_language:
            preview_source_lang = detected_language

        if (
            not preview_disabled
            and latest_text
            and latest_start is not None
            and latest_end is not None
            and preview_source_lang
            and base_language(preview_source_lang) != base_language(target_lang)
        ):
            key = (float(latest_start), float(latest_end), latest_text)
            if key != preview_last_key:
                preview_last_key = key
                preview_buffer.append((latest_text, float(latest_start), float(latest_end)))
                if len(preview_buffer) >= preview_batch_size:
                    batch = list(preview_buffer)
                    preview_buffer.clear()
                    cancel_check()
                    if preview_worker is not None and preview_worker.broken:
                        preview_disabled = True
                        preview_worker.stop()
                        preview_worker = None
                    if not preview_disabled and preview_worker is None:
                        preview_worker = _PreviewWorker(
                            lambda: LLMTranslator(settings),
                            source_lang=preview_source_lang,
                            target_lang=target_lang,
                            glossary=params.glossary,
                            cancel_check=cancel_check,
                            on_result=on_preview_result,
                        )
                    if preview_worker is not None:
                        preview_worker.submit(batch)

        with preview_lock:
            if preview_state:
                details.update(preview_state)
            if preview_usage:
                details.update(preview_usage)
        emit(
            Stage.TRANSCRIBING,
            12.0 + 53.0 * max(0.0, min(1.0, fraction)),
            **details,
        )

    asr_settings = settings
    asr_updates: dict[str, object] = {
        f"asr_{key}": value
        for key, value in params.asr.model_dump(exclude_none=True).items()
    }
    if params.vad_filter is not None:
        asr_updates["asr_vad_filter"] = params.vad_filter
    if asr_updates:
        # Keep the global Settings object immutable while two workers run jobs
        # with different VAD/advanced options.
        asr_settings = settings.model_copy(update=asr_updates)

    try:
        if reused_transcript and transcript is not None:
            logger.info(
                "reusing %d cached transcript segment(s) for %s; skipping audio extraction and ASR",
                len(transcript.segments),
                input_path.name,
            )
            last = transcript.segments[-1]
            reuse_details: dict[str, object] = {
                "latest_source_text": last.text,
                "latest_start": float(last.start),
                "latest_end": float(last.end),
            }
            if media.duration > 0:
                reuse_details["duration"] = float(media.duration)
            emit(Stage.TRANSCRIBING, 65.0, **reuse_details)
        else:
            with _exclusive_stage(
                Stage.TRANSCRIBING,
                cancel_check,
                lambda: emit(Stage.TRANSCRIBING, 12.0, waiting_for=Stage.TRANSCRIBING.value),
            ):
                emit(Stage.TRANSCRIBING, 12.0, waiting_for="")
                transcript = transcribe_audio(
                    asr_settings,
                    model_name,
                    audio_path,
                    source_setting,
                    media.duration,
                    on_asr_progress,
                    cancel_check,
                    checkpoint_path=work_dir / "asr_checkpoint.jsonl",
                    on_wait=on_asr_wait,
                )
            cache_path.write_text(
                json.dumps(
                    _transcript_payload(
                        input_path.name, model_name, transcript, asr_signature=asr_signature
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
                newline="\n",
            )
            try:
                signature_path.write_text(asr_signature, encoding="utf-8")
            except OSError:
                pass
    finally:
        with preview_lock:
            preview_finished = True
        if preview_worker is not None:
            preview_worker.stop()
            preview_worker = None
    if not transcript.segments:
        raise PipelineError("没有识别到语音内容（可能是纯音乐、静音或音频过短）。")

    detected = base_language(transcript.language) or "unknown"
    source_lang = params.source_lang if params.source_lang != "auto" else detected
    stem = safe_output_stem(input_path.name)

    transcript_path = output_dir / f"{stem}.transcript.json"
    transcript_payload = _transcript_payload(
        input_path.name, model_name, transcript, asr_signature=asr_signature
    )
    transcript_path.write_text(
        json.dumps(transcript_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    emit(Stage.SEGMENTING, 65.0, detected_language=detected)
    cancel_check()
    source_cfg = SubtitleConfig.from_settings(settings)
    cues = build_cues(transcript.segments, source_cfg, source_lang)
    if not cues:
        raise PipelineError("没有生成可用的字幕内容。")
    emit(Stage.SEGMENTING, 68.0)

    translated = False
    llm_usage: dict[str, int] = dict(preview_usage)
    original_cue_texts = [cue.text for cue in cues]
    if base_language(source_lang) != base_language(target_lang):
        if not (settings.llm_base_url or "").strip() or not (settings.llm_model or "").strip():
            raise PipelineError("未配置 LLM_BASE_URL 或 LLM_MODEL，无法翻译字幕。")
        if not settings.llm_api_key and not _is_local_llm(settings.llm_base_url):
            raise PipelineError(
                "未配置 LLM_API_KEY，无法调用云端翻译。请在 .env 中设置 LLM_API_KEY，"
                "或将目标语言设为与源语言相同以只生成原文字幕。"
            )
        cancel_check()

        def on_translation_progress(fraction: float, **extra: object) -> None:
            details = _sum_usage(_usage_details(translator), preview_usage)
            details.update(extra)
            emit(
                Stage.TRANSLATING,
                68.0 + 20.0 * max(0.0, min(1.0, fraction)),
                **details,
            )

        with _exclusive_stage(
            Stage.TRANSLATING,
            cancel_check,
            lambda: emit(Stage.TRANSLATING, 68.0, waiting_for=Stage.TRANSLATING.value),
            limit=settings.translate_concurrency,
        ):
            emit(Stage.TRANSLATING, 68.0, waiting_for="")
            target_cfg = SubtitleConfig.from_settings(settings)
            translator = LLMTranslator(settings)

            def on_translation_live(
                source_text: str,
                translated_text: str,
                fraction: float,
                start: float | None = None,
                end: float | None = None,
            ) -> None:
                extra: dict[str, object] = {
                    "latest_source_text": source_text,
                    "latest_translation_text": translated_text,
                }
                if start is not None:
                    extra["latest_start"] = float(start)
                    extra["latest_translation_start"] = float(start)
                if end is not None:
                    extra["latest_end"] = float(end)
                    extra["latest_translation_end"] = float(end)
                on_translation_progress(fraction, **extra)

            cues = translator.translate(
                cues,
                source_lang=source_lang,
                target_lang=target_lang,
                glossary=params.glossary,
                max_chars=target_cfg.max_chars(target_lang),
                progress_cb=on_translation_progress,
                cancel_check=cancel_check,
                live_cb=on_translation_live,
                checkpoint_path=work_dir / "translate_checkpoint.json",
            )
            translated = True
            for cue, original_text in zip(cues, original_cue_texts):
                if not cue.source_text:
                    cue.source_text = original_text
            llm_usage = _sum_usage(_usage_details(translator), preview_usage)
            warnings.extend(getattr(translator, "warnings", []) or [])
            emit(
                Stage.TRANSLATING,
                88.0,
                waiting_for="",
                **llm_usage,
            )

    cancel_check()
    emit(Stage.RENDERING, 88.0)
    target_cfg = SubtitleConfig.from_settings(settings)
    wrap_cues(
        cues,
        target_cfg,
        target_lang,
        source_language=source_lang,
    )
    warnings.extend(analyze_cues(cues, target_cfg, target_lang))

    source_code = base_language(source_lang) or source_lang
    if translated:
        if source_code == target_lang:
            source_name = f"{stem}.{source_code}.source.srt"
        else:
            source_name = f"{stem}.{source_code}.srt"
        track_specs: list[tuple[str, str, str]] = [
            ("source", source_name, format_srt(cues, track="source")),
            ("translation", f"{stem}.{target_lang}.srt", format_srt(cues, track="translation")),
            ("bilingual", f"{stem}.{target_lang}.bilingual.srt", format_srt(cues, track="bilingual")),
        ]
    else:
        track_specs = [
            ("source", f"{stem}.{target_lang}.srt", format_srt(cues, track="translation")),
        ]
    if any(not text.strip() for _, _, text in track_specs):
        raise PipelineError("生成字幕文件失败：字幕内容为空。")

    srt_paths: dict[str, Path] = {}
    artifacts: list[Artifact] = []
    for role, filename, text in track_specs:
        path = output_dir / filename
        path.write_text(text, encoding="utf-8", newline="\n")
        srt_paths[role] = path
        artifacts.append(
            Artifact(
                name=path.name,
                kind="subtitle",
                size=path.stat().st_size,
                track=role,
            )
        )
    embed_tracks = _build_embed_tracks(srt_paths, source_lang, target_lang, translated)
    emit(Stage.RENDERING, 92.0)

    # Jobs that reuse a cached transcript skip the audio-extraction block
    # above, so make sure the source video is still staged locally before the
    # mux reads it. Reading big videos directly from a network share inside
    # ffmpeg bypasses the bandwidth cap and can knock an SMB server offline
    # when several retranslations run in parallel.
    if (
        (replace_mode or should_mux)
        and cache_source_wanted
        and media.has_video
        and source_cache is None
        and source_size > 0
    ):
        emit(Stage.MUXING, 92.0, waiting_for="")
        copied = False
        try:
            free = shutil.disk_usage(work_dir).free
        except OSError:
            free = 0
        need = source_size * 2 + 256 * 1024 * 1024
        if free >= need:
            try:
                _cache_local_source(
                    input_path,
                    cache_candidate,
                    source_size,
                    lambda fraction: None,
                    cancel_check,
                )
                source_cache = cache_candidate
                mux_input_path = cache_candidate
                copied = True
            except JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - fall back to shared path
                logger.warning(
                    "cannot cache source %s locally (%s); reading from network share",
                    input_path.name,
                    exc,
                )
                source_cache = None
                mux_input_path = input_path
                try:
                    cache_candidate.unlink(missing_ok=True)
                except OSError:
                    pass
        else:
            logger.warning(
                "not enough local disk for source cache (%s); reading from network share",
                input_path.name,
            )
            try:
                cache_candidate.unlink(missing_ok=True)
            except OSError:
                pass
        if copied:
            logger.info("cached source locally for mux: %s", cache_candidate)

    if sidecar:
        actual_mode = "sidecar"
    elif replace_mode:
        # Becomes "replace" only after the atomic swap succeeds.
        actual_mode = "fallback_sidecar"
    elif should_mux:
        actual_mode = "mp4"
    else:
        actual_mode = "output_only"
    result_size: int | None = None
    result_mtime_ns: int | None = None
    result_video_path: Path | None = None

    def write_sidecar_srts() -> list[Path]:
        written: list[Path] = []
        try:
            for role, _, text in track_specs:
                srt_path = srt_paths[role]
                sidecar_path = input_path.parent / srt_path.name
                if sidecar_path.resolve() != srt_path.resolve():
                    sidecar_path.write_text(text, encoding="utf-8", newline="\n")
                written.append(sidecar_path)
        except OSError as exc:
            raise PipelineError(f"无法把字幕写入原视频同目录：{exc}") from exc
        return written

    if sidecar:
        written = write_sidecar_srts()
        warnings.append(
            "SRT 已同时写入原视频同目录："
            + "、".join(str(path) for path in written)
        )
        emit(Stage.MUXING, 100.0)

    if replace_mode:
        cancel_check()
        fallback_reason: str | None = None
        codec = replace_subtitle_codec(mux_input_path)
        if not media.has_video:
            fallback_reason = "输入文件没有视频画面"
        elif codec is None and not settings.replace_remux_to_mp4:
            fallback_reason = f"容器格式 {input_path.suffix or '未知'} 不支持通用软字幕内嵌"
        if fallback_reason is None and codec is not None:
            local_embed = work_dir / f"subtitledock-embed{input_path.suffix.lower()}"
            expected_subs = expected_embedded_subtitle_count(
                media, target_lang, source_lang, len(embed_tracks)
            )
            try:
                local_ready = False
                if local_embed.is_file() and local_embed.stat().st_size > 0:
                    try:
                        # Resume after an interruption during publishing: the
                        # completed local mux can be verified and reused instead
                        # of reading the source and muxing again.
                        verify_embedded_media(local_embed, media, expected_subs)
                        local_ready = True
                    except ReplaceFallback:
                        try:
                            local_embed.unlink(missing_ok=True)
                        except OSError:
                            pass
                if local_ready:
                    logger.info("reusing verified local mux for %s", input_path.name)
                    emit(Stage.MUXING, 95.0, waiting_for="")
                    emit(Stage.MUXING, 96.0)
                else:
                    with _exclusive_stage(
                        Stage.MUXING,
                        cancel_check,
                        lambda: emit(Stage.MUXING, 92.0, waiting_for=Stage.MUXING.value),
                        limit=settings.mux_concurrency,
                    ):
                        emit(Stage.MUXING, 92.0, waiting_for="")
                        mux_embedded_local(
                            mux_input_path,
                            embed_tracks,
                            local_embed,
                            media,
                            codec,
                            cancel_check,
                            lambda fraction: emit(
                                Stage.MUXING,
                                92.0 + 2.8 * max(0.0, min(1.0, fraction)),
                            ),
                        )
                        emit(Stage.MUXING, 95.0)
                        verify_embedded_media(local_embed, media, expected_subs)
                        emit(Stage.MUXING, 96.0)
                # Publishing to the share (slow sequential copy + read-back
                # verification + atomic replace) deliberately runs outside the
                # mux gate: other jobs may mux locally while this one uploads.
                result_size, result_mtime_ns = publish_replaced_video(
                    local_embed,
                    input_path,
                    media,
                    expected_subs,
                    work_dir.name or "job",
                    cancel_check,
                    lambda fraction: emit(
                        Stage.MUXING, 96.0 + 3.5 * max(0.0, min(1.0, fraction))
                    ),
                    verify_sha256=settings.replace_verify_sha256,
                )
                actual_mode = "replace"
                warnings.append(f"已内嵌字幕并替换原视频：{input_path}")
            except JobCancelled:
                raise
            except ReplaceFallback as exc:
                fallback_reason = str(exc)
            except PipelineError as exc:
                fallback_reason = str(exc)
            except Exception as exc:  # noqa: BLE001 - never risk the original
                logger.exception("replace mode failed for %s; falling back", input_path.name)
                fallback_reason = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    local_embed.unlink(missing_ok=True)
                except OSError:
                    pass
        elif fallback_reason is None:
            # AVI/TS/WMV/FLV/WebM etc. cannot carry universal soft subtitles:
            # remux (prefer stream copy) into a sibling MP4 with mov_text
            # tracks instead of scattering three sidecar SRT files.
            target_path = _unique_remux_target(input_path, target_lang)
            local_remux = work_dir / "subtitledock-remux.mp4"
            mode_path = work_dir / "subtitledock-remux.mode"
            verify_media = remuxed_verification_media(media)
            expected_subs = len(embed_tracks)
            try:
                local_ready = False
                remux_mode: str | None = None
                if local_remux.is_file() and local_remux.stat().st_size > 0:
                    try:
                        # Resume after an interruption during publishing.
                        verify_embedded_media(local_remux, verify_media, expected_subs)
                        local_ready = True
                        if mode_path.is_file():
                            remux_mode = mode_path.read_text(encoding="utf-8").strip() or None
                    except OSError:
                        local_ready = local_remux.is_file()
                    except ReplaceFallback:
                        try:
                            local_remux.unlink(missing_ok=True)
                            mode_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                if local_ready:
                    logger.info("reusing verified local remux for %s", input_path.name)
                    emit(Stage.MUXING, 95.0, waiting_for="")
                    emit(Stage.MUXING, 96.0)
                else:
                    with _exclusive_stage(
                        Stage.MUXING,
                        cancel_check,
                        lambda: emit(Stage.MUXING, 92.0, waiting_for=Stage.MUXING.value),
                        limit=settings.mux_concurrency,
                    ):
                        emit(Stage.MUXING, 92.0, waiting_for="")
                        remux_mode = mux_subtitles_into_mp4(
                            mux_input_path,
                            embed_tracks,
                            local_remux,
                            media,
                            progress_cb=lambda fraction: emit(
                                Stage.MUXING,
                                92.0 + 2.8 * max(0.0, min(1.0, fraction)),
                            ),
                            cancel_check=cancel_check,
                        )
                        try:
                            mode_path.write_text(remux_mode or "", encoding="utf-8")
                        except OSError:
                            pass
                        emit(Stage.MUXING, 95.0)
                        verify_embedded_media(local_remux, verify_media, expected_subs)
                        emit(Stage.MUXING, 96.0)
                logger.info(
                    "remux replace: %s -> %s (mode=%s)",
                    input_path.name,
                    target_path.name,
                    remux_mode or "resumed",
                )
                result_size, result_mtime_ns = publish_replaced_video(
                    local_remux,
                    input_path,
                    media,
                    expected_subs,
                    work_dir.name or "job",
                    cancel_check,
                    lambda fraction: emit(
                        Stage.MUXING, 96.0 + 3.5 * max(0.0, min(1.0, fraction))
                    ),
                    verify_sha256=settings.replace_verify_sha256,
                    target_path=target_path,
                    verify_media=verify_media,
                )
                # Publish is verified and atomic; only now retire the source.
                removed_original = True
                try:
                    input_path.unlink()
                except OSError as exc:
                    removed_original = False
                    logger.warning(
                        "remux replace: published %s but cannot remove source %s: %s",
                        target_path,
                        input_path,
                        exc,
                    )
                    warnings.append(
                        f"已生成新 MP4，但未能删除原视频 {input_path.name}：{exc}"
                    )
                actual_mode = "replace"
                result_video_path = target_path
                if remux_mode == "audio_reencoded":
                    warnings.append(
                        "原始音频编码无法直接放入 MP4，转封装时已将音频重新编码为 AAC。"
                    )
                elif remux_mode == "video_reencoded":
                    warnings.append(
                        "原始视频编码无法直接放入 MP4，转封装时已重新编码视频和音频。"
                    )
                if media.video_streams > 1:
                    warnings.append("原视频包含多个视频流，转封装为 MP4 时仅保留了主视频流。")
                if removed_original:
                    warnings.append(
                        f"已将 {input_path.suffix or '原文件'} 转封装为 MP4 并内嵌字幕，"
                        f"替换原文件：{target_path}"
                    )
                else:
                    warnings.append(
                        f"已将 {input_path.suffix or '原文件'} 转封装为 MP4 并内嵌字幕：{target_path}"
                    )
            except JobCancelled:
                raise
            except ReplaceFallback as exc:
                fallback_reason = str(exc)
            except PipelineError as exc:
                fallback_reason = str(exc)
            except Exception as exc:  # noqa: BLE001 - never risk the original
                logger.exception("remux replace failed for %s; falling back", input_path.name)
                fallback_reason = f"{type(exc).__name__}: {exc}"
            finally:
                for leftover in (local_remux, mode_path):
                    try:
                        leftover.unlink(missing_ok=True)
                    except OSError:
                        pass
        if fallback_reason is not None:
            cancel_check()
            written = write_sidecar_srts()
            actual_mode = "fallback_sidecar"
            warnings.append(
                f"未内嵌字幕：{fallback_reason}。已回退为外挂 SRT："
                + "、".join(str(path) for path in written)
            )
        emit(Stage.MUXING, 100.0)

    elif should_mux and media.has_video:
        cancel_check()
        with _exclusive_stage(
            Stage.MUXING,
            cancel_check,
            lambda: emit(Stage.MUXING, 92.0, waiting_for=Stage.MUXING.value),
            limit=settings.mux_concurrency,
        ):
            emit(Stage.MUXING, 92.0, waiting_for="")
            mp4_path = output_dir / f"{stem}.{target_lang}.mp4"
            mode = mux_subtitles_into_mp4(
                mux_input_path,
                embed_tracks,
                mp4_path,
                media,
                progress_cb=lambda fraction: emit(
                    Stage.MUXING, 92.0 + 8.0 * max(0.0, min(1.0, fraction))
                ),
                cancel_check=cancel_check,
            )
            if mode == "audio_reencoded":
                warnings.append("原始音频编码无法直接放入 MP4，已自动将音频重新编码为 AAC。")
            elif mode == "video_reencoded":
                warnings.append("原始视频编码无法直接放入 MP4，已自动重新编码视频和音频。")
            artifacts.append(Artifact(name=mp4_path.name, kind="video", size=mp4_path.stat().st_size))
        emit(Stage.MUXING, 100.0)
    else:
        if should_mux and not media.has_video:
            warnings.append("输入文件没有视频画面，跳过 MP4 封装。")
            actual_mode = "output_only"
        if not sidecar:
            emit(Stage.MUXING, 100.0)

    artifacts.append(
        Artifact(name=transcript_path.name, kind="transcript", size=transcript_path.stat().st_size)
    )

    logger.info(
        "pipeline done: input=%s cues=%d detected=%s source=%s target=%s translated=%s artifacts=%d",
        input_path.name,
        len(cues),
        detected,
        source_lang,
        target_lang,
        translated,
        len(artifacts),
    )
    return PipelineResult(
        artifacts=artifacts,
        warnings=warnings,
        detected_language=detected,
        translated=translated,
        llm_prompt_tokens=int(llm_usage.get("llm_prompt_tokens", 0)),
        llm_completion_tokens=int(llm_usage.get("llm_completion_tokens", 0)),
        llm_total_tokens=int(llm_usage.get("llm_total_tokens", 0)),
        llm_cached_tokens=int(llm_usage.get("llm_cached_tokens", 0)),
        llm_requests=int(llm_usage.get("llm_requests", 0)),
        output_mode_actual=actual_mode,
        result_size=result_size,
        result_mtime_ns=result_mtime_ns,
        result_path=str(result_video_path) if result_video_path is not None else None,
    )
