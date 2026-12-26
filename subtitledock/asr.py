"""faster-whisper (CTranslate2) speech recognition.

Audio is decoded to a 16 kHz mono WAV by FFmpeg and then loaded with the
standard-library ``wave`` module. Passing a NumPy array to faster-whisper
avoids its optional PyAV file-decoding path, which has had breaking changes
across PyAV releases.
"""

from __future__ import annotations

import json
import logging
import threading
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .config import Settings
from . import skipzh
from .errors import JobCancelled, PipelineError, SourceLanguageSkipped
from .languages import base_language
from .simplified import to_simplified
from .types import Segment, Transcript, Word

logger = logging.getLogger(__name__)

_model_lock = threading.RLock()
_model_cache: dict[tuple[str, str, str, str], object] = {}
_pipeline_cache: dict[int, tuple[object, object]] = {}
# Only one Whisper inference may run at a time. Multiple job workers can still
# extract audio, call the translation API and mux finished videos in parallel;
# keeping ASR serialized avoids competing for the same 8 GB of GPU memory.
_inference_slot = threading.BoundedSemaphore(1)


def _supports_batched_inference(model: object) -> bool:
    """True for real faster-whisper models (test doubles use the plain path)."""
    return hasattr(model, "feature_extractor") and hasattr(model, "model")


def _get_batched_pipeline(model: object):
    """Return a cached BatchedInferencePipeline wrapping ``model``."""
    key = id(model)
    with _model_lock:
        cached = _pipeline_cache.get(key)
        if cached is not None and cached[0] is model:
            return cached[1]
        try:
            from faster_whisper import BatchedInferencePipeline
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(f"无法导入 faster-whisper 批量推理：{exc}") from exc
        pipeline = BatchedInferencePipeline(model=model)
        _pipeline_cache[key] = (model, pipeline)
        return pipeline


def resolve_asr_device(settings: Settings) -> tuple[str, str, int]:
    """Return (device, compute_type, cuda_device_count)."""
    cuda_count = 0
    try:
        import ctranslate2

        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001 - device discovery must never crash the app
        cuda_count = 0

    device = (settings.asr_device or "auto").strip().lower()
    if device == "auto":
        device = "cuda" if cuda_count > 0 else "cpu"

    compute_type = (settings.asr_compute_type or "auto").strip().lower()
    if compute_type == "auto":
        compute_type = "int8_float16" if device == "cuda" else "int8"
    return device, compute_type, cuda_count


def device_info(settings: Settings) -> dict:
    device, compute_type, cuda_count = resolve_asr_device(settings)
    return {
        "requested_device": settings.asr_device,
        "device": device,
        "compute_type": compute_type,
        "cuda_device_count": cuda_count,
    }


def _maybe_skip_source(language: str | None, probability: float | None) -> None:
    if skipzh.should_skip(language, probability):
        raise SourceLanguageSkipped(str(language), float(probability or 0.0))


def _vad_parameters(settings: Settings) -> dict:
    return {
        "threshold": settings.asr_vad_threshold,
        "min_silence_duration_ms": settings.asr_vad_min_silence_ms,
        "speech_pad_ms": settings.asr_vad_speech_pad_ms,
    }


def _get_model(settings: Settings, model_name: str):
    settings.apply_hf_env()
    device, compute_type, _ = resolve_asr_device(settings)
    model_path = Path(model_name).expanduser()
    model_source = str(model_path) if model_path.is_dir() else model_name
    cache_dir = str(settings.whisper_cache_dir)
    key = (model_source, device, compute_type, cache_dir)
    with _model_lock:
        cached = _model_cache.get(key)
        if cached is not None:
            return cached

        settings.whisper_cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(f"无法导入 faster-whisper：{exc}") from exc

        logger.info(
            "Loading ASR model=%s device=%s compute_type=%s", model_source, device, compute_type
        )
        try:
            model = WhisperModel(
                model_source,
                device=device,
                compute_type=compute_type,
                cpu_threads=settings.asr_cpu_threads,
                download_root=cache_dir,
            )
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                "加载语音识别模型失败："
                f"{exc}。如果使用 GPU，请确认 Docker 能访问 NVIDIA GPU，"
                "且镜像内的 CUDA/cuDNN 与 CTranslate2 匹配。"
            ) from exc
        _model_cache[key] = model
        return model


def _load_wav_16k_mono(path: Path):
    try:
        with wave.open(str(path), "rb") as wav:
            if (
                wav.getframerate() != 16000
                or wav.getnchannels() != 1
                or wav.getsampwidth() != 2
            ):
                raise PipelineError("内部音频格式错误：需要 16kHz 单声道 16-bit PCM WAV")
            frames = wav.readframes(wav.getnframes())
    except PipelineError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"读取音频失败：{exc}") from exc

    import numpy as np

    if not frames:
        raise PipelineError("音频为空，无法识别语音")
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _load_asr_checkpoint(
    path: Path | None,
) -> tuple[list[Segment], dict | None]:
    """Read completed segments from a JSONL checkpoint (tolerating a torn last line)."""
    if path is None or not path.is_file():
        return [], None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return [], None
    segments: list[Segment] = []
    meta: dict | None = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        if item.get("type") == "meta":
            meta = item
        elif item.get("type") == "segment":
            try:
                segments.append(
                    Segment(
                        start=float(item["start"]),
                        end=float(item["end"]),
                        text=str(item["text"]),
                        words=[
                            Word(
                                start=float(word["start"]),
                                end=float(word["end"]),
                                word=str(word["word"]),
                            )
                            for word in item.get("words", [])
                        ],
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
    segments.sort(key=lambda item: (item.start, item.end))
    return segments, meta


def _write_checkpoint_line(handle, payload: dict) -> None:
    try:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
    except OSError as exc:  # pragma: no cover - disk full / permissions
        logger.warning("cannot append ASR checkpoint: %s", exc)


def _slice_audio(audio, offset_seconds: float):
    """Return (sliced_audio, actual_offset); (None, offset) when nothing remains."""
    if offset_seconds <= 0:
        return audio, 0.0
    try:
        start_sample = int(offset_seconds * 16000)
        sliced = audio[start_sample:]
        size = getattr(sliced, "size", None)
        if size is None:
            size = len(sliced)
        if size <= 0:
            return None, float(start_sample) / 16000.0
        return sliced, float(start_sample) / 16000.0
    except Exception:  # noqa: BLE001 - fake/non-array audio in tests
        return audio, 0.0


def transcribe_audio(
    settings: Settings,
    model_name: str,
    audio_path: str | Path,
    language: str | None,
    duration: float,
    progress_cb: Callable[..., None],
    cancel_check: Callable[[], None],
    checkpoint_path: str | Path | None = None,
    on_wait: Callable[[bool], None] | None = None,
) -> Transcript:
    cancel_check()
    waiting = False
    while not _inference_slot.acquire(timeout=0.2):
        cancel_check()
        if not waiting and on_wait is not None:
            waiting = True
            on_wait(True)
    if waiting and on_wait is not None:
        on_wait(False)
    try:
        return _transcribe_audio_locked(
            settings,
            model_name,
            audio_path,
            language,
            duration,
            progress_cb,
            cancel_check,
            checkpoint_path,
        )
    finally:
        _inference_slot.release()


def _transcribe_audio_locked(
    settings: Settings,
    model_name: str,
    audio_path: str | Path,
    language: str | None,
    duration: float,
    progress_cb: Callable[..., None],
    cancel_check: Callable[[], None],
    checkpoint_path: str | Path | None = None,
) -> Transcript:
    cancel_check()
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    saved_segments, checkpoint_meta = _load_asr_checkpoint(checkpoint)
    resume_point = float(saved_segments[-1].end) if saved_segments else 0.0

    model = _get_model(settings, model_name)
    cancel_check()
    audio = _load_wav_16k_mono(Path(audio_path))

    detected_language = language
    detected_probability: float | None = None
    if detected_language is None:
        if checkpoint_meta and checkpoint_meta.get("language"):
            detected_language = str(checkpoint_meta["language"])
            detected_probability = float(checkpoint_meta.get("language_probability") or 0.0)
        else:
            cancel_check()
            try:
                detected_language, probability, _ = model.detect_language(
                    audio,
                    vad_filter=settings.asr_language_detection_vad,
                    vad_parameters=_vad_parameters(settings),
                    language_detection_segments=settings.asr_language_detection_segments,
                )
                detected_probability = float(probability or 0.0)
                logger.info(
                    "Language detected=%s probability=%.3f vad=%s",
                    detected_language,
                    detected_probability,
                    settings.asr_language_detection_vad,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Language detection failed, falling back to Whisper auto detection: %s",
                    exc,
                )
                detected_language = None
                detected_probability = None
    if language is None and detected_language is not None:
        _maybe_skip_source(detected_language, detected_probability)

    options: dict = {
        "language": detected_language,
        "beam_size": settings.asr_beam_size,
        "word_timestamps": True,
        "vad_filter": settings.asr_vad_filter,
        "condition_on_previous_text": False,
        "no_speech_threshold": settings.asr_no_speech_threshold,
        "log_prob_threshold": settings.asr_log_prob_threshold,
        "repetition_penalty": settings.asr_repetition_penalty,
    }
    if settings.asr_no_repeat_ngram_size > 0:
        options["no_repeat_ngram_size"] = settings.asr_no_repeat_ngram_size
    if settings.asr_hallucination_silence_threshold > 0:
        options["hallucination_silence_threshold"] = (
            settings.asr_hallucination_silence_threshold
        )
    if settings.asr_vad_filter:
        options["vad_parameters"] = _vad_parameters(settings)
    if settings.asr_initial_prompt.strip():
        options["initial_prompt"] = settings.asr_initial_prompt.strip()

    audio_offset = 0.0
    audio_input = audio
    if saved_segments and resume_point > 0:
        sliced, actual_offset = _slice_audio(audio, max(0.0, resume_point - 0.2))
        if sliced is None:
            # Crash happened after the final segment was checkpointed.
            return Transcript(
                language=detected_language or "unknown",
                language_probability=detected_probability or 0.0,
                duration=float(duration or resume_point),
                segments=saved_segments,
            )
        audio_input = sliced
        audio_offset = actual_offset

    fast_batch_size = (
        settings.asr_batch_size
        if settings.asr_vad_filter
        and settings.asr_batch_size > 1
        and _supports_batched_inference(model)
        else 1
    )

    def _open_transcript(batch_size: int):
        if batch_size > 1:
            pipeline = _get_batched_pipeline(model)
            return pipeline.transcribe(audio_input, batch_size=batch_size, **options)
        return model.transcribe(audio_input, **options)

    try:
        segment_iter, info = _open_transcript(fast_batch_size)
    except Exception as exc:  # noqa: BLE001
        if fast_batch_size > 1:
            logger.warning(
                "Batched ASR failed to start (batch_size=%d): %s; falling back to sequential decoding",
                fast_batch_size,
                exc,
            )
            try:
                segment_iter, info = _open_transcript(1)
            except Exception as fallback_exc:  # noqa: BLE001
                raise PipelineError(f"启动语音识别失败：{fallback_exc}") from fallback_exc
        else:
            raise PipelineError(f"启动语音识别失败：{exc}") from exc

    total_duration = float(duration or 0.0) or float(
        getattr(info, "duration", 0.0) or 0.0
    )
    resolved_language = (
        detected_language or str(getattr(info, "language", "unknown") or "unknown")
    )
    resolved_probability = (
        detected_probability
        if detected_probability is not None
        else float(getattr(info, "language_probability", 0.0) or 0.0)
    )
    if language is None and detected_language is None:
        # Language detection above failed and Whisper auto-detected inside
        # transcribe(); still honour the skip option before decoding segments.
        _maybe_skip_source(resolved_language, resolved_probability)
    transcript = Transcript(
        language=resolved_language,
        language_probability=resolved_probability,
        duration=total_duration,
        segments=list(saved_segments),
    )

    checkpoint_fh = None
    if checkpoint is not None:
        try:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_fh = checkpoint.open("a", encoding="utf-8")
            if checkpoint_meta is None:
                _write_checkpoint_line(
                    checkpoint_fh,
                    {
                        "type": "meta",
                        "language": resolved_language,
                        "language_probability": resolved_probability,
                        "duration": total_duration,
                    },
                )
        except OSError as exc:
            logger.warning("cannot write ASR checkpoint %s: %s", checkpoint, exc)
            checkpoint_fh = None

    if transcript.segments:
        # Restore the visible progress immediately after a resume.
        last = transcript.segments[-1]
        fraction = (
            max(0.0, min(1.0, last.end / total_duration))
            if total_duration > 0
            else 0.0
        )
        progress_cb(
            fraction,
            latest_text=last.text,
            latest_start=last.start,
            latest_end=last.end,
            detected_language=resolved_language,
        )

    active_batch_size = fast_batch_size
    appended = 0
    if active_batch_size > 1:
        logger.info(
            "ASR fast mode: batched inference batch_size=%d model=%s",
            active_batch_size,
            model_name,
        )
    simplify_zh = bool(settings.asr_zh_simplified) and (
        base_language(resolved_language) == "zh"
    )

    try:
        while True:
            try:
                for segment in segment_iter:
                    cancel_check()
                    text = (segment.text or "").strip()
                    if not text:
                        continue
                    if simplify_zh:
                        text = to_simplified(text)
                    start = float(segment.start) + audio_offset
                    end = float(segment.end) + audio_offset
                    if transcript.segments and end <= transcript.segments[-1].end + 0.05:
                        continue
                    words: list[Word] = []
                    for word in segment.words or []:
                        if word is None or not word.word:
                            continue
                        word_text = str(word.word)
                        if simplify_zh:
                            word_text = to_simplified(word_text)
                        words.append(
                            Word(
                                start=float(word.start) + audio_offset,
                                end=float(word.end) + audio_offset,
                                word=word_text,
                            )
                        )
                    new_segment = Segment(start=start, end=end, text=text, words=words)
                    transcript.segments.append(new_segment)
                    appended += 1
                    if checkpoint_fh is not None:
                        _write_checkpoint_line(
                            checkpoint_fh,
                            {"type": "segment", **asdict(new_segment)},
                        )
                    fraction = (
                        max(0.0, min(1.0, end / total_duration))
                        if total_duration > 0
                        else 0.0
                    )
                    progress_cb(
                        fraction,
                        latest_text=text,
                        latest_start=start,
                        latest_end=end,
                        detected_language=resolved_language,
                    )
                break
            except JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                if active_batch_size > 1 and appended == 0:
                    logger.warning(
                        "Batched ASR failed before yielding segments (batch_size=%d): %s; "
                        "falling back to sequential decoding",
                        active_batch_size,
                        exc,
                    )
                    active_batch_size = 1
                    cancel_check()
                    try:
                        segment_iter, info = _open_transcript(1)
                    except Exception as fallback_exc:  # noqa: BLE001
                        raise PipelineError(f"启动语音识别失败：{fallback_exc}") from fallback_exc
                    continue
                raise PipelineError(f"语音识别失败：{exc}") from exc
    except JobCancelled:
        raise
    finally:
        if checkpoint_fh is not None:
            checkpoint_fh.close()

    return transcript


def download_model_weights(settings: Settings, model_name: str) -> Path:
    """Download (or locate) CTranslate2 Whisper model files without loading them."""
    model_path = Path(model_name).expanduser()
    if model_path.is_dir():
        return model_path
    settings.apply_hf_env()
    settings.whisper_cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        from faster_whisper.utils import download_model
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"无法导入 faster-whisper：{exc}") from exc
    try:
        path = download_model(model_name, cache_dir=str(settings.whisper_cache_dir))
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(
            f"下载语音识别模型失败：{exc}。请检查 HF_ENDPOINT/网络后重试，"
            "或参考 README 使用本地模型目录。"
        ) from exc
    return Path(path)
