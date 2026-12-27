from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from dataclasses import replace

import pytest

import subtitledock.pipeline as pipeline
from conftest import requires_ffmpeg
from subtitledock.errors import JobCancelled, ReplaceFallback
from subtitledock.media import probe_media
from subtitledock.schemas import JobParams, Stage
from subtitledock.types import Segment, Transcript, Word


@requires_ffmpeg
def test_pipeline_with_fake_asr_and_translator_muxes_soft_subtitles(
    settings, sample_video, tmp_path, monkeypatch
):
    def fake_transcribe(
        settings_arg, model_name, audio_path, language, duration, progress_cb, cancel_check,
        checkpoint_path=None, on_wait=None,
    ):
        cancel_check()
        progress_cb(0.5, latest_text="Hello", latest_start=0.0, latest_end=0.6)
        progress_cb(1.0, latest_text="Hello world", latest_start=0.0, latest_end=1.2)
        return Transcript(
            language="en",
            language_probability=0.99,
            duration=duration,
            segments=[
                Segment(
                    start=0.0,
                    end=1.2,
                    text="Hello world",
                    words=[Word(0.0, 0.6, "Hello"), Word(0.6, 1.2, " world")],
                )
            ],
        )

    class FakeTranslator:
        def __init__(self, settings_arg):
            self.warnings = []
            self.usage = {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
                "cached_tokens": 80,
                "requests": 2,
            }

        def translate(self, cues, **kwargs):
            kwargs["progress_cb"](1.0)
            kwargs["cancel_check"]()
            live_cb = kwargs.get("live_cb")
            if live_cb is not None:
                live_cb(cues[-1].text, "你好，世界", 1.0, cues[-1].start, cues[-1].end)
            return [replace(cue, text="你好，世界", lines=[]) for cue in cues]

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(pipeline, "LLMTranslator", FakeTranslator)

    reports: list[tuple[Stage, float]] = []
    live_details: list[dict] = []

    def report(stage, progress, **details):
        reports.append((stage, progress))
        if details:
            live_details.append(details)

    work_dir = tmp_path / "work"
    output_dir = tmp_path / "output"
    result = pipeline.run_pipeline(
        sample_video,
        JobParams(target_lang="zh", source_lang="auto", mux=True),
        settings,
        work_dir,
        output_dir,
        report,
        lambda: None,
    )

    assert result.translated is True
    assert result.detected_language == "en"
    assert {artifact.kind for artifact in result.artifacts} == {"subtitle", "video", "transcript"}
    srt = output_dir / "sample video.zh.srt"
    mp4 = output_dir / "sample video.zh.mp4"
    transcript = output_dir / "sample video.transcript.json"
    assert srt.is_file() and mp4.is_file() and transcript.is_file()
    assert "你好，世界" in srt.read_text(encoding="utf-8")
    assert passed_stage(reports, Stage.TRANSLATING)
    assert passed_stage(reports, Stage.MUXING)

    progress_values = [progress for _, progress in reports]
    assert progress_values == sorted(progress_values)
    assert any(item.get("latest_source_text") == "Hello world" for item in live_details)
    assert any(item.get("latest_translation_text") == "你好，世界" for item in live_details)
    assert any(item.get("detected_language") == "en" for item in live_details)
    assert any(
        item.get("latest_start") == 0.0 and item.get("latest_end") == 1.2
        for item in live_details
    )
    assert result.llm_prompt_tokens == 120
    assert result.llm_completion_tokens == 30
    assert result.llm_total_tokens == 150
    assert result.llm_cached_tokens == 80
    assert result.llm_requests == 2
    assert any(item.get("llm_total_tokens") == 150 for item in live_details)

    output_info = probe_media(mp4)
    assert output_info.has_video and output_info.has_audio
    assert output_info.subtitle_streams == 3
    track_titles = " ".join(track.title for track in output_info.subtitle_tracks)
    assert "原文" in track_titles and "译文" in track_titles and "双语" in track_titles


def passed_stage(reports, stage):
    return any(reported_stage == stage for reported_stage, _ in reports)


@requires_ffmpeg
def test_pipeline_sidecar_writes_srt_next_to_input_without_copying_video(
    settings, sample_video, tmp_path, monkeypatch
):
    def fake_transcribe(
        settings_arg, model_name, audio_path, language, duration, progress_cb, cancel_check,
        checkpoint_path=None, on_wait=None,
    ):
        cancel_check()
        progress_cb(1.0, latest_text="Hello world")
        return Transcript(
            language="en",
            language_probability=0.99,
            duration=duration,
            segments=[
                Segment(
                    start=0.0,
                    end=1.2,
                    text="Hello world",
                    words=[Word(0.0, 0.6, "Hello"), Word(0.6, 1.2, " world")],
                )
            ],
        )

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)
    output_dir = tmp_path / "sidecar-output"
    result = pipeline.run_pipeline(
        sample_video,
        JobParams(
            target_lang="en",
            source_lang="en",
            mux=True,
            output_mode="sidecar",
        ),
        settings,
        tmp_path / "sidecar-work",
        output_dir,
        lambda *args, **kwargs: None,
        lambda: None,
    )

    sidecar = sample_video.parent / "sample video.en.srt"
    assert sidecar.is_file()
    assert "Hello world" in sidecar.read_text(encoding="utf-8")
    assert {artifact.kind for artifact in result.artifacts} == {"subtitle", "transcript"}
    assert not (output_dir / "sample video.en.mp4").exists()
    assert any("原视频同目录" in warning for warning in result.warnings)


@requires_ffmpeg
def test_pipeline_per_job_vad_override(settings, sample_video, tmp_path, monkeypatch):
    settings.asr_vad_filter = True
    seen: dict[str, object] = {}

    def fake_transcribe(
        settings_arg, model_name, audio_path, language, duration, progress_cb, cancel_check,
        checkpoint_path=None, on_wait=None,
    ):
        seen["vad"] = settings_arg.asr_vad_filter
        seen["advanced"] = {
            "no_speech_threshold": settings_arg.asr_no_speech_threshold,
            "log_prob_threshold": settings_arg.asr_log_prob_threshold,
            "hallucination_silence_threshold": settings_arg.asr_hallucination_silence_threshold,
            "repetition_penalty": settings_arg.asr_repetition_penalty,
            "no_repeat_ngram_size": settings_arg.asr_no_repeat_ngram_size,
            "vad_threshold": settings_arg.asr_vad_threshold,
            "vad_min_silence_ms": settings_arg.asr_vad_min_silence_ms,
            "vad_speech_pad_ms": settings_arg.asr_vad_speech_pad_ms,
            "language_detection_segments": settings_arg.asr_language_detection_segments,
            "initial_prompt": settings_arg.asr_initial_prompt,
        }
        progress_cb(1.0, latest_text="Hello")
        return Transcript(
            language="en",
            language_probability=0.99,
            duration=duration,
            segments=[
                Segment(
                    start=0.0,
                    end=1.2,
                    text="Hello",
                    words=[Word(0.0, 1.2, "Hello")],
                )
            ],
        )

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)
    pipeline.run_pipeline(
        sample_video,
        JobParams(
            target_lang="en",
            source_lang="en",
            vad_filter=False,
            mux=False,
            asr={
                "no_speech_threshold": 0.45,
                "log_prob_threshold": -1.3,
                "hallucination_silence_threshold": 2.5,
                "repetition_penalty": 1.15,
                "no_repeat_ngram_size": 4,
                "vad_threshold": 0.6,
                "vad_min_silence_ms": 800,
                "vad_speech_pad_ms": 250,
                "language_detection_segments": 3,
                "initial_prompt": "人物名：测试",
            },
        ),
        settings,
        tmp_path / "work",
        tmp_path / "output",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert seen["vad"] is False
    assert settings.asr_vad_filter is True
    assert seen["advanced"] == {  # noqa: E501
        "no_speech_threshold": 0.45,
        "log_prob_threshold": -1.3,
        "hallucination_silence_threshold": 2.5,
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 4,
        "vad_threshold": 0.6,
        "vad_min_silence_ms": 800,
        "vad_speech_pad_ms": 250,
        "language_detection_segments": 3,
        "initial_prompt": "人物名：测试",
    }


def test_exclusive_stage_serializes_and_reports_waiting():
    first_entered = threading.Event()
    release_first = threading.Event()
    second_waiting = threading.Event()
    order: list[str] = []

    def first():
        with pipeline._exclusive_stage(Stage.TRANSLATING, lambda: None):
            first_entered.set()
            release_first.wait(5.0)
            order.append("first")

    def second():
        with pipeline._exclusive_stage(
            Stage.TRANSLATING, lambda: None, on_wait=second_waiting.set
        ):
            order.append("second")

    thread1 = threading.Thread(target=first)
    thread2 = threading.Thread(target=second)
    thread1.start()
    assert first_entered.wait(2.0)
    thread2.start()
    assert second_waiting.wait(2.0)
    assert order == []
    release_first.set()
    thread1.join(2.0)
    thread2.join(2.0)
    assert order == ["first", "second"]


def test_exclusive_stage_wait_can_be_cancelled():
    gate = pipeline._STAGE_GATES[Stage.MUXING]
    assert gate._active == 0
    with pipeline._exclusive_stage(Stage.MUXING, lambda: None, limit=1):
        def cancel() -> None:
            raise JobCancelled()

        with pytest.raises(JobCancelled):
            with pipeline._exclusive_stage(Stage.MUXING, cancel, limit=1):
                pass
    # The gate must still be usable after a cancelled waiter.
    with pipeline._exclusive_stage(Stage.MUXING, lambda: None, limit=1):
        pass


def test_exclusive_stage_allows_configured_parallelism():
    entered = threading.Event()
    third_waiting = threading.Event()
    release = threading.Event()
    active_order: list[int] = []

    def worker(index: int) -> None:
        with pipeline._exclusive_stage(
            Stage.MUXING,
            lambda: None,
            (lambda: third_waiting.set()) if index == 2 else None,
            limit=2,
        ):
            active_order.append(index)
            if len(active_order) == 2:
                entered.set()
            release.wait(5.0)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for thread in threads:
        thread.start()
    try:
        assert entered.wait(2.0)
        assert third_waiting.wait(2.0)
        assert len(active_order) == 2
        release.set()
    finally:
        release.set()
        for thread in threads:
            thread.join(3.0)
    assert sorted(active_order) == [0, 1, 2]


@requires_ffmpeg
def test_pipeline_reuses_cached_transcript_on_resume(settings, sample_video, tmp_path, monkeypatch):
    calls = {"asr": 0}

    def fake_transcribe(
        settings_arg, model_name, audio_path, language, duration, progress_cb, cancel_check,
        checkpoint_path=None, on_wait=None,
    ):
        calls["asr"] += 1
        progress_cb(1.0, latest_text="Hello", latest_start=0.0, latest_end=1.2)
        return Transcript(
            language="en",
            language_probability=0.99,
            duration=duration,
            segments=[
                Segment(
                    start=0.0,
                    end=1.2,
                    text="Hello",
                    words=[Word(0.0, 1.2, "Hello")],
                )
            ],
        )

    class FakeTranslator:
        def __init__(self, settings_arg):
            self.warnings = []

        def translate(self, cues, **kwargs):
            kwargs["progress_cb"](1.0)
            return [replace(cue, text="你好，世界", lines=[]) for cue in cues]

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(pipeline, "LLMTranslator", FakeTranslator)
    params = JobParams(target_lang="zh", source_lang="en", mux=False)
    work_dir = tmp_path / "work"
    output_dir = tmp_path / "output"
    for _ in range(2):
        result = pipeline.run_pipeline(
            sample_video,
            params,
            settings,
            work_dir,
            output_dir,
            lambda *args, **kwargs: None,
            lambda: None,
        )
        assert result.detected_language == "en"
        assert result.translated is True
    assert calls["asr"] == 1
    assert (work_dir / "transcript.json").is_file()


@requires_ffmpeg
def test_pipeline_preview_translates_during_asr_and_reports_full_usage(
    settings, sample_video, tmp_path, monkeypatch
):
    texts = ["Line one", "Line two", "Line three", "Line four"]
    preview_done = threading.Event()

    def fake_transcribe(
        settings_arg, model_name, audio_path, language, duration, progress_cb, cancel_check,
        checkpoint_path=None, on_wait=None,
    ):
        callback_durations: list[float] = []
        for index, text in enumerate(texts):
            start = index * 0.4
            end = start + 0.4
            tick = time.monotonic()
            progress_cb(
                (index + 1) / len(texts),
                latest_text=text,
                latest_start=start,
                latest_end=end,
                detected_language="en",
            )
            callback_durations.append(time.monotonic() - tick)
        # Recognition callbacks must not wait for the slow preview LLM call.
        assert max(callback_durations) < 0.15
        assert preview_done.wait(timeout=3.0)
        time.sleep(0.05)
        progress_cb(
            1.0,
            latest_text=texts[-1],
            latest_start=1.2,
            latest_end=1.6,
            detected_language="en",
        )
        return Transcript(
            language="en",
            language_probability=0.99,
            duration=duration,
            segments=[
                Segment(
                    start=index * 0.4,
                    end=index * 0.4 + 0.4,
                    text=text,
                    words=[Word(index * 0.4, index * 0.4 + 0.4, text)],
                )
                for index, text in enumerate(texts)
            ],
        )

    preview_calls: list[str] = []

    class FakeTranslator:
        instances = 0

        def __init__(self, settings_arg):
            FakeTranslator.instances += 1
            self.warnings = []
            if FakeTranslator.instances == 1:
                self.usage = {
                    "prompt_tokens": 50,
                    "completion_tokens": 10,
                    "total_tokens": 60,
                    "cached_tokens": 0,
                    "requests": 1,
                }
            else:
                self.usage = {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                    "cached_tokens": 80,
                    "requests": 2,
                }

        def translate_block(self, text, **kwargs):
            preview_calls.append(text)
            time.sleep(0.25)
            lines = text.splitlines()
            translated = "\n".join(f"临时译文{index}" for index in range(1, len(lines) + 1))
            if len(preview_calls) >= 2:
                preview_done.set()
            return translated

        def translate(self, cues, **kwargs):
            kwargs["progress_cb"](1.0)
            kwargs["cancel_check"]()
            return [replace(cue, text="最终译文", lines=[]) for cue in cues]

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(pipeline, "LLMTranslator", FakeTranslator)

    preview_settings = settings.model_copy(update={"preview_translation_segments": 2})
    reports: list[tuple[Stage, float, dict]] = []
    work_dir = tmp_path / "preview-work"
    output_dir = tmp_path / "preview-output"
    result = pipeline.run_pipeline(
        sample_video,
        JobParams(target_lang="zh", source_lang="en", mux=False),
        preview_settings,
        work_dir,
        output_dir,
        lambda stage, progress, **details: reports.append((stage, progress, details)),
        lambda: None,
    )

    assert preview_calls == ["Line one\nLine two", "Line three\nLine four"]
    preview_events = [
        details
        for stage, _, details in reports
        if stage == Stage.TRANSCRIBING and details.get("latest_translation_text")
    ]
    assert preview_events
    assert preview_events[-1]["latest_translation_text"] == "临时译文1\n临时译文2"
    assert preview_events[-1]["latest_translation_start"] == 0.8
    assert preview_events[-1]["latest_translation_end"] == 1.6
    assert result.translated is True
    assert result.llm_prompt_tokens == 170
    assert result.llm_completion_tokens == 40
    assert result.llm_total_tokens == 210
    assert result.llm_cached_tokens == 80
    assert result.llm_requests == 3
    srt = output_dir / "sample video.zh.srt"
    assert "最终译文" in srt.read_text(encoding="utf-8")
    assert "临时译文" not in srt.read_text(encoding="utf-8")


@requires_ffmpeg
def test_pipeline_bilingual_srt_contains_source_and_translation(
    settings, sample_video, tmp_path, monkeypatch
):
    def fake_transcribe(
        settings_arg, model_name, audio_path, language, duration, progress_cb, cancel_check,
        checkpoint_path=None, on_wait=None,
    ):
        cancel_check()
        progress_cb(1.0, latest_text="Hello world")
        return Transcript(
            language="en",
            language_probability=0.99,
            duration=duration,
            segments=[
                Segment(
                    start=0.0,
                    end=1.2,
                    text="Hello world",
                    words=[Word(0.0, 0.6, "Hello"), Word(0.6, 1.2, " world")],
                )
            ],
        )

    class FakeTranslator:
        def __init__(self, settings_arg):
            self.warnings = []
            self.usage = {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cached_tokens": 0,
                "requests": 1,
            }

        def translate(self, cues, **kwargs):
            kwargs["progress_cb"](1.0)
            kwargs["cancel_check"]()
            return [
                replace(cue, source_text=cue.text, text="你好，世界", lines=[])
                for cue in cues
            ]

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(pipeline, "LLMTranslator", FakeTranslator)
    output_dir = tmp_path / "bilingual-output"
    result = pipeline.run_pipeline(
        sample_video,
        JobParams(target_lang="zh", source_lang="en", mux=False),
        settings,
        tmp_path / "bilingual-work",
        output_dir,
        lambda *args, **kwargs: None,
        lambda: None,
    )
    translation_srt = output_dir / "sample video.zh.srt"
    source_srt = output_dir / "sample video.en.srt"
    bilingual_srt = output_dir / "sample video.zh.bilingual.srt"
    assert translation_srt.is_file() and source_srt.is_file() and bilingual_srt.is_file()
    assert "Hello world" in source_srt.read_text(encoding="utf-8")
    assert "Hello world" not in translation_srt.read_text(encoding="utf-8")
    assert "你好，世界" in translation_srt.read_text(encoding="utf-8")
    assert "Hello world\n你好，世界" in bilingual_srt.read_text(encoding="utf-8")
    subtitle_tracks = {
        artifact.track for artifact in result.artifacts if artifact.kind == "subtitle"
    }
    assert subtitle_tracks == {"source", "translation", "bilingual"}
    assert result.translated is True


@requires_ffmpeg
def test_pipeline_preview_translation_can_be_disabled_per_job(
    settings, sample_video, tmp_path, monkeypatch
):
    def fake_transcribe(
        settings_arg, model_name, audio_path, language, duration, progress_cb, cancel_check,
        checkpoint_path=None, on_wait=None,
    ):
        cancel_check()
        for index in range(3):
            progress_cb((index + 1) / 3, latest_text=f"Line {index}", latest_start=0.0, latest_end=0.4)
        return Transcript(
            language="en",
            language_probability=0.99,
            duration=duration,
            segments=[
                Segment(
                    start=0.0,
                    end=1.0,
                    text="Hello world",
                    words=[Word(0.0, 0.6, "Hello"), Word(0.6, 1.0, " world")],
                )
            ],
        )

    class FakeTranslator:
        def __init__(self, settings_arg):
            self.warnings = []
            self.usage = {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cached_tokens": 0,
                "requests": 1,
            }

        def translate_block(self, *args, **kwargs):
            raise AssertionError("preview translation should be disabled for this job")

        def translate(self, cues, **kwargs):
            kwargs["progress_cb"](1.0)
            kwargs["cancel_check"]()
            return [replace(cue, source_text=cue.text, text="你好", lines=[]) for cue in cues]

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(pipeline, "LLMTranslator", FakeTranslator)
    preview_settings = settings.model_copy(update={"preview_translation": True, "preview_translation_segments": 1})
    result = pipeline.run_pipeline(
        sample_video,
        JobParams(target_lang="zh", source_lang="en", mux=False, preview_translation=False),
        preview_settings,
        tmp_path / "work-off",
        tmp_path / "out-off",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.translated is True
    assert "你好" in (tmp_path / "out-off" / "sample video.zh.srt").read_text(encoding="utf-8")


def _install_fake_asr(monkeypatch, text="Hello world", language="en"):
    def fake_transcribe(
        settings_arg, model_name, audio_path, language_arg, duration, progress_cb, cancel_check,
        checkpoint_path=None, on_wait=None,
    ):
        cancel_check()
        progress_cb(1.0, latest_text=text, latest_start=0.0, latest_end=1.0)
        return Transcript(
            language=language,
            language_probability=0.99,
            duration=duration,
            segments=[
                Segment(
                    start=0.0,
                    end=1.2,
                    text=text,
                    words=[Word(0.0, 0.6, text.split()[0]), Word(0.6, 1.2, " ".join(text.split()[1:]) or "x")],
                )
            ],
        )

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)


class _FakeTranslator:
    def __init__(self, settings_arg):
        self.warnings = []
        self.usage = {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cached_tokens": 0,
            "requests": 1,
        }

    def translate(self, cues, **kwargs):
        kwargs["progress_cb"](1.0)
        kwargs["cancel_check"]()
        return [replace(cue, source_text=cue.text, text="你好，世界", lines=[]) for cue in cues]


@requires_ffmpeg
def test_pipeline_replace_embeds_subtitle_and_atomically_replaces_original(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    monkeypatch.setattr(pipeline, "LLMTranslator", _FakeTranslator)
    nas_dir = tmp_path / "nas"
    nas_dir.mkdir()
    video = nas_dir / "replace me.mp4"
    shutil.copyfile(sample_video, video)
    original_info = probe_media(video)
    settings.preview_translation = False
    params = JobParams(
        target_lang="zh",
        source_lang="en",
        output_mode="replace",
        mux=True,
    )
    result = pipeline.run_pipeline(
        video,
        params,
        settings,
        tmp_path / "work-replace",
        tmp_path / "out-replace",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.output_mode_actual == "replace"
    assert video.is_file()
    replaced_info = probe_media(video)
    assert replaced_info.has_video and replaced_info.has_audio
    assert replaced_info.subtitle_streams == original_info.subtitle_streams + 3
    titles = " ".join(track.title for track in replaced_info.subtitle_tracks)
    assert "原文" in titles and "译文" in titles and "双语" in titles
    assert any("SubtitleDock" in track.title for track in replaced_info.subtitle_tracks)
    assert result.result_size == video.stat().st_size
    assert result.result_mtime_ns == video.stat().st_mtime_ns
    assert not (nas_dir / "replace me.zh.srt").exists()
    assert not list(nas_dir.glob(".*subtitledock-tmp-*"))
    assert {artifact.kind for artifact in result.artifacts} == {"subtitle", "transcript"}
    assert any("已内嵌字幕并替换原视频" in warning for warning in result.warnings)

    # A forced re-run replaces the previous SubtitleDock track instead of stacking duplicates.
    pipeline.run_pipeline(
        video,
        params,
        settings,
        tmp_path / "work-replace-2",
        tmp_path / "out-replace-2",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    rerun_info = probe_media(video)
    assert rerun_info.subtitle_streams == original_info.subtitle_streams + 3
    assert not list(nas_dir.glob(".*subtitledock-tmp-*"))


def _make_container(sample_video, output, *extra: str):
    ffmpeg = shutil.which("ffmpeg")
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(sample_video),
            *extra,
            str(output),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr[-300:]
    return output


def test_unique_remux_target_avoids_existing_mp4(tmp_path):
    video = tmp_path / "episode.ts"
    video.write_bytes(b"x")
    assert pipeline._unique_remux_target(video, "zh") == tmp_path / "episode.mp4"
    (tmp_path / "episode.mp4").write_bytes(b"existing")
    assert pipeline._unique_remux_target(video, "zh") == tmp_path / "episode.zh.mp4"
    (tmp_path / "episode.zh.mp4").write_bytes(b"existing")
    assert pipeline._unique_remux_target(video, "zh") == tmp_path / "episode.zh.2.mp4"


@requires_ffmpeg
def test_pipeline_replace_remuxes_avi_to_mp4_with_embedded_subtitles(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    monkeypatch.setattr(pipeline, "LLMTranslator", _FakeTranslator)
    nas_dir = tmp_path / "nas-avi"
    nas_dir.mkdir()
    video = nas_dir / "legacy.avi"
    _make_container(
        sample_video, video, "-c:v", "mpeg4", "-q:v", "5", "-c:a", "mp2"
    )
    settings.preview_translation = False
    params = JobParams(target_lang="zh", source_lang="en", output_mode="replace", mux=True)
    result = pipeline.run_pipeline(
        video,
        params,
        settings,
        tmp_path / "work-avi",
        tmp_path / "out-avi",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    target = nas_dir / "legacy.mp4"
    assert result.output_mode_actual == "replace"
    assert result.result_path == str(target)
    assert target.is_file()
    assert not video.exists()
    info = probe_media(target)
    assert info.has_video and info.has_audio
    assert info.subtitle_streams == 3
    titles = " ".join(track.title for track in info.subtitle_tracks)
    assert "原文" in titles and "译文" in titles and "双语" in titles
    assert not list(nas_dir.glob("*.srt"))
    assert not list(nas_dir.glob(".*subtitledock-tmp-*"))
    assert result.result_size == target.stat().st_size
    assert any("转封装为 MP4" in warning for warning in result.warnings)

    # A forced rerun on the remuxed MP4 replaces the SubtitleDock tracks
    # instead of stacking three more duplicates.
    rerun = pipeline.run_pipeline(
        target,
        params,
        settings,
        tmp_path / "work-avi-rerun",
        tmp_path / "out-avi-rerun",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert rerun.output_mode_actual == "replace"
    assert rerun.result_path is None
    assert probe_media(target).subtitle_streams == 3


@requires_ffmpeg
def test_pipeline_replace_remuxes_ts_with_stream_copy(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    monkeypatch.setattr(pipeline, "LLMTranslator", _FakeTranslator)
    nas_dir = tmp_path / "nas-ts"
    nas_dir.mkdir()
    video = nas_dir / "broadcast.ts"
    _make_container(sample_video, video, "-c", "copy", "-f", "mpegts")
    settings.preview_translation = False
    result = pipeline.run_pipeline(
        video,
        JobParams(target_lang="zh", source_lang="en", output_mode="replace", mux=True),
        settings,
        tmp_path / "work-ts",
        tmp_path / "out-ts",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    target = nas_dir / "broadcast.mp4"
    assert result.output_mode_actual == "replace"
    assert result.result_path == str(target)
    assert target.is_file() and not video.exists()
    info = probe_media(target)
    assert info.has_video and info.has_audio
    assert info.subtitle_streams == 3
    assert not list(nas_dir.glob("*.srt"))
    assert not any("重新编码" in warning for warning in result.warnings)


@requires_ffmpeg
def test_pipeline_replace_remux_publish_failure_keeps_original_and_falls_back(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    monkeypatch.setattr(pipeline, "LLMTranslator", _FakeTranslator)
    nas_dir = tmp_path / "nas-remux-fail"
    nas_dir.mkdir()
    video = nas_dir / "legacy.avi"
    _make_container(
        sample_video, video, "-c:v", "mpeg4", "-q:v", "5", "-c:a", "mp2"
    )
    before = video.read_bytes()
    settings.preview_translation = False

    def fail_publish(*args, **kwargs):
        raise ReplaceFallback("模拟转封装发布失败")

    monkeypatch.setattr(pipeline, "publish_replaced_video", fail_publish)
    result = pipeline.run_pipeline(
        video,
        JobParams(target_lang="zh", source_lang="en", output_mode="replace", mux=True),
        settings,
        tmp_path / "work-remux-fail",
        tmp_path / "out-remux-fail",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.output_mode_actual == "fallback_sidecar"
    assert video.read_bytes() == before
    assert not (nas_dir / "legacy.mp4").exists()
    assert (nas_dir / "legacy.en.srt").is_file()
    assert (nas_dir / "legacy.zh.srt").is_file()
    assert (nas_dir / "legacy.zh.bilingual.srt").is_file()
    assert any("模拟转封装发布失败" in warning for warning in result.warnings)
    assert not list(nas_dir.glob(".*subtitledock-tmp-*"))


@requires_ffmpeg
def test_pipeline_replace_remux_can_be_disabled(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    monkeypatch.setattr(pipeline, "LLMTranslator", _FakeTranslator)
    nas_dir = tmp_path / "nas-remux-off"
    nas_dir.mkdir()
    video = nas_dir / "legacy.avi"
    _make_container(
        sample_video, video, "-c:v", "mpeg4", "-q:v", "5", "-c:a", "mp2"
    )
    before = video.read_bytes()
    settings = settings.model_copy(update={"replace_remux_to_mp4": False})
    result = pipeline.run_pipeline(
        video,
        JobParams(target_lang="zh", source_lang="en", output_mode="replace", mux=True),
        settings,
        tmp_path / "work-remux-off",
        tmp_path / "out-remux-off",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.output_mode_actual == "fallback_sidecar"
    assert video.read_bytes() == before
    assert not (nas_dir / "legacy.mp4").exists()
    assert (nas_dir / "legacy.zh.srt").is_file()


@requires_ffmpeg
def test_pipeline_replace_publish_failure_keeps_original_and_falls_back(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    nas_dir = tmp_path / "nas-fail"
    nas_dir.mkdir()
    video = nas_dir / "keep me.mp4"
    shutil.copyfile(sample_video, video)
    before = video.read_bytes()
    settings.preview_translation = False

    def fail_publish(*args, **kwargs):
        raise ReplaceFallback("模拟暂存校验失败")

    monkeypatch.setattr(pipeline, "publish_replaced_video", fail_publish)
    result = pipeline.run_pipeline(
        video,
        JobParams(target_lang="en", source_lang="en", output_mode="replace", mux=True),
        settings,
        tmp_path / "work-fail",
        tmp_path / "out-fail",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.output_mode_actual == "fallback_sidecar"
    assert video.read_bytes() == before
    assert (nas_dir / "keep me.en.srt").is_file()
    assert any("模拟暂存校验失败" in warning for warning in result.warnings)
    assert not list(nas_dir.glob(".*subtitledock-tmp-*"))


@requires_ffmpeg
def test_pipeline_replace_works_for_mkv_and_keeps_existing_subtitle_tracks(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    nas_dir = tmp_path / "nas-mkv"
    nas_dir.mkdir()
    video = nas_dir / "episode.mkv"
    shutil.copyfile(sample_video, video)
    original_info = probe_media(video)
    settings.preview_translation = False
    params = JobParams(target_lang="en", source_lang="en", output_mode="replace", mux=True)
    result = pipeline.run_pipeline(
        video,
        params,
        settings,
        tmp_path / "work-mkv",
        tmp_path / "out-mkv",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.output_mode_actual == "replace"
    info = probe_media(video)
    assert info.subtitle_streams == original_info.subtitle_streams + 1
    assert any("SubtitleDock" in track.title for track in info.subtitle_tracks)
    assert not (nas_dir / "episode.en.srt").exists()
    assert not list(nas_dir.glob(".*subtitledock-tmp-*"))

    # Forced re-run replaces the previous SubtitleDock subtitle track.
    pipeline.run_pipeline(
        video,
        params,
        settings,
        tmp_path / "work-mkv-2",
        tmp_path / "out-mkv-2",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert probe_media(video).subtitle_streams == original_info.subtitle_streams + 1


@requires_ffmpeg
def test_pipeline_reuses_cached_transcript_without_extraction_or_asr(
    settings, sample_video, tmp_path, monkeypatch
):
    def fail_extract(*args, **kwargs):
        raise AssertionError("extract_audio must be skipped when a transcript is cached")

    def fail_transcribe(*args, **kwargs):
        raise AssertionError("transcribe_audio must be skipped when a transcript is cached")

    class FakeTranslator:
        def __init__(self, settings_arg):
            self.warnings = []
            self.usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "requests": 1}

        def translate(self, cues, **kwargs):
            kwargs["progress_cb"](1.0)
            kwargs["cancel_check"]()
            return [replace(cue, text="你好，世界", lines=[]) for cue in cues]

    monkeypatch.setattr(pipeline, "extract_audio", fail_extract)
    monkeypatch.setattr(pipeline, "transcribe_audio", fail_transcribe)
    monkeypatch.setattr(pipeline, "LLMTranslator", FakeTranslator)

    work_dir = tmp_path / "work"
    output_dir = tmp_path / "out"
    work_dir.mkdir()
    params = JobParams(target_lang="zh", source_lang="ja")
    model_name = (params.model or settings.asr_model).strip()
    signature = pipeline._asr_signature(model_name, params, settings)
    (work_dir / "transcript.json").write_text(
        json.dumps(
            {
                "input": sample_video.name,
                "model": model_name,
                "detected_language": "ja",
                "language_probability": 0.95,
                "duration": 2.0,
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "こんにちは", "words": []},
                    {"start": 1.0, "end": 2.0, "text": "世界", "words": []},
                ],
                "asr_signature": signature,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (work_dir / "transcript.signature").write_text(signature, encoding="utf-8")

    reports: list[tuple[Stage, float]] = []

    def report(stage, progress, **details):
        reports.append((stage, progress))

    result = pipeline.run_pipeline(
        sample_video,
        params,
        settings,
        work_dir,
        output_dir,
        report,
        lambda: None,
    )

    assert result.translated is True
    assert result.detected_language == "ja"
    assert result.llm_total_tokens == 15
    srt = output_dir / "sample video.zh.srt"
    assert srt.is_file() and "你好，世界" in srt.read_text(encoding="utf-8")
    stages = [stage for stage, _ in reports]
    assert Stage.EXTRACTING not in stages
    assert Stage.TRANSCRIBING in stages
    assert Stage.TRANSLATING in stages
    progress_values = [progress for _, progress in reports]
    assert progress_values == sorted(progress_values)
    # Resume starts at the end of ASR instead of dropping back to low progress.
    assert min(progress_values) >= 65.0
    assert not (work_dir / "audio16k.wav").exists()


@requires_ffmpeg
def test_pipeline_replace_publish_does_not_hold_mux_gate(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    settings.preview_translation = False
    settings.mux_concurrency = 1
    nas_dir = tmp_path / "nas-publish"
    nas_dir.mkdir()
    video = nas_dir / "publish.mp4"
    shutil.copyfile(sample_video, video)

    publish_entered = threading.Event()
    release_publish = threading.Event()

    def slow_publish(*args, **kwargs):
        publish_entered.set()
        assert release_publish.wait(5.0)
        raise ReplaceFallback("simulated slow publish")

    monkeypatch.setattr(pipeline, "publish_replaced_video", slow_publish)
    result_holder: dict[str, object] = {}

    def run_pipeline_call() -> None:
        result_holder["result"] = pipeline.run_pipeline(
            video,
            JobParams(target_lang="en", source_lang="en", output_mode="replace", mux=True),
            settings,
            tmp_path / "work-pub",
            tmp_path / "out-pub",
            lambda *args, **kwargs: None,
            lambda: None,
        )

    runner_thread = threading.Thread(target=run_pipeline_call, daemon=True)
    runner_thread.start()
    gate_acquired = threading.Event()
    gate_thread = None
    try:
        assert publish_entered.wait(5.0)

        def try_acquire_mux_gate() -> None:
            with pipeline._exclusive_stage(Stage.MUXING, lambda: None, limit=1):
                gate_acquired.set()

        gate_thread = threading.Thread(target=try_acquire_mux_gate, daemon=True)
        gate_thread.start()
        assert gate_acquired.wait(1.0)
    finally:
        release_publish.set()
        runner_thread.join(5.0)
        if gate_thread is not None:
            gate_thread.join(2.0)
    assert not runner_thread.is_alive()
    result = result_holder.get("result")
    assert result is not None
    assert result.output_mode_actual == "fallback_sidecar"


@requires_ffmpeg
def test_pipeline_replace_reads_local_source_copy_for_extract_and_mux(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    settings.preview_translation = False
    settings.cache_source_local = True
    nas_dir = tmp_path / "nas-local-copy"
    nas_dir.mkdir()
    video = nas_dir / "localcopy.mp4"
    shutil.copyfile(sample_video, video)
    work_dir = tmp_path / "work-local-copy"

    seen: dict[str, object] = {}
    real_extract = pipeline.extract_audio
    real_mux = pipeline.mux_embedded_local

    def spy_extract(source, *args, **kwargs):
        seen["extract"] = source
        return real_extract(source, *args, **kwargs)

    def spy_mux(source, *args, **kwargs):
        seen["mux"] = source
        return real_mux(source, *args, **kwargs)

    monkeypatch.setattr(pipeline, "extract_audio", spy_extract)
    monkeypatch.setattr(pipeline, "mux_embedded_local", spy_mux)

    result = pipeline.run_pipeline(
        video,
        JobParams(target_lang="en", source_lang="en", output_mode="replace", mux=True),
        settings,
        work_dir,
        tmp_path / "out-local-copy",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.output_mode_actual == "replace"
    local_copy = work_dir / "source.mp4"
    assert local_copy.is_file()
    assert seen["extract"] == local_copy
    assert seen["mux"] == local_copy


@requires_ffmpeg
def test_pipeline_bandwidth_limit_caches_source_locally(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    settings.preview_translation = False
    assert settings.cache_source_local is False
    from subtitledock import bandwidth

    bandwidth.configure(80.0)
    nas_dir = tmp_path / "nas-bandwidth"
    nas_dir.mkdir()
    video = nas_dir / "limited.mp4"
    shutil.copyfile(sample_video, video)
    work_dir = tmp_path / "work-bandwidth"

    seen: dict[str, object] = {}
    real_extract = pipeline.extract_audio

    def spy_extract(source, *args, **kwargs):
        seen["extract"] = source
        return real_extract(source, *args, **kwargs)

    monkeypatch.setattr(pipeline, "extract_audio", spy_extract)

    pipeline.run_pipeline(
        video,
        JobParams(target_lang="en", source_lang="en", output_mode="replace", mux=True),
        settings,
        work_dir,
        tmp_path / "out-bandwidth",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    try:
        local_copy = work_dir / "source.mp4"
        assert local_copy.is_file()
        assert seen["extract"] == local_copy
    finally:
        from subtitledock import bandwidth

        bandwidth.configure(0.0)


@requires_ffmpeg
def test_pipeline_replace_reads_original_when_source_cache_disabled(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    settings.preview_translation = False
    assert settings.cache_source_local is False
    nas_dir = tmp_path / "nas-direct-read"
    nas_dir.mkdir()
    video = nas_dir / "direct.mp4"
    shutil.copyfile(sample_video, video)
    work_dir = tmp_path / "work-direct-read"

    seen: dict[str, object] = {}
    real_extract = pipeline.extract_audio
    real_mux = pipeline.mux_embedded_local

    def spy_extract(source, *args, **kwargs):
        seen["extract"] = source
        return real_extract(source, *args, **kwargs)

    def spy_mux(source, *args, **kwargs):
        seen["mux"] = source
        return real_mux(source, *args, **kwargs)

    monkeypatch.setattr(pipeline, "extract_audio", spy_extract)
    monkeypatch.setattr(pipeline, "mux_embedded_local", spy_mux)

    result = pipeline.run_pipeline(
        video,
        JobParams(target_lang="en", source_lang="en", output_mode="replace", mux=True),
        settings,
        work_dir,
        tmp_path / "out-direct-read",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.output_mode_actual == "replace"
    assert not (work_dir / "source.mp4").exists()
    assert seen["extract"] == video
    assert seen["mux"] == video


@requires_ffmpeg
def test_pipeline_replace_reuses_verified_local_mux_after_interruption(
    settings, sample_video, tmp_path, monkeypatch
):
    _install_fake_asr(monkeypatch)
    settings.preview_translation = False
    nas_dir = tmp_path / "nas-resume-mux"
    nas_dir.mkdir()
    video = nas_dir / "resume.mp4"
    shutil.copyfile(sample_video, video)
    work_dir = tmp_path / "work-resume-mux"
    work_dir.mkdir()
    local_embed = work_dir / "subtitledock-embed.mp4"
    local_embed.write_bytes(b"verified local mux")

    def verify_ok(*args, **kwargs):
        return probe_media(sample_video)

    def fail_mux(*args, **kwargs):
        raise AssertionError("completed local mux should be reused")

    publish_called = {}

    def fake_publish(source, original, *args, **kwargs):
        publish_called["source"] = Path(source)
        return Path(original).stat().st_size, Path(original).stat().st_mtime_ns

    monkeypatch.setattr(pipeline, "verify_embedded_media", verify_ok)
    monkeypatch.setattr(pipeline, "mux_embedded_local", fail_mux)
    monkeypatch.setattr(pipeline, "publish_replaced_video", fake_publish)

    from pathlib import Path

    result = pipeline.run_pipeline(
        video,
        JobParams(target_lang="en", source_lang="en", output_mode="replace", mux=True),
        settings,
        work_dir,
        tmp_path / "out-resume-mux",
        lambda *args, **kwargs: None,
        lambda: None,
    )
    assert result.output_mode_actual == "replace"
    assert publish_called["source"] == local_embed


def test_local_source_copy_resumes_unchanged_partial_file(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x" * 100)
    dest = tmp_path / "source-cache.mp4"
    partial = dest.with_name(dest.name + ".part")
    meta = dest.with_name(dest.name + ".part.json")
    partial.write_bytes(b"x" * 25)
    meta.write_text(
        json.dumps({"mtime_ns": source.stat().st_mtime_ns, "size": 100}),
        encoding="utf-8",
    )
    events: list[float] = []
    pipeline._cache_local_source(source, dest, 100, events.append, lambda: None)
    assert dest.read_bytes() == source.read_bytes()
    assert not partial.exists() and not meta.exists()
    assert events[0] == 0.25
    assert events[-1] == 1.0

    # A stale partial file (source changed) must not be spliced: restart copy.
    dest.unlink()
    partial.write_bytes(b"y" * 25)
    meta.write_text(json.dumps({"mtime_ns": -1, "size": 100}), encoding="utf-8")
    events.clear()
    pipeline._cache_local_source(source, dest, 100, events.append, lambda: None)
    assert dest.read_bytes() == source.read_bytes()
    assert events == [1.0]


def test_cached_chinese_transcript_is_simplified(tmp_path):
    transcript = Transcript(
        language="zh",
        language_probability=0.99,
        duration=3.0,
        segments=[
            Segment(
                start=0.0,
                end=3.0,
                text="這是漢字",
                words=[Word(0.0, 1.0, "這是"), Word(1.0, 3.0, "漢字")],
            )
        ],
    )
    payload = pipeline._transcript_payload(
        "a.mp4", "large-v3", transcript, asr_signature="sig"
    )
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    simplified = pipeline._load_cached_transcript(
        path, "large-v3", "sig", simplify_zh=True
    )
    assert simplified is not None
    assert simplified.segments[0].text == "这是汉字"
    assert [w.word for w in simplified.segments[0].words] == ["这是", "汉字"]

    raw = pipeline._load_cached_transcript(
        path, "large-v3", "sig", simplify_zh=False
    )
    assert raw is not None
    assert raw.segments[0].text == "這是漢字"


def test_pipeline_skips_cached_chinese_transcript_when_option_enabled(
    tmp_path, settings, monkeypatch
):
    from subtitledock import pipeline, skipzh
    from subtitledock.errors import SourceLanguageSkipped
    from subtitledock.schemas import JobParams

    skipzh.configure(True)
    params = JobParams(target_lang="zh", source_lang="auto")
    work_dir = tmp_path / "work"
    output_dir = tmp_path / "out"
    work_dir.mkdir()
    model_name = (params.model or settings.asr_model).strip()
    signature = pipeline._asr_signature(model_name, params, settings)
    (work_dir / "transcript.json").write_text(
        json.dumps(
            {
                "input": "cn.mp4",
                "model": model_name,
                "detected_language": "zh",
                "language_probability": 0.97,
                "duration": 2.0,
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "你好", "words": []},
                ],
                "asr_signature": signature,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (work_dir / "transcript.signature").write_text(signature, encoding="utf-8")
    video = tmp_path / "cn.mp4"
    video.write_bytes(b"x")

    def fail(*args, **kwargs):
        raise AssertionError("ASR path must not run for a skipped Chinese transcript")

    monkeypatch.setattr(pipeline, "extract_audio", fail)
    monkeypatch.setattr(pipeline, "transcribe_audio", fail)
    with pytest.raises(SourceLanguageSkipped):
        pipeline.run_pipeline(
            video,
            params,
            settings,
            work_dir,
            output_dir,
            lambda *args, **kwargs: None,
            lambda: None,
        )


@requires_ffmpeg
def test_pipeline_retranslate_caches_source_locally_under_bandwidth_limit(
    settings, sample_video, tmp_path, monkeypatch
):
    """Retranslation skips extraction/ASR, but replace muxing must still read a
    throttled local copy instead of hitting the NAS directly from ffmpeg."""
    from subtitledock import bandwidth

    assert settings.cache_source_local is False
    settings.preview_translation = False
    bandwidth.configure(80.0)
    nas_dir = tmp_path / "nas-retranslate"
    nas_dir.mkdir()
    video = nas_dir / "retranslate.mp4"
    shutil.copyfile(sample_video, video)
    work_dir = tmp_path / "work-retranslate"
    output_dir = tmp_path / "out-retranslate"
    work_dir.mkdir()

    def fail_extract(*args, **kwargs):
        raise AssertionError("extract_audio must be skipped for cached transcripts")

    def fail_transcribe(*args, **kwargs):
        raise AssertionError("transcribe_audio must be skipped for cached transcripts")

    class FakeTranslator:
        def __init__(self, settings_arg):
            self.warnings = []
            self.usage = {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cached_tokens": 0,
                "requests": 1,
            }

        def translate(self, cues, **kwargs):
            kwargs["progress_cb"](1.0)
            kwargs["cancel_check"]()
            return [replace(cue, text="你好", lines=[]) for cue in cues]

    monkeypatch.setattr(pipeline, "extract_audio", fail_extract)
    monkeypatch.setattr(pipeline, "transcribe_audio", fail_transcribe)
    monkeypatch.setattr(pipeline, "LLMTranslator", FakeTranslator)

    seen: dict[str, object] = {}
    real_mux = pipeline.mux_embedded_local

    def spy_mux(source, *args, **kwargs):
        seen["mux"] = source
        return real_mux(source, *args, **kwargs)

    monkeypatch.setattr(pipeline, "mux_embedded_local", spy_mux)

    params = JobParams(
        target_lang="zh", source_lang="ja", output_mode="replace", mux=True
    )
    model_name = (params.model or settings.asr_model).strip()
    signature = pipeline._asr_signature(model_name, params, settings)
    (work_dir / "transcript.json").write_text(
        json.dumps(
            {
                "input": video.name,
                "model": model_name,
                "detected_language": "ja",
                "language_probability": 0.95,
                "duration": 2.0,
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "こんにちは", "words": []},
                ],
                "asr_signature": signature,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (work_dir / "transcript.signature").write_text(signature, encoding="utf-8")

    reports: list[tuple[Stage, float]] = []

    def report(stage, progress, **details):
        reports.append((stage, progress))

    try:
        result = pipeline.run_pipeline(
            video,
            params,
            settings,
            work_dir,
            output_dir,
            report,
            lambda: None,
        )
    finally:
        bandwidth.configure(0.0)

    assert result.output_mode_actual == "replace"
    local_copy = work_dir / "source.mp4"
    assert local_copy.is_file()
    assert seen["mux"] == local_copy
    progress_values = [progress for _, progress in reports]
    assert progress_values == sorted(progress_values)
