from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import subtitledock.asr as asr


class FakeSegment:
    start = 0.0
    end = 1.0
    text = "こんにちは"
    words = []


class FakeModel:
    def __init__(self):
        self.detect_calls: list[bool] = []
        self.detect_kwargs: list[dict] = []
        self.transcribe_options: list[dict] = []
        self.audio_lengths: list[int] = []

    def detect_language(self, audio, vad_filter=False, **kwargs):
        self.detect_calls.append(vad_filter)
        self.detect_kwargs.append(dict(kwargs))
        return "ja", 0.94, [("ja", 0.94)]

    def transcribe(self, audio, **options):
        self.transcribe_options.append(dict(options))
        self.audio_lengths.append(len(audio) if hasattr(audio, "__len__") else 0)
        info = SimpleNamespace(
            duration=2.0,
            language=options.get("language") or "en",
            language_probability=0.5,
        )
        return iter([FakeSegment()]), info


def test_auto_language_detection_uses_vad_even_when_transcription_vad_is_off(
    settings, monkeypatch
):
    settings.asr_vad_filter = False
    settings.asr_language_detection_vad = True
    fake_model = FakeModel()
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: fake_model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())

    transcript = asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        None,
        2.0,
        lambda *args, **kwargs: None,
        lambda: None,
    )

    assert fake_model.detect_calls == [True]
    assert fake_model.transcribe_options[0]["language"] == "ja"
    assert fake_model.transcribe_options[0]["vad_filter"] is False
    assert transcript.language == "ja"
    assert transcript.language_probability == 0.94
    assert transcript.segments[0].text == "こんにちは"


def test_fixed_language_skips_language_detection(settings, monkeypatch):
    fake_model = FakeModel()
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: fake_model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())

    asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        "en",
        2.0,
        lambda *args, **kwargs: None,
        lambda: None,
    )

    assert fake_model.detect_calls == []
    assert fake_model.transcribe_options[0]["language"] == "en"


def test_asr_progress_includes_segment_timestamps(settings, monkeypatch):
    class TimedSegment:
        start = 1.25
        end = 3.5
        text = " こんにちは "
        words = []

    class TimedModel(FakeModel):
        def transcribe(self, audio, **options):
            self.transcribe_options.append(dict(options))
            info = SimpleNamespace(duration=10.0, language=options.get("language"), language_probability=0.9)
            return iter([TimedSegment()]), info

    fake_model = TimedModel()
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: fake_model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())
    events: list[tuple[float, dict]] = []

    transcript = asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        "ja",
        10.0,
        lambda fraction, **kwargs: events.append((fraction, kwargs)),
        lambda: None,
    )

    assert transcript.segments[0].start == 1.25
    assert transcript.segments[0].end == 3.5
    assert events[-1] == (
        0.35,
        {
            "latest_text": "こんにちは",
            "latest_start": 1.25,
            "latest_end": 3.5,
            "detected_language": "ja",
        },
    )


def test_advanced_asr_settings_are_forwarded(settings, monkeypatch):
    settings = settings.model_copy(
        update={
            "asr_vad_filter": True,
            "asr_language_detection_vad": True,
            "asr_no_speech_threshold": 0.4,
            "asr_log_prob_threshold": -1.5,
            "asr_hallucination_silence_threshold": 3.0,
            "asr_repetition_penalty": 1.2,
            "asr_no_repeat_ngram_size": 4,
            "asr_vad_threshold": 0.6,
            "asr_vad_min_silence_ms": 750,
            "asr_vad_speech_pad_ms": 200,
            "asr_language_detection_segments": 3,
            "asr_initial_prompt": "测试提示",
        }
    )
    fake_model = FakeModel()
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: fake_model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())

    asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        None,
        2.0,
        lambda *args, **kwargs: None,
        lambda: None,
    )

    options = fake_model.transcribe_options[0]
    assert options["no_speech_threshold"] == 0.4
    assert options["log_prob_threshold"] == -1.5
    assert options["hallucination_silence_threshold"] == 3.0
    assert options["repetition_penalty"] == 1.2
    assert options["no_repeat_ngram_size"] == 4
    assert options["initial_prompt"] == "测试提示"
    assert options["vad_parameters"] == {
        "threshold": 0.6,
        "min_silence_duration_ms": 750,
        "speech_pad_ms": 200,
    }
    detect_kwargs = fake_model.detect_kwargs[0]
    assert detect_kwargs["language_detection_segments"] == 3
    assert detect_kwargs["vad_parameters"] == options["vad_parameters"]


def test_asr_checkpoint_resume_continues_from_last_segment(settings, tmp_path, monkeypatch):
    import pytest

    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    from subtitledock.errors import PipelineError

    audio = np.zeros(16000 * 10, dtype=np.float32)

    class Seg:
        def __init__(self, start, end, text):
            self.start = start
            self.end = end
            self.text = text
            self.words = []

    class FirstModel(FakeModel):
        def transcribe(self, audio, **options):
            self.audio_lengths.append(len(audio))
            info = SimpleNamespace(duration=10.0, language="ja", language_probability=0.9)
            return (
                iter([Seg(0.0, 1.0, "one"), Seg(1.0, 2.0, "two"), Seg(2.0, 9.0, "boom")]),
                info,
            )

    class ResumeModel(FakeModel):
        def transcribe(self, audio, **options):
            self.audio_lengths.append(len(audio))
            info = SimpleNamespace(duration=8.0, language="ja", language_probability=0.9)
            return iter([Seg(0.0, 0.2, "dup"), Seg(0.3, 1.2, "three")]), info

    checkpoint = tmp_path / "asr_checkpoint.jsonl"
    model_one = FirstModel()
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: model_one)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: audio)

    def crash_on_boom(fraction, **kwargs):
        if kwargs.get("latest_text") == "two":
            raise RuntimeError("simulated process interruption")

    with pytest.raises(PipelineError):
        asr.transcribe_audio(
            settings,
            "large-v3",
            "unused.wav",
            None,
            10.0,
            crash_on_boom,
            lambda: None,
            checkpoint_path=checkpoint,
        )
    lines = checkpoint.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3  # meta + two saved segments

    model_two = ResumeModel()
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: model_two)
    events: list[tuple[float, dict]] = []
    transcript = asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        None,
        10.0,
        lambda fraction, **kwargs: events.append((fraction, kwargs)),
        lambda: None,
        checkpoint_path=checkpoint,
    )

    # A saved language avoids running detection again, and only the remaining
    # audio (10s minus the 1.8s offset) is sent to the model.
    assert model_two.detect_calls == []
    assert abs(model_two.audio_lengths[0] - int((10.0 - 1.8) * 16000)) <= 1
    assert [segment.text for segment in transcript.segments] == ["one", "two", "three"]
    assert [segment.start for segment in transcript.segments] == [0.0, 1.0, 2.1]
    assert transcript.language == "ja"
    assert transcript.language_probability == 0.94
    assert events[0][1] == {
        "latest_text": "two",
        "latest_start": 1.0,
        "latest_end": 2.0,
        "detected_language": "ja",
    }
    assert events[-1][1]["latest_text"] == "three"
    assert events[-1][1]["latest_end"] == 3.0


def test_transcribe_audio_reports_waiting_for_inference_slot(settings, monkeypatch):
    fake_model = FakeModel()
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: fake_model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())
    asr._inference_slot.acquire()

    def release_later() -> None:
        time.sleep(0.25)
        asr._inference_slot.release()

    releaser = threading.Thread(target=release_later)
    releaser.start()
    waits: list[bool] = []
    try:
        asr.transcribe_audio(
            settings,
            "large-v3",
            "unused.wav",
            "en",
            2.0,
            lambda *args, **kwargs: None,
            lambda: None,
            on_wait=waits.append,
        )
    finally:
        releaser.join()
    assert waits == [True, False]


def test_config_defaults_enable_conservative_vad():
    from subtitledock.config import Settings

    fields = Settings.model_fields
    assert fields["asr_vad_filter"].default is True
    assert fields["asr_batch_size"].default == 4
    assert fields["asr_vad_threshold"].default == 0.25
    assert fields["asr_vad_min_silence_ms"].default == 2000
    assert fields["asr_vad_speech_pad_ms"].default == 800


def test_conservative_vad_defaults_are_forwarded(settings, monkeypatch):
    settings = settings.model_copy(
        update={
            "asr_vad_filter": True,
            "asr_vad_threshold": 0.25,
            "asr_vad_min_silence_ms": 2000,
            "asr_vad_speech_pad_ms": 800,
        }
    )
    fake_model = FakeModel()
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: fake_model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())

    asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        "ja",
        2.0,
        lambda *args, **kwargs: None,
        lambda: None,
    )

    options = fake_model.transcribe_options[0]
    assert options["vad_filter"] is True
    assert options["vad_parameters"] == {
        "threshold": 0.25,
        "min_silence_duration_ms": 2000,
        "speech_pad_ms": 800,
    }


def test_fast_mode_uses_batched_pipeline_with_configured_batch_size(settings, monkeypatch):
    from types import SimpleNamespace

    class BatchModel(FakeModel):
        feature_extractor = object()
        model = object()

    model = BatchModel()
    calls: list[tuple[int, dict]] = []

    class FakePipeline:
        def transcribe(self, audio, batch_size=8, **options):
            calls.append((batch_size, dict(options)))
            info = SimpleNamespace(
                duration=2.0,
                language=options.get("language") or "en",
                language_probability=0.5,
            )
            return iter([FakeSegment()]), info

    settings = settings.model_copy(
        update={"asr_vad_filter": True, "asr_batch_size": 4}
    )
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())
    monkeypatch.setattr(asr, "_get_batched_pipeline", lambda model_arg: FakePipeline())

    transcript = asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        "ja",
        2.0,
        lambda *args, **kwargs: None,
        lambda: None,
    )

    assert len(calls) == 1
    assert calls[0][0] == 4
    assert calls[0][1]["vad_filter"] is True
    assert calls[0][1]["word_timestamps"] is True
    assert calls[0][1]["vad_parameters"] == {
        "threshold": 0.25,
        "min_silence_duration_ms": 2000,
        "speech_pad_ms": 800,
    }
    assert model.transcribe_options == []
    assert transcript.segments[0].text == "こんにちは"


def test_standard_mode_does_not_use_batched_pipeline(settings, monkeypatch):
    class BatchModel(FakeModel):
        feature_extractor = object()
        model = object()

    model = BatchModel()
    settings = settings.model_copy(
        update={"asr_vad_filter": False, "asr_batch_size": 4}
    )
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())

    def fail_if_batched(model_arg):
        raise AssertionError("batched pipeline must not be used in standard mode")

    monkeypatch.setattr(asr, "_get_batched_pipeline", fail_if_batched)

    transcript = asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        "ja",
        2.0,
        lambda *args, **kwargs: None,
        lambda: None,
    )

    assert model.transcribe_options[0]["vad_filter"] is False
    assert model.transcribe_options[0]["word_timestamps"] is True
    assert transcript.segments[0].text == "こんにちは"


def test_batched_asr_falls_back_to_sequential_before_segments(settings, monkeypatch, caplog):
    from types import SimpleNamespace

    class BatchModel(FakeModel):
        feature_extractor = object()
        model = object()

    model = BatchModel()
    settings = settings.model_copy(
        update={"asr_vad_filter": True, "asr_batch_size": 4}
    )

    class FailingSegments:
        def __iter__(self):
            raise RuntimeError("CUDA out of memory")

    class FailingPipeline:
        def transcribe(self, audio, batch_size=8, **options):
            info = SimpleNamespace(
                duration=2.0,
                language=options.get("language") or "en",
                language_probability=0.5,
            )
            return FailingSegments(), info

    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())
    monkeypatch.setattr(asr, "_get_batched_pipeline", lambda model_arg: FailingPipeline())

    with caplog.at_level("WARNING"):
        transcript = asr.transcribe_audio(
            settings,
            "large-v3",
            "unused.wav",
            "ja",
            2.0,
            lambda *args, **kwargs: None,
            lambda: None,
        )

    assert "falling back to sequential decoding" in caplog.text
    assert model.transcribe_options[0]["vad_filter"] is True
    assert transcript.segments[0].text == "こんにちは"
def test_zh_simplified_flag_default_on():
    from subtitledock.config import Settings

    assert Settings().asr_zh_simplified is True
