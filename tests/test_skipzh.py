from __future__ import annotations

from types import SimpleNamespace

import pytest

import subtitledock.asr as asr
from subtitledock import skipzh
from subtitledock.errors import SourceLanguageSkipped


class FakeSegment:
    start = 0.0
    end = 1.0
    text = "你好"
    words = []


class FakeModel:
    def __init__(self, language="zh", probability=0.93):
        self.language = language
        self.probability = probability
        self.transcribe_options: list[dict] = []

    def detect_language(self, audio, vad_filter=False, **kwargs):
        return self.language, self.probability, [(self.language, self.probability)]

    def transcribe(self, audio, **options):
        self.transcribe_options.append(dict(options))
        info = SimpleNamespace(
            duration=2.0,
            language=options.get("language") or self.language,
            language_probability=self.probability,
        )
        return iter([FakeSegment()]), info


def _transcribe(settings, monkeypatch, model, language=None):
    monkeypatch.setattr(asr, "_get_model", lambda settings_arg, model_name: model)
    monkeypatch.setattr(asr, "_load_wav_16k_mono", lambda path: object())
    return asr.transcribe_audio(
        settings,
        "large-v3",
        "unused.wav",
        language,
        2.0,
        lambda *args, **kwargs: None,
        lambda: None,
    )


def test_should_skip_matches_chinese_only_with_confidence():
    skipzh.configure(True)
    assert skipzh.should_skip("zh", 0.95) is True
    assert skipzh.should_skip("zh-CN", 0.8) is True
    assert skipzh.should_skip("yue", 0.9) is True
    assert skipzh.should_skip("zh", 0.3) is False
    assert skipzh.should_skip("en", 0.99) is False
    assert skipzh.should_skip(None, 0.99) is False
    skipzh.configure(False)
    assert skipzh.should_skip("zh", 0.99) is False


def test_skipzh_load_save_and_default(tmp_path):
    assert skipzh.load_enabled(tmp_path, default=True) is True
    assert skipzh.load_enabled(tmp_path, default=False) is False
    skipzh.save_enabled(tmp_path, True)
    assert skipzh.load_enabled(tmp_path, default=False) is True
    skipzh.save_enabled(tmp_path, False)
    assert skipzh.load_enabled(tmp_path, default=True) is False


def test_transcribe_skips_chinese_source_when_enabled(settings, monkeypatch):
    skipzh.configure(True)
    model = FakeModel("zh", 0.97)
    with pytest.raises(SourceLanguageSkipped) as excinfo:
        _transcribe(settings, monkeypatch, model)
    assert excinfo.value.language == "zh"
    assert "中文" in str(excinfo.value)
    assert model.transcribe_options == []


def test_transcribe_keeps_chinese_when_option_disabled(settings, monkeypatch):
    model = FakeModel("zh", 0.97)
    transcript = _transcribe(settings, monkeypatch, model)
    assert transcript.language == "zh"
    assert len(model.transcribe_options) == 1


def test_transcribe_keeps_low_confidence_chinese(settings, monkeypatch):
    skipzh.configure(True)
    model = FakeModel("zh", 0.25)
    transcript = _transcribe(settings, monkeypatch, model)
    assert transcript.language == "zh"
    assert len(model.transcribe_options) == 1


def test_transcribe_skips_chinese_when_detection_falls_back_to_info(settings, monkeypatch):
    skipzh.configure(True)
    model = FakeModel("zh", 0.92)

    def broken_detect(*args, **kwargs):
        raise RuntimeError("detector unavailable")

    model.detect_language = broken_detect
    with pytest.raises(SourceLanguageSkipped):
        _transcribe(settings, monkeypatch, model)


def test_transcribe_with_explicit_source_language_is_not_skipped(settings, monkeypatch):
    skipzh.configure(True)
    model = FakeModel("zh", 0.97)
    transcript = _transcribe(settings, monkeypatch, model, language="zh")
    assert transcript.language == "zh"
    assert model.transcribe_options[0]["language"] == "zh"
