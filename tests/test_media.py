from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from conftest import requires_ffmpeg
from subtitledock.errors import PipelineError
from subtitledock.errors import ReplaceFallback
from subtitledock.media import (
    EmbedSubtitleTrack,
    extract_audio,
    mux_subtitles_into_mp4,
    probe_media,
    publish_replaced_video,
)

FFPROBE = shutil.which("ffprobe")


@requires_ffmpeg
def test_probe_extract_and_soft_mux(sample_video, tmp_path):
    info = probe_media(sample_video)
    assert info.has_video and info.has_audio
    assert info.video_stream_index is not None
    assert info.audio_stream_index is not None
    assert 1.5 <= info.duration <= 3.0

    wav = tmp_path / "audio.wav"
    fractions: list[float] = []
    extract_audio(
        sample_video,
        wav,
        info.audio_stream_index,
        duration=info.duration,
        progress_cb=fractions.append,
    )
    assert wav.stat().st_size > 1000
    assert fractions
    assert all(0.0 <= fraction <= 1.0 for fraction in fractions)
    assert fractions == sorted(fractions)

    srt = tmp_path / "sub.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好，世界\n", encoding="utf-8")
    track = EmbedSubtitleTrack(srt, "zh", "translation", "译文 · 简体中文", True)
    output = tmp_path / "output.mp4"
    mode = mux_subtitles_into_mp4(sample_video, [track], output, info)
    assert mode == "copy"
    assert output.is_file() and output.stat().st_size > 1000

    proc = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            str(output),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    streams = json.loads(proc.stdout)["streams"]
    subtitles = [stream for stream in streams if stream.get("codec_type") == "subtitle"]
    assert len(subtitles) == 1
    assert subtitles[0]["codec_name"] == "mov_text"
    assert subtitles[0].get("tags", {}).get("language") == "zho"


def test_probe_missing_file_raises():
    with pytest.raises(PipelineError):
        probe_media("definitely-not-here.mp4")


def test_publish_replaced_video_keeps_original_when_copy_verification_fails(
    sample_video, tmp_path, monkeypatch
):
    import subtitledock.media as media_mod

    local = tmp_path / "local.mp4"
    shutil.copyfile(sample_video, local)
    nas_dir = tmp_path / "nas"
    nas_dir.mkdir()
    original = nas_dir / "video.mp4"
    shutil.copyfile(sample_video, original)
    before = original.read_bytes()
    info = media_mod.probe_media(original)
    monkeypatch.setattr(media_mod, "sha256_file", lambda *args, **kwargs: "0" * 64)
    with pytest.raises(ReplaceFallback):
        publish_replaced_video(
            local, original, info, info.subtitle_streams + 1, "jobtoken", lambda: None
        )
    assert original.read_bytes() == before
    assert not list(nas_dir.glob(".*subtitledock-tmp-*"))


def test_publish_replaced_video_cancel_cleans_staging_and_keeps_original(
    sample_video, tmp_path
):
    import subtitledock.media as media_mod
    from subtitledock.errors import JobCancelled

    local = tmp_path / "local.mp4"
    shutil.copyfile(sample_video, local)
    nas_dir = tmp_path / "nas-cancel"
    nas_dir.mkdir()
    original = nas_dir / "video.mp4"
    shutil.copyfile(sample_video, original)
    before = original.read_bytes()
    info = media_mod.probe_media(original)

    def cancel():
        raise JobCancelled()

    with pytest.raises(JobCancelled):
        publish_replaced_video(
            local, original, info, info.subtitle_streams + 1, "jobtoken", cancel
        )
    assert original.read_bytes() == before
    assert not list(nas_dir.glob(".*subtitledock-tmp-*"))
