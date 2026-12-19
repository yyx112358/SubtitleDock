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
    find_existing_target_subtitles,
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

    # Real ffprobe detection of the embedded target-language track.
    found = find_existing_target_subtitles(output, "zh")
    assert any("内嵌字幕轨" in item and "简体中文" in item for item in found)
    assert find_existing_target_subtitles(output, "ja") == []


def test_existing_target_subtitles_detects_sidecar_and_embedded(tmp_path):
    from subtitledock.languages import language_tag_matches, language_title_matches
    from subtitledock.media import (
        MediaInfo,
        SubtitleTrack,
        find_existing_target_subtitles,
    )

    assert language_tag_matches("zh-CN", "zh")
    assert language_tag_matches("zh_Hans", "zh")
    assert language_tag_matches("chi", "zh")
    assert language_tag_matches("zho", "zh")
    assert not language_tag_matches("eng", "zh")
    assert language_title_matches("SubtitleDock 简体中文", "zh")
    assert language_title_matches("Chinese (Simplified)", "zh")
    assert language_title_matches("English SDH", "en")

    video = tmp_path / "Movie.mp4"
    video.write_bytes(b"fake")
    assert find_existing_target_subtitles(video, "zh") == []
    sidecar = tmp_path / "Movie.chs.srt"
    sidecar.write_text("1\n", encoding="utf-8")
    found = find_existing_target_subtitles(video, "zh")
    assert any("Movie.chs.srt" in item for item in found)
    assert find_existing_target_subtitles(video, "ja") == []
    sidecar.unlink()

    media = MediaInfo(
        duration=1.0,
        has_video=True,
        has_audio=True,
        subtitle_streams=1,
        subtitle_tracks=[SubtitleTrack(1, "mov_text", "jpn", "日本語")],
    )
    found = find_existing_target_subtitles(video, "ja", media=media)
    assert any("内嵌字幕轨" in item and "日本語" in item for item in found)
    assert find_existing_target_subtitles(video, "zh", media=media) == []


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


def test_sha256_file_reports_progress(tmp_path):
    import subtitledock.media as media_mod

    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"x" * (media_mod._COPY_CHUNK * 2 + 123))
    seen: list[float] = []
    digest = media_mod.sha256_file(blob, progress_cb=seen.append)
    assert len(digest) == 64
    assert len(seen) >= 3
    assert seen == sorted(seen)
    assert seen[-1] == 1.0


def test_publish_replaced_video_can_skip_sha256_and_reports_progress(
    sample_video, tmp_path, monkeypatch
):
    import subtitledock.media as media_mod

    local = tmp_path / "local.mp4"
    shutil.copyfile(sample_video, local)
    nas_dir = tmp_path / "nas-nohash"
    nas_dir.mkdir()
    original = nas_dir / "video.mp4"
    shutil.copyfile(sample_video, original)
    info = media_mod.probe_media(original)
    monkeypatch.setattr(media_mod, "verify_embedded_media", lambda *args, **kwargs: info)

    def fail_sha(*args, **kwargs):
        raise AssertionError("sha256 read-back should be skipped")

    monkeypatch.setattr(media_mod, "sha256_file", fail_sha)
    events: list[float] = []
    size, mtime_ns = publish_replaced_video(
        local,
        original,
        info,
        info.subtitle_streams + 1,
        "jobtoken",
        lambda: None,
        events.append,
        verify_sha256=False,
    )
    assert size == local.stat().st_size
    assert mtime_ns is not None
    assert original.read_bytes() == local.read_bytes()
    assert events == sorted(events)
    assert events[-1] == 1.0


@requires_ffmpeg
def test_local_mux_progress_reports_media_timeline(sample_video, tmp_path):
    from subtitledock.media import mux_embedded_local

    info = probe_media(sample_video)
    srt = tmp_path / "progress.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    track = EmbedSubtitleTrack(srt, "zh", "translation", "译文 · 简体中文", True)

    replace_events: list[float] = []
    embedded = tmp_path / "embedded.mp4"
    mux_embedded_local(
        sample_video,
        [track],
        embedded,
        info,
        "mov_text",
        lambda: None,
        replace_events.append,
    )
    assert embedded.is_file() and embedded.stat().st_size > 0
    assert replace_events
    assert replace_events == sorted(replace_events)
    assert all(0.0 <= value <= 1.0 for value in replace_events)
    assert replace_events[-1] == 1.0

    mp4_events: list[float] = []
    output = tmp_path / "progress-output.mp4"
    mode = mux_subtitles_into_mp4(
        sample_video,
        [track],
        output,
        info,
        progress_cb=mp4_events.append,
        cancel_check=lambda: None,
    )
    assert mode == "copy"
    assert output.is_file() and output.stat().st_size > 0
    assert mp4_events
    assert mp4_events == sorted(mp4_events)
    assert mp4_events[-1] == 1.0
