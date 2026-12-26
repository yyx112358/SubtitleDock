"""FFmpeg/FFprobe helpers.

Every external command is executed with an argument list (never a shell and
never PowerShell string interpolation), so spaces, quotes and CJK characters
in paths are safe on Windows and Linux alike.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import bandwidth
from .errors import JobCancelled, PipelineError, ReplaceFallback
from .files import safe_output_stem
from .languages import (
    ISO639_2,
    base_language,
    language_tag_matches,
    language_title_matches,
)

logger = logging.getLogger(__name__)


@dataclass
class SubtitleTrack:
    index: int
    codec: str = ""
    language: str = ""
    title: str = ""


@dataclass
class EmbedSubtitleTrack:
    """One subtitle file to embed into a video container."""

    srt_path: Path
    language: str
    role: str  # "source", "translation" or "bilingual"
    title: str
    default: bool = False


def _iso_code(language: str) -> str:
    return ISO639_2.get(language, ISO639_2.get(base_language(language), language))


@dataclass
class MediaInfo:
    duration: float
    has_video: bool
    has_audio: bool
    video_stream_index: int | None = None
    audio_stream_index: int | None = None
    video_codec: str | None = None
    audio_codec: str | None = None
    video_streams: int = 0
    audio_streams: int = 0
    subtitle_streams: int = 0
    subtitle_tracks: list[SubtitleTrack] = field(default_factory=list)


def _binary(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise PipelineError(
            f"找不到 {name}。请确认 FFmpeg 已安装并加入 PATH；Docker 镜像中已内置。"
        )
    return exe


def _tail(text: str | None, limit: int = 1500) -> str:
    value = (text or "").strip()
    if not value:
        return "命令未返回错误信息"
    return value[-limit:]


def _parse_float(value: object) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if result != result or result in (float("inf"), float("-inf")):
        return 0.0
    return max(0.0, result)


def _run(cmd: list[str], error_prefix: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise PipelineError(f"{error_prefix}：找不到可执行文件 {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(f"{error_prefix}：处理超时（>{timeout:.0f} 秒）") from exc
    if proc.returncode != 0:
        raise PipelineError(f"{error_prefix}：{_tail(proc.stderr)}")
    return proc


def probe_duration_seconds(path: str | Path, timeout: float = 15.0) -> float | None:
    """Return media duration in seconds, or None when it cannot be probed.

    Used for the inbox file list, so it only asks ffprobe for the container
    duration and never raises: one unreadable file must not break the list.
    """
    media_path = Path(path)
    if not media_path.is_file():
        return None
    try:
        ffprobe = _binary("ffprobe")
    except PipelineError:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("duration probe failed for %s: %s", media_path, exc)
        return None
    if proc.returncode != 0:
        logger.debug("duration probe failed for %s: %s", media_path, _tail(proc.stderr))
        return None
    for line in (proc.stdout or "").splitlines():
        duration = _parse_float(line.strip())
        if duration > 0:
            return duration
    # Some containers omit format duration; fall back to the full probe.
    try:
        return probe_media(media_path).duration or None
    except Exception:  # noqa: BLE001 - listing must tolerate broken media
        return None


def probe_media(path: str | Path) -> MediaInfo:
    media_path = Path(path)
    if not media_path.is_file():
        raise PipelineError(f"输入文件不存在：{media_path}")

    ffprobe = _binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    proc = _run(cmd, "无法解析媒体文件", timeout=120)
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise PipelineError("无法解析媒体文件：FFprobe 返回了无效的 JSON") from exc

    streams = data.get("streams") or []
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    subtitle_tracks = []
    for stream in streams:
        if stream.get("codec_type") != "subtitle":
            continue
        tags = stream.get("tags") or {}
        # MP4/mov_text stores the track label in handler_name; MKV in title.
        label = tags.get("title") or tags.get("handler_name") or ""
        subtitle_tracks.append(
            SubtitleTrack(
                index=int(stream.get("index", 0)),
                codec=str(stream.get("codec_name") or ""),
                language=str(tags.get("language") or ""),
                title=str(label),
            )
        )
    audio_stream = audio_streams[0] if audio_streams else None
    video_stream = next(
        (
            stream
            for stream in video_streams
            if not (stream.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )

    duration = _parse_float((data.get("format") or {}).get("duration"))
    if duration <= 0:
        for stream in streams:
            duration = max(duration, _parse_float(stream.get("duration")))

    return MediaInfo(
        duration=duration,
        has_video=video_stream is not None,
        has_audio=audio_stream is not None,
        video_stream_index=(
            int(video_stream["index"]) if video_stream and "index" in video_stream else None
        ),
        audio_stream_index=(
            int(audio_stream["index"]) if audio_stream and "index" in audio_stream else None
        ),
        video_codec=video_stream.get("codec_name") if video_stream else None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        video_streams=len(video_streams),
        audio_streams=len(audio_streams),
        subtitle_streams=len(subtitle_tracks),
        subtitle_tracks=subtitle_tracks,
    )


SUBTITLE_FILE_EXTENSIONS = {".srt", ".vtt", ".ass", ".ssa", ".sub"}


def probe_subtitle_tracks(
    path: str | Path, timeout: float = 12.0
) -> list[SubtitleTrack]:
    """Read embedded subtitle stream metadata; returns [] on any failure."""
    media_path = Path(path)
    if not media_path.is_file():
        return []
    try:
        ffprobe = _binary("ffprobe")
    except PipelineError:
        return []
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "s",
                "-show_entries",
                "stream=index,codec_name:stream_tags=language,title,handler_name",
                "-of",
                "json",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("subtitle probe failed for %s: %s", media_path, exc)
        return []
    if proc.returncode != 0:
        logger.debug("subtitle probe failed for %s: %s", media_path, _tail(proc.stderr))
        return []
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return []
    tracks: list[SubtitleTrack] = []
    for stream in data.get("streams") or []:
        tags = stream.get("tags") or {}
        label = tags.get("title") or tags.get("handler_name") or ""
        tracks.append(
            SubtitleTrack(
                index=int(stream.get("index", 0)),
                codec=str(stream.get("codec_name") or ""),
                language=str(tags.get("language") or ""),
                title=str(label),
            )
        )
    return tracks


def find_existing_target_subtitles(
    input_path: str | Path,
    target_lang: str,
    *,
    media: MediaInfo | None = None,
    sibling_names: list[str] | tuple[str, ...] | set[str] | None = None,
) -> list[str]:
    """Describe target-language subtitles already present next to/inside a video.

    Checks sibling subtitle files first (cheap, skips ffprobe when found), then
    embedded subtitle tracks. Never raises: detection failures simply mean no
    existing subtitle was found and normal processing can continue.
    """
    path = Path(input_path)
    target = base_language(target_lang)
    if not target:
        return []

    found: list[str] = []
    stems = {path.stem.lower(), safe_output_stem(path.name).lower()}
    names = sibling_names
    if names is None:
        try:
            names = [entry.name for entry in path.parent.iterdir()]
        except OSError:
            names = []
    for name in names:
        lower = name.lower()
        ext = os.path.splitext(lower)[1]
        if ext not in SUBTITLE_FILE_EXTENSIONS:
            continue
        base_name = lower[: -len(ext)]
        for stem in stems:
            if not stem:
                continue
            prefix = f"{stem}."
            if not base_name.startswith(prefix):
                continue
            tag = base_name[len(prefix) :].split(".", 1)[0]
            if language_tag_matches(tag, target):
                found.append(f"同目录字幕：{name}")
                break
    if found:
        return found

    try:
        tracks = media.subtitle_tracks if media is not None else probe_subtitle_tracks(path)
    except Exception:  # noqa: BLE001 - detection must never block submission
        tracks = []
    for track in tracks:
        if language_tag_matches(track.language, target) or language_title_matches(
            track.title, target
        ):
            label = " ".join(
                part
                for part in (
                    track.title.strip(),
                    f"[{track.language}]" if track.language else "",
                )
                if part
            )
            found.append(f"内嵌字幕轨：{label or '未标注语言'}")
    return found


def extract_audio(
    input_path: str | Path,
    output_wav: str | Path,
    audio_stream_index: int | None = None,
    duration: float | None = None,
    progress_cb: Callable[[float], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> Path:
    """Extract the first (or specified) audio stream to 16 kHz mono PCM WAV.

    FFmpeg writes machine-readable progress to stdout.  Reporting it while the
    process runs keeps the UI moving even when extracting a long video takes a
    meaningful fraction of the job time.  Cancellation is checked on every
    progress update.
    """
    ffmpeg = _binary("ffmpeg")
    output_path = Path(output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stream_map = f"0:{audio_stream_index}" if audio_stream_index is not None else "0:a:0"

    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        str(input_path),
        "-vn",
        "-sn",
        "-dn",
        "-map",
        stream_map,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise PipelineError("抽取音频失败：找不到 FFmpeg") from exc

    error_lines: list[str] = []
    total = float(duration or 0.0)
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if cancel_check is not None:
                cancel_check()
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("out_time_us="):
                if total > 0 and progress_cb is not None:
                    try:
                        seconds = float(line.split("=", 1)[1]) / 1_000_000.0
                    except ValueError:
                        seconds = 0.0
                    progress_cb(max(0.0, min(1.0, seconds / total)))
            elif line.startswith(
                (
                    "out_time_ms=",
                    "out_time=",
                    "frame=",
                    "fps=",
                    "stream_0_",
                    "bitrate=",
                    "total_size=",
                    "packet=",
                    "speed=",
                    "progress=",
                )
            ):
                continue
            else:
                error_lines.append(line)
        returncode = proc.wait()
    except BaseException:
        # Includes JobCancelled and Ctrl+C; do not leave an FFmpeg child behind.
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise

    if returncode != 0:
        raise PipelineError(f"抽取音频失败：{_tail(chr(10).join(error_lines))}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise PipelineError("抽取音频失败：没有生成音频文件")
    return output_path


def _subtitle_metadata_args(
    tracks: list[EmbedSubtitleTrack],
    *,
    start_ordinal: int,
    title_suffix: str = "",
    handler_prefix: str = "",
) -> list[str]:
    cmd: list[str] = []
    for offset, track in enumerate(tracks):
        ordinal = start_ordinal + offset
        title = f"{track.title}{title_suffix}"
        cmd += [
            f"-metadata:s:s:{ordinal}",
            f"language={_iso_code(track.language)}",
            f"-metadata:s:s:{ordinal}",
            f"title={title}",
            f"-disposition:s:{ordinal}",
            "default" if track.default else "0",
        ]
        if handler_prefix:
            cmd += [f"-metadata:s:s:{ordinal}", f"handler_name={handler_prefix}{title}"]
    return cmd


def _mux_command(
    input_path: Path,
    tracks: list[EmbedSubtitleTrack],
    output_path: Path,
    video_stream_index: int | None,
    video_codec: list[str],
    audio_codec: list[str],
) -> list[str]:
    ffmpeg = _binary("ffmpeg")
    video_map = f"0:{video_stream_index}" if video_stream_index is not None else "0:v:0"
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        str(input_path),
    ]
    for track in tracks:
        cmd += ["-i", str(track.srt_path)]
    cmd += [
        "-map",
        video_map,
        "-map",
        "0:a?",
        "-map_chapters",
        "0",
    ]
    for index in range(len(tracks)):
        cmd += ["-map", f"{index + 1}:0"]
    cmd += [
        *video_codec,
        *audio_codec,
        "-c:s",
        "mov_text",
        *_subtitle_metadata_args(
            tracks,
            start_ordinal=0,
            title_suffix=SUBTITLEDOCK_TRACK_TITLE_SUFFIX,
            handler_prefix="SubtitleDock ",
        ),
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    return cmd


def mux_subtitles_into_mp4(
    input_path: str | Path,
    tracks: list[EmbedSubtitleTrack],
    output_mp4: str | Path,
    media: MediaInfo,
    progress_cb: Callable[[float], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> str:
    """Soft-mux one or more SRT tracks into a new MP4.

    Returns one of "copy", "audio_reencoded" or "video_reencoded". The first
    attempt keeps every stream as-is; later attempts only run when the input
    container/codecs cannot be placed in MP4 without re-encoding.
    """
    if not media.has_video:
        raise PipelineError("输入文件没有视频画面，无法封装 MP4")
    if not tracks:
        raise PipelineError("没有可封装的字幕轨")
    input_file = Path(input_path)
    output_file = Path(output_mp4)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    attempts: list[tuple[str, list[str], list[str], bool]] = [
        ("copy", ["-c:v", "copy"], ["-c:a", "copy"], False),
        ("audio_reencoded", ["-c:v", "copy"], ["-c:a", "aac", "-b:a", "192k"], True),
        (
            "video_reencoded",
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"],
            ["-c:a", "aac", "-b:a", "192k"],
            True,
        ),
    ]

    last_error = ""
    for mode, video_args, audio_args, reencodes in attempts:
        if output_file.exists():
            output_file.unlink()
        cmd = _mux_command(
            input_file,
            tracks,
            output_file,
            media.video_stream_index,
            video_args,
            audio_args,
        )
        returncode, error_text = _run_ffmpeg_stream(
            cmd,
            cancel_check=cancel_check,
            total_duration=media.duration,
            progress_cb=progress_cb,
        )
        if returncode == 127:
            raise PipelineError("封装 MP4 失败：找不到 FFmpeg")
        if returncode == 0 and output_file.is_file() and output_file.stat().st_size > 0:
            logger.info("MP4 mux mode=%s tracks=%d", mode, len(tracks))
            return mode
        last_error = _tail(error_text) if error_text else "FFmpeg 退出失败"
        logger.warning("MP4 mux mode=%s failed: %s", mode, last_error)
        if not reencodes:
            continue

    if output_file.exists():
        try:
            output_file.unlink()
        except OSError:
            pass
    raise PipelineError(
        "封装 MP4 失败。请确认输入视频可以正常播放，或查看容器日志。"
        f" FFmpeg 最后错误：{last_error}"
    )


# -- In-place subtitle embedding (replace output mode) ----------------------

# Only containers with reliable, broadly compatible soft-subtitle support are
# considered. Everything else falls back to a sidecar SRT next to the video.
REPLACE_SUBTITLE_CODECS = {
    ".mp4": "mov_text",
    ".m4v": "mov_text",
    ".mov": "mov_text",
    ".mkv": "srt",
}
SUBTITLEDOCK_TRACK_TITLE_SUFFIX = " · SubtitleDock"
_COPY_CHUNK = 4 * 1024 * 1024
_MIN_FREE_MARGIN = 32 * 1024 * 1024


def replace_subtitle_codec(input_path: str | Path) -> str | None:
    """Return the subtitle codec for in-place embedding, or None if unsupported."""
    return REPLACE_SUBTITLE_CODECS.get(Path(input_path).suffix.lower())


def _subtitledock_track_indices(
    media: MediaInfo, target_lang: str, source_lang: str | None = None
) -> list[int]:
    """Absolute stream indices of subtitle tracks this tool embedded earlier.

    Tracks embedded for the same translation set (target language translation
    and bilingual tracks, plus the source-language original track) are replaced
    on a forced rerun instead of stacking duplicates.
    """
    target_iso = _iso_code(target_lang).lower()
    target_base = base_language(target_lang)
    source_base = base_language(source_lang) if source_lang else ""
    source_iso = _iso_code(source_base).lower() if source_base else ""
    removed: list[int] = []
    for track in media.subtitle_tracks:
        if "subtitledock" not in track.title.lower():
            continue
        lang = track.language.lower()
        if lang in {"", target_iso, target_lang.lower(), target_base}:
            removed.append(track.index)
        elif source_base and lang in {source_iso, source_base} and "原文" in track.title:
            removed.append(track.index)
    return removed


def expected_embedded_subtitle_count(
    media: MediaInfo,
    target_lang: str,
    source_lang: str | None = None,
    added_tracks: int = 1,
) -> int:
    removed = _subtitledock_track_indices(media, target_lang, source_lang)
    return media.subtitle_streams - len(removed) + int(added_tracks)


def remuxed_verification_media(original: MediaInfo) -> MediaInfo:
    """Expected layout of a remuxed MP4: main video, original audio, new subs.

    A remux into MP4 maps the primary video stream, all audio streams and the
    freshly added subtitle tracks; secondary video/attachment/data streams and
    old container subtitle tracks are intentionally not carried over.
    """
    return MediaInfo(
        duration=original.duration,
        has_video=original.has_video,
        has_audio=original.has_audio,
        video_streams=1 if original.has_video else 0,
        audio_streams=original.audio_streams,
        subtitle_streams=0,
        subtitle_tracks=[],
    )


def _replace_mux_command(
    input_path: Path,
    tracks: list[EmbedSubtitleTrack],
    output_path: Path,
    media: MediaInfo,
    codec: str,
) -> list[str]:
    if not tracks:
        raise ReplaceFallback("没有可内嵌的字幕轨")
    ffmpeg = _binary("ffmpeg")
    target_lang = next(
        (track.language for track in tracks if track.role == "translation"),
        tracks[0].language,
    )
    source_lang = next(
        (track.language for track in tracks if track.role == "source"),
        None,
    )
    removed = _subtitledock_track_indices(media, target_lang, source_lang)
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        str(input_path),
    ]
    for track in tracks:
        cmd += ["-i", str(track.srt_path)]
    # Preserve every original stream (video, all audio, existing subtitles,
    # attachments, data streams and chapters), drop stale SubtitleDock tracks,
    # then append the new subtitle tracks.
    cmd += ["-map", "0"]
    for index in removed:
        cmd += ["-map", f"-0:{index}"]
    for index in range(len(tracks)):
        cmd += ["-map", f"{index + 1}:0"]
    cmd += ["-map_chapters", "0", "-c", "copy"]
    first_new = media.subtitle_streams - len(removed)
    for offset in range(len(tracks)):
        cmd += [f"-c:s:{first_new + offset}", codec]
    cmd += _subtitle_metadata_args(
        tracks,
        start_ordinal=first_new,
        title_suffix=SUBTITLEDOCK_TRACK_TITLE_SUFFIX,
        handler_prefix="SubtitleDock ",
    )
    if codec == "mov_text":
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(output_path))
    return cmd


def _run_ffmpeg_stream(
    cmd: list[str],
    cancel_check: Callable[[], None] | None = None,
    total_duration: float | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[int, str]:
    """Run FFmpeg with ``-progress pipe:1`` and return (returncode, error text)."""
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except FileNotFoundError:
        return 127, "找不到 FFmpeg"
    total = float(total_duration or 0.0)
    error_lines: list[str] = []
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if cancel_check is not None:
                cancel_check()
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("out_time_us="):
                if total > 0 and progress_cb is not None:
                    try:
                        seconds = float(line.split("=", 1)[1]) / 1_000_000.0
                    except ValueError:
                        seconds = 0.0
                    progress_cb(max(0.0, min(1.0, seconds / total)))
            elif line.startswith(
                (
                    "out_time_ms=",
                    "out_time=",
                    "frame=",
                    "fps=",
                    "stream_0_",
                    "bitrate=",
                    "total_size=",
                    "out_time_us=",
                    "packet=",
                    "speed=",
                    "progress=",
                    "dup_frames=",
                    "drop_frames=",
                )
            ):
                continue
            else:
                error_lines.append(line)
        returncode = proc.wait()
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait()
            except OSError:
                pass
        raise
    if returncode == 0 and total > 0 and progress_cb is not None:
        # Short/fast jobs may exit between FFmpeg progress ticks without ever
        # reporting the final timestamp; make successful runs always finish
        # at 100%.
        progress_cb(1.0)
    return returncode, "\n".join(error_lines)


def _run_cancellable(
    cmd: list[str],
    cancel_check: Callable[[], None] | None,
    error_prefix: str,
    total_duration: float | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> None:
    returncode, stderr = _run_ffmpeg_stream(
        cmd,
        cancel_check=cancel_check,
        total_duration=total_duration,
        progress_cb=progress_cb,
    )
    if returncode == 127:
        raise ReplaceFallback(f"{error_prefix}：找不到 FFmpeg")
    if returncode != 0:
        raise ReplaceFallback(f"{error_prefix}：{_tail(stderr)}")


def mux_embedded_local(
    input_path: str | Path,
    tracks: list[EmbedSubtitleTrack],
    local_output: str | Path,
    media: MediaInfo,
    codec: str,
    cancel_check: Callable[[], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> Path:
    """Mux subtitle tracks into a local stream-copied file; never touches the source."""
    input_file = Path(input_path)
    output_file = Path(local_output)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.exists():
        output_file.unlink()
    cmd = _replace_mux_command(input_file, tracks, output_file, media, codec)
    _run_cancellable(
        cmd,
        cancel_check,
        "内嵌字幕封装失败",
        total_duration=media.duration,
        progress_cb=progress_cb,
    )
    if not output_file.is_file() or output_file.stat().st_size <= 0:
        raise ReplaceFallback("内嵌字幕封装失败：没有生成有效的临时视频")
    return output_file


def verify_embedded_media(
    output_path: str | Path,
    original: MediaInfo,
    expected_subtitles: int | None = None,
) -> MediaInfo:
    """Probe a muxed/staged file and confirm the original content is intact."""
    path = Path(output_path)
    try:
        info = probe_media(path)
    except PipelineError as exc:
        raise ReplaceFallback(f"封装结果无法解析：{exc}") from exc
    if not info.has_video:
        raise ReplaceFallback("封装结果缺少视频画面")
    if original.video_streams and info.video_streams < original.video_streams:
        raise ReplaceFallback("封装结果丢失了原有视频流")
    if info.audio_streams < original.audio_streams:
        raise ReplaceFallback("封装结果丢失了原有音频流")
    if original.duration > 0 and info.duration > 0:
        tolerance = max(1.0, original.duration * 0.002)
        if abs(info.duration - original.duration) > tolerance:
            raise ReplaceFallback(
                f"封装结果时长异常（{info.duration:.1f}s，原视频 {original.duration:.1f}s）"
            )
    expected = (
        expected_subtitles
        if expected_subtitles is not None
        else original.subtitle_streams + 1
    )
    if info.subtitle_streams < expected:
        raise ReplaceFallback("封装结果中没有找到新增的字幕轨")
    return info


def sha256_file(
    path: Path,
    cancel_check: Callable[[], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> str:
    digest = hashlib.sha256()
    try:
        total = path.stat().st_size
    except OSError:
        total = 0
    done = 0
    with path.open("rb") as handle:
        while True:
            if cancel_check is not None:
                cancel_check()
            chunk = handle.read(_COPY_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            bandwidth.throttle(len(chunk), cancel_check)
            done += len(chunk)
            if progress_cb is not None and total > 0:
                progress_cb(min(1.0, done / total))
    return digest.hexdigest()


def publish_replaced_video(
    local_file: str | Path,
    original_path: str | Path,
    original_media: MediaInfo,
    expected_subtitles: int,
    token: str,
    cancel_check: Callable[[], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
    verify_sha256: bool = True,
    *,
    target_path: str | Path | None = None,
    verify_media: MediaInfo | None = None,
) -> tuple[int, int | None]:
    """Copy a locally verified video next to the original and atomically publish it.

    With no ``target_path`` the original file is atomically replaced. When
    ``target_path`` is given (for example an AVI/TS remuxed to a sibling MP4)
    the new file is published atomically without overwriting any existing
    target; the caller removes the original only after this returns.

    The only temporary file written on the NAS/share is a hidden sequential
    staging copy. If anything fails or the job is cancelled, the staging copy
    is removed and the original file is left untouched. Progress spans copy
    (0-0.8), optional SHA-256 read-back (0.8-0.98) and ffprobe verification.
    """
    source = Path(local_file)
    original = Path(original_path)
    target = Path(target_path) if target_path is not None else original
    same_target = os.path.normcase(str(target.absolute())) == os.path.normcase(
        str(original.absolute())
    )
    if not same_target and target.exists():
        raise ReplaceFallback(f"目标文件已存在：{target.name}")
    source_size = source.stat().st_size
    if source_size <= 0:
        raise ReplaceFallback("本地封装文件为空")
    parent = target.parent
    copy_span = 0.8 if verify_sha256 else 0.96
    verify_source = verify_media if verify_media is not None else original_media
    try:
        original_stat = original.stat()
        original_mode = original_stat.st_mode & 0o777
    except OSError as exc:
        raise ReplaceFallback(f"无法读取原视频信息：{exc}") from exc

    try:
        free = shutil.disk_usage(parent).free
    except OSError:
        free = None
    if free is not None and free < source_size + _MIN_FREE_MARGIN:
        need_mb = (source_size + _MIN_FREE_MARGIN) / 1048576
        raise ReplaceFallback(f"NAS 剩余空间不足（替换前需要约 {need_mb:.0f} MB 可用空间）")

    staging = parent / f".{target.name}.subtitledock-tmp-{token}-{uuid.uuid4().hex[:6]}"
    logger.info(
        "publish replace: copying %.1f MB local output to share staging -> %s (sha256=%s)",
        source_size / 1048576,
        target.name,
        verify_sha256,
    )
    try:
        source_digest = hashlib.sha256() if verify_sha256 else None
        done = 0
        with source.open("rb") as fin, staging.open("wb") as fout:
            while True:
                if cancel_check is not None:
                    cancel_check()
                chunk = fin.read(_COPY_CHUNK)
                if not chunk:
                    break
                fout.write(chunk)
                bandwidth.throttle(len(chunk), cancel_check)
                if source_digest is not None:
                    source_digest.update(chunk)
                done += len(chunk)
                if progress_cb is not None and source_size > 0:
                    progress_cb(min(1.0, done / source_size) * copy_span)
            fout.flush()
            try:
                os.fsync(fout.fileno())
            except OSError:
                pass
        if staging.stat().st_size != source_size:
            raise ReplaceFallback("暂存文件大小校验失败")
        if verify_sha256:
            def on_hash_progress(fraction: float) -> None:
                if progress_cb is not None:
                    progress_cb(0.8 + 0.18 * max(0.0, min(1.0, fraction)))

            assert source_digest is not None
            if sha256_file(staging, cancel_check, on_hash_progress) != source_digest.hexdigest():
                raise ReplaceFallback("暂存文件 SHA-256 校验失败")
        if progress_cb is not None:
            progress_cb(0.98)
        expected = (
            expected_subtitles
            if expected_subtitles is not None
            else original_media.subtitle_streams + 1
        )
        verify_embedded_media(staging, verify_source, expected)
        if progress_cb is not None:
            progress_cb(1.0)
        if cancel_check is not None:
            cancel_check()
        if not same_target and target.exists():
            raise ReplaceFallback(f"目标文件已存在：{target.name}")
        try:
            os.replace(staging, target)
        except OSError as exc:
            action = "替换原视频" if same_target else "写入新视频"
            raise ReplaceFallback(f"{action}失败：{exc}") from exc
        logger.info(
            "publish replace: verified and atomically published %s (%.1f MB)",
            target.name,
            source_size / 1048576,
        )
        try:
            os.chmod(target, original_mode)
        except OSError:
            pass
        try:
            stat = target.stat()
            return stat.st_size, stat.st_mtime_ns
        except OSError:
            return source_size, None
    finally:
        if staging.exists():
            try:
                staging.unlink()
            except OSError as exc:
                logger.warning("cannot remove staging file %s: %s", staging, exc)
