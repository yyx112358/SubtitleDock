from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import pytest

from subtitledock.config import Settings
from subtitledock import bandwidth, exclude, skipzh

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
requires_ffmpeg = pytest.mark.skipif(
    not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe are not available"
)


@pytest.fixture(autouse=True)
def _reset_bandwidth():
    bandwidth.configure(0.0)
    yield
    bandwidth.configure(0.0)


@pytest.fixture(autouse=True)
def _reset_exclude():
    exclude.configure([])
    yield
    exclude.configure([])


@pytest.fixture(autouse=True)
def _reset_skipzh():
    skipzh.configure(False)
    yield
    skipzh.configure(False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        inbox_dir=tmp_path / "inbox",
        model_dir=tmp_path / "models",
        llm_api_key="test-key",
        llm_base_url="http://127.0.0.1:9/v1",
        llm_model="test-model",
        llm_retry_backoff_s=0.0,
        llm_max_retries=2,
        # Unit tests of the base translation pass keep one call per batch;
        # review-pass tests opt in with llm_review_pass=True.
        llm_review_pass=False,
        hf_endpoint="https://hf-mirror.com",
        # Never inherit NAS_UNC from the project .env during tests: a configured
        # NAS gates job workers until the login page mounts it.
        nas_unc="",
        # Keep source caching deterministic regardless of the local .env;
        # tests for the caching path opt in explicitly.
        cache_source_local=False,
        # Keep bandwidth throttling off in tests unless a test opts in.
        nas_bandwidth_limit_mbps=0.0,
    )


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    if not (FFMPEG and FFPROBE):
        pytest.skip("ffmpeg/ffprobe are not available")
    path = tmp_path / "sample video.mp4"
    cmd = [
        FFMPEG,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=160x90:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        pytest.skip(f"cannot generate sample video: {proc.stderr[-300:]}")
    return path


def wait_for(predicate, timeout: float = 8.0, interval: float = 0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition was not met in time")
