from __future__ import annotations

import time

import pytest

from subtitledock import bandwidth


def test_throttle_paces_shared_rate():
    bandwidth.configure(80.0)  # 10 MB/s
    try:
        start = time.monotonic()
        bandwidth.throttle(1_000_000)  # first chunk goes immediately
        bandwidth.throttle(1_000_000)  # next one waits ~0.1s
        elapsed = time.monotonic() - start
        assert elapsed >= 0.07
        assert elapsed < 1.0
    finally:
        bandwidth.configure(0.0)


def test_zero_limit_disables_throttle():
    bandwidth.configure(0.0)
    start = time.monotonic()
    bandwidth.throttle(50_000_000)
    assert time.monotonic() - start < 0.05
    assert bandwidth.enabled() is False


def test_throttle_honours_cancel_check():
    bandwidth.configure(0.008)  # 1 KB/s, so a 1 MB chunk waits a long time
    try:
        bandwidth.throttle(1)
        with pytest.raises(RuntimeError):
            bandwidth.throttle(
                1_000_000,
                cancel_check=lambda: (_ for _ in ()).throw(RuntimeError("stop")),
            )
    finally:
        bandwidth.configure(0.0)
