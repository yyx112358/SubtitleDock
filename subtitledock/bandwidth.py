"""Very simple process-wide bandwidth cap for bulk NAS transfers.

Not a precise traffic shaper: chunked copies report how many bytes they just
moved and sleep until the shared aggregate rate fits under the configured cap.
That is enough to stop a few parallel jobs from saturating a gigabit LAN.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

_lock = threading.Lock()
_bytes_per_second = 0.0
_next_slot = 0.0


def configure(limit_mbps: float) -> None:
    """Set the aggregate cap in megabits per second (0 disables throttling)."""
    global _bytes_per_second, _next_slot
    with _lock:
        _bytes_per_second = max(0.0, float(limit_mbps or 0.0)) * 1_000_000.0 / 8.0
        _next_slot = 0.0


def enabled() -> bool:
    with _lock:
        return _bytes_per_second > 0.0


def throttle(nbytes: int, cancel_check: Callable[[], None] | None = None) -> None:
    """Pace ``nbytes`` under the shared cap; raises if ``cancel_check`` does."""
    global _next_slot
    if nbytes <= 0:
        return
    with _lock:
        if _bytes_per_second <= 0.0:
            return
        now = time.monotonic()
        start = max(now, _next_slot)
        _next_slot = start + nbytes / _bytes_per_second
    delay = start - time.monotonic()
    while delay > 0:
        if cancel_check is not None:
            cancel_check()
        time.sleep(min(delay, 0.2))
        delay = start - time.monotonic()
