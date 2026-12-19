"""Lightweight CPU/GPU status sampling for the corner status widget.

CPU usage is computed from ``/proc/stat`` deltas (inside the container this
reflects the Docker VM, whose virtual CPUs map to the host logical CPUs).
GPU metrics come from ``nvidia-smi`` and degrade gracefully when no NVIDIA
GPU or driver is available. No third-party dependencies are required.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_PROC_STAT = Path("/proc/stat")
_GPU_QUERY = (
    "index,name,utilization.gpu,memory.used,memory.total,"
    "power.draw,power.limit,temperature.gpu"
)


def parse_cpu_times(text: str) -> tuple[int, int] | None:
    """Parse the aggregate ``cpu`` line into ``(idle, total)`` jiffies."""
    for line in text.splitlines():
        if not line.startswith("cpu "):
            continue
        parts = line.split()[1:]
        try:
            values = [int(part) for part in parts]
        except ValueError:
            return None
        if len(values) < 4:
            return None
        # user nice system idle iowait irq softirq steal guest guest_nice
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        total = sum(values)
        if total <= 0:
            return None
        return idle, total
    return None


def read_cpu_times(path: Path = _PROC_STAT) -> tuple[int, int] | None:
    try:
        return parse_cpu_times(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def _optional_number(text: str) -> float | None:
    value = text.strip()
    if not value or value.startswith("["):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_nvidia_smi(output: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` query output."""
    gpus: list[dict[str, Any]] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            index = len(gpus)
        gpus.append(
            {
                "index": index,
                "name": parts[1],
                "utilization_percent": _optional_number(parts[2]),
                "memory_used_mb": _optional_number(parts[3]),
                "memory_total_mb": _optional_number(parts[4]),
                "power_draw_w": _optional_number(parts[5]),
                "power_limit_w": _optional_number(parts[6]),
                "temperature_c": _optional_number(parts[7]),
            }
        )
    return gpus


class SystemMonitor:
    """Thread-safe sampler shared by all ``/api/system`` requests."""

    GPU_CACHE_SECONDS = 0.8
    NVIDIA_SMI_TIMEOUT_SECONDS = 2.0

    def __init__(self, gpu_cache_seconds: float | None = None) -> None:
        self._lock = threading.Lock()
        self._previous_cpu = read_cpu_times()
        self._gpu_cache_seconds = (
            self.GPU_CACHE_SECONDS if gpu_cache_seconds is None else gpu_cache_seconds
        )
        self._gpu_sampled_at = 0.0
        self._gpu_cache: tuple[list[dict[str, Any]], str] | None = None

    def sample(self) -> dict[str, Any]:
        with self._lock:
            cpu_percent = self._sample_cpu_locked()
            gpus, gpu_error = self._sample_gpu_locked()
        return {
            "cpu": {"percent": cpu_percent, "cores": os.cpu_count() or 0},
            "gpus": gpus,
            "gpu_error": gpu_error,
        }

    def _sample_cpu_locked(self) -> float | None:
        current = read_cpu_times()
        if current is None:
            return None
        previous = self._previous_cpu
        self._previous_cpu = current
        if previous is None:
            return None
        delta_idle = current[0] - previous[0]
        delta_total = current[1] - previous[1]
        if delta_total <= 0:
            return None
        busy = 1.0 - max(0, min(delta_total, delta_idle)) / delta_total
        return round(max(0.0, min(1.0, busy)) * 100.0, 1)

    def _sample_gpu_locked(self) -> tuple[list[dict[str, Any]], str]:
        now = time.monotonic()
        if (
            self._gpu_cache is not None
            and now - self._gpu_sampled_at < self._gpu_cache_seconds
        ):
            return self._gpu_cache
        gpus: list[dict[str, Any]] = []
        error = ""
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    f"--query-gpu={_GPU_QUERY}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=self.NVIDIA_SMI_TIMEOUT_SECONDS,
                check=False,
            )
            if completed.returncode == 0:
                gpus = parse_nvidia_smi(completed.stdout)
                if not gpus:
                    error = "nvidia-smi 未返回 GPU 数据"
            else:
                error = "nvidia-smi 不可用"
        except FileNotFoundError:
            error = "未检测到 NVIDIA GPU"
        except subprocess.TimeoutExpired:
            error = "GPU 状态读取超时"
        except Exception as exc:  # noqa: BLE001 - monitor must never fail the page
            logger.debug("nvidia-smi sampling failed: %s", exc)
            error = "GPU 状态读取失败"
        self._gpu_cache = (gpus, error)
        self._gpu_sampled_at = now
        return self._gpu_cache
