from __future__ import annotations

from types import SimpleNamespace

from subtitledock import sysmon
from subtitledock.sysmon import SystemMonitor, parse_cpu_times, parse_nvidia_smi


def test_parse_cpu_times_aggregates_idle_and_iowait():
    text = (
        "cpu  100 10 20 800 50 0 0 0 0 0\n"
        "cpu0 50 0 10 400 25 0 0 0 0 0\n"
        "intr 123\n"
    )
    parsed = parse_cpu_times(text)
    assert parsed == (850, 980)
    assert parse_cpu_times("cpu0 1 2 3 4\n") is None
    assert parse_cpu_times("garbage") is None


def test_parse_nvidia_smi_handles_supported_and_missing_fields():
    output = (
        "0, NVIDIA GeForce RTX 3070, 48, 4046, 8192, 129.49, 220.00, 58.50\n"
        "1, Tesla K80, [N/A], [N/A], 11441, [Not Supported], [Not Supported], [N/A]\n"
        "malformed line\n"
    )
    gpus = parse_nvidia_smi(output)
    assert gpus[0] == {
        "index": 0,
        "name": "NVIDIA GeForce RTX 3070",
        "utilization_percent": 48.0,
        "memory_used_mb": 4046.0,
        "memory_total_mb": 8192.0,
        "power_draw_w": 129.49,
        "power_limit_w": 220.0,
        "temperature_c": 58.5,
    }
    assert gpus[1]["index"] == 1
    assert gpus[1]["name"] == "Tesla K80"
    assert gpus[1]["utilization_percent"] is None
    assert gpus[1]["memory_used_mb"] is None
    assert gpus[1]["power_draw_w"] is None
    assert gpus[1]["temperature_c"] is None


def test_system_monitor_cpu_delta_gpu_sampling_and_cache(monkeypatch):
    samples = iter([(800, 1000), (850, 1100), (860, 1300)])
    monkeypatch.setattr(sysmon, "read_cpu_times", lambda: next(samples))
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(
            returncode=0,
            stdout="0, NVIDIA GeForce RTX 3070, 48, 4046, 8192, 129.49, 220.00, 58.50\n",
        )

    monkeypatch.setattr(sysmon.subprocess, "run", fake_run)
    monitor = SystemMonitor(gpu_cache_seconds=60)
    first = monitor.sample()
    assert first["cpu"]["percent"] == 50.0
    assert first["cpu"]["cores"] >= 1
    assert first["gpu_error"] == ""
    assert first["gpus"][0]["utilization_percent"] == 48.0
    assert first["gpus"][0]["power_draw_w"] == 129.49
    assert len(calls) == 1

    second = monitor.sample()
    assert second["cpu"]["percent"] == 95.0
    # GPU is cached briefly so frequent polling does not repeatedly spawn nvidia-smi.
    assert len(calls) == 1
    assert second["gpus"][0]["name"] == "NVIDIA GeForce RTX 3070"
    assert "utilization.gpu" in calls[0][1]


def test_system_monitor_degrades_gracefully_without_gpu(monkeypatch):
    monkeypatch.setattr(sysmon, "read_cpu_times", lambda: None)

    def missing_nvidia_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(sysmon.subprocess, "run", missing_nvidia_smi)
    result = SystemMonitor().sample()
    assert result["cpu"]["percent"] is None
    assert result["gpus"] == []
    assert result["gpu_error"] == "未检测到 NVIDIA GPU"
