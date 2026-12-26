"""Runtime switch for skipping jobs whose detected source audio is Chinese.

The option is persisted in ``data/skip_chinese_source.txt`` and falls back to
the ``ASR_SKIP_CHINESE_SOURCE`` setting when the file does not exist.
"""

from __future__ import annotations

import os
from pathlib import Path

from .languages import base_language

_FILE = "skip_chinese_source.txt"
MIN_PROBABILITY = 0.5
_enabled = False


def configure(enabled: bool) -> bool:
    global _enabled
    _enabled = bool(enabled)
    return _enabled


def enabled() -> bool:
    return _enabled


def load_enabled(data_dir: str | Path, default: bool = False) -> bool:
    try:
        raw = (Path(data_dir) / _FILE).read_text(encoding="utf-8").strip().lower()
    except OSError:
        return bool(default)
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return bool(default)


def save_enabled(data_dir: str | Path, enabled: bool) -> None:
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / _FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("1\n" if enabled else "0\n", encoding="utf-8")
    os.replace(tmp, path)


def should_skip(language: str | None, probability: float | None = None) -> bool:
    """True when skipping is enabled and ``language`` is Chinese.

    A low-confidence non-zero probability is treated as uncertain and keeps
    the job running, so a stray music intro cannot skip a foreign video.
    """
    if not _enabled or not language:
        return False
    if base_language(str(language)) not in {"zh", "yue"}:
        return False
    prob = float(probability or 0.0)
    return not (0.0 < prob < MIN_PROBABILITY)
