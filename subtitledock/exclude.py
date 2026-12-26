"""Exclude folders from recursive inbox scans.

Entries are plain folder names (matched at any depth, e.g. ``backup``) or
paths relative to the current inbox root (matched only there and below, e.g.
``tv/done``). Matching is case-insensitive and the runtime list is persisted
in ``data/exclude_dirs.txt`` so the web UI can adjust it without a restart.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

_lock = threading.Lock()
_entries: list[tuple[str, tuple[str, ...]]] = []

_FILE = "exclude_dirs.txt"
_SPLIT_RE = re.compile(r"[\r\n,;，；]+")
MAX_ENTRIES = 200
MAX_PARTS = 16
MAX_PART_LEN = 120


def normalize_entries(raw: list[str] | str) -> list[str]:
    """Normalize UI/env input into clean relative folder entries."""
    if isinstance(raw, str):
        items = _SPLIT_RE.split(raw)
    else:
        items = []
        for item in raw:
            items.extend(_SPLIT_RE.split(str(item)))
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = item.strip()
        if not text:
            continue
        entry = text.replace("\\", "/").strip("/")
        parts = [part for part in entry.split("/") if part]
        if not parts or any(
            part in {".", ".."} or ":" in part or "\x00" in part for part in parts
        ):
            raise ValueError(f"无效的文件夹名称：{text}")
        if len(parts) > MAX_PARTS or any(len(part) > MAX_PART_LEN for part in parts):
            raise ValueError(f"文件夹名称过长：{text}")
        normalized = "/".join(parts)
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(normalized)
    if len(cleaned) > MAX_ENTRIES:
        raise ValueError(f"排除文件夹最多 {MAX_ENTRIES} 个")
    return cleaned


def configure(entries: list[str] | str) -> list[str]:
    """Replace the active exclusion list; returns the normalized entries."""
    global _entries
    normalized = normalize_entries(entries)
    compiled = [
        (entry, tuple(part.lower() for part in entry.split("/")))
        for entry in normalized
    ]
    with _lock:
        _entries = compiled
    return normalized


def current() -> list[str]:
    with _lock:
        return [entry for entry, _ in _entries]


def match_rule(relative_dir: str | Path) -> str | None:
    """Return the exclusion entry matching ``relative_dir``, or ``None``."""
    text = str(relative_dir).replace("\\", "/").strip("/")
    parts = tuple(part.lower() for part in text.split("/") if part and part != ".")
    if not parts:
        return None
    with _lock:
        rules = list(_entries)
    for entry, pattern in rules:
        if len(pattern) == 1:
            if pattern[0] in parts:
                return entry
        elif parts[: len(pattern)] == pattern:
            return entry
    return None


def is_excluded(relative_dir: str | Path) -> bool:
    """True when ``relative_dir`` (relative to the inbox root) is excluded."""
    return match_rule(relative_dir) is not None


def load_entries(
    data_dir: str | Path, default_raw: str | list[str] = ""
) -> list[str]:
    """Read the persisted runtime list, falling back to the env default."""
    raw: str | list[str] | None
    try:
        raw = (Path(data_dir) / _FILE).read_text(encoding="utf-8")
    except OSError:
        raw = None
    if raw is None:
        raw = default_raw
    try:
        return normalize_entries(raw)
    except ValueError:
        return []


def save_entries(data_dir: str | Path, entries: list[str]) -> None:
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / _FILE
    tmp = path.with_name(path.name + ".tmp")
    body = "".join(f"{entry}\n" for entry in entries)
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)
