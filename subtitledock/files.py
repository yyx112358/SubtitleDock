"""Filename helpers that are safe on Windows and POSIX."""

from __future__ import annotations

import os
import re

_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def clean_filename(name: str) -> str:
    """Return a single safe filename (never a path), preserving an extension."""
    base = (name or "").replace("\\", "/").split("/")[-1].strip()
    base = _INVALID_CHARS.sub("_", base).rstrip(" .")
    if not base:
        return "video"

    stem, ext = os.path.splitext(base)
    stem = stem.strip(" .") or "video"
    if stem.upper() in _RESERVED_NAMES:
        stem = f"_{stem}"
    ext = _INVALID_CHARS.sub("", ext)[:20]

    max_stem = max(1, 150 - len(ext))
    if len(stem) > max_stem:
        stem = stem[:max_stem]
    return f"{stem}{ext}"


def safe_output_stem(name: str) -> str:
    """Return a filename stem suitable for generated output files."""
    base = clean_filename(name)
    stem, _ = os.path.splitext(base)
    return (stem[:100] or "video")


def is_allowed_extension(filename: str, allowed: set[str]) -> bool:
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    return bool(ext) and ext in allowed
