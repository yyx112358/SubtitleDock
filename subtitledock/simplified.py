"""Traditional -> Simplified Chinese conversion for ASR output.

Whisper's multilingual models were trained on a mix of Simplified and
Traditional Chinese subtitles, so Mandarin speech is often transcribed with
Traditional characters (sometimes mixed within a single sentence). This
project targets Simplified Chinese for ``zh``, so ASR segments are normalised
with OpenCC's ``t2s`` profile when the recognised language is Chinese.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_convert: Callable[[str], str] | None = None
_load_failed = False


def _converter() -> Callable[[str], str] | None:
    global _convert, _load_failed
    if _convert is not None or _load_failed:
        return _convert
    with _lock:
        if _convert is not None or _load_failed:
            return _convert
        try:
            from opencc import OpenCC

            _convert = OpenCC("t2s").convert
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "OpenCC unavailable; Chinese ASR text will not be converted to Simplified: %s",
                exc,
            )
            _load_failed = True
    return _convert


def to_simplified(text: str) -> str:
    """Convert Traditional Chinese characters to Simplified; other text is untouched."""
    if not text:
        return text
    convert = _converter()
    if convert is None:
        return text
    try:
        return convert(text)
    except Exception:  # noqa: BLE001
        return text
