"""Language metadata shared by subtitles, prompts and MP4 metadata."""

from __future__ import annotations

import re

# Target languages supported by the UI, CLI and API. Whisper also accepts many
# other source languages for auto-detection; these are the ones with complete
# labels, prompts, styles and ISO metadata.
TARGET_LANGUAGES = ("zh", "en", "ja", "ko", "es", "fr", "de", "ru", "pt", "it")
SOURCE_LANGUAGES = ("auto", *TARGET_LANGUAGES)

LANGUAGE_LABELS = {
    "zh": "简体中文",
    "en": "English",
    "ja": "日本語",
    "ko": "한국어",
    "es": "Español",
    "fr": "Français",
    "de": "Deutsch",
    "ru": "Русский",
    "pt": "Português",
    "it": "Italiano",
}

PROMPT_LANGUAGE_NAMES = {
    "zh": "Simplified Chinese (简体中文)",
    "en": "English",
    "ja": "Japanese (日本語)",
    "ko": "Korean (한국어)",
    "es": "Spanish (Español)",
    "fr": "French (Français)",
    "de": "German (Deutsch)",
    "ru": "Russian (Русский)",
    "pt": "Portuguese (Português)",
    "it": "Italian (Italiano)",
}

# Whisper may detect languages outside the supported list. Giving the prompt a
# readable name is nicer than passing a bare code to the LLM.
_EXTRA_PROMPT_LANGUAGE_NAMES = {
    "yue": "Cantonese",
    "ar": "Arabic",
    "hi": "Hindi",
    "th": "Thai",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "ms": "Malay",
    "tr": "Turkish",
    "nl": "Dutch",
    "pl": "Polish",
    "uk": "Ukrainian",
    "sv": "Swedish",
    "cs": "Czech",
    "el": "Greek",
    "he": "Hebrew",
    "fa": "Persian",
}

TARGET_STYLES = {
    "zh": (
        "Use natural, contemporary Simplified Chinese suitable for subtitles; "
        "keep it concise and conversational, without unnecessary classical or "
        "stiff phrasing."
    ),
    "en": (
        "Use natural, contemporary English suitable for subtitles; keep it "
        "concise and conversational."
    ),
    "ja": (
        "Use natural Japanese suitable for subtitles; keep a neutral-polite "
        "tone and preserve honorifics and names."
    ),
    "ko": (
        "Use natural, contemporary Korean suitable for subtitles; keep it "
        "concise and conversational, preserving honorifics and names."
    ),
    "es": (
        "Use natural, contemporary Spanish suitable for subtitles; keep it "
        "concise and conversational."
    ),
    "fr": (
        "Use natural, contemporary French suitable for subtitles; keep it "
        "concise and conversational."
    ),
    "de": (
        "Use natural, contemporary German suitable for subtitles; keep it "
        "concise and conversational."
    ),
    "ru": (
        "Use natural, contemporary Russian suitable for subtitles; keep it "
        "concise and conversational."
    ),
    "pt": (
        "Use natural, contemporary Portuguese suitable for subtitles; keep it "
        "concise and conversational."
    ),
    "it": (
        "Use natural, contemporary Italian suitable for subtitles; keep it "
        "concise and conversational."
    ),
}

ISO639_2 = {
    "zh": "zho",
    "en": "eng",
    "ja": "jpn",
    "ko": "kor",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
    "ru": "rus",
    "pt": "por",
    "it": "ita",
}
SUBTITLE_TRACK_TITLES = dict(LANGUAGE_LABELS)

LANGUAGE_ENGLISH_NAMES = {
    "zh": "chinese",
    "en": "english",
    "ja": "japanese",
    "ko": "korean",
    "es": "spanish",
    "fr": "french",
    "de": "german",
    "ru": "russian",
    "pt": "portuguese",
    "it": "italian",
}

_LANGUAGE_CODE_ALIASES = {
    "zh": {"zh", "zho", "chi", "chs", "cht"},
    "en": {"en", "eng"},
    "ja": {"ja", "jpn", "jp"},
    "ko": {"ko", "kor"},
    "es": {"es", "spa"},
    "fr": {"fr", "fra", "fre"},
    "de": {"de", "deu", "ger"},
    "ru": {"ru", "rus"},
    "pt": {"pt", "por"},
    "it": {"it", "ita"},
}


def language_tag_matches(tag: str | None, target: str | None) -> bool:
    """Whether a subtitle code (``zh-CN``, ``chi``, ``zho``...) means ``target``."""
    base = base_language(target)
    normalized = (tag or "").strip().lower().replace("_", "-")
    if not base or not normalized:
        return False
    aliases = _LANGUAGE_CODE_ALIASES.get(
        base, {base, ISO639_2.get(base, base).lower()}
    )
    if normalized in aliases:
        return True
    return normalized.split("-", 1)[0] in aliases


def language_title_matches(text: str | None, target: str | None) -> bool:
    """Whether a free-form track title/name mentions ``target`` language."""
    base = base_language(target)
    raw = (text or "").strip().lower()
    if not base or not raw:
        return False
    label = LANGUAGE_LABELS.get(base, "").lower()
    if label and label in raw:
        return True
    english = LANGUAGE_ENGLISH_NAMES.get(base, "")
    if english and english in raw:
        return True
    aliases = _LANGUAGE_CODE_ALIASES.get(base, {base})
    tokens = [token for token in re.split(r"[^a-z0-9]+", raw) if token]
    return any(token in aliases for token in tokens)

_CJK_BASE_LANGUAGES = {"zh", "ja", "ko"}


def base_language(code: str | None) -> str:
    return (code or "").replace("_", "-").split("-")[0].strip().lower()


def is_cjk_language(code: str | None) -> bool:
    return base_language(code) in _CJK_BASE_LANGUAGES


def prompt_language_name(code: str | None) -> str:
    base = base_language(code)
    return PROMPT_LANGUAGE_NAMES.get(
        base, _EXTRA_PROMPT_LANGUAGE_NAMES.get(base, code or "unknown")
    )
