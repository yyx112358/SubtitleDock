"""Language metadata shared by subtitles, prompts and MP4 metadata."""

from __future__ import annotations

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
