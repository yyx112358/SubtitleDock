from __future__ import annotations

from subtitledock.languages import (
    LANGUAGE_LABELS,
    PROMPT_LANGUAGE_NAMES,
    SOURCE_LANGUAGES,
    SUBTITLE_TRACK_TITLES,
    TARGET_LANGUAGES,
    TARGET_STYLES,
    base_language,
    is_cjk_language,
    prompt_language_name,
)
from subtitledock.schemas import JobParams


def test_language_metadata_is_complete_for_supported_languages():
    assert TARGET_LANGUAGES[:3] == ("zh", "en", "ja")
    assert SOURCE_LANGUAGES == ("auto", *TARGET_LANGUAGES)
    for code in TARGET_LANGUAGES:
        assert code in LANGUAGE_LABELS
        assert code in PROMPT_LANGUAGE_NAMES
        assert code in TARGET_STYLES
        assert code in SUBTITLE_TRACK_TITLES
        assert prompt_language_name(code) == PROMPT_LANGUAGE_NAMES[code]
        params = JobParams(source_lang=code, target_lang=code)
        assert params.source_lang == code
        assert params.target_lang == code
    assert JobParams(source_lang="ja", target_lang="ko").target_lang == "ko"


def test_korean_uses_cjk_width_and_unknown_detected_languages_have_names():
    assert is_cjk_language("ko")
    assert is_cjk_language("ja-JP")
    assert not is_cjk_language("es")
    assert base_language("pt_BR") == "pt"
    assert prompt_language_name("th") == "Thai"
    assert prompt_language_name("xx-unknown") == "xx-unknown"
