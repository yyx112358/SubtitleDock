from __future__ import annotations

from subtitledock.subtitles import (
    SubtitleConfig,
    analyze_cues,
    build_cues,
    finalize_timings,
    format_srt,
    parse_srt,
    wrap_cues,
    wrap_text,
)
from subtitledock.types import Cue, Segment, Word


def _cfg(**overrides) -> SubtitleConfig:
    values = dict(
        max_lines=2,
        width_latin=20,
        width_cjk=10,
        max_duration=5.0,
        min_duration=0.2,
        min_gap=0.05,
        merge_gap=0.0,
        pause_break=1.0,
    )
    values.update(overrides)
    return SubtitleConfig(**values)


def test_wrap_english_preserves_text_and_respects_preferred_lines():
    text = "This is a fairly long subtitle line that should wrap into several lines."
    lines, overflow = wrap_text(text, 20, 2)
    assert len(lines) >= 2
    assert overflow is (len(lines) > 2)
    assert " ".join(lines) == text
    assert all(len(line) <= 21 for line in lines)


def test_wrap_cjk_moves_closing_punctuation():
    text = "这是一段比较长的中文字幕，用来测试换行时标点符号不会跑到下一行开头。"
    lines, overflow = wrap_text(text, 10, 2)
    assert overflow
    assert "".join(lines) == text
    assert all(not line[0] in "，。！？；：、" for line in lines[1:])
    assert all(len(line) <= 11 for line in lines)


def test_wrap_long_word_is_split_without_loss():
    lines, _ = wrap_text("supercalifragilisticexpialidocious", 8, 2)
    assert "".join(lines) == "supercalifragilisticexpialidocious"
    assert all(len(line) <= 8 for line in lines)


def test_build_cues_splits_long_segment_and_keeps_order():
    texts = [
        "This",
        " is",
        " a",
        " long",
        " sentence",
        " that",
        " should",
        " be",
        " split",
        " into",
        " several",
        " subtitle",
        " cues",
        " for",
        " testing.",
    ]
    words: list[Word] = []
    cursor = 0.0
    for text in texts:
        start = cursor
        end = cursor + 0.25
        words.append(Word(start=start, end=end, word=text))
        cursor = end
    segment = Segment(start=0.0, end=cursor, text="".join(texts), words=words)
    cfg = _cfg(width_latin=12, max_duration=5.0)
    cues = build_cues([segment], cfg, "en")

    assert len(cues) >= 2
    assert all(cue.text for cue in cues)
    for index, cue in enumerate(cues):
        assert cue.end > cue.start
        assert len(cue.text) <= cfg.max_chars("en")
        if index:
            assert cue.start >= cues[index - 1].end - 0.001
        assert cue.end - cue.start <= cfg.max_duration + 0.001
    assert "".join(" ".join(cue.text.split()) for cue in cues).replace(" ", "") == "".join(texts).replace(" ", "")


def test_build_cues_without_word_timestamps_uses_proportional_times():
    segment = Segment(
        start=1.0,
        end=7.0,
        text="这是一个没有词时间戳的测试句子。它应该被切成多条字幕。",
        words=[],
    )
    cfg = _cfg(width_cjk=8, max_duration=2.0)
    cues = build_cues([segment], cfg, "zh")
    assert len(cues) >= 2
    assert cues[0].start >= 1.0
    assert all(cue.end > cue.start for cue in cues)
    for index, cue in enumerate(cues[1:], 1):
        assert cue.start >= cues[index - 1].end - 0.001
    assert "".join(cue.text for cue in cues) == "这是一个没有词时间戳的测试句子。它应该被切成多条字幕。"


def test_finalize_timings_fixes_overlap_and_invalid_durations():
    cues = [
        Cue(0.0, 0.1, "a"),
        Cue(0.05, 0.2, "b"),
        Cue(2.0, 2.0, "c"),
    ]
    cfg = _cfg(min_duration=0.5, min_gap=0.1, max_duration=5.0)
    result = finalize_timings(cues, cfg)
    assert len(result) == 3
    for index, cue in enumerate(result):
        assert cue.end > cue.start
        assert cue.end - cue.start >= 0.49
        if index:
            assert cue.start >= result[index - 1].end + 0.099


def test_format_srt_and_layout_warnings():
    cues = [
        Cue(1.0, 2.5, "Hello", ["Hello"]),
        Cue(3661.001, 3662.0, "中文", ["中", "文"]),
    ]
    srt = format_srt(cues)
    assert "1\n00:00:01,000 --> 00:00:02,500\nHello" in srt
    assert "2\n01:01:01,001 --> 01:01:02,000\n中\n文" in srt
    assert srt.endswith("\n")

    long_cue = Cue(0.0, 1.0, "1234567890", [])
    cfg = _cfg(width_cjk=4, max_lines=1, max_cps_cjk=1.0)
    wrap_cues([long_cue], cfg, "zh")
    warnings = analyze_cues([long_cue], cfg, "zh")
    assert any("超过" in warning for warning in warnings)


def test_parse_srt_reads_formatted_blocks():
    cues = [
        Cue(1.0, 2.5, "Hello", ["Hello"]),
        Cue(3661.001, 3662.0, "中文", ["中", "文"]),
    ]
    parsed = parse_srt(format_srt(cues))
    assert len(parsed) == 2
    assert parsed[0] == (1.0, 2.5, "Hello")
    assert abs(parsed[1][0] - 3661.001) < 1e-6
    assert parsed[1][1] == 3662.0
    assert parsed[1][2] == "中文"


def test_chinese_uses_cjk_widths():
    cfg = _cfg()
    assert cfg.max_chars("zh") == 20
    assert cfg.max_chars("ja") == 20
    assert cfg.max_chars("en") == 40


def test_bilingual_srt_stacks_source_above_translation_each_wrapped():
    cfg = _cfg(width_latin=10, width_cjk=5, max_lines=2)
    cue = Cue(
        0.0,
        2.0,
        "一二三四五六七八",
        source_text="one two three four",
    )
    wrap_cues([cue], cfg, "zh", source_language="en")
    assert len(cue.source_lines) == 2
    assert len(cue.lines) == 2
    srt = format_srt([cue], track="bilingual")
    block = srt.strip().split("\n")
    assert block[0] == "1"
    assert block[1] == "00:00:00,000 --> 00:00:02,000"
    body = block[2:]
    assert "\n".join(body) == "\n".join(cue.source_lines + cue.lines)
    # Separate source and translation tracks stay monolingual.
    source = format_srt([cue], track="source")
    translation = format_srt([cue], track="translation")
    assert "one two" in source and "一二三" not in source
    assert "一二三" in translation and "one two" not in translation


def test_wrap_cjk_prefers_punctuation_and_avoids_orphan_lines():
    lines, overflow = wrap_text("不太明白，不太清楚什么是要去了，但感觉非常", 20, 2)
    assert lines == ["不太明白，不太清楚什么是要去了，", "但感觉非常"]
    assert overflow is False

    lines, overflow = wrap_text("よくなってなんかこんな感じなのかなってはい", 20, 2)
    assert lines == ["よくなってなんかこんな感じなのかなって", "はい"]
    assert overflow is False


def test_build_cues_prefers_particle_breaks_and_ignores_stretched_pause():
    texts = [
        "よく", "分", "か", "ん", "ない", "んだ", "な", "あんまり", "何", "が",
        "いく", "の", "か", "ちょっと", "分", "か", "ん", "ない", "んです",
        "けど", "すごい", "気", "持", "ち", "よく",
    ]
    words: list[Word] = []
    cursor = 0.0
    for text in texts:
        words.append(Word(start=cursor, end=cursor + 0.25, word=text))
        cursor += 0.25
    segment = Segment(start=0.0, end=cursor, text="".join(texts), words=words)
    cfg = _cfg(width_cjk=10, max_duration=5.0, pause_break=1.0)
    cues = build_cues([segment], cfg, "ja")

    assert "".join(cue.text for cue in cues) == "".join(texts)
    assert all(len(cue.text) <= cfg.max_chars("ja") for cue in cues)
    assert all(cue.end - cue.start <= cfg.max_duration + 0.001 for cue in cues)
    assert any(cue.text.endswith("けど") for cue in cues)
    assert any("気持ちよく" in cue.text for cue in cues)
    assert all(cue.text != "気" for cue in cues)

    # A stretched single-character timestamp with a silence gap inside a word
    # must not cut 気持ちよく into 気 + 持ちよく.
    stretched = [
        Word(0.0, 1.6, "気"),
        Word(3.8, 4.05, "持"),
        Word(4.05, 4.3, "ち"),
        Word(4.3, 4.55, "よく"),
        Word(4.55, 4.8, "し"),
        Word(4.8, 5.05, "て"),
        Word(5.05, 5.3, "くれる"),
    ]
    seg2 = Segment(0.0, 5.3, "".join(w.word for w in stretched), words=stretched)
    cues2 = build_cues(
        [seg2], _cfg(width_cjk=20, max_duration=6.0, pause_break=1.0), "ja"
    )
    assert [cue.text for cue in cues2] == ["気持ちよくしてくれる"]
