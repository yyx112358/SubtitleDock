"""Subtitle cue building, line wrapping, SRT export and readability checks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .languages import is_cjk_language
from .types import Cue, Segment

_WS_RE = re.compile(r"\s+")

# Closing punctuation should stay with the preceding text rather than start a
# new subtitle line. Opening punctuation should not dangle at the end of a line.
_CLOSING_PUNCT = set("，。！？；：、,.!?;:%)]}>」』）】》〉…")
_OPENING_PUNCT = set("（「『【《〈([{")
_BREAK_PUNCT = set("。！？!?…，,、；;：:.")
_SENTENCE_END = set("。！？.!?…")
_QUOTE_STRIP = "”’\"'」』）)]}"
# Multi-character particles/conjunctions after which a subtitle may naturally
# break, and discourse starters that prefer to begin the next cue.  Single
# Japanese kana are deliberately excluded: Whisper emits them one character at
# a time, so treating them as particles would cut words such as 気持ちよく.
_JA_BREAK_AFTER = {
    "けど", "けれど", "けれども", "から", "ので", "のに", "なら", "ならば",
    "って", "たり", "だり", "ながら", "つつ", "ます", "ました", "ません",
    "でした", "です", "でしょう", "だろう", "ましょう", "でしょうか",
    "かな", "かしら", "よね", "んだ", "んです", "のだ", "ものの", "ところで",
    "とか", "なんて", "くらい", "ぐらい", "ばかり", "だけ", "しか", "ほど",
    "より", "みたい", "ながらも", "ため", "もの", "こと", "わけ", "はず",
    "つもり", "ところ", "あと", "とき",
}
_JA_BREAK_BEFORE = {
    "はい", "うん", "いや", "えっと", "えー", "でも", "だから", "それで",
    "じゃあ", "じゃ",
}
_ZH_BREAK_AFTER = {
    "的", "了", "吗", "呢", "吧", "啊", "呀", "哦", "嘛", "着", "过",
    "和", "或", "但", "而", "却", "所以", "因为", "如果", "然后", "不过",
    "还是", "就是", "可以", "一下", "的时候", "之后", "以前", "以后",
}


def normalize_text(text: str) -> str:
    """Collapse whitespace and strip; subtitle text must be a single line."""
    return _WS_RE.sub(" ", (text or "").replace("\u00a0", " ")).strip()


@dataclass
class SubtitleConfig:
    max_lines: int = 2
    width_cjk: int = 20
    width_latin: int = 42
    max_duration: float = 7.0
    min_duration: float = 0.8
    min_gap: float = 0.05
    merge_gap: float = 0.35
    pause_break: float = 1.0
    max_cps_cjk: float = 9.0
    max_cps_latin: float = 17.0

    @classmethod
    def from_settings(cls, settings) -> "SubtitleConfig":
        return cls(
            max_lines=settings.sub_max_lines,
            width_cjk=settings.sub_line_width_cjk,
            width_latin=settings.sub_line_width_latin,
            max_duration=settings.sub_max_duration,
            min_duration=settings.sub_min_duration,
            min_gap=settings.sub_min_gap,
            merge_gap=settings.sub_merge_gap,
            pause_break=settings.sub_pause_break,
            max_cps_cjk=settings.sub_max_cps_cjk,
            max_cps_latin=settings.sub_max_cps_latin,
        )

    def width(self, language: str | None) -> int:
        return self.width_cjk if is_cjk_language(language) else self.width_latin

    def max_chars(self, language: str | None) -> int:
        return self.width(language) * self.max_lines

    def max_cps(self, language: str | None) -> float:
        return self.max_cps_cjk if is_cjk_language(language) else self.max_cps_latin


# ---------------------------------------------------------------------------
# Line wrapping
# ---------------------------------------------------------------------------

_CJK_RANGES = (
    (0x2E80, 0x2FFF),
    (0x3000, 0x303F),
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF),
    (0xFE30, 0xFE4F),
    (0xFF00, 0xFFEF),
    (0x20000, 0x2FA1F),
)


def _is_cjk_char(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _CJK_RANGES)


@dataclass
class _Unit:
    text: str
    space_before: bool


def _split_units(text: str) -> list[_Unit]:
    """Split text into wrapping units: CJK characters vs. Latin word runs."""
    units: list[_Unit] = []
    buffer: list[str] = []
    pending_space = False
    space_before = False

    def flush_buffer() -> None:
        nonlocal buffer, space_before
        if buffer:
            units.append(_Unit("".join(buffer), space_before))
            buffer = []
            space_before = False

    for char in text:
        if char.isspace():
            flush_buffer()
            pending_space = True
            continue
        if _is_cjk_char(char):
            flush_buffer()
            units.append(_Unit(char, pending_space and bool(units)))
            pending_space = False
        else:
            if not buffer:
                space_before = pending_space and bool(units)
                pending_space = False
            buffer.append(char)
    flush_buffer()
    return units


def _fix_line_breaks(lines: list[str]) -> list[str]:
    lines = [line.strip() for line in lines if line.strip()]
    if not lines:
        return []

    # Move closing punctuation at the start of a line to the previous line.
    index = 1
    while index < len(lines):
        while lines[index] and lines[index][0] in _CLOSING_PUNCT:
            lines[index - 1] += lines[index][0]
            lines[index] = lines[index][1:].lstrip()
        if not lines[index]:
            lines.pop(index)
            continue
        index += 1

    # Move opening punctuation at the end of a line to the next line.
    for index in range(len(lines) - 1):
        while lines[index] and lines[index][-1] in _OPENING_PUNCT:
            char = lines[index][-1]
            lines[index] = lines[index][:-1].rstrip()
            lines[index + 1] = char + lines[index + 1].lstrip()

    return [line for line in (line.strip() for line in lines) if line]


def _contains_cjk(text: str) -> bool:
    return any(_is_cjk_char(char) for char in text)


def _prefer_punctuation_breaks(lines: list[str], width: int) -> list[str]:
    """For CJK lines, prefer breaking after punctuation when the tail fits.

    Example: a 21-character line wrapped as 20+1 becomes 16+5 when a comma
    sits at position 16, instead of splitting a word at the width boundary.
    """
    if not _contains_cjk("".join(lines)):
        return lines
    changed = True
    while changed:
        changed = False
        for index in range(len(lines) - 1):
            left, right = lines[index], lines[index + 1]
            if not left or not right or len(right) >= width:
                continue
            min_pos = max(1, width // 2)
            cut = 0
            for pos in range(len(left) - 1, min_pos - 1, -1):
                if left[pos] in _BREAK_PUNCT:
                    cut = pos + 1
                    break
            if not cut or cut >= len(left):
                continue
            tail = left[cut:]
            if not tail.strip() or len(tail) + len(right) > width:
                continue
            left = left[:cut]
            right = tail + right
            if left and right and left[-1] not in _OPENING_PUNCT:
                lines[index] = left
                lines[index + 1] = right
                changed = True
                break
    return lines


def _rebalance_orphan_line(lines: list[str]) -> list[str]:
    """Avoid a one-character final line by pulling a character from the line above.

    Never splits Latin words or moves closing punctuation to the next line.
    """
    if len(lines) < 2 or len(lines[-1]) >= 2:
        return lines
    previous, last = lines[-2], lines[-1]
    if len(previous) <= 2:
        return lines
    carry = 0
    while len(last) < 2 and len(previous) - carry > 2:
        char = previous[-1 - carry]
        if char in _CLOSING_PUNCT or char in _OPENING_PUNCT:
            break
        if char.isascii() and char.isalnum():
            break
        carry += 1
        last = previous[-carry:] + last
    if not carry:
        return lines
    lines[-2] = previous[:-carry].rstrip()
    lines[-1] = last.lstrip()
    return [line for line in lines if line]


def wrap_text(text: str, width: int, max_lines: int) -> tuple[list[str], bool]:
    """Wrap subtitle text into at most (preferably) ``max_lines`` lines.

    Returns ``(lines, overflow)``. Text is never truncated; ``overflow`` tells
    the caller that the preferred line count was exceeded.  CJK text prefers
    breaks after punctuation and avoids a single orphan character on the last
    line, so words like 非常 or はい stay together.
    """
    text = normalize_text(text)
    if not text:
        return [], False
    width = max(1, int(width or 1))
    units = _split_units(text)

    lines: list[str] = []
    current = ""
    for unit in units:
        if len(unit.text) > width:
            # Very long Latin word or URL: hard-split it.
            if current:
                lines.append(current)
                current = ""
            chunks = [unit.text[i : i + width] for i in range(0, len(unit.text), width)]
            lines.extend(chunks[:-1])
            current = chunks[-1]
            continue
        separator = " " if unit.space_before and current else ""
        if current and len(current) + len(separator) + len(unit.text) > width:
            lines.append(current)
            current = unit.text
        else:
            current += separator + unit.text
    if current:
        lines.append(current)

    lines = _fix_line_breaks(lines)
    lines = _prefer_punctuation_breaks(lines, width)
    lines = _rebalance_orphan_line(lines)
    lines = _fix_line_breaks(lines)
    return lines, len(lines) > max_lines


# ---------------------------------------------------------------------------
# Cue building
# ---------------------------------------------------------------------------


@dataclass
class _Token:
    text: str
    start: float
    end: float


def _split_into_chunks(text: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        cut = max_chars
        space = remaining.rfind(" ", max(1, max_chars // 2), max_chars + 1)
        if space > 0:
            cut = space
        piece = remaining[:cut].strip()
        if piece:
            chunks.append(piece)
        remaining = remaining[cut:].lstrip()
    if remaining.strip():
        chunks.append(remaining.strip())
    return chunks


def _fallback_tokens(segment: Segment, cfg: SubtitleConfig, language: str) -> list[_Token]:
    """Make approximate tokens for engines/segments without word timestamps."""
    text = normalize_text(segment.text)
    if not text:
        return []
    max_chars = cfg.max_chars(language)
    pieces = _split_into_chunks(text, max_chars)

    duration = max(0.0, segment.end - segment.start)
    min_parts = max(1, math.ceil(duration / cfg.max_duration)) if cfg.max_duration > 0 else 1
    while len(pieces) < min_parts:
        largest = max(range(len(pieces)), key=lambda index: len(pieces[index]))
        piece = pieces[largest]
        if len(piece) < 2:
            break
        middle = len(piece) // 2
        space = piece.rfind(" ", 0, middle + 1)
        cut = space if space > 0 else middle
        pieces[largest : largest + 1] = [
            piece[:cut].strip(),
            piece[cut:].strip(),
        ]
        pieces = [item for item in pieces if item]

    pieces = [item for item in pieces if item]
    if not pieces:
        return []

    total_chars = sum(len(item) for item in pieces) or 1
    duration = max(0.01, segment.end - segment.start)
    tokens: list[_Token] = []
    cursor = segment.start
    for piece in pieces:
        piece_duration = duration * len(piece) / total_chars
        tokens.append(_Token(piece, cursor, cursor + piece_duration))
        cursor += piece_duration
    return tokens


def _word_tokens(segment: Segment, cfg: SubtitleConfig, language: str) -> list[_Token]:
    if not segment.words:
        return _fallback_tokens(segment, cfg, language)

    raw: list[_Token] = []
    for word in segment.words:
        text = word.word or ""
        if not text.strip():
            continue
        start = max(0.0, float(word.start))
        end = max(0.0, float(word.end))
        if end < start:
            end = start
        raw.append(_Token(text, start, end))
    if not raw:
        return _fallback_tokens(segment, cfg, language)

    max_chars = cfg.max_chars(language)
    tokens: list[_Token] = []
    for token in raw:
        normalized = normalize_text(token.text)
        if not normalized:
            continue
        if len(normalized) <= max_chars:
            tokens.append(token)
            continue

        pieces = _split_into_chunks(normalized, max_chars)
        total_chars = sum(len(piece) for piece in pieces) or 1
        duration = max(0.0, token.end - token.start)
        cursor = token.start
        for index, piece in enumerate(pieces):
            piece_duration = duration * len(piece) / total_chars
            text = piece
            if index == 0 and token.text[:1].isspace():
                text = " " + text
            if index == len(pieces) - 1 and token.text[-1:].isspace():
                text = text + " "
            tokens.append(_Token(text, cursor, cursor + piece_duration))
            cursor += piece_duration
    return tokens


def _ends_with(text: str, chars: set[str]) -> bool:
    stripped = text.rstrip(_QUOTE_STRIP)
    return bool(stripped) and stripped[-1] in chars


def _is_bogus_pause(previous: _Token, current: _Token) -> bool:
    """Whether a pause between tokens is likely a stretched timestamp.

    Whisper sometimes stretches a single Japanese character over a long time
    (e.g. 気 lasting 2.1s and 持 starting 2.5s later), which used to cut
    気持ちよく into a one-character cue 気 followed by 持ちよく.
    """
    text_length = len(normalize_text(previous.text))
    return text_length <= 1 and (previous.end - previous.start) >= 1.0


def _break_after_words(language: str) -> set[str]:
    if language.startswith("ja"):
        return _JA_BREAK_AFTER
    if language.startswith("zh"):
        return _ZH_BREAK_AFTER
    return set()


def _only_trailing_particles(tokens: list[_Token], index: int, last: int) -> bool:
    """True when tokens after ``index`` are only short final particles.

    Breaking after んだ in "言ったんだ|よ" would leave the final よ stranded in
    the next cue, so keep the natural limit in that case.
    """
    if index >= last:
        return False
    for token in tokens[index + 1 : last + 1]:
        text = normalize_text(token.text)
        if len(text) > 1 and text not in _JA_BREAK_AFTER:
            return False
    return True


def _choose_break(
    tokens: list[_Token],
    start_index: int,
    last: int,
    cfg: SubtitleConfig,
    language: str,
    max_chars: int,
) -> int:
    """Pick a natural cue boundary at or before ``last``.

    Punctuation beats a short pause, which beats a particle/conjunction or a
    discourse starter.  If nothing natural is found, keep the original limit.
    """
    if last <= start_index:
        return last
    min_chars = max(6, max_chars // 3)
    min_particle_chars = max(8, int(max_chars * 0.6))
    pause_threshold = min(0.4, max(0.15, cfg.pause_break * 0.5))
    break_after = _break_after_words(language)
    is_cjk = bool(break_after) or language.startswith("ko")
    best_index = last
    best_score = 0
    for index in range(start_index, last + 1):
        candidate_text = normalize_text(
            "".join(token.text for token in tokens[start_index : index + 1])
        )
        candidate_len = len(candidate_text)
        if index != last and candidate_len < min_chars:
            continue
        score = 0
        if _ends_with(candidate_text, _BREAK_PUNCT):
            score = 3
        else:
            if index < last:
                next_token = tokens[index + 1]
                gap = next_token.start - tokens[index].end
                if gap >= pause_threshold and not _is_bogus_pause(
                    tokens[index], next_token
                ):
                    score = 2
            if score == 0 and is_cjk and candidate_len >= min_particle_chars:
                token_text = normalize_text(tokens[index].text)
                trailing_ja = language.startswith("ja") and _only_trailing_particles(
                    tokens, index, last
                )
                if token_text in break_after and not trailing_ja:
                    score = 1
                elif (
                    language.startswith("ja")
                    and not trailing_ja
                    and index + 1 <= last
                    and normalize_text(tokens[index + 1].text) in _JA_BREAK_BEFORE
                ):
                    score = 1
        if score > best_score or (
            score == best_score and score > 0 and index > best_index
        ):
            best_score = score
            best_index = index
    return best_index


def _merge_tiny_chunks(
    chunks: list[Cue], cfg: SubtitleConfig, language: str
) -> list[Cue]:
    """Merge a 1-2 character fragment into its neighbour when timing allows."""
    max_chars = cfg.max_chars(language)
    merged: list[Cue] = []
    for chunk in chunks:
        if merged:
            previous = merged[-1]
            gap = chunk.start - previous.end
            combined = _join_text(previous.text, chunk.text, language)
            if (
                (len(chunk.text) <= 2 or len(previous.text) <= 2)
                and 0.0 <= gap <= cfg.pause_break
                and len(combined) <= max_chars
                and chunk.end - previous.start <= cfg.max_duration
            ):
                previous.text = combined
                previous.end = chunk.end
                continue
        merged.append(chunk)
    return merged


def _chunk_tokens(tokens: list[_Token], cfg: SubtitleConfig, language: str) -> list[Cue]:
    chunks: list[Cue] = []
    max_chars = cfg.max_chars(language)
    total = len(tokens)
    start_index = 0

    while start_index < total:
        end_index = start_index
        while end_index < total:
            if end_index > start_index:
                gap = tokens[end_index].start - tokens[end_index - 1].end
                if gap > cfg.pause_break and not _is_bogus_pause(
                    tokens[end_index - 1], tokens[end_index]
                ):
                    break

            candidate_text = normalize_text(
                "".join(token.text for token in tokens[start_index : end_index + 1])
            )
            candidate_duration = tokens[end_index].end - tokens[start_index].start
            if end_index > start_index and (
                len(candidate_text) > max_chars or candidate_duration > cfg.max_duration
            ):
                break
            if len(candidate_text) > max_chars:
                # A single oversized token; keep it as one cue rather than loop.
                break
            end_index += 1

        last = end_index - 1
        if last < start_index:
            last = start_index
        last = _choose_break(tokens, start_index, last, cfg, language, max_chars)

        chunk_tokens = tokens[start_index : last + 1]
        text = normalize_text("".join(token.text for token in chunk_tokens))
        if text:
            chunks.append(
                Cue(
                    start=float(chunk_tokens[0].start),
                    end=float(chunk_tokens[-1].end),
                    text=text,
                )
            )
        start_index = last + 1

    return _merge_tiny_chunks(chunks, cfg, language)


def _join_text(left: str, right: str, language: str) -> str:
    left = normalize_text(left)
    right = normalize_text(right)
    if not left:
        return right
    if not right:
        return left
    if is_cjk_language(language):
        if (
            left[-1].isascii()
            and left[-1].isalnum()
            and right[0].isascii()
            and right[0].isalnum()
        ):
            return f"{left} {right}"
        return f"{left}{right}"
    return f"{left} {right}"


def finalize_timings(cues: list[Cue], cfg: SubtitleConfig) -> list[Cue]:
    """Sort cues and enforce positive duration, minimum gaps and max duration."""
    cues = [cue for cue in cues if normalize_text(cue.text)]
    cues.sort(key=lambda cue: (cue.start, cue.end))

    previous_end = -cfg.min_gap
    result: list[Cue] = []
    for cue in cues:
        start = max(0.0, float(cue.start))
        if start < previous_end + cfg.min_gap:
            start = previous_end + cfg.min_gap
        end = max(float(cue.end), start + cfg.min_duration)
        if end - start > cfg.max_duration:
            end = start + cfg.max_duration
        if end <= start:
            end = start + 0.1

        cue.start = round(start, 3)
        cue.end = round(end, 3)
        if cue.end <= cue.start:
            cue.end = round(cue.start + 0.1, 3)
        result.append(cue)
        previous_end = cue.end
    return result


def build_cues(segments: list[Segment], cfg: SubtitleConfig, language: str) -> list[Cue]:
    raw: list[Cue] = []
    for segment in segments:
        tokens = _word_tokens(segment, cfg, language)
        if not tokens:
            continue
        raw.extend(_chunk_tokens(tokens, cfg, language))

    merged: list[Cue] = []
    for cue in raw:
        if merged:
            previous = merged[-1]
            gap = cue.start - previous.end
            fits = (
                -0.01 <= gap <= cfg.merge_gap
                and previous.end <= cue.end
                and cue.end - previous.start <= cfg.max_duration
                and len(previous.text) + len(cue.text) <= cfg.max_chars(language)
                and not _ends_with(previous.text, _SENTENCE_END)
            )
            if fits:
                previous.text = _join_text(previous.text, cue.text, language)
                previous.end = cue.end
                continue
        merged.append(cue)

    return finalize_timings(merged, cfg)


def wrap_cues(
    cues: list[Cue],
    cfg: SubtitleConfig,
    language: str,
    *,
    source_language: str | None = None,
) -> None:
    width = cfg.width(language)
    source_width = cfg.width(source_language or language)
    for cue in cues:
        lines, _ = wrap_text(cue.text, width, cfg.max_lines)
        cue.lines = lines
        if cue.source_text:
            source_lines, _ = wrap_text(cue.source_text, source_width, cfg.max_lines)
            cue.source_lines = source_lines
        else:
            cue.source_lines = []


def analyze_cues(cues: list[Cue], cfg: SubtitleConfig, language: str) -> list[str]:
    """Return human-readable layout warnings (bounded to avoid UI spam)."""
    details: list[str] = []
    max_cps = cfg.max_cps(language)
    max_chars = cfg.max_chars(language)

    for index, cue in enumerate(cues, 1):
        text = normalize_text(cue.text)
        if not text:
            details.append(f"第 {index} 条字幕内容为空。")
            continue
        if len(text) > max_chars:
            details.append(
                f"第 {index} 条字幕共 {len(text)} 字，超过每屏建议上限 {max_chars} 字。"
            )
        lines = cue.lines or []
        if len(lines) > cfg.max_lines:
            details.append(
                f"第 {index} 条字幕排成了 {len(lines)} 行，超过建议的 {cfg.max_lines} 行。"
            )
        duration = cue.end - cue.start
        if duration > 0:
            cps = len(text) / duration
            if cps > max_cps * 1.05:
                details.append(
                    f"第 {index} 条字幕阅读速度约 {cps:.1f} 字/秒，"
                    f"超过建议值 {max_cps:g} 字/秒。"
                )
        else:
            details.append(f"第 {index} 条字幕时长无效。")
        if duration > cfg.max_duration + 0.01:
            details.append(
                f"第 {index} 条字幕时长 {duration:.1f} 秒，超过建议的 {cfg.max_duration:g} 秒。"
            )

    for index in range(1, len(cues)):
        if cues[index].start < cues[index - 1].end - 0.001:
            details.append(f"第 {index + 1} 条字幕与上一条时间重叠。")

    if len(details) > 10:
        return details[:10] + [f"……另有 {len(details) - 10} 条排版提示。"]
    return details


# ---------------------------------------------------------------------------
# SRT
# ---------------------------------------------------------------------------


def _srt_time(seconds: float) -> str:
    milliseconds = max(0, int(round(max(0.0, float(seconds)) * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


_SRT_TIMING_RE = re.compile(
    r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def _srt_seconds(hours: str, minutes: str, seconds: str, millis: str) -> float:
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(millis.ljust(3, "0")[:3]) / 1000
    )


def parse_srt(text: str) -> list[tuple[float, float, str]]:
    """Parse SRT text into ``(start, end, one-line text)`` cues."""
    normalized = (text or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cues: list[tuple[float, float, str]] = []
    for block in re.split(r"\n\s*\n", normalized.strip()):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        timing_index = next(
            (index for index, line in enumerate(lines) if "-->" in line), None
        )
        if timing_index is None:
            continue
        match = _SRT_TIMING_RE.search(lines[timing_index])
        if match is None:
            continue
        start = _srt_seconds(*match.group(1, 2, 3, 4))
        end = _srt_seconds(*match.group(5, 6, 7, 8))
        body_parts = lines[timing_index + 1 :]
        if not body_parts:
            continue
        body = body_parts[0]
        for part in body_parts[1:]:
            separator = "" if (_is_cjk_char(body[-1]) or _is_cjk_char(part[0])) else " "
            body = f"{body}{separator}{part}"
        if body:
            cues.append((start, end, body))
    return cues


def format_srt(cues: list[Cue], *, track: str = "translation") -> str:
    """Render SRT for one track: source, translation or bilingual."""
    if track not in {"source", "translation", "bilingual"}:
        raise ValueError(f"unknown subtitle track: {track}")
    blocks: list[str] = []
    number = 1
    for cue in cues:
        if track == "source":
            raw_lines = cue.source_lines or [cue.source_text or cue.text]
        else:
            raw_lines = cue.lines or [cue.text]
        lines = [normalize_text(line) for line in raw_lines]
        lines = [line for line in lines if line]
        if not lines:
            continue
        if track == "bilingual" and cue.source_text and cue.source_text != cue.text:
            raw_source = cue.source_lines or [cue.source_text]
            source_lines = [normalize_text(line) for line in raw_source]
            lines = [line for line in source_lines if line] + lines
        timing = f"{_srt_time(cue.start)} --> {_srt_time(cue.end)}"
        blocks.append(f"{number}\n{timing}\n" + "\n".join(lines))
        number += 1
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"
