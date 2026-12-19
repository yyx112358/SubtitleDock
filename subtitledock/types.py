"""Plain data containers used throughout the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    start: float
    end: float
    word: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    language: str
    language_probability: float
    duration: float
    segments: list[Segment] = field(default_factory=list)


@dataclass
class Cue:
    start: float
    end: float
    text: str
    lines: list[str] = field(default_factory=list)
    # Original recognized text, kept by LLMTranslator for bilingual output.
    source_text: str = ""
    source_lines: list[str] = field(default_factory=list)


@dataclass
class Artifact:
    name: str
    kind: str
    size: int = 0
    # For subtitle artifacts: "source", "translation" or "bilingual".
    track: str = ""


@dataclass
class PipelineResult:
    artifacts: list[Artifact]
    warnings: list[str]
    detected_language: str
    translated: bool
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_total_tokens: int = 0
    llm_cached_tokens: int = 0
    llm_requests: int = 0
    output_mode_actual: str | None = None
    result_size: int | None = None
    result_mtime_ns: int | None = None
    # Final video path when replace mode changes the container/extension
    # (for example AVI/TS remuxed to MP4 beside the original).
    result_path: str | None = None
