"""Pydantic models used by the API, the job store and the pipeline."""

from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

LanguageCode = Literal["zh", "en", "ja", "ko", "es", "fr", "de", "ru", "pt", "it"]
SourceLanguage = Literal[
    "auto", "zh", "en", "ja", "ko", "es", "fr", "de", "ru", "pt", "it"
]

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")
_MAX_GLOSSARY_CHARS = 6000


class Stage(str, Enum):
    QUEUED = "queued"
    PROBING = "probing"
    EXTRACTING = "extracting"
    TRANSCRIBING = "transcribing"
    SEGMENTING = "segmenting"
    TRANSLATING = "translating"
    RENDERING = "rendering"
    MUXING = "muxing"
    DONE = "done"
    FAILED = "failed"
    CANCELED = "canceled"
    SKIPPED = "skipped"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELED = "canceled"
    SKIPPED = "skipped"


TERMINAL_STATUSES = {
    JobStatus.DONE,
    JobStatus.FAILED,
    JobStatus.CANCELED,
    JobStatus.SKIPPED,
}


class AsrOptions(BaseModel):
    """Optional per-job overrides for advanced Whisper decoding settings.

    ``None`` means "use the server default" (the ASR_* environment settings).
    """

    no_speech_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    log_prob_threshold: float | None = Field(default=None, ge=-10.0, le=0.0)
    hallucination_silence_threshold: float | None = Field(default=None, ge=0.0, le=60.0)
    repetition_penalty: float | None = Field(default=None, ge=0.5, le=2.5)
    no_repeat_ngram_size: int | None = Field(default=None, ge=0, le=10)
    vad_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    vad_min_silence_ms: int | None = Field(default=None, ge=100, le=10000)
    vad_speech_pad_ms: int | None = Field(default=None, ge=0, le=2000)
    language_detection_segments: int | None = Field(default=None, ge=1, le=10)
    initial_prompt: str | None = None

    @field_validator("initial_prompt")
    @classmethod
    def _validate_initial_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if len(value) > 1000:
            raise ValueError("提示词过长（最多 1000 个字符）")
        return value


class JobParams(BaseModel):
    target_lang: LanguageCode = "zh"
    source_lang: SourceLanguage = "auto"
    model: str | None = None
    # None uses ASR_VAD_FILTER from the server. A per-job false value is useful
    # for speech buried under music that Silero VAD may skip.
    vad_filter: bool | None = None
    mux: bool = True
    # "sidecar": write the SRT next to the original video and skip the MP4 copy.
    # "mp4": generate the soft-subtitled MP4 as before.
    # "replace": embed the subtitle into the original video and atomically
    # replace it; fall back to a sidecar SRT when embedding is not possible.
    # None keeps the legacy behaviour driven by ``mux``.
    output_mode: Literal["sidecar", "mp4", "replace"] | None = None
    # Draft LLM translation shown while ASR is still running. None uses the
    # server default (PREVIEW_TRANSLATION); False skips preview calls entirely.
    preview_translation: bool | None = None
    glossary: str = ""
    asr: AsrOptions = Field(default_factory=AsrOptions)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if ".." in value or not _MODEL_NAME_RE.fullmatch(value):
            raise ValueError(
                "模型名称无效：只能使用模型别名或 owner/repo 形式，且不能包含 .."
            )
        return value

    @field_validator("glossary")
    @classmethod
    def _validate_glossary(cls, value: str) -> str:
        value = (value or "").strip()
        if len(value) > _MAX_GLOSSARY_CHARS:
            raise ValueError(f"术语表过长（最多 {_MAX_GLOSSARY_CHARS} 个字符）")
        return value


class SubmitRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=1024)
    options: JobParams = Field(default_factory=JobParams)
    # Process even when a target-language subtitle already exists next to the
    # video or as an embedded track.
    confirm_existing: bool = False


class JobUpdateRequest(BaseModel):
    options: JobParams


class BatchRequest(BaseModel):
    options: JobParams = Field(default_factory=JobParams)
    recursive: bool = True
    limit: int = Field(default=5000, ge=1, le=5000)
    # Skip videos already processed with the same options and an unchanged
    # source file (or an unchanged replaced result file).
    skip_processed: bool = True
    # Process videos that already have a target-language subtitle.
    confirm_existing: bool = False


class InboxFile(BaseModel):
    name: str
    size: int
    modified_at: float
    duration: float | None = None
    # True when the duration is not cached yet and the client may request
    # /api/inbox/duration for this file to probe it progressively.
    duration_pending: bool = False
    # True when the most recent job for this video was skipped by the user;
    # the video stays in the candidate list marked as skipped.
    skipped: bool = False


class InboxDuration(BaseModel):
    name: str
    duration: float | None = None
    duration_pending: bool = False


class ArtifactOut(BaseModel):
    name: str
    kind: str
    size: int
    url: str
    track: str = ""


class PreviewLine(BaseModel):
    text: str = ""
    start: float | None = None
    end: float | None = None


class PreviewLines(BaseModel):
    source: list[PreviewLine] = Field(default_factory=list)
    translation: list[PreviewLine] = Field(default_factory=list)


class JobOut(BaseModel):
    id: str
    status: JobStatus
    stage: Stage
    progress: float
    # 1-based position among waiting jobs; None unless currently queued.
    queue_position: int | None = None
    input_name: str
    params: JobParams
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactOut] = Field(default_factory=list)
    # Inline video URL opened from the task card (output video when present,
    # otherwise the source video). None when no video file is available.
    video_url: str | None = None
    detected_language: str | None = None
    translated: bool | None = None
    latest_source_text: str | None = None
    latest_translation_text: str | None = None
    latest_start: float | None = None
    latest_end: float | None = None
    latest_translation_start: float | None = None
    latest_translation_end: float | None = None
    preview_lines: PreviewLines = Field(default_factory=PreviewLines)
    duration: float | None = None
    # What actually happened at output time: sidecar, mp4, replace,
    # fallback_sidecar or output_only.
    output_mode_actual: str | None = None
    # Set while the job is waiting for another job to finish the same heavy
    # stage (extracting / transcribing / translating / muxing).
    waiting_for: str | None = None
    # Paused time excluded from elapsed/processing timers: total closed wait
    # for the whole job, closed wait in the current stage, and the start of an
    # in-progress wait (millisecond ISO timestamp).
    waited_ms: int = 0
    stage_waited_ms: int = 0
    wait_started_at: str | None = None
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_total_tokens: int = 0
    llm_cached_tokens: int = 0
    llm_requests: int = 0
    stage_started_at: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class JobPageOut(BaseModel):
    jobs: list[JobOut]
    total: int
    offset: int
    limit: int
    counts: dict[str, int]
    active_ids: list[str] = Field(default_factory=list)


class RetryOut(BaseModel):
    job: JobOut
    transcript_reused: bool = False


class RetryFailedOut(BaseModel):
    retried: int
    reused_transcript: int
    skipped: int


class UploadResponse(BaseModel):
    jobs: list[JobOut]


class SkippedFile(BaseModel):
    name: str
    reason: Literal["done", "active", "existing"]


class BatchResponse(BaseModel):
    jobs: list[JobOut]
    skipped: list[SkippedFile] = Field(default_factory=list)


class BandwidthLimitIn(BaseModel):
    limit_mbps: float = Field(ge=0.0, le=10000.0)


class ExcludeFoldersIn(BaseModel):
    folders: list[str] = Field(default_factory=list, max_length=200)


class SkipChineseIn(BaseModel):
    enabled: bool
