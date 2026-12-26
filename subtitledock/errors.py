"""Exceptions shared by the SubtitleDock pipeline and worker."""


class SubtitleDockError(RuntimeError):
    """Base class for errors whose message is safe to show to the user."""


class PipelineError(SubtitleDockError):
    """A user-facing processing failure."""


class JobCancelled(SubtitleDockError):
    """Raised cooperatively when a running job is cancelled."""


class JobRestart(JobCancelled):
    """Raised cooperatively when a running job's options changed.

    Subclasses JobCancelled so every cancellation-aware stage propagates it
    without treating the interruption as a failure or fallback.
    """


class SourceLanguageSkipped(SubtitleDockError):
    """Raised when the detected source language matches the auto-skip option."""

    def __init__(self, language: str, probability: float = 0.0) -> None:
        self.language = str(language or "")
        self.probability = float(probability or 0.0)
        confidence = (
            f"（置信度 {self.probability * 100:.0f}%）" if self.probability > 0 else ""
        )
        super().__init__(f"检测到原声为中文{confidence}，已按“跳过中文原声”设置自动跳过。")


class JobActiveError(SubtitleDockError):
    """Raised when an operation is refused because a job is still active."""


class ReplaceFallback(SubtitleDockError):
    """Raised when embedding subtitles into the original video is not possible.

    The pipeline falls back to writing a sidecar SRT and leaves the original
    video untouched.
    """
