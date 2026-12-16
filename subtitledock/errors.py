"""Exceptions shared by the SubtitleDock pipeline and worker."""


class SubtitleDockError(RuntimeError):
    """Base class for errors whose message is safe to show to the user."""


class PipelineError(SubtitleDockError):
    """A user-facing processing failure."""


class JobCancelled(SubtitleDockError):
    """Raised cooperatively when a running job is cancelled."""


class JobActiveError(SubtitleDockError):
    """Raised when an operation is refused because a job is still active."""


class ReplaceFallback(SubtitleDockError):
    """Raised when embedding subtitles into the original video is not possible.

    The pipeline falls back to writing a sidecar SRT and leaves the original
    video untouched.
    """
