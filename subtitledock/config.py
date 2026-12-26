"""Application settings, loaded from environment variables and an optional .env."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .files import is_allowed_extension


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "SubtitleDock"

    # Paths. Defaults are relative for running directly on the host; Docker
    # overrides these with the mounted /data, /inbox and /models paths.
    data_dir: Path = Path("./data")
    inbox_dir: Path = Path("./inbox")
    model_dir: Path = Path("./models")
    max_upload_mb: int = Field(default=4096, ge=1, le=100000)
    allowed_extensions: str = "mp4,mkv,mov,avi,webm,m4v,ts,flv,wmv"
    # Number of job worker slots. ASR remains globally serialized (GPU), while
    # extraction, translation, local muxing and NAS publishing can overlap on
    # different jobs; per-stage limits below keep heavy stages bounded.
    max_concurrent_jobs: int = Field(default=8, ge=1, le=8)
    # Parallelism for the non-ASR heavy stages. ASR stays single-flight.
    extract_concurrency: int = Field(default=2, ge=1, le=8)
    translate_concurrency: int = Field(default=3, ge=1, le=8)
    mux_concurrency: int = Field(default=2, ge=1, le=8)
    # Copy the source video to the local work directory before audio extraction
    # so both extraction and the local subtitle mux read the local copy instead
    # of reading the same file from a slow network share twice. Off by default:
    # with native WSL2 Docker / fast LAN the extra copy costs more than it saves;
    # enable it when the inbox share is much slower than local disk (e.g. Docker
    # Desktop user-mode networking or a slow remote mount).
    cache_source_local: bool = False
    # Simple aggregate cap (megabits/s) for bulk NAS reads/writes (source
    # streaming + publish copies/verification). 0 disables it. When enabled,
    # source files are copied locally through the shared throttle so ffmpeg
    # does not bypass the cap, and publish/verify loops are paced as well.
    nas_bandwidth_limit_mbps: float = Field(default=0.0, ge=0.0, le=10000.0)
    # Folders skipped by recursive inbox scans: comma/newline separated folder
    # names (matched at any depth) or inbox-relative paths (e.g. tv/done).
    # The web UI can override and persist this at runtime in
    # data/exclude_dirs.txt, which takes precedence over this default.
    inbox_exclude_dirs: str = ""
    # Read back the staged replacement file and compare SHA-256 before the
    # atomic swap. Very safe, but on a slow share it is another full read;
    # disabling still checks byte size and ffprobe stream layout.
    replace_verify_sha256: bool = True
    # In replace mode, containers that cannot carry universal soft subtitles
    # (AVI/TS/WMV/FLV/WebM) are remuxed to a sibling MP4 with mov_text
    # subtitle tracks instead of falling back to three sidecar SRT files.
    # Prefer stream copy; only re-encode audio/video when MP4 cannot hold it.
    replace_remux_to_mp4: bool = True

    # Network / model download
    hf_endpoint: str | None = None

    # NAS SMB/CIFS share (optional). When NAS is used, /inbox is mounted at
    # runtime after the user logs in on the web page. Credentials are never
    # stored in the database, environment or host filesystem.
    # INBOX_MODE: auto (NAS_UNC decides), local (always use INBOX_HOST_PATH,
    # no login page), nas (always require NAS login with NAS_UNC).
    inbox_mode: str = "auto"
    nas_unc: str = ""
    nas_vers: str = "3.0"
    # Optional passphrase enabling "remember NAS password". When set, saved
    # credentials are encrypted with a key derived from this value and the key
    # stays outside the data volume. Leave empty to auto-generate a key file
    # inside the data directory (weaker: anyone with the whole volume can
    # decrypt) or to disable remembering by leaving the checkbox unchecked.
    nas_cred_key: str = ""

    @field_validator("inbox_mode")
    @classmethod
    def _validate_inbox_mode(cls, value: str) -> str:
        normalized = (value or "auto").strip().lower()
        if normalized not in {"auto", "local", "nas"}:
            raise ValueError("INBOX_MODE 只能是 auto、local 或 nas")
        return normalized

    # Speech recognition
    asr_model: str = "large-v3"
    asr_device: str = "auto"
    asr_compute_type: str = "auto"
    asr_beam_size: int = Field(default=5, ge=1, le=10)
    # Fast mode batching: when VAD/fast mode is enabled, decode up to this many
    # <=30s speech chunks in parallel on the GPU (BatchedInferencePipeline).
    # 1 keeps sequential decoding (still with VAD if enabled).
    asr_batch_size: int = Field(default=4, ge=1, le=16)
    # Silero VAD is enabled by default with a conservative preset: only
    # clearly silent or music-only spans are skipped, while quiet speech and
    # lead-in dialogue are kept. It speeds up long recordings and reduces
    # repeated hallucinations in silence. A job can still disable it per task.
    asr_vad_filter: bool = True
    # Even when transcription keeps all audio (VAD off), detect the language
    # from speech-only audio. This avoids music intros being mistaken for a
    # spoken language (for example Japanese videos being detected as English).
    asr_language_detection_vad: bool = True
    asr_initial_prompt: str = ""
    # Normalise Chinese ASR output to Simplified characters (OpenCC t2s).
    asr_zh_simplified: bool = True
    # Skip jobs whose detected source audio is Chinese (only when the source
    # language is auto-detected). The web UI can override and persist this at
    # runtime in data/skip_chinese_source.txt, which takes precedence.
    asr_skip_chinese_source: bool = False
    asr_cpu_threads: int = Field(default=0, ge=0)
    # Advanced decoding options (faster-whisper defaults). Exposed as optional
    # per-job overrides in the collapsed "advanced" section of the web form.
    asr_no_speech_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    asr_log_prob_threshold: float = Field(default=-1.0, ge=-10.0, le=0.0)
    # 0 disables the check. Requires word timestamps (always enabled here).
    asr_hallucination_silence_threshold: float = Field(default=0.0, ge=0.0, le=60.0)
    asr_repetition_penalty: float = Field(default=1.0, ge=0.5, le=2.5)
    # 0 disables the n-gram restriction.
    asr_no_repeat_ngram_size: int = Field(default=0, ge=0, le=10)
    # Conservative Silero VAD preset: a low threshold keeps more quiet speech,
    # only silences longer than 2s split a chunk, and 800ms padding protects
    # softer words at the beginning and end of each speech region.
    asr_vad_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    asr_vad_min_silence_ms: int = Field(default=2000, ge=100, le=10000)
    asr_vad_speech_pad_ms: int = Field(default=800, ge=0, le=2000)
    asr_language_detection_segments: int = Field(default=1, ge=1, le=10)

    # Translation (any OpenAI-compatible chat completion endpoint)
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-flash"
    # Optional explicit HTTP(S) proxy for LLM requests (for example
    # http://host.docker.internal:7890). Leave empty to use environment
    # proxies, except loopback proxies (127.0.0.1/localhost) which can never
    # work from inside a container and are ignored.
    llm_proxy: str = ""
    llm_timeout_s: float = Field(default=180.0, gt=0)
    llm_temperature: float = Field(default=0.2, ge=0, le=2)
    llm_batch_cues: int = Field(default=30, ge=1, le=100)
    llm_batch_chars: int = Field(default=3000, ge=200)
    llm_json_mode: bool = True
    llm_max_retries: int = Field(default=4, ge=1, le=10)
    llm_retry_backoff_s: float = Field(default=1.0, ge=0)
    llm_context_lines: int = Field(default=4, ge=0, le=20)
    llm_fit_overlong: bool = True
    # After translating all cues, review every batch once (source ASR text +
    # draft translation) to catch ASR-induced mistranslations, wrong names or
    # inconsistent terms. Roughly doubles LLM calls/tokens for translation.
    llm_review_pass: bool = True
    # Reasoning models such as deepseek-flash think by default; subtitle
    # translation does not need it and thinking inflates output tokens by ~10x.
    # False sends thinking={"type": "disabled"}; endpoints that reject the
    # parameter fall back automatically.
    llm_thinking: bool = False
    # Draft translation while ASR is still running: every N recognized
    # segments are sent to the LLM for a live preview. After ASR completes the
    # whole transcript is translated again from scratch for the final subtitle.
    preview_translation: bool = True
    # Larger batches amortize the fixed per-request prompt/token overhead.
    preview_translation_segments: int = Field(default=20, ge=1, le=200)

    # Subtitle layout
    sub_max_lines: int = Field(default=2, ge=1, le=4)
    sub_line_width_cjk: int = Field(default=20, ge=4, le=100)
    sub_line_width_latin: int = Field(default=42, ge=4, le=200)
    sub_max_duration: float = Field(default=7.0, ge=1.0)
    sub_min_duration: float = Field(default=0.8, ge=0.1)
    sub_min_gap: float = Field(default=0.05, ge=0.0)
    sub_merge_gap: float = Field(default=0.35, ge=0.0)
    sub_pause_break: float = Field(default=1.0, ge=0.1)
    sub_max_cps_cjk: float = Field(default=9.0, gt=0)
    sub_max_cps_latin: float = Field(default=17.0, gt=0)

    log_level: str = "INFO"

    @property
    def nas_required(self) -> bool:
        mode = (self.inbox_mode or "auto").strip().lower()
        if mode == "local":
            return False
        if mode == "nas":
            return True
        return bool(self.nas_unc.strip())

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "output"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobs.sqlite3"

    @property
    def whisper_cache_dir(self) -> Path:
        return self.model_dir / "whisper"

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {
            part.strip().lower().lstrip(".")
            for part in self.allowed_extensions.split(",")
            if part.strip()
        }

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def is_allowed_video(self, filename: str) -> bool:
        return is_allowed_extension(filename, self.allowed_extensions_set)

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.uploads_dir,
            self.work_dir,
            self.output_dir,
            self.inbox_dir,
            self.model_dir,
            self.whisper_cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def apply_hf_env(self) -> None:
        """Configure huggingface_hub for mirrors and reliable downloads.

        Must be called before huggingface_hub is imported for the first time.
        The Xet storage backend is disabled because the mirror and some
        environments do not support it and it may write outside our cache.
        """
        if self.hf_endpoint:
            os.environ.setdefault("HF_ENDPOINT", self.hf_endpoint)
        os.environ.setdefault("HF_HOME", str((self.model_dir / "hf").resolve()))
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
