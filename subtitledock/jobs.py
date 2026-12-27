"""SQLite-backed job store and a single-threaded GPU worker."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Callable

from .config import Settings
from .errors import (
    JobActiveError,
    JobCancelled,
    JobRestart,
    SourceLanguageSkipped,
    SubtitleDockError,
)
from .files import safe_output_stem
from .media import find_existing_target_subtitles
from .nas import is_cifs_mounted
from .pipeline import _asr_signature, _load_cached_transcript, run_pipeline
from .schemas import (
    TERMINAL_STATUSES,
    JobParams,
    JobStatus,
    Stage,
)
from .types import Artifact, PipelineResult

logger = logging.getLogger(__name__)

MAX_PREVIEW_LINES = 200


def empty_preview_lines() -> dict[str, list[dict[str, object]]]:
    return {"source": [], "translation": []}


def _preview_time(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalise_preview_lines(value: object) -> dict[str, list[dict[str, object]]]:
    result = empty_preview_lines()
    if not isinstance(value, dict):
        return result
    for key in ("source", "translation"):
        raw = value.get(key)
        if not isinstance(raw, list):
            continue
        lines: list[dict[str, object]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            lines.append(
                {
                    "text": text,
                    "start": _preview_time(item.get("start")),
                    "end": _preview_time(item.get("end")),
                }
            )
        result[key] = lines[-MAX_PREVIEW_LINES:] if lines else []
    return result


def append_preview_line(
    lines: list[dict[str, object]],
    text: str,
    start: object,
    end: object,
) -> bool:
    clean = (text or "").strip()
    if not clean:
        return False
    start_value = _preview_time(start)
    end_value = _preview_time(end)
    if lines:
        last = lines[-1]
        last_start = last.get("start")
        last_end = last.get("end")

        def _same(left: object, right: object) -> bool:
            if left is None and right is None:
                return True
            if left is None or right is None:
                return False
            return abs(float(left) - float(right)) < 0.02

        if (
            last.get("text") == clean
            and _same(last_start, start_value)
            and _same(last_end, end_value)
        ):
            return False
    lines.append({"text": clean, "start": start_value, "end": end_value})
    if len(lines) > MAX_PREVIEW_LINES:
        del lines[:-MAX_PREVIEW_LINES]
    return True


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def utc_now_iso_ms() -> str:
    """Millisecond-precision timestamp used for pause/wait accounting."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _iso_elapsed_ms(start_iso: str | None, end_iso: str | None) -> int:
    if not start_iso or not end_iso:
        return 0
    try:
        start = datetime.fromisoformat(start_iso)
        end = datetime.fromisoformat(end_iso)
    except ValueError:
        return 0
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return max(0, int((end - start).total_seconds() * 1000))


def effective_output_mode(params: JobParams) -> str:
    """Normalize the output mode for display and deduplication."""
    if params.output_mode:
        return params.output_mode
    return "mp4" if params.mux else "sidecar"


def job_options_key(params: JobParams) -> str:
    """Stable digest of the options that determine a job's final result.

    Preview translation is excluded because it never changes the final files.
    """
    payload = {
        "target_lang": params.target_lang,
        "source_lang": params.source_lang,
        "model": (params.model or "").strip(),
        "output_mode": effective_output_mode(params),
        "glossary": (params.glossary or "").strip(),
        "vad_filter": params.vad_filter,
        "asr": params.asr.model_dump(mode="json"),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def param_change_scopes(old: JobParams, new: JobParams) -> set[str]:
    """Classify which processing stages are affected by an option change."""
    scopes: set[str] = set()
    old_asr = {
        "source_lang": old.source_lang,
        "model": (old.model or "").strip(),
        "vad_filter": old.vad_filter,
        "asr": old.asr.model_dump(mode="json"),
    }
    new_asr = {
        "source_lang": new.source_lang,
        "model": (new.model or "").strip(),
        "vad_filter": new.vad_filter,
        "asr": new.asr.model_dump(mode="json"),
    }
    if old_asr != new_asr:
        scopes.add("asr")
    if (old.source_lang, old.target_lang, (old.glossary or "").strip()) != (
        new.source_lang,
        new.target_lang,
        (new.glossary or "").strip(),
    ):
        scopes.add("translation")
    if effective_output_mode(old) != effective_output_mode(new):
        scopes.add("output")
    if old.preview_translation != new.preview_translation:
        scopes.add("preview")
    return scopes


@dataclass
class JobRecord:
    id: str
    status: JobStatus
    stage: Stage
    progress: float
    input_name: str
    input_path: str
    params: JobParams
    input_size: int | None = None
    input_mtime_ns: int | None = None
    options_key: str = ""
    output_mode_actual: str | None = None
    result_size: int | None = None
    result_mtime_ns: int | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    detected_language: str | None = None
    translated: bool | None = None
    latest_source_text: str | None = None
    latest_translation_text: str | None = None
    latest_start: float | None = None
    latest_end: float | None = None
    latest_translation_start: float | None = None
    latest_translation_end: float | None = None
    preview_lines: dict[str, list[dict[str, object]]] = field(
        default_factory=empty_preview_lines
    )
    duration: float | None = None
    waiting_for: str | None = None
    # Time spent paused waiting for another job's stage lock. ``waited_ms``
    # accumulates closed waits across the whole job; ``stage_waited_ms`` is the
    # same for the current stage; ``wait_started_at`` marks an in-progress wait
    # (millisecond ISO) so clients can freeze elapsed timers.
    waited_ms: int = 0
    stage_waited_ms: int = 0
    wait_started_at: str | None = None
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_total_tokens: int = 0
    llm_cached_tokens: int = 0
    llm_requests: int = 0
    stage_started_at: str | None = None
    created_at: str = ""
    updated_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None


class JobStore:
    """Small SQLite repository. Each operation uses its own short connection."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def initialize(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        status TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        progress REAL NOT NULL DEFAULT 0,
                        input_name TEXT NOT NULL,
                        input_path TEXT NOT NULL,
                        params_json TEXT NOT NULL,
                        input_size INTEGER,
                        input_mtime_ns INTEGER,
                        options_key TEXT NOT NULL DEFAULT '',
                        output_mode_actual TEXT,
                        result_size INTEGER,
                        result_mtime_ns INTEGER,
                        error TEXT,
                        warnings_json TEXT NOT NULL DEFAULT '[]',
                        artifacts_json TEXT NOT NULL DEFAULT '[]',
                        detected_language TEXT,
                        translated INTEGER,
                        latest_source_text TEXT,
                        latest_translation_text TEXT,
                        latest_start REAL,
                        latest_end REAL,
                        latest_translation_start REAL,
                        latest_translation_end REAL,
                        preview_lines TEXT,
                        duration REAL,
                        waiting_for TEXT,
                        waited_ms INTEGER NOT NULL DEFAULT 0,
                        stage_waited_ms INTEGER NOT NULL DEFAULT 0,
                        wait_started_at TEXT,
                        llm_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                        llm_completion_tokens INTEGER NOT NULL DEFAULT 0,
                        llm_total_tokens INTEGER NOT NULL DEFAULT 0,
                        llm_cached_tokens INTEGER NOT NULL DEFAULT 0,
                        llm_requests INTEGER NOT NULL DEFAULT 0,
                        stage_started_at TEXT,
                        started_at TEXT,
                        finished_at TEXT
                    )
                    """
                )
                existing_columns = {
                    row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
                }
                if "waited_ms" not in existing_columns:
                    conn.execute(
                        "ALTER TABLE jobs ADD COLUMN waited_ms INTEGER NOT NULL DEFAULT 0"
                    )
                if "stage_waited_ms" not in existing_columns:
                    conn.execute(
                        "ALTER TABLE jobs ADD COLUMN stage_waited_ms INTEGER NOT NULL DEFAULT 0"
                    )
                if "wait_started_at" not in existing_columns:
                    conn.execute("ALTER TABLE jobs ADD COLUMN wait_started_at TEXT")
                if "preview_lines" not in existing_columns:
                    conn.execute("ALTER TABLE jobs ADD COLUMN preview_lines TEXT")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_dedupe "
                    "ON jobs(input_path, options_key, status)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ui_preferences (
                        client_id TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        artifacts: list[Artifact] = []
        for item in json.loads(row["artifacts_json"] or "[]"):
            artifacts.append(
                Artifact(
                    name=str(item.get("name", "")),
                    kind=str(item.get("kind", "")),
                    size=int(item.get("size", 0) or 0),
                    track=str(item.get("track", "") or ""),
                )
            )
        raw_preview: object = {}
        if "preview_lines" in row.keys():
            try:
                raw_preview = json.loads(row["preview_lines"] or "{}")
            except ValueError:
                raw_preview = {}
        return JobRecord(
            id=row["id"],
            status=JobStatus(row["status"]),
            stage=Stage(row["stage"]),
            progress=float(row["progress"]),
            input_name=row["input_name"],
            input_path=row["input_path"],
            params=JobParams.model_validate_json(row["params_json"]),
            input_size=row["input_size"],
            input_mtime_ns=row["input_mtime_ns"],
            options_key=row["options_key"] or "",
            output_mode_actual=row["output_mode_actual"],
            result_size=row["result_size"],
            result_mtime_ns=row["result_mtime_ns"],
            error=row["error"],
            warnings=list(json.loads(row["warnings_json"] or "[]")),
            artifacts=artifacts,
            detected_language=row["detected_language"],
            translated=None if row["translated"] is None else bool(row["translated"]),
            latest_source_text=row["latest_source_text"],
            latest_translation_text=row["latest_translation_text"],
            latest_start=row["latest_start"],
            latest_end=row["latest_end"],
            latest_translation_start=row["latest_translation_start"],
            latest_translation_end=row["latest_translation_end"],
            preview_lines=normalise_preview_lines(raw_preview),
            duration=row["duration"],
            waiting_for=row["waiting_for"],
            waited_ms=int(row["waited_ms"] or 0),
            stage_waited_ms=int(row["stage_waited_ms"] or 0),
            wait_started_at=row["wait_started_at"],
            llm_prompt_tokens=int(row["llm_prompt_tokens"] or 0),
            llm_completion_tokens=int(row["llm_completion_tokens"] or 0),
            llm_total_tokens=int(row["llm_total_tokens"] or 0),
            llm_cached_tokens=int(row["llm_cached_tokens"] or 0),
            llm_requests=int(row["llm_requests"] or 0),
            stage_started_at=row["stage_started_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    def create(self, record: JobRecord) -> None:
        with self._lock:
            columns = [
                "id",
                "created_at",
                "updated_at",
                "status",
                "stage",
                "progress",
                "input_name",
                "input_path",
                "params_json",
                "input_size",
                "input_mtime_ns",
                "options_key",
                "output_mode_actual",
                "result_size",
                "result_mtime_ns",
                "error",
                "warnings_json",
                "artifacts_json",
                "detected_language",
                "translated",
                "latest_source_text",
                "latest_translation_text",
                "latest_start",
                "latest_end",
                "latest_translation_start",
                "latest_translation_end",
                "preview_lines",
                "duration",
                "waiting_for",
                "waited_ms",
                "stage_waited_ms",
                "wait_started_at",
                "llm_prompt_tokens",
                "llm_completion_tokens",
                "llm_total_tokens",
                "llm_cached_tokens",
                "llm_requests",
                "stage_started_at",
                "started_at",
                "finished_at",
            ]
            values = (
                record.id,
                record.created_at,
                record.updated_at,
                record.status.value,
                record.stage.value,
                record.progress,
                record.input_name,
                record.input_path,
                record.params.model_dump_json(),
                record.input_size,
                record.input_mtime_ns,
                record.options_key,
                record.output_mode_actual,
                record.result_size,
                record.result_mtime_ns,
                record.error,
                json.dumps(record.warnings, ensure_ascii=False),
                json.dumps(
                    [asdict(artifact) for artifact in record.artifacts],
                    ensure_ascii=False,
                ),
                record.detected_language,
                None if record.translated is None else int(bool(record.translated)),
                record.latest_source_text,
                record.latest_translation_text,
                record.latest_start,
                record.latest_end,
                record.latest_translation_start,
                record.latest_translation_end,
                json.dumps(
                    record.preview_lines or empty_preview_lines(),
                    ensure_ascii=False,
                ),
                record.duration,
                record.waiting_for,
                record.waited_ms,
                record.stage_waited_ms,
                record.wait_started_at,
                record.llm_prompt_tokens,
                record.llm_completion_tokens,
                record.llm_total_tokens,
                record.llm_cached_tokens,
                record.llm_requests,
                record.stage_started_at,
                record.started_at,
                record.finished_at,
            )
            placeholders = ", ".join("?" for _ in columns)
            with closing(self._connect()) as conn:
                conn.execute(
                    f"INSERT INTO jobs ({', '.join(columns)}) VALUES ({placeholders})",
                    values,
                )
                conn.commit()

    @staticmethod
    def _encode_field(field_name: str, value: object) -> object:
        if field_name == "params":
            return value.model_dump_json() if isinstance(value, JobParams) else value
        if field_name in {"status", "stage"}:
            return value.value if isinstance(value, Enum) else value
        if field_name == "warnings":
            return json.dumps(list(value or []), ensure_ascii=False)
        if field_name == "artifacts":
            return json.dumps(
                [asdict(item) if isinstance(item, Artifact) else item for item in (value or [])],
                ensure_ascii=False,
            )
        if field_name == "preview_lines":
            if isinstance(value, str):
                return value
            return json.dumps(normalise_preview_lines(value), ensure_ascii=False)
        if field_name == "translated":
            return None if value is None else int(bool(value))
        return value

    def update(self, job_id: str, **fields: object) -> None:
        allowed = {
            "params",
            "options_key",
            "status",
            "stage",
            "progress",
            "input_name",
            "input_path",
            "error",
            "warnings",
            "artifacts",
            "detected_language",
            "translated",
            "latest_source_text",
            "latest_translation_text",
            "latest_start",
            "latest_end",
            "latest_translation_start",
            "latest_translation_end",
            "preview_lines",
            "duration",
            "waiting_for",
            "waited_ms",
            "stage_waited_ms",
            "wait_started_at",
            "output_mode_actual",
            "result_size",
            "result_mtime_ns",
            "llm_prompt_tokens",
            "llm_completion_tokens",
            "llm_total_tokens",
            "llm_cached_tokens",
            "llm_requests",
            "stage_started_at",
            "started_at",
            "finished_at",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"cannot update job fields: {sorted(unknown)}")
        column_names = {
            "warnings": "warnings_json",
            "artifacts": "artifacts_json",
            "params": "params_json",
        }
        with self._lock:
            fields["updated_at"] = utc_now_iso()
            columns = ", ".join(
                f"{column_names.get(name, name)} = ?" for name in fields
            )
            values = [self._encode_field(name, value) for name, value in fields.items()]
            values.append(job_id)
            with closing(self._connect()) as conn:
                conn.execute(f"UPDATE jobs SET {columns} WHERE id = ?", values)
                conn.commit()

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            with closing(self._connect()) as conn:
                row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def by_input_path(self, input_path: str) -> list[JobRecord]:
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE input_path = ? ORDER BY rowid DESC",
                    (input_path,),
                ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list(self, limit: int = 100) -> list[JobRecord]:
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY rowid DESC LIMIT ?", (int(limit),)
                ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def summary_rows(
        self, status: str | None = None, query: str = ""
    ) -> list[tuple[int, str, str, float]]:
        """Lightweight rows used to order and paginate job listings."""
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        query = query.strip()
        if query:
            escaped = (
                query.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            pattern = f"%{escaped}%"
            clauses.append(
                "(input_name LIKE ? ESCAPE '\\' OR id LIKE ? ESCAPE '\\')"
            )
            params.extend([pattern, pattern])
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT rowid AS row_id, id, status, progress FROM jobs"
                    f"{where} ORDER BY rowid DESC",
                    params,
                ).fetchall()
        return [
            (
                int(row["row_id"]),
                row["id"],
                row["status"],
                float(row["progress"] or 0.0),
            )
            for row in rows
        ]

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {"all": 0, **{item.value: 0 for item in JobStatus}}
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT status, COUNT(*) AS count FROM jobs GROUP BY status"
                ).fetchall()
        for row in rows:
            count = int(row["count"])
            counts["all"] += count
            status = str(row["status"])
            if status in counts:
                counts[status] += count
        return counts

    def active_ids(self) -> list[str]:
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT id FROM jobs WHERE status IN (?, ?) ORDER BY rowid ASC",
                    (JobStatus.RUNNING.value, JobStatus.QUEUED.value),
                ).fetchall()
        return [row["id"] for row in rows]

    def get_many(self, job_ids: list[str]) -> list[JobRecord]:
        if not job_ids:
            return []
        records: dict[str, JobRecord] = {}
        with self._lock:
            with closing(self._connect()) as conn:
                for start in range(0, len(job_ids), 500):
                    chunk = job_ids[start : start + 500]
                    placeholders = ", ".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT * FROM jobs WHERE id IN ({placeholders})",
                        chunk,
                    ).fetchall()
                    for row in rows:
                        records[row["id"]] = self._row_to_record(row)
        return [records[job_id] for job_id in job_ids if job_id in records]

    def get_ui_preferences(self, client_id: str) -> dict:
        """Return per-browser default form preferences stored for backup."""
        with self._lock:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT payload_json FROM ui_preferences WHERE client_id = ?",
                    (client_id,),
                ).fetchone()
        if row is None:
            return {}
        try:
            data = json.loads(row["payload_json"])
        except (TypeError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def save_ui_preferences(self, client_id: str, prefs: dict) -> None:
        encoded = json.dumps(prefs, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO ui_preferences (client_id, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(client_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (client_id, encoded, utc_now_iso()),
                )
                conn.commit()

    def queued_ids(self) -> list[str]:
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT id FROM jobs WHERE status = ? ORDER BY rowid ASC",
                    (JobStatus.QUEUED.value,),
                ).fetchall()
        return [row["id"] for row in rows]

    def ids_by_status(self, *statuses: JobStatus | str) -> list[str]:
        values = [
            status.value if isinstance(status, Enum) else str(status) for status in statuses
        ]
        if not values:
            return []
        placeholders = ", ".join("?" for _ in values)
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    f"SELECT id FROM jobs WHERE status IN ({placeholders}) ORDER BY rowid ASC",
                    values,
                ).fetchall()
        return [row["id"] for row in rows]

    def active_input_paths(self) -> set[str]:
        """Resolved input paths of jobs currently queued or running."""
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT DISTINCT input_path FROM jobs WHERE status IN (?, ?)",
                    (JobStatus.QUEUED.value, JobStatus.RUNNING.value),
                ).fetchall()
        return {str(row["input_path"]) for row in rows}

    def active_records(self) -> list[JobRecord]:
        """All queued or running jobs, newest first."""
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status IN (?, ?) ORDER BY rowid DESC",
                    (JobStatus.RUNNING.value, JobStatus.QUEUED.value),
                ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def done_records(self) -> list[JobRecord]:
        """All successfully completed jobs, newest first."""
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY rowid DESC",
                    (JobStatus.DONE.value,),
                ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def skipped_latest_input_paths(self) -> set[str]:
        """Input paths whose most recent job was skipped by the user."""
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT input_path, status FROM jobs ORDER BY rowid DESC"
                ).fetchall()
        latest: dict[str, str] = {}
        for row in rows:
            latest.setdefault(str(row["input_path"]), str(row["status"]))
        return {
            path for path, status in latest.items() if status == JobStatus.SKIPPED.value
        }

    def delete(self, job_id: str) -> bool:
        with self._lock:
            with closing(self._connect()) as conn:
                cursor = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
                conn.commit()
        return cursor.rowcount > 0

    def migrate_legacy_vad_defaults(self) -> int:
        """One-time migration for jobs saved while VAD was off by default.

        The web form used to store ``vad_filter: false`` explicitly on every
        queued job. Clear that snapshot (so ``None`` inherits the server's new
        conservative VAD preset) for jobs that are still waiting. Running jobs
        are left untouched: they are requeued right afterwards with their
        existing ASR checkpoint, which must keep matching recognition options.
        """
        with self._lock:
            with closing(self._connect()) as conn:
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                if version >= 1:
                    return 0
                rows = conn.execute(
                    "SELECT id, params_json FROM jobs WHERE status = ?",
                    (JobStatus.QUEUED.value,),
                ).fetchall()
                migrated = 0
                for row in rows:
                    try:
                        params = JobParams.model_validate_json(row["params_json"])
                    except ValueError:
                        continue
                    if params.vad_filter is not False:
                        continue
                    updated = params.model_copy(update={"vad_filter": None})
                    conn.execute(
                        "UPDATE jobs SET params_json = ?, options_key = ? WHERE id = ?",
                        (
                            updated.model_dump_json(),
                            job_options_key(updated),
                            row["id"],
                        ),
                    )
                    migrated += 1
                conn.execute("PRAGMA user_version = 1")
                conn.commit()
                return migrated

    def requeue_interrupted(self) -> int:
        """Put jobs left running by a previous process back into the queue.

        Their work directory (and any ASR/translation checkpoints) is kept, so
        the pipeline resumes instead of failing the job or starting over.
        """
        with self._lock:
            now = utc_now_iso()
            with closing(self._connect()) as conn:
                cursor = conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, stage = ?, progress = 0, error = NULL,
                        detected_language = NULL, translated = NULL,
                        latest_source_text = NULL, latest_translation_text = NULL,
                        latest_start = NULL, latest_end = NULL,
                        latest_translation_start = NULL, latest_translation_end = NULL,
                        preview_lines = NULL,
                        waiting_for = NULL, waited_ms = 0, stage_waited_ms = 0,
                        wait_started_at = NULL,
                        stage_started_at = NULL, started_at = NULL,
                        finished_at = NULL, updated_at = ?
                    WHERE status = ?
                    """,
                    (
                        JobStatus.QUEUED.value,
                        Stage.QUEUED.value,
                        now,
                        JobStatus.RUNNING.value,
                    ),
                )
                conn.commit()
        return cursor.rowcount


_ASR_STAGE_KEYS = {
    Stage.PROBING.value,
    Stage.EXTRACTING.value,
    Stage.TRANSCRIBING.value,
}


class _JobQueue:
    """Thread-safe FIFO queue that supports promoting a waiting job to the front."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._items: list[str] = []
        self._unfinished = 0

    def put(self, item: str) -> None:
        with self._cond:
            if item not in self._items:
                self._items.append(item)
                self._unfinished += 1
                self._cond.notify_all()

    def get(self, timeout: float | None = None) -> str:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while not self._items:
                if deadline is None:
                    self._cond.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise queue.Empty
                self._cond.wait(remaining)
            return self._items.pop(0)

    def get_runnable(
        self, predicate: Callable[[str], bool], timeout: float | None = None
    ) -> str:
        """Pop the first waiting item accepted by ``predicate``.

        Items rejected by the predicate keep their queue position, so a job
        that cannot start yet (for example one waiting for the serialized ASR
        slot) never blocks jobs that can run immediately.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                for index, item in enumerate(self._items):
                    if predicate(item):
                        found = self._items.pop(index)
                        self._cond.notify_all()
                        return found
                if deadline is None:
                    self._cond.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise queue.Empty
                self._cond.wait(remaining)

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def task_done(self) -> None:
        with self._cond:
            if self._unfinished > 0:
                self._unfinished -= 1

    def discard(self, item: str) -> bool:
        """Remove a waiting item that will never be processed (e.g. canceled)."""
        with self._cond:
            try:
                self._items.remove(item)
            except ValueError:
                return False
            if self._unfinished > 0:
                self._unfinished -= 1
            self._cond.notify_all()
            return True

    def promote(self, item: str) -> bool:
        """Move a waiting item to the front; False when it is not waiting."""
        with self._cond:
            try:
                index = self._items.index(item)
            except ValueError:
                return False
            if index > 0:
                self._items.insert(0, self._items.pop(index))
            self._cond.notify_all()
            return True

    def position(self, item: str) -> int | None:
        with self._cond:
            try:
                return self._items.index(item) + 1
            except ValueError:
                return None

    def positions(self) -> dict[str, int]:
        with self._cond:
            return {item: index + 1 for index, item in enumerate(self._items)}


class JobManager:
    """Queue jobs and process them in background worker threads."""

    def __init__(
        self,
        settings: Settings,
        store: JobStore | None = None,
        runner: Callable | None = None,
    ):
        self.settings = settings
        self.store = store or JobStore(settings.db_path)
        self.runner = runner or run_pipeline
        self._queue: _JobQueue = _JobQueue()
        self._events: dict[str, threading.Event] = {}
        self._restart_flags: set[str] = set()
        self._skip_flags: set[str] = set()
        # Jobs entering the serialized ASR stage need a pipeline slot. Allow
        # the one currently transcribing plus one next job preparing its audio
        # (probing/extracting), so ASR overlaps the next job's preparation.
        # With a single extra slot the remaining workers stay available for
        # jobs reusing cached transcripts and for translation/rendering.
        # Small worker pools (1-2) keep a single slot so the fast lane never
        # loses its only worker to prefetching.
        worker_count = max(1, int(settings.max_concurrent_jobs))
        self._asr_claim_limit = max(1, min(2, worker_count - 1))
        self._asr_claim_lock = threading.RLock()
        self._asr_claims: set[str] = set()
        self._needs_asr_cache: dict[str, bool] = {}
        self._state_lock = threading.RLock()
        self._stop = threading.Event()
        self._nas_ready = threading.Event()
        # Set while workers are allowed to run; cleared while the queue is
        # globally paused. check_cancel() blocks on this gate so an in-flight
        # job freezes at its next stage checkpoint instead of being canceled.
        self._run_gate = threading.Event()
        self._run_gate.set()
        # UTC ISO timestamp when the current pause began (None while running).
        self._paused_at: str | None = None
        self._threads: list[threading.Thread] = []
        self._started = False
        # Set by the web app to NasMounter.inbox_path so jobs recorded under an
        # older inbox layout can be relocated under the selected folder.
        self.inbox_path_resolver: Callable[[], Path] | None = None
        self._recovery_done = threading.Event()
        self._recovery_lock = threading.Lock()

    # -- lifecycle ----------------------------------------------------------
    def pause(self) -> bool:
        """Globally pause queue dispatch and freeze in-flight jobs.

        Returns True when the state changed (callers use this to toast only on
        a real transition). The pause gate is cleared so workers stop claiming
        new jobs and running jobs block at their next check_cancel() checkpoint.
        """
        with self._state_lock:
            if not self._run_gate.is_set():
                return False
            self._paused_at = utc_now_iso_ms()
            self._run_gate.clear()
            logger.info("Job processing paused by request")
            return True

    def resume(self) -> bool:
        """Resume a previously paused queue. Returns True on a real transition."""
        with self._state_lock:
            if self._run_gate.is_set():
                return False
            self._paused_at = None
            self._run_gate.set()
            logger.info("Job processing resumed by request")
            return True

    @property
    def is_paused(self) -> bool:
        return not self._run_gate.is_set()

    @property
    def paused_at(self) -> str | None:
        """UTC ISO start of the current pause, or None when not paused."""
        return self._paused_at

    def start(self) -> None:
        with self._state_lock:
            if self._started:
                return
            self._run_gate.set()
            self._paused_at = None
            self.store.initialize()
            migrated_vad = self.store.migrate_legacy_vad_defaults()
            if migrated_vad:
                logger.info(
                    "Migrated %d queued job(s) to inherit the conservative VAD default",
                    migrated_vad,
                )
            interrupted = self.store.requeue_interrupted()
            if interrupted:
                logger.info("Requeued %d interrupted job(s) for resume", interrupted)
            self._cleanup_orphan_uploads()
            self._stop.clear()
            self._nas_ready.clear()
            self._skip_flags.clear()
            self._recovery_done.clear()
            # A configured NAS must be unlocked (or already mounted after an
            # in-container process restart) before workers touch /inbox.
            if not self.settings.nas_required or is_cifs_mounted(self.settings.inbox_dir):
                self._nas_ready.set()
                self._recovery_done.set()
            worker_count = max(1, int(self.settings.max_concurrent_jobs))
            self._threads = [
                threading.Thread(
                    target=self._loop,
                    name=f"subtitledock-worker-{index + 1}",
                    daemon=True,
                )
                for index in range(worker_count)
            ]
            for thread in self._threads:
                thread.start()
            for job_id in self.store.queued_ids():
                self._enqueue(job_id)
            self._started = True
            logger.info("Started %d job worker(s)", worker_count)

    def shutdown(self) -> None:
        with self._state_lock:
            self._stop.set()
            # Release any worker blocked on the pause gate so it can observe
            # _stop and exit instead of waiting out the join timeout.
            self._run_gate.set()
            self._paused_at = None
            self._started = False
            threads = list(self._threads)
            self._threads = []
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=2.0)

    def _enqueue(self, job_id: str) -> None:
        with self._state_lock:
            self._events.setdefault(job_id, threading.Event())
            self._queue.put(job_id)

    def mark_nas_ready(self) -> None:
        """Allow workers to process jobs after the NAS share has been mounted."""
        self._nas_ready.set()

    @property
    def nas_ready(self) -> bool:
        return self._nas_ready.is_set()

    def _rebased_input_path(self, record: JobRecord) -> Path | None:
        """Relocate a missing inbox job path under the currently selected folder.

        Jobs queued before the inbox mount switched from a NAS subpath to the
        share root still store ``/inbox/<name>``; the current selected inbox
        is ``/inbox/<subpath>/<name>``. Only relocate when the recorded path is
        missing and the same relative path exists under the current inbox.
        """
        if self.inbox_path_resolver is None:
            return None
        try:
            recorded = Path(record.input_path).resolve()
            if recorded.is_file():
                return None
            inbox_root = self.settings.inbox_dir.resolve()
            relative = recorded.relative_to(inbox_root)
        except (OSError, RuntimeError, ValueError):
            return None
        try:
            current_root = Path(self.inbox_path_resolver()).resolve()
        except (OSError, RuntimeError):
            return None
        candidate = (current_root / relative).resolve()
        try:
            candidate.relative_to(current_root)
        except ValueError:
            return None
        if candidate != recorded and candidate.is_file():
            return candidate
        return None

    def recover_rebased_failed_jobs(self) -> int:
        """Requeue failed jobs whose only problem was a stale inbox path."""
        recovered = 0
        with self._state_lock:
            for job_id in self.store.ids_by_status(JobStatus.FAILED):
                record = self.store.get(job_id)
                if record is None or not (record.error or "").startswith("输入文件不存在："):
                    continue
                rebased = self._rebased_input_path(record)
                if rebased is None:
                    continue
                self._restart_flags.discard(job_id)
                self.store.update(
                    job_id,
                    input_path=str(rebased),
                    status=JobStatus.QUEUED,
                    stage=Stage.QUEUED,
                    progress=0.0,
                    error=None,
                    warnings=[],
                    artifacts=[],
                    detected_language=None,
                    translated=None,
                    latest_source_text=None,
                    latest_translation_text=None,
                    latest_start=None,
                    latest_end=None,
                    latest_translation_start=None,
                    latest_translation_end=None,
                preview_lines=empty_preview_lines(),
                    waiting_for=None,
                    waited_ms=0,
                    stage_waited_ms=0,
                    wait_started_at=None,
                    llm_prompt_tokens=0,
                    llm_completion_tokens=0,
                    llm_total_tokens=0,
                    llm_cached_tokens=0,
                    llm_requests=0,
                    stage_started_at=None,
                    started_at=None,
                    finished_at=None,
                    output_mode_actual=None,
                    result_size=None,
                    result_mtime_ns=None,
                )
                self._events[job_id] = threading.Event()
                self._queue.put(job_id)
                recovered += 1
                logger.info(
                    "job %s requeued with rebased input path: %s -> %s",
                    job_id,
                    record.input_path,
                    rebased,
                )
        return recovered

    # -- public API ---------------------------------------------------------
    def _submit_locked(
        self, params: JobParams, input_path: str | Path, input_name: str
    ) -> JobRecord:
        resolved = Path(input_path).resolve()
        try:
            stat = resolved.stat()
            input_size: int | None = stat.st_size
            input_mtime_ns: int | None = stat.st_mtime_ns
        except OSError:
            input_size = None
            input_mtime_ns = None
        now = utc_now_iso()
        job_id = uuid.uuid4().hex[:12]
        record = JobRecord(
            id=job_id,
            status=JobStatus.QUEUED,
            stage=Stage.QUEUED,
            progress=0.0,
            input_name=input_name,
            input_path=str(resolved),
            params=params,
            input_size=input_size,
            input_mtime_ns=input_mtime_ns,
            options_key=job_options_key(params),
            created_at=now,
            updated_at=now,
        )
        self.store.create(record)
        self._events[job_id] = threading.Event()
        self._queue.put(job_id)
        logger.info(
            "job %s queued: %s -> %s",
            job_id,
            input_name,
            params.target_lang,
        )
        return record

    def submit(self, params: JobParams, input_path: str | Path, input_name: str) -> JobRecord:
        with self._state_lock:
            return self._submit_locked(params, input_path, input_name)

    def processed_input_paths(
        self, stats: dict[str, object] | None = None
    ) -> set[str]:
        """Resolved input paths of completed jobs whose output is still valid."""
        processed: set[str] = set()
        for record in self.store.done_records():
            try:
                resolved = str(Path(record.input_path).resolve())
            except OSError:
                continue
            if stats is not None:
                stat = stats.get(resolved)
                if stat is None:
                    continue
            else:
                try:
                    stat = Path(record.input_path).stat()
                except OSError:
                    continue
            if self._processed_still_valid(record, stat):
                processed.add(resolved)
        return processed

    def _processed_still_valid(self, record: JobRecord, stat: object) -> bool:
        """Whether a finished job's output is still present for this source file."""
        input_path = Path(record.input_path)
        if not input_path.is_file():
            return False
        size = int(getattr(stat, "st_size"))
        mtime_ns = int(getattr(stat, "st_mtime_ns"))
        actual = record.output_mode_actual or effective_output_mode(record.params)
        if actual == "replace":
            if record.result_size is None or record.result_mtime_ns is None:
                return False
            return record.result_size == size and record.result_mtime_ns == mtime_ns
        if record.input_size is None or record.input_mtime_ns is None:
            return False
        if record.input_size != size or record.input_mtime_ns != mtime_ns:
            return False
        stem = safe_output_stem(record.input_name)
        if actual in {"sidecar", "fallback_sidecar"}:
            subtitle_names = [
                artifact.name for artifact in record.artifacts if artifact.kind == "subtitle"
            ]
            if not subtitle_names:
                subtitle_names = [f"{stem}.{record.params.target_lang}.srt"]
            for name in subtitle_names:
                sidecar = input_path.parent / name
                try:
                    if not sidecar.is_file() or sidecar.stat().st_size <= 0:
                        return False
                except OSError:
                    return False
            return True
        for artifact in record.artifacts:
            if actual == "mp4" and artifact.kind != "video":
                continue
            if actual == "output_only" and artifact.kind != "subtitle":
                continue
            path = self.settings.output_dir / record.id / artifact.name
            try:
                if path.is_file() and path.stat().st_size > 0:
                    return True
            except OSError:
                continue
        return False

    def _skip_reason_locked(
        self, input_path: str | Path, params: JobParams, stat: object
    ) -> str | None:
        resolved = str(Path(input_path).resolve())
        key = job_options_key(params)
        for record in self.store.by_input_path(resolved):
            if record.options_key != key:
                continue
            if record.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
                return "active"
            if record.status == JobStatus.DONE and self._processed_still_valid(record, stat):
                return "done"
        return None

    def submit_or_skip(
        self,
        params: JobParams,
        input_path: str | Path,
        input_name: str,
        *,
        skip_processed: bool = True,
        confirm_existing: bool = False,
        existing: list[str] | None = None,
        sibling_names: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> tuple[JobRecord | None, str | None]:
        """Submit a job unless the same video/options is active or already done.

        Videos that already have a target-language subtitle next to them or
        embedded in the container are skipped (reason ``existing``) unless
        ``confirm_existing`` is set.
        """
        resolved = Path(input_path).resolve()
        try:
            stat = resolved.stat()
        except OSError:
            stat = None
        precomputed_existing = existing
        if (
            not confirm_existing
            and precomputed_existing is None
            and stat is not None
        ):
            precomputed_existing = self.existing_subtitles(
                resolved,
                params.target_lang,
                sibling_names=sibling_names,
            )
        with self._state_lock:
            if skip_processed and stat is not None:
                reason = self._skip_reason_locked(resolved, params, stat)
                if reason is not None:
                    return None, reason
            if not confirm_existing:
                current = (
                    precomputed_existing
                    if precomputed_existing is not None
                    else self.existing_subtitles(
                        resolved,
                        params.target_lang,
                        sibling_names=sibling_names,
                    )
                )
                if current:
                    return None, "existing"
            return self._submit_locked(params, resolved, input_name), None

    def existing_subtitles(
        self,
        input_path: str | Path,
        target_lang: str,
        *,
        sibling_names: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> list[str]:
        """Human-readable list of target-language subtitles already present."""
        return find_existing_target_subtitles(
            input_path,
            target_lang,
            sibling_names=sibling_names,
        )

    def cancel(self, job_id: str) -> JobRecord | None:
        upload_path: str | None = None
        with self._state_lock:
            record = self.store.get(job_id)
            if record is None:
                return None
            if record.status in TERMINAL_STATUSES:
                return record
            event = self._events.get(job_id)
            if event is None:
                event = threading.Event()
                self._events[job_id] = event
            event.set()
            if record.status == JobStatus.QUEUED:
                self._queue.discard(job_id)
                self.store.update(
                    job_id,
                    status=JobStatus.CANCELED,
                    stage=Stage.CANCELED,
                    finished_at=utc_now_iso(),
                )
                upload_path = record.input_path
            result = self.store.get(job_id)
        if upload_path is not None:
            self._remove_upload_copy(upload_path)
        return result

    def cancel_all(self) -> list[JobRecord]:
        """Cancel every queued or running job, returning their final records."""
        cancelled: list[JobRecord] = []
        for job_id in self.store.ids_by_status(JobStatus.QUEUED, JobStatus.RUNNING):
            record = self.cancel(job_id)
            if record is not None:
                cancelled.append(record)
        return cancelled

    def skip(self, job_id: str) -> tuple[JobRecord | None, str]:
        """Skip one queued/running job, returning ``(record, action)``.

        Queued jobs are removed immediately; running jobs are interrupted
        cooperatively and recorded as skipped once the worker unwinds. A
        skipped job's video returns to the inbox with a skipped marker.
        """
        upload_path: str | None = None
        with self._state_lock:
            record = self.store.get(job_id)
            if record is None:
                return None, "missing"
            if record.status in TERMINAL_STATUSES:
                return record, "terminal"
            if record.status == JobStatus.QUEUED:
                self._queue.discard(job_id)
                self._restart_flags.discard(job_id)
                self._skip_flags.discard(job_id)
                self.store.update(
                    job_id,
                    status=JobStatus.SKIPPED,
                    stage=Stage.SKIPPED,
                    waiting_for=None,
                    error=None,
                    finished_at=utc_now_iso(),
                )
                upload_path = record.input_path
                result = self.store.get(job_id)
            else:
                self._skip_flags.add(job_id)
                event = self._events.get(job_id)
                if event is None:
                    event = threading.Event()
                    self._events[job_id] = event
                event.set()
                result = self.store.get(job_id)
        if upload_path is not None:
            self._remove_upload_copy(upload_path)
        return result, "ok"

    def delete(self, job_id: str) -> JobRecord | None:
        """Delete a finished job and its generated files. Active jobs must be stopped first."""
        with self._state_lock:
            record = self.store.get(job_id)
            if record is None:
                return None
            if record.status not in TERMINAL_STATUSES:
                raise JobActiveError("任务仍在排队或运行中，请先停止再删除。")
            self.store.delete(job_id)
            event = self._events.pop(job_id, None)
            if event is not None:
                event.set()
        self._cleanup_files(record)
        return record

    def clear_failed(self) -> int:
        """Delete all failed job records and their generated files."""
        return self._clear_status(JobStatus.FAILED)

    def queue_position(self, job_id: str) -> int | None:
        """1-based position among waiting jobs, or None if not waiting."""
        return self._queue.position(job_id)

    def queue_positions(self) -> dict[str, int]:
        return self._queue.positions()

    def move_to_top(self, job_id: str) -> JobRecord | None:
        """Promote a queued job so it is picked up next by a worker."""
        with self._state_lock:
            record = self.store.get(job_id)
            if record is None:
                return None
            if record.status != JobStatus.QUEUED:
                raise JobActiveError("只有排队中的任务可以移到候选队列顶部。")
            if not self._queue.promote(job_id):
                raise JobActiveError("任务正在开始执行，无法移到队列顶部。")
            return self.store.get(job_id)

    def clear_canceled(self) -> int:
        """Delete all canceled job records and their temporary outputs."""
        return self._clear_status(JobStatus.CANCELED)

    def clear_skipped(self) -> int:
        """Delete all skipped job records and their temporary outputs."""
        return self._clear_status(JobStatus.SKIPPED)

    def _clear_status(self, status: JobStatus) -> int:
        deleted = 0
        for job_id in self.store.ids_by_status(status):
            try:
                if self.delete(job_id) is not None:
                    deleted += 1
            except JobActiveError:
                continue
        return deleted

    def update_params(self, job_id: str, params: JobParams) -> tuple[JobRecord | None, str]:
        """Apply new options to one job.

        Returns ``(record, action)`` where action is one of ``missing``,
        ``unchanged``, ``updated``, ``restart`` (running job interrupted and
        restarted from the affected stage) or ``queued`` (terminal job reset
        and enqueued again).
        """
        with self._state_lock:
            record = self.store.get(job_id)
            if record is None:
                return None, "missing"
            if params == record.params:
                return record, "unchanged"
            changes = param_change_scopes(record.params, params)
            key = job_options_key(params)
            if record.status == JobStatus.RUNNING:
                self.store.update(job_id, params=params, options_key=key)
                self._restart_flags.add(job_id)
                return self.store.get(job_id), "restart"
            if record.status == JobStatus.QUEUED:
                self.store.update(job_id, params=params, options_key=key)
                self._forget_job_schedule(job_id)
                return self.store.get(job_id), "updated"
            if record.status == JobStatus.DONE and changes <= {"preview"}:
                # Preview is only a live aid while ASR runs; it does not change
                # any final output file, so a finished job is not re-run.
                self.store.update(job_id, params=params, options_key=key)
                return self.store.get(job_id), "updated"
            self._remove_job_artifacts(record)
            self.store.update(
                job_id,
                params=params,
                options_key=key,
                status=JobStatus.QUEUED,
                stage=Stage.QUEUED,
                progress=0.0,
                error=None,
                warnings=[],
                artifacts=[],
                detected_language=None,
                translated=None,
                latest_source_text=None,
                latest_translation_text=None,
                latest_start=None,
                latest_end=None,
                latest_translation_start=None,
                latest_translation_end=None,
                preview_lines=empty_preview_lines(),
                waiting_for=None,
                waited_ms=0,
                stage_waited_ms=0,
                wait_started_at=None,
                llm_prompt_tokens=0,
                llm_completion_tokens=0,
                llm_total_tokens=0,
                llm_cached_tokens=0,
                llm_requests=0,
                stage_started_at=None,
                started_at=None,
                finished_at=None,
                output_mode_actual=None,
                result_size=None,
                result_mtime_ns=None,
            )
            self._restart_flags.discard(job_id)
            self._skip_flags.discard(job_id)
            event = self._events.get(job_id)
            if event is None:
                event = threading.Event()
                self._events[job_id] = event
            else:
                event.clear()
            self._forget_job_schedule(job_id)
            self._queue.put(job_id)
            return self.store.get(job_id), "queued"

    def retry_failed_job(self, job_id: str) -> tuple[JobRecord | None, str, bool]:
        """Requeue a failed or canceled job, reusing its transcript/checkpoints.

        Returns ``(record, action, reused_transcript)`` where action is
        ``missing``, ``not_failed``, ``source_missing`` or ``queued``.
        """
        reused = False
        with self._state_lock:
            record = self.store.get(job_id)
            if record is None:
                return None, "missing", False
            if record.status not in (JobStatus.FAILED, JobStatus.CANCELED):
                return record, "not_failed", False
            source = Path(record.input_path)
            try:
                source_exists = source.is_file()
            except OSError:
                # A stale/broken CIFS mount raises OSError (e.g. Errno 112
                # "Host is down") instead of returning False. Treat it as a
                # missing source for this single job rather than letting it
                # abort the whole batch retry.
                logger.warning("retry: cannot stat source for %s (NAS mount issue?)", job_id)
                return record, "source_missing", False
            if not source_exists:
                return record, "source_missing", False
            reused = self._restore_retry_cache(record, source)
            self.store.update(
                job_id,
                status=JobStatus.QUEUED,
                stage=Stage.QUEUED,
                # Keep the progress reached before failure when the transcript
                # is reused, so a resumed job does not drop back to 0%.
                progress=65.0 if reused else 0.0,
                error=None,
                warnings=[],
                artifacts=[],
                detected_language=None,
                translated=None,
                latest_source_text=None,
                latest_translation_text=None,
                latest_start=None,
                latest_end=None,
                latest_translation_start=None,
                latest_translation_end=None,
                preview_lines=empty_preview_lines(),
                waiting_for=None,
                waited_ms=0,
                stage_waited_ms=0,
                wait_started_at=None,
                llm_prompt_tokens=0,
                llm_completion_tokens=0,
                llm_total_tokens=0,
                llm_cached_tokens=0,
                llm_requests=0,
                stage_started_at=None,
                started_at=None,
                finished_at=None,
                output_mode_actual=None,
                result_size=None,
                result_mtime_ns=None,
            )
            self._restart_flags.discard(job_id)
            self._skip_flags.discard(job_id)
            event = self._events.get(job_id)
            if event is None:
                event = threading.Event()
                self._events[job_id] = event
            else:
                event.clear()
            with self._asr_claim_lock:
                self._needs_asr_cache[job_id] = not reused
            self._queue.put(job_id)
            if reused:
                self._queue.promote(job_id)
            return self.store.get(job_id), "queued", reused

    def retry_failed_jobs(self) -> tuple[int, int, int]:
        """Requeue every failed job; returns (retried, reused_transcript, skipped)."""
        retried = 0
        reused = 0
        skipped = 0
        for job_id in self.store.ids_by_status(JobStatus.FAILED):
            try:
                record, action, transcript_reused = self.retry_failed_job(job_id)
            except OSError:
                # One job's stale NAS path must not abort the entire batch.
                logger.warning("retry failed job %s: source unreachable, skipping", job_id)
                skipped += 1
                continue
            if record is not None and action == "queued":
                retried += 1
                if transcript_reused:
                    reused += 1
            else:
                skipped += 1
        return retried, reused, skipped

    def retranslate_job(self, job_id: str) -> tuple[JobRecord | None, str]:
        """Re-run segmentation and translation from an existing transcript.

        Audio extraction and ASR are skipped entirely: the saved transcript is
        staged into the work directory and the job re-enters the queue at the
        translation stage.  Returns ``(record, action)`` where action is one of
        ``missing``, ``active``, ``not_allowed``, ``source_missing``,
        ``no_transcript``, ``error`` or ``queued``.
        """
        with self._state_lock:
            record = self.store.get(job_id)
            if record is None:
                return None, "missing"
            if record.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                return record, "active"
            if record.status not in (
                JobStatus.DONE,
                JobStatus.FAILED,
                JobStatus.CANCELED,
            ):
                return record, "not_allowed"
            source = Path(record.input_path)
            try:
                source_exists = source.is_file()
            except OSError:
                logger.warning(
                    "retranslate: cannot stat source for %s (NAS mount issue?)",
                    job_id,
                )
                source_exists = False
            if not source_exists:
                return record, "source_missing"
            model_name = (record.params.model or self.settings.asr_model).strip()
            if not model_name:
                return record, "no_transcript"
            try:
                signature = _asr_signature(model_name, record.params, self.settings)
            except Exception:  # noqa: BLE001
                return record, "no_transcript"
            stem = safe_output_stem(record.input_name)
            output_dir = self.settings.output_dir / job_id
            work_dir = self.settings.work_dir / job_id
            retry_dir = self._retry_cache_dir(job_id)
            candidates = (
                output_dir / f"{stem}.transcript.json",
                retry_dir / "transcript.json",
                work_dir / "transcript.json",
            )
            transcript_raw: str | None = None
            seen: set[Path] = set()
            for candidate in candidates:
                if candidate in seen or not candidate.is_file():
                    continue
                seen.add(candidate)
                try:
                    raw = candidate.read_text(encoding="utf-8")
                    data = json.loads(raw)
                except (OSError, ValueError):
                    continue
                if not isinstance(data, dict):
                    continue
                if (
                    data.get("model") != model_name
                    or data.get("asr_signature") != signature
                    or not data.get("segments")
                ):
                    continue
                transcript_raw = raw
                break
            if transcript_raw is None:
                return record, "no_transcript"

            # Remove old artifacts only after the transcript has been read;
            # stage a clean work directory with just the transcript so the
            # translation checkpoint cannot suppress re-translation.
            self._remove_job_artifacts(record)
            try:
                work_dir.mkdir(parents=True, exist_ok=True)
                (work_dir / "transcript.json").write_text(
                    transcript_raw, encoding="utf-8", newline="\n"
                )
                (work_dir / "transcript.signature").write_text(
                    signature, encoding="utf-8"
                )
            except OSError as exc:
                logger.warning(
                    "retranslate: cannot stage transcript for %s: %s", job_id, exc
                )
                return record, "error"

            self.store.update(
                job_id,
                status=JobStatus.QUEUED,
                stage=Stage.QUEUED,
                progress=65.0,
                error=None,
                warnings=[],
                artifacts=[],
                detected_language=None,
                translated=None,
                latest_source_text=None,
                latest_translation_text=None,
                latest_start=None,
                latest_end=None,
                latest_translation_start=None,
                latest_translation_end=None,
                preview_lines=empty_preview_lines(),
                waiting_for=None,
                waited_ms=0,
                stage_waited_ms=0,
                wait_started_at=None,
                llm_prompt_tokens=0,
                llm_completion_tokens=0,
                llm_total_tokens=0,
                llm_cached_tokens=0,
                llm_requests=0,
                stage_started_at=None,
                started_at=None,
                finished_at=None,
                output_mode_actual=None,
                result_size=None,
                result_mtime_ns=None,
            )
            self._restart_flags.discard(job_id)
            self._skip_flags.discard(job_id)
            event = self._events.get(job_id)
            if event is None:
                event = threading.Event()
                self._events[job_id] = event
            else:
                event.clear()
            self._forget_job_schedule(job_id)
            with self._asr_claim_lock:
                self._needs_asr_cache[job_id] = False
            self._queue.put(job_id)
            self._queue.promote(job_id)
            return self.store.get(job_id), "queued"

    def _retry_cache_dir(self, job_id: str) -> Path:
        return self.settings.output_dir / job_id / "retry"

    def _preserve_failed_work(self, job_id: str, work_dir: Path) -> None:
        """Keep small ASR/translation caches after a job failure for retry."""
        names = (
            "asr_checkpoint.jsonl",
            "transcript.json",
            "translate_checkpoint.json",
        )
        retry_dir = self._retry_cache_dir(job_id)
        for name in names:
            source = work_dir / name
            if not source.is_file():
                continue
            try:
                retry_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, retry_dir / name)
            except OSError as exc:
                logger.warning(
                    "cannot preserve retry cache %s for job %s: %s",
                    name,
                    job_id,
                    exc,
                )

    def _restore_retry_cache(self, record: JobRecord, source: Path) -> bool:
        """Restore valid transcript/checkpoints into work_dir before a retry."""
        try:
            stat = source.stat()
        except OSError:
            return False
        if (
            record.input_size is not None
            and record.input_mtime_ns is not None
            and (
                stat.st_size != record.input_size
                or stat.st_mtime_ns != record.input_mtime_ns
            )
        ):
            return False
        retry_dir = self._retry_cache_dir(record.id)
        output_dir = self.settings.output_dir / record.id
        work_dir = self.settings.work_dir / record.id
        try:
            work_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False

        asr_checkpoint = retry_dir / "asr_checkpoint.jsonl"
        if asr_checkpoint.is_file():
            try:
                shutil.copy2(asr_checkpoint, work_dir / "asr_checkpoint.jsonl")
            except OSError:
                pass

        model_name = (record.params.model or self.settings.asr_model).strip()
        try:
            signature = _asr_signature(model_name, record.params, self.settings)
        except Exception:  # noqa: BLE001 - retry still works without reuse
            signature = ""
        reused = False
        if signature:
            candidates = (
                output_dir / f"{safe_output_stem(record.input_name)}.transcript.json",
                retry_dir / "transcript.json",
            )
            seen: set[Path] = set()
            for candidate in candidates:
                if candidate in seen or not candidate.is_file():
                    continue
                seen.add(candidate)
                try:
                    raw = candidate.read_text(encoding="utf-8")
                    data = json.loads(raw)
                except (OSError, ValueError):
                    continue
                if not isinstance(data, dict):
                    continue
                if (
                    data.get("model") != model_name
                    or data.get("asr_signature") != signature
                    or not data.get("segments")
                ):
                    continue
                try:
                    (work_dir / "transcript.json").write_text(
                        raw, encoding="utf-8", newline="\n"
                    )
                    (work_dir / "transcript.signature").write_text(
                        signature, encoding="utf-8"
                    )
                except OSError:
                    continue
                reused = True
                break
        if reused:
            translate_checkpoint = retry_dir / "translate_checkpoint.json"
            if translate_checkpoint.is_file():
                try:
                    shutil.copy2(
                        translate_checkpoint, work_dir / "translate_checkpoint.json"
                    )
                except OSError:
                    pass
        return reused

    def _remove_job_artifacts(self, record: JobRecord) -> None:
        """Remove files produced by a finished job before re-running it."""
        for directory in (
            self.settings.output_dir / record.id,
            self.settings.work_dir / record.id,
        ):
            shutil.rmtree(directory, ignore_errors=True)
        actual = record.output_mode_actual or effective_output_mode(record.params)
        if actual in {"sidecar", "fallback_sidecar"}:
            parent = Path(record.input_path).parent
            for artifact in record.artifacts:
                if artifact.kind != "subtitle":
                    continue
                try:
                    (parent / artifact.name).unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("cannot remove stale sidecar %s: %s", artifact.name, exc)

    def _invalidate_work_cache(self, job_id: str, changes: set[str]) -> None:
        work_dir = self.settings.work_dir / job_id
        names: list[str] = []
        if "asr" in changes:
            names = [
                "transcript.json",
                "transcript.signature",
                "asr_checkpoint.jsonl",
                "translate_checkpoint.json",
            ]
        elif "translation" in changes:
            names = ["translate_checkpoint.json"]
        for name in names:
            try:
                (work_dir / name).unlink(missing_ok=True)
            except OSError:
                pass
        if changes - {"preview"}:
            # Drop previously emitted preview/output files so a restarted run
            # cannot leave artifacts from an older option set behind.
            shutil.rmtree(self.settings.output_dir / job_id, ignore_errors=True)

    def _upload_copy_relative(self, input_path: str | Path) -> tuple[Path, Path] | None:
        """Return (uploads_root, resolved target) when input is an uploaded copy."""
        try:
            uploads_root = self.settings.uploads_dir.resolve()
            target = Path(input_path).resolve()
            relative = target.relative_to(uploads_root)
            if target == uploads_root:
                return None
        except (OSError, ValueError):
            return None
        return uploads_root, target

    def _remove_upload_copy(self, input_path: str | Path) -> None:
        """Delete an uploaded source copy; refer to inbox originals freely."""
        located = self._upload_copy_relative(input_path)
        if located is None:
            return
        uploads_root, target = located
        relative = target.relative_to(uploads_root)
        try:
            if len(relative.parts) >= 2:
                shutil.rmtree(uploads_root / relative.parts[0], ignore_errors=True)
            elif len(relative.parts) == 1:
                target.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("cannot remove upload copy %s: %s", input_path, exc)

    def _cleanup_orphan_uploads(self) -> None:
        """Remove upload folders not referenced by any queued/running job."""
        if not self.settings.uploads_dir.is_dir():
            return
        active: set[str] = set()
        for job_id in self.store.ids_by_status(JobStatus.QUEUED, JobStatus.RUNNING):
            record = self.store.get(job_id)
            if record is None:
                continue
            located = self._upload_copy_relative(record.input_path)
            if located is None:
                continue
            uploads_root, target = located
            relative = target.relative_to(uploads_root)
            if relative.parts:
                active.add(relative.parts[0])
        for child in self.settings.uploads_dir.iterdir():
            if child.name in active:
                continue
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("cannot remove orphan upload %s: %s", child, exc)

    def _cleanup_files(self, record: JobRecord) -> None:
        """Remove per-job work/output folders and uploaded source copies.

        Files in the inbox folder (original videos and sidecar SRTs written next
        to them) are never touched.
        """
        for directory in (
            self.settings.output_dir / record.id,
            self.settings.work_dir / record.id,
        ):
            shutil.rmtree(directory, ignore_errors=True)
        self._remove_upload_copy(record.input_path)

    # -- worker -------------------------------------------------------------
    def _has_reusable_transcript(self, record: JobRecord) -> bool:
        cache_path = self.settings.work_dir / record.id / "transcript.json"
        if not cache_path.is_file():
            return False
        model_name = (record.params.model or self.settings.asr_model).strip()
        if not model_name:
            return False
        try:
            signature = _asr_signature(model_name, record.params, self.settings)
        except Exception:  # noqa: BLE001 - treat as cache miss
            return False
        return _load_cached_transcript(cache_path, model_name, signature) is not None

    def _job_needs_asr_slot(self, job_id: str) -> bool:
        with self._asr_claim_lock:
            cached = self._needs_asr_cache.get(job_id)
            if cached is not None:
                return cached
            record = self.store.get(job_id)
            if record is None or record.status != JobStatus.QUEUED:
                needs = False
            else:
                needs = not self._has_reusable_transcript(record)
            self._needs_asr_cache[job_id] = needs
            return needs

    def _can_start_job(self, job_id: str) -> bool:
        if not self._job_needs_asr_slot(job_id):
            return True
        with self._asr_claim_lock:
            if job_id in self._asr_claims:
                return True
            if len(self._asr_claims) >= self._asr_claim_limit:
                return False
            self._asr_claims.add(job_id)
            return True

    def _release_asr_claim(self, job_id: str) -> None:
        released = False
        with self._asr_claim_lock:
            if job_id in self._asr_claims:
                self._asr_claims.discard(job_id)
                released = True
        if released:
            self._queue.wake()

    def _forget_job_schedule(self, job_id: str) -> None:
        with self._asr_claim_lock:
            self._needs_asr_cache.pop(job_id, None)

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self._nas_ready.wait(timeout=0.25):
                continue
            # While paused, do not claim new jobs. In-flight jobs freeze at
            # their own check_cancel() checkpoints; idle workers simply wait
            # here until resume() opens the gate again.
            if not self._run_gate.wait(timeout=0.25):
                continue
            if not self._recovery_done.is_set():
                # Runs once just after the NAS share is unlocked: repair failed
                # jobs left over from an older inbox mount layout, then allow
                # normal queue processing to continue.
                with self._recovery_lock:
                    if not self._recovery_done.is_set():
                        self.recover_rebased_failed_jobs()
                        self._recovery_done.set()
            try:
                job_id = self._queue.get_runnable(self._can_start_job, timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._run_job(job_id)
            except Exception:  # noqa: BLE001
                logger.exception("Unexpected worker error for job %s", job_id)
            finally:
                self._release_asr_claim(job_id)
                self._forget_job_schedule(job_id)
                self._queue.task_done()

    def _run_job(self, job_id: str) -> None:
        canceled_before_start: str | None = None
        with self._state_lock:
            record = self.store.get(job_id)
            if record is None:
                self._events.pop(job_id, None)
                return
            event = self._events.setdefault(job_id, threading.Event())
            if record.status != JobStatus.QUEUED:
                self._events.pop(job_id, None)
                return
            if event.is_set():
                self.store.update(
                    job_id,
                    status=JobStatus.CANCELED,
                    stage=Stage.CANCELED,
                    finished_at=utc_now_iso(),
                )
                self._events.pop(job_id, None)
                canceled_before_start = record.input_path
            else:
                started_at = utc_now_iso()
                reused_transcript = self._has_reusable_transcript(record)
                self.store.update(
                    job_id,
                    status=JobStatus.RUNNING,
                    stage=Stage.TRANSCRIBING if reused_transcript else Stage.PROBING,
                    progress=65.0 if reused_transcript else 1.0,
                    waited_ms=0,
                    stage_waited_ms=0,
                    wait_started_at=None,
                    started_at=started_at,
                    stage_started_at=started_at,
                    error=None,
                )
                record = self.store.get(job_id)
                if record is None:
                    self._events.pop(job_id, None)
                    return
        if canceled_before_start is not None:
            self._remove_upload_copy(canceled_before_start)
            return

        work_dir = self.settings.work_dir / job_id
        output_dir = self.settings.output_dir / job_id

        current_stage = Stage.PROBING.value
        waited_ms = int(record.waited_ms or 0)
        stage_waited_ms = int(record.stage_waited_ms or 0)
        waiting_now = record.waiting_for
        wait_started_at = record.wait_started_at
        preview_lines = normalise_preview_lines(record.preview_lines)

        def report(stage: Stage | str, progress: float, **details: object) -> None:
            nonlocal current_stage, waited_ms, stage_waited_ms
            nonlocal waiting_now, wait_started_at
            value = float(progress)
            value = max(0.0, min(100.0, value))
            stage_key = stage.value if isinstance(stage, Enum) else stage
            fields: dict[str, object] = {"stage": stage, "progress": value}
            new_stage = stage_key != current_stage
            explicit_wait = "waiting_for" in details
            if explicit_wait:
                raw_waiting = details["waiting_for"]
                next_waiting = str(raw_waiting).strip() if raw_waiting else None
            elif new_stage:
                next_waiting = None
            else:
                next_waiting = waiting_now
            now_ms = (
                utc_now_iso_ms()
                if new_stage or next_waiting != waiting_now
                else None
            )
            if new_stage:
                # Leaving a stage closes any wait that belonged to the old one.
                if waiting_now and wait_started_at and now_ms:
                    waited_ms += _iso_elapsed_ms(wait_started_at, now_ms)
                waiting_now = None
                wait_started_at = None
                stage_waited_ms = 0
                fields["stage_started_at"] = utc_now_iso()
                current_stage = stage_key
                fields["waiting_for"] = None
                if stage_key not in _ASR_STAGE_KEYS:
                    # ASR is finished: let the next queued job use the GPU
                    # slot while this job continues translating/rendering.
                    self._release_asr_claim(job_id)
            if next_waiting != waiting_now:
                if waiting_now and wait_started_at and now_ms:
                    delta = _iso_elapsed_ms(wait_started_at, now_ms)
                    waited_ms += delta
                    stage_waited_ms += delta
                waiting_now = next_waiting
                wait_started_at = (
                    now_ms or utc_now_iso_ms() if waiting_now else None
                )
                fields["waiting_for"] = waiting_now
            elif explicit_wait:
                fields["waiting_for"] = waiting_now
            fields["waited_ms"] = waited_ms
            fields["stage_waited_ms"] = stage_waited_ms
            fields["wait_started_at"] = wait_started_at
            for token_key in (
                "llm_prompt_tokens",
                "llm_completion_tokens",
                "llm_total_tokens",
                "llm_cached_tokens",
                "llm_requests",
            ):
                if token_key in details and details[token_key] is not None:
                    fields[token_key] = max(0, int(details[token_key]))  # type: ignore[arg-type]
            if "latest_source_text" in details:
                fields["latest_source_text"] = details["latest_source_text"] or ""
            if "latest_translation_text" in details:
                fields["latest_translation_text"] = details["latest_translation_text"] or ""
            for time_key in (
                "latest_start",
                "latest_end",
                "latest_translation_start",
                "latest_translation_end",
            ):
                if details.get(time_key) is not None:
                    fields[time_key] = float(details[time_key])
            preview_changed = False
            if "latest_source_text" in details:
                source_text = str(details.get("latest_source_text") or "")
                if source_text.strip() and append_preview_line(
                    preview_lines["source"],
                    source_text,
                    details.get("latest_start", fields.get("latest_start")),
                    details.get("latest_end", fields.get("latest_end")),
                ):
                    preview_changed = True
            if "latest_translation_text" in details:
                translation_text = str(details.get("latest_translation_text") or "")
                if translation_text.strip() and append_preview_line(
                    preview_lines["translation"],
                    translation_text,
                    details.get(
                        "latest_translation_start",
                        details.get("latest_start", fields.get("latest_translation_start")),
                    ),
                    details.get(
                        "latest_translation_end",
                        details.get("latest_end", fields.get("latest_translation_end")),
                    ),
                ):
                    preview_changed = True
            if preview_changed:
                fields["preview_lines"] = preview_lines
            if details.get("duration"):
                fields["duration"] = float(details["duration"])  # type: ignore[arg-type]
            if details.get("detected_language"):
                fields["detected_language"] = details["detected_language"]
            self.store.update(job_id, **fields)

        def wait_while_paused() -> None:
            """Block at a checkpoint while the queue is globally paused.

            Time spent frozen is accounted as waiting (not processing) so the
            ETA and per-stage elapsed stats stay meaningful after a resume.
            Cancel/restart/shutdown requests interrupt the wait immediately.
            """
            nonlocal waited_ms, stage_waited_ms
            if self._run_gate.is_set():
                return
            pause_started = time.monotonic()
            while not self._run_gate.wait(timeout=0.2):
                if event.is_set():
                    raise JobCancelled()
                if job_id in self._restart_flags:
                    raise JobRestart()
                if self._stop.is_set():
                    raise JobCancelled()
            frozen_ms = int((time.monotonic() - pause_started) * 1000)
            # When the job was already waiting for another job's stage lock,
            # settling ``wait_started_at`` later already covers this interval;
            # adding it here as well would count the pause twice.
            if frozen_ms > 0 and waiting_now is None:
                waited_ms += frozen_ms
                stage_waited_ms += frozen_ms

        def check_cancel() -> None:
            if event.is_set():
                raise JobCancelled()
            wait_while_paused()
            if event.is_set():
                raise JobCancelled()

        def settle_wait_fields() -> dict[str, object]:
            """Close an in-progress wait so final elapsed time excludes it."""
            nonlocal waited_ms, stage_waited_ms, waiting_now, wait_started_at
            if waiting_now:
                now_ms = utc_now_iso_ms()
                if wait_started_at:
                    delta = _iso_elapsed_ms(wait_started_at, now_ms)
                    waited_ms += delta
                    stage_waited_ms += delta
                waiting_now = None
                wait_started_at = None
            return {
                "waited_ms": waited_ms,
                "stage_waited_ms": stage_waited_ms,
                "wait_started_at": None,
            }

        preserve_upload = False
        try:
            while True:
                with self._state_lock:
                    record = self.store.get(job_id)
                    if record is None:
                        return
                    event = self._events.setdefault(job_id, threading.Event())
                active_params = record.params
                current_stage = Stage.PROBING.value
                waited_ms = int(record.waited_ms or 0)
                stage_waited_ms = int(record.stage_waited_ms or 0)
                waiting_now = record.waiting_for
                wait_started_at = record.wait_started_at

                def check_cancel() -> None:
                    if event.is_set():
                        raise JobCancelled()
                    if job_id in self._restart_flags:
                        raise JobRestart()
                    wait_while_paused()
                    if event.is_set():
                        raise JobCancelled()
                    if job_id in self._restart_flags:
                        raise JobRestart()

                try:
                    check_cancel()
                    rebased = self._rebased_input_path(record)
                    if rebased is not None:
                        logger.info(
                            "job %s input path rebased: %s -> %s",
                            job_id,
                            record.input_path,
                            rebased,
                        )
                        self.store.update(job_id, input_path=str(rebased))
                        refreshed = self.store.get(job_id)
                        if refreshed is not None:
                            record = refreshed
                    work_dir.mkdir(parents=True, exist_ok=True)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    result: PipelineResult = self.runner(
                        Path(record.input_path),
                        active_params,
                        self.settings,
                        work_dir,
                        output_dir,
                        report,
                        check_cancel,
                    )
                    if job_id in self._restart_flags:
                        raise JobRestart()
                    if event.is_set():
                        raise JobCancelled()
                    result_extra: dict[str, object] = {}
                    if result.output_mode_actual == "replace":
                        # An uploaded copy is temporary and would normally be removed at
                        # job end. Keep the replaced video by moving it into the job's
                        # downloadable output folder first. Remuxed AVI/TS results live
                        # at a new sibling .mp4 path reported via result_path.
                        replaced_path = (
                            Path(result.result_path)
                            if result.result_path
                            else Path(record.input_path)
                        )
                        located = self._upload_copy_relative(replaced_path)
                        if located is not None:
                            _, uploaded_path = located
                            suffix = uploaded_path.suffix.lower() or ".mp4"
                            dest = output_dir / (
                                f"{safe_output_stem(record.input_name)}.{record.params.target_lang}{suffix}"
                            )
                            try:
                                shutil.move(str(uploaded_path), str(dest))
                                result.artifacts.append(
                                    Artifact(name=dest.name, kind="video", size=dest.stat().st_size)
                                )
                            except OSError as exc:
                                preserve_upload = True
                                logger.warning("cannot move replaced upload to output: %s", exc)
                                result.warnings.append(
                                    f"替换成功，但无法把上传视频移到输出目录：{exc}"
                                )
                        elif result.result_path:
                            new_path = Path(result.result_path)
                            try:
                                changed = new_path.resolve() != Path(
                                    record.input_path
                                ).resolve()
                            except OSError:
                                changed = str(new_path) != record.input_path
                            if changed:
                                # Follow the renamed result so inbox hiding and
                                # duplicate detection apply to the new MP4.
                                result_extra["input_path"] = str(new_path)
                                result_extra["input_name"] = (
                                    Path(record.input_name)
                                    .with_suffix(new_path.suffix)
                                    .as_posix()
                                )
                    if job_id in self._restart_flags:
                        raise JobRestart()
                    self.store.update(
                        job_id,
                        status=JobStatus.DONE,
                        stage=Stage.DONE,
                        progress=100.0,
                        artifacts=result.artifacts,
                        warnings=result.warnings,
                        detected_language=result.detected_language,
                        translated=result.translated,
                        waiting_for=None,
                        **settle_wait_fields(),
                        llm_prompt_tokens=max(0, int(result.llm_prompt_tokens)),
                        llm_completion_tokens=max(0, int(result.llm_completion_tokens)),
                        llm_total_tokens=max(0, int(result.llm_total_tokens)),
                        llm_cached_tokens=max(0, int(result.llm_cached_tokens)),
                        llm_requests=max(0, int(result.llm_requests)),
                        output_mode_actual=result.output_mode_actual,
                        result_size=result.result_size,
                        result_mtime_ns=result.result_mtime_ns,
                        error=None,
                        finished_at=utc_now_iso(),
                        **result_extra,
                    )
                    logger.info(
                        "job %s done: %s artifacts=%d",
                        job_id,
                        record.input_name,
                        len(result.artifacts),
                    )
                    return
                except JobRestart:
                    with self._state_lock:
                        latest = self.store.get(job_id)
                        if latest is None:
                            return
                        if event.is_set():
                            raise JobCancelled()
                        self._restart_flags.discard(job_id)
                        changes = param_change_scopes(active_params, latest.params)
                        self._invalidate_work_cache(job_id, changes)
                        settled = settle_wait_fields()
                        self.store.update(
                            job_id,
                            status=JobStatus.RUNNING,
                            stage=Stage.PROBING,
                            progress=0.0,
                            waiting_for=None,
                            waited_ms=settled["waited_ms"],
                            stage_waited_ms=0,
                            wait_started_at=None,
                            error=None,
                            stage_started_at=utc_now_iso(),
                            preview_lines=empty_preview_lines(),
                        )
                        preview_lines = empty_preview_lines()
                    logger.info(
                        "job %s options changed; restarting affected stages (%s)",
                        job_id,
                        ",".join(sorted(changes)) or "none",
                    )
                    continue
        except SourceLanguageSkipped as exc:
            self.store.update(
                job_id,
                status=JobStatus.SKIPPED,
                stage=Stage.SKIPPED,
                waiting_for=None,
                detected_language=exc.language or None,
                error=str(exc),
                **settle_wait_fields(),
                finished_at=utc_now_iso(),
            )
            logger.info("job %s auto-skipped (chinese source): %s", job_id, exc)
        except JobCancelled:
            with self._state_lock:
                skipped = job_id in self._skip_flags
            if skipped:
                self.store.update(
                    job_id,
                    status=JobStatus.SKIPPED,
                    stage=Stage.SKIPPED,
                    waiting_for=None,
                    **settle_wait_fields(),
                    finished_at=utc_now_iso(),
                    error=None,
                )
                logger.info("job %s skipped", job_id)
            else:
                # Keep ASR/translation caches so a canceled job can be
                # restarted later without repeating paid speech recognition.
                self._preserve_failed_work(job_id, work_dir)
                self.store.update(
                    job_id,
                    status=JobStatus.CANCELED,
                    stage=Stage.CANCELED,
                    waiting_for=None,
                    **settle_wait_fields(),
                    finished_at=utc_now_iso(),
                    error=None,
                )
                logger.info("job %s canceled", job_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("job %s failed", job_id)
            # Preserve retry caches and remove the work dir before exposing the
            # FAILED status, so an immediate retry cannot race the cleanup.
            self._preserve_failed_work(job_id, work_dir)
            shutil.rmtree(work_dir, ignore_errors=True)
            self.store.update(
                job_id,
                status=JobStatus.FAILED,
                stage=Stage.FAILED,
                waiting_for=None,
                **settle_wait_fields(),
                error=self._format_error(exc),
                finished_at=utc_now_iso(),
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            if not preserve_upload:
                self._remove_upload_copy(record.input_path)
            with self._state_lock:
                self._events.pop(job_id, None)
                self._restart_flags.discard(job_id)
                self._skip_flags.discard(job_id)

    @staticmethod
    def _format_error(exc: Exception) -> str:
        message = str(exc) if isinstance(exc, SubtitleDockError) else f"{type(exc).__name__}: {exc}"
        message = message.strip() or type(exc).__name__
        return message[:2000]
