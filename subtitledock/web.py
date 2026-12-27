"""FastAPI application: JSON API, file downloads and the bundled web UI."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat as stat_mod
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import __version__, bandwidth, exclude, skipzh
from .asr import device_info
from .config import Settings
from .errors import JobActiveError
from .files import clean_filename
from .jobs import MAX_PREVIEW_LINES, JobManager, JobRecord
from .languages import LANGUAGE_LABELS, base_language
from .media import probe_duration_seconds
from .nas import NasError, NasMounter, normalize_subpath
from .subtitles import parse_srt
from .sysmon import SystemMonitor
from .schemas import (
    ArtifactOut,
    BandwidthLimitIn,
    BatchRequest,
    ExcludeFoldersIn,
    SkipChineseIn,
    BatchResponse,
    InboxDuration,
    InboxFile,
    JobOut,
    JobPageOut,
    RetryFailedOut,
    RetryOut,
    JobParams,
    JobStatus,
    JobUpdateRequest,
    SkippedFile,
    SubmitRequest,
    UploadResponse,
)
from .types import Artifact

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
SKIP_SCAN_DIRS = {
    "#recycle",
    "$RECYCLE.BIN",
    "System Volume Information",
    "@eaDir",
    ".Trash",
    ".Trash-1000",
    "lost+found",
}
PREF_COOKIE = "sd_pref_id"
PREF_COOKIE_MAX_AGE = 60 * 60 * 24 * 365 * 5
PREF_MAX_BYTES = 64 * 1024
PREF_CLIENT_RE = re.compile(r"^[0-9a-f]{32}$")
VIDEO_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".ts": "video/mp2t",
    ".flv": "video/x-flv",
    ".wmv": "video/x-ms-wmv",
}


def _video_media_type(path: Path) -> str:
    return VIDEO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")


def _artifact_path(settings: Settings, record: JobRecord, artifact: Artifact) -> Path | None:
    """Resolve a job artifact inside its output directory, or None if invalid."""
    output_root = (settings.output_dir / record.id).resolve()
    path = (output_root / artifact.name).resolve()
    try:
        path.relative_to(output_root)
    except ValueError:
        return None
    return path


def _validation_message(exc: ValidationError) -> str:
    messages = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = error.get("msg", "参数无效")
        messages.append(f"{location}: {message}" if location else message)
    return "；".join(messages) or "参数无效"


def _existing_subtitle_conflict(existing: list[str], target_lang: str) -> JSONResponse:
    label = LANGUAGE_LABELS.get(base_language(target_lang), target_lang)
    shown = existing[:5]
    if len(existing) > len(shown):
        shown.append(f"…另 {len(existing) - len(shown)} 项")
    message = (
        f"检测到已有目标语言（{label}）的字幕：\n"
        + "\n".join(shown)
        + "\n\n如仍要重新处理，请确认后继续。"
    )
    return JSONResponse(
        status_code=409,
        content={"detail": message, "code": "existing_subtitle", "existing": existing},
    )


def to_job_out(
    record: JobRecord,
    queue_position: int | None = None,
    video_url: str | None = None,
) -> JobOut:
    artifacts = [
        ArtifactOut(
            name=artifact.name,
            kind=artifact.kind,
            size=artifact.size,
            url=f"/api/jobs/{record.id}/artifacts/{quote(artifact.name, safe='')}",
            track=artifact.track,
        )
        for artifact in record.artifacts
    ]
    return JobOut(
        id=record.id,
        status=record.status,
        stage=record.stage,
        progress=round(record.progress, 2),
        queue_position=queue_position,
        input_name=record.input_name,
        params=record.params,
        error=record.error,
        warnings=record.warnings,
        artifacts=artifacts,
        video_url=video_url,
        detected_language=record.detected_language,
        translated=record.translated,
        latest_source_text=record.latest_source_text,
        latest_translation_text=record.latest_translation_text,
        latest_start=record.latest_start,
        latest_end=record.latest_end,
        latest_translation_start=record.latest_translation_start,
        latest_translation_end=record.latest_translation_end,
        preview_lines=record.preview_lines or {"source": [], "translation": []},
        duration=record.duration,
        output_mode_actual=record.output_mode_actual,
        waiting_for=record.waiting_for,
        waited_ms=record.waited_ms,
        stage_waited_ms=record.stage_waited_ms,
        wait_started_at=record.wait_started_at,
        llm_prompt_tokens=record.llm_prompt_tokens,
        llm_completion_tokens=record.llm_completion_tokens,
        llm_total_tokens=record.llm_total_tokens,
        llm_cached_tokens=record.llm_cached_tokens,
        llm_requests=record.llm_requests,
        stage_started_at=record.stage_started_at,
        created_at=record.created_at,
        started_at=record.started_at,
        finished_at=record.finished_at,
    )


def create_app(
    settings: Settings | None = None,
    manager: JobManager | None = None,
    mounter: NasMounter | None = None,
) -> FastAPI:
    if manager is not None:
        settings = manager.settings
    elif settings is None:
        settings = Settings()
    assert settings is not None
    if manager is None:
        manager = JobManager(settings)
    if mounter is None:
        mounter = NasMounter(settings)
    manager.inbox_path_resolver = mounter.inbox_path
    bandwidth.configure(
        bandwidth.load_limit(settings.data_dir, settings.nas_bandwidth_limit_mbps)
    )
    exclude.configure(
        exclude.load_entries(settings.data_dir, settings.inbox_exclude_dirs)
    )
    skipzh.configure(
        skipzh.load_enabled(settings.data_dir, settings.asr_skip_chinese_source)
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        settings.ensure_dirs()
        manager.start()
        if mounter.required:
            if mounter.mounted():
                manager.mark_nas_ready()
            else:
                auto_mount = getattr(mounter, "auto_mount", None)
                has_saved = getattr(mounter, "has_saved_credentials", None)
                if callable(auto_mount) and callable(has_saved) and has_saved():
                    def run_auto_mount() -> None:
                        ok = False
                        try:
                            ok, _ = auto_mount()
                        except Exception:  # noqa: BLE001
                            logger.exception("NAS auto-mount thread failed")
                        if ok:
                            manager.mark_nas_ready()

                    # Never block startup/health checks on a slow or offline NAS.
                    threading.Thread(
                        target=run_auto_mount, name="nas-auto-mount", daemon=True
                    ).start()
        try:
            yield
        finally:
            manager.shutdown()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Personal video subtitle generator with GPU speech recognition and LLM translation.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.manager = manager
    app.state.mounter = mounter
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _is_upload_source(record: JobRecord) -> bool:
        """Whether the input path is a temporary browser-upload copy."""
        try:
            source = Path(os.path.abspath(record.input_path))
            uploads = Path(os.path.abspath(settings.uploads_dir))
            return source != uploads and source.is_relative_to(uploads)
        except (OSError, ValueError):
            return False

    def job_video_url(record: JobRecord) -> str | None:
        if any(artifact.kind == "video" for artifact in record.artifacts):
            return f"/api/jobs/{record.id}/video"
        # Upload copies are deleted when the job ends; without a video artifact
        # (for example "sidecar" mode) there is no video left to open.
        if _is_upload_source(record) and record.status not in {
            JobStatus.QUEUED,
            JobStatus.RUNNING,
        }:
            return None
        return f"/api/jobs/{record.id}/video"

    def job_video_path(record: JobRecord) -> Path | None:
        for artifact in record.artifacts:
            if artifact.kind != "video":
                continue
            path = _artifact_path(settings, record, artifact)
            if path is not None and path.is_file():
                return path
        source = Path(record.input_path)
        if source.is_file():
            return source
        return None

    def preview_lines_from_artifacts(record: JobRecord) -> dict[str, list[dict[str, object]]]:
        def load_srt(artifact: Artifact) -> list[dict[str, object]]:
            path = _artifact_path(settings, record, artifact)
            if path is None or not path.is_file():
                return []
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return []
            lines = [
                {"text": item_text, "start": start, "end": end}
                for start, end, item_text in parse_srt(content)
            ]
            return lines[-MAX_PREVIEW_LINES:]

        source_artifact = next(
            (
                item
                for item in record.artifacts
                if item.kind == "subtitle" and item.track == "source"
            ),
            None,
        )
        translation_artifact = next(
            (
                item
                for item in record.artifacts
                if item.kind == "subtitle" and item.track == "translation"
            ),
            None,
        )
        source_lines = load_srt(source_artifact) if source_artifact else []
        translation_lines = (
            load_srt(translation_artifact) if translation_artifact else []
        )
        if not source_lines:
            transcript_artifact = next(
                (item for item in record.artifacts if item.kind == "transcript"), None
            )
            if transcript_artifact is not None:
                path = _artifact_path(settings, record, transcript_artifact)
                if path is not None and path.is_file():
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        for segment in payload.get("segments") or []:
                            item_text = str(segment.get("text") or "").strip()
                            if not item_text:
                                continue
                            source_lines.append(
                                {
                                    "text": item_text,
                                    "start": segment.get("start"),
                                    "end": segment.get("end"),
                                }
                            )
                        source_lines = source_lines[-MAX_PREVIEW_LINES:]
                    except (OSError, ValueError, TypeError, AttributeError):
                        pass
        return {"source": source_lines, "translation": translation_lines}

    def ensure_preview_lines(record: JobRecord) -> JobRecord:
        if record.status != JobStatus.DONE:
            return record
        current = record.preview_lines or {}
        if current.get("source") or current.get("translation"):
            return record
        lines = preview_lines_from_artifacts(record)
        if not (lines["source"] or lines["translation"]):
            return record
        record.preview_lines = lines
        try:
            manager.store.update(record.id, preview_lines=lines)
        except Exception:  # noqa: BLE001 - backfill must never break listings
            logger.debug("cannot persist preview backfill for %s", record.id, exc_info=True)
        return record

    def job_out(record: JobRecord) -> JobOut:
        ensure_preview_lines(record)
        position = (
            manager.queue_position(record.id)
            if record.status == JobStatus.QUEUED
            else None
        )
        return to_job_out(
            record,
            queue_position=position,
            video_url=job_video_url(record),
        )

    nas_open_paths = {
        "/api/health",
        "/api/system",
        "/api/bandwidth",
        "/api/exclude",
        "/api/skip-zh",
        "/api/nas/status",
        "/api/nas/mount",
        "/api/nas/forget",
    }
    system_monitor = SystemMonitor()
    duration_cache: dict[str, tuple[int, float, float | None]] = {}
    duration_lock = threading.Lock()

    def nas_locked() -> bool:
        return bool(mounter.required and not mounter.mounted())

    def nas_allowed_when_locked(path: str, method: str) -> bool:
        # Read APIs stay locked so stale browser tabs notice the lock and show
        # the login page again, but stopping/deleting existing jobs never needs
        # the NAS share and must keep working.
        if path in {
            "/api/jobs/cancel-all",
            "/api/jobs/clear-failed",
            "/api/jobs/clear-canceled",
            "/api/jobs/clear-skipped",
            "/api/pause",
            "/api/resume",
        }:
            return True
        if path.startswith("/api/jobs/") and (
            path.endswith("/cancel") or path.endswith("/skip") or method.upper() == "DELETE"
        ):
            return True
        return False

    @app.middleware("http")
    async def require_nas_when_locked(request, call_next):
        # While the configured NAS share has not been mounted yet, only the
        # login/status endpoints, the health check and job cancellation remain
        # reachable.
        path = request.url.path
        if (
            path.startswith("/api/")
            and path not in nas_open_paths
            and not nas_allowed_when_locked(path, request.method)
            and nas_locked()
        ):
            return JSONResponse(
                status_code=423,
                content={"detail": "NAS 尚未挂载，请先登录 NAS。"},
            )
        return await call_next(request)

    @app.middleware("http")
    async def no_cache_ui(request, call_next):
        # The bundled HTML/JS/CSS is replaced on every image update; make sure
        # browsers never keep running a stale UI after a container rebuild.
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    def resolve_inbox_path(raw: str) -> tuple[Path, str]:
        if (
            not raw
            or raw != raw.strip()
            or "\x00" in raw
            or any(ord(char) < 32 for char in raw)
        ):
            raise HTTPException(status_code=400, detail="文件名无效")
        normalized = raw.replace("\\", "/")
        if normalized.startswith("/") or normalized.endswith("/"):
            raise HTTPException(status_code=400, detail="文件名无效")
        parts = normalized.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise HTTPException(status_code=400, detail="文件名无效")
        if not settings.is_allowed_video(parts[-1]):
            raise HTTPException(status_code=400, detail=f"不支持的视频格式：{parts[-1]}")
        root = mounter.inbox_path().resolve()
        path = root.joinpath(*parts).resolve()
        try:
            relative = path.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="文件名无效") from exc
        if exclude.is_excluded(relative.parent.as_posix()):
            raise HTTPException(status_code=400, detail="该视频所在的文件夹已在排除列表中")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="本地视频文件夹中找不到该文件")
        return path, relative.as_posix()

    def iter_inbox_videos(recursive: bool):
        root = mounter.inbox_path().resolve()
        if not root.is_dir():
            return
        if not recursive:
            try:
                entries = sorted(root.iterdir(), key=lambda item: item.name)
            except OSError:
                return
            for path in entries:
                if path.name.startswith(".") or path.is_symlink() or not path.is_file():
                    continue
                if settings.is_allowed_video(path.name):
                    yield path
            return
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current = Path(dirpath)
            relative_here = current.relative_to(root).as_posix()
            dirnames[:] = sorted(
                name
                for name in dirnames
                if not name.startswith(".")
                and name not in SKIP_SCAN_DIRS
                and not (current / name).is_symlink()
                and not exclude.is_excluded(
                    name if relative_here == "." else f"{relative_here}/{name}"
                )
            )
            for filename in sorted(filenames):
                if filename.startswith("."):
                    continue
                path = current / filename
                if path.is_symlink() or not path.is_file():
                    continue
                if settings.is_allowed_video(filename):
                    yield path

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    def _preference_client(request: Request) -> tuple[str, bool]:
        raw = request.cookies.get(PREF_COOKIE) or ""
        if PREF_CLIENT_RE.fullmatch(raw):
            return raw, False
        return uuid.uuid4().hex, True

    def _preference_response(payload: dict, client_id: str, is_new: bool) -> JSONResponse:
        response = JSONResponse(payload)
        if is_new:
            response.set_cookie(
                PREF_COOKIE,
                client_id,
                max_age=PREF_COOKIE_MAX_AGE,
                httponly=True,
                samesite="lax",
                path="/",
            )
        return response

    @app.get("/api/preferences")
    def get_preferences(request: Request) -> JSONResponse:
        """Per-browser backup of default form options (localStorage fallback)."""
        client_id, is_new = _preference_client(request)
        prefs = {} if is_new else manager.store.get_ui_preferences(client_id)
        return _preference_response({"preferences": prefs}, client_id, is_new)

    @app.put("/api/preferences")
    async def put_preferences(request: Request) -> JSONResponse:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > PREF_MAX_BYTES:
            raise HTTPException(status_code=413, detail="默认选项内容过大。")
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="请求格式无效。") from exc
        if not isinstance(body, dict) or not isinstance(body.get("preferences"), dict):
            raise HTTPException(status_code=400, detail="参数格式无效。")
        prefs = body["preferences"]
        try:
            encoded = json.dumps(prefs, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="参数格式无效。") from exc
        if len(encoded.encode("utf-8")) > PREF_MAX_BYTES:
            raise HTTPException(status_code=413, detail="默认选项内容过大。")
        client_id, is_new = _preference_client(request)
        manager.store.save_ui_preferences(client_id, prefs)
        return _preference_response({"saved": True}, client_id, is_new)

    def nas_status_payload() -> dict:
        required = mounter.required
        mounted = bool(required and mounter.mounted())
        inbox = mounter.inbox_path() if required else None
        return {
            "required": required,
            "mounted": mounted,
            "unc": mounter.unc if required else "",
            "host": str(getattr(mounter, "host", "") or "") if required else "",
            "share_root": mounter.share_root if required else "",
            "vers": mounter.vers if required else "",
            "inbox_relative": mounter.selected_subpath if required else "",
            "inbox_exists": bool(inbox is not None and inbox.is_dir()) if required else True,
            "remember_supported": bool(
                required and getattr(mounter, "remember_supported", False)
            ),
            "remembered": bool(required and getattr(mounter, "remembered", False)),
            "auto_mounting": bool(
                required and getattr(mounter, "auto_mounting", False)
            ),
            "auto_mount_error": (
                str(getattr(mounter, "auto_mount_error", "") or "")
                if required
                else ""
            ),
        }

    @app.get("/api/nas/status")
    def nas_status() -> dict:
        return nas_status_payload()

    @app.post("/api/nas/mount")
    async def nas_mount(request: Request) -> dict:
        """Mount the SMB share with credentials from the login page.

        The body is parsed manually so validation errors can never echo the
        submitted password back. Credentials are used only for this mount call
        and are not stored anywhere.
        """
        if not mounter.required:
            raise HTTPException(status_code=400, detail="未配置 NAS_UNC，无需挂载。")
        try:
            payload = await request.json()
        except Exception as exc:  # noqa: BLE001
            if mounter.mounted():
                manager.mark_nas_ready()
                return {"mounted": True, **nas_status_payload()}
            raise HTTPException(status_code=400, detail="请求格式无效。") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="请求格式无效。")
        host = payload.get("host")
        if host is not None and not isinstance(host, str):
            raise HTTPException(status_code=400, detail="NAS 地址格式无效。")
        host = host.strip() if isinstance(host, str) else ""
        current_host = str(getattr(mounter, "host", "") or "")
        if mounter.mounted() and (not host or host == current_host):
            manager.mark_nas_ready()
            return {"mounted": True, **nas_status_payload()}
        username = payload.get("username")
        password = payload.get("password")
        domain = payload.get("domain") or ""
        vers = payload.get("vers")
        if not isinstance(username, str) or not isinstance(password, str):
            raise HTTPException(status_code=400, detail="请输入用户名和密码。")
        if not isinstance(domain, str) or (vers is not None and not isinstance(vers, str)):
            raise HTTPException(status_code=400, detail="参数格式无效。")
        remember = payload.get("remember")
        if remember is not None and not isinstance(remember, bool):
            raise HTTPException(status_code=400, detail="参数格式无效。")
        if remember is True and not getattr(mounter, "remember_supported", False):
            raise HTTPException(
                status_code=400, detail="当前配置不支持加密保存 NAS 密码。"
            )
        if host:
            set_host = getattr(mounter, "set_host", None)
            if not callable(set_host):
                raise HTTPException(status_code=400, detail="当前配置不支持修改 NAS 地址。")
            try:
                set_host(host)
            except NasError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            mounter.mount(username, password, domain, vers or None)
        except NasError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if remember is True:
            save_credentials = getattr(mounter, "save_credentials", None)
            if not (
                callable(save_credentials)
                and save_credentials(username, password, domain, vers or None)
            ):
                logger.warning("NAS mounted but encrypted credentials were not saved")
        elif remember is False:
            clear_credentials = getattr(mounter, "clear_credentials", None)
            if callable(clear_credentials):
                try:
                    clear_credentials()
                except NasError as exc:
                    logger.warning("saved NAS credentials were not cleared: %s", exc)
        manager.mark_nas_ready()
        return {"mounted": True, **nas_status_payload()}

    @app.post("/api/nas/forget")
    def nas_forget() -> dict:
        """Delete the optional encrypted NAS credential saved for auto-mount."""
        clear_credentials = getattr(mounter, "clear_credentials", None)
        if not callable(clear_credentials):
            return {"cleared": False, "remembered": False}
        try:
            cleared = bool(clear_credentials())
        except NasError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "cleared": cleared,
            "remembered": bool(getattr(mounter, "remembered", False)),
        }

    @app.get("/api/nas/dirs")
    def nas_dirs(path: str = "") -> dict:
        """List subdirectories inside the mounted share for the folder picker."""
        if not mounter.required:
            raise HTTPException(status_code=400, detail="未配置 NAS_UNC。")
        if not mounter.mounted():
            raise HTTPException(status_code=423, detail="NAS 尚未挂载，请先登录 NAS。")
        try:
            relative = normalize_subpath(path)
        except NasError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        mount_root = settings.inbox_dir.resolve()
        target = mount_root.joinpath(*relative.split("/")) if relative else mount_root
        if target.is_symlink() or not target.is_dir():
            raise HTTPException(status_code=404, detail="文件夹不存在。")
        try:
            target.resolve().relative_to(mount_root)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="文件夹路径无效。") from exc
        dirs: list[dict[str, str]] = []
        try:
            with os.scandir(target) as entries:
                for entry in entries:
                    name = entry.name
                    if name.startswith(".") or name in SKIP_SCAN_DIRS:
                        continue
                    try:
                        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    child = f"{relative}/{name}" if relative else name
                    dirs.append({"name": name, "path": child})
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"无法读取文件夹：{exc}") from exc
        dirs.sort(key=lambda item: item["name"].lower())
        parent = ""
        if relative:
            parent = relative.rsplit("/", 1)[0] if "/" in relative else ""
        return {
            "path": relative,
            "parent": parent if relative else None,
            "dirs": dirs,
        }

    @app.post("/api/nas/inbox")
    async def nas_select_inbox(request: Request) -> dict:
        """Choose the inbox subfolder inside the already-mounted share."""
        if not mounter.required:
            raise HTTPException(status_code=400, detail="未配置 NAS_UNC。")
        try:
            payload = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="请求格式无效。") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("path"), str):
            raise HTTPException(status_code=400, detail="文件夹路径无效。")
        try:
            relative = mounter.select_subpath(payload["path"])
        except NasError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"inbox_relative": relative, "mounted": mounter.mounted()}

    @app.get("/api/bandwidth")
    def get_bandwidth_limit() -> dict:
        limit = bandwidth.current_limit_mbps()
        return {"limit_mbps": limit, "enabled": limit > 0}

    @app.post("/api/bandwidth")
    def set_bandwidth_limit(req: BandwidthLimitIn) -> dict:
        limit = round(float(req.limit_mbps), 3)
        bandwidth.configure(limit)
        try:
            bandwidth.save_limit(settings.data_dir, limit)
        except OSError as exc:
            logger.warning("cannot persist bandwidth limit: %s", exc)
        return {"limit_mbps": bandwidth.current_limit_mbps(), "enabled": limit > 0}

    @app.get("/api/exclude")
    def get_exclude_folders() -> dict:
        folders = exclude.current()
        return {"folders": folders, "enabled": bool(folders)}

    @app.post("/api/exclude")
    def set_exclude_folders(req: ExcludeFoldersIn) -> dict:
        try:
            folders = exclude.configure(req.folders)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            exclude.save_entries(settings.data_dir, folders)
        except OSError as exc:
            logger.warning("cannot persist exclude folders: %s", exc)
        return {"folders": exclude.current(), "enabled": bool(folders)}

    @app.get("/api/skip-zh")
    def get_skip_chinese_source() -> dict:
        return {"enabled": skipzh.enabled()}

    @app.post("/api/skip-zh")
    def set_skip_chinese_source(req: SkipChineseIn) -> dict:
        enabled = skipzh.configure(req.enabled)
        try:
            skipzh.save_enabled(settings.data_dir, enabled)
        except OSError as exc:
            logger.warning("cannot persist skip-chinese setting: %s", exc)
        return {"enabled": skipzh.enabled()}

    @app.get("/api/system")
    def system_status() -> dict:
        """Lightweight CPU/GPU readings for the bottom-right status widget."""
        data = system_monitor.sample()
        data["paused"] = manager.is_paused
        data["paused_at"] = manager.paused_at
        data["bandwidth_limit_mbps"] = bandwidth.current_limit_mbps()
        data["exclude_folders"] = exclude.current()
        data["skip_chinese_source"] = skipzh.enabled()
        return data

    @app.get("/api/health")
    def health() -> dict:
        try:
            asr = device_info(settings)
        except Exception as exc:  # noqa: BLE001
            logger.warning("device info failed: %s", exc)
            asr = {
                "requested_device": settings.asr_device,
                "device": "unknown",
                "compute_type": "unknown",
                "cuda_device_count": 0,
            }
        return {
            "status": "ok",
            "version": __version__,
            "asr_model": settings.asr_model,
            "asr_device": asr["device"],
            "asr_compute_type": asr["compute_type"],
            "cuda_device_count": asr["cuda_device_count"],
            "asr_vad_filter": settings.asr_vad_filter,
            "asr_batch_size": settings.asr_batch_size,
            "asr_language_detection_vad": settings.asr_language_detection_vad,
            "asr_options": {
                "no_speech_threshold": settings.asr_no_speech_threshold,
                "log_prob_threshold": settings.asr_log_prob_threshold,
                "hallucination_silence_threshold": settings.asr_hallucination_silence_threshold,
                "repetition_penalty": settings.asr_repetition_penalty,
                "no_repeat_ngram_size": settings.asr_no_repeat_ngram_size,
                "vad_threshold": settings.asr_vad_threshold,
                "vad_min_silence_ms": settings.asr_vad_min_silence_ms,
                "vad_speech_pad_ms": settings.asr_vad_speech_pad_ms,
                "language_detection_segments": settings.asr_language_detection_segments,
                "initial_prompt": settings.asr_initial_prompt,
            },
            "max_concurrent_jobs": settings.max_concurrent_jobs,
            "llm_model": settings.llm_model,
            "llm_base_url": settings.llm_base_url,
            "llm_has_api_key": bool(settings.llm_api_key),
            "preview_translation": settings.preview_translation,
            "preview_translation_segments": settings.preview_translation_segments,
            "hf_endpoint": settings.hf_endpoint,
            "max_upload_mb": settings.max_upload_mb,
        }

    def cached_duration_lookup(
        path: Path, size: int, mtime: float
    ) -> tuple[bool, float | None]:
        """Return ``(known, duration)`` from the in-memory duration cache."""
        key = str(path)
        with duration_lock:
            cached = duration_cache.get(key)
            if cached is not None and cached[0] == size and cached[1] == mtime:
                return True, cached[2]
        return False, None

    def cached_duration(path: Path, size: int, mtime: float) -> float | None:
        known, duration = cached_duration_lookup(path, size, mtime)
        if known:
            return duration
        duration = probe_duration_seconds(path)
        with duration_lock:
            duration_cache[str(path)] = (size, mtime, duration)
        return duration

    @app.get("/api/inbox/dirs")
    def inbox_dirs(path: str = "") -> dict:
        """List subdirectories under the inbox root for the exclude picker."""
        try:
            relative = normalize_subpath(path)
        except NasError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        root = mounter.inbox_path().resolve()
        if not root.is_dir():
            raise HTTPException(status_code=404, detail="本地视频文件夹不存在")
        target = root.joinpath(*relative.split("/")) if relative else root
        if target.is_symlink() or not target.is_dir():
            raise HTTPException(status_code=404, detail="文件夹不存在。")
        try:
            target.resolve().relative_to(root)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="文件夹路径无效。") from exc
        dirs: list[dict[str, object]] = []
        try:
            with os.scandir(target) as entries:
                for entry in entries:
                    name = entry.name
                    if name.startswith(".") or name in SKIP_SCAN_DIRS:
                        continue
                    try:
                        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    child = f"{relative}/{name}" if relative else name
                    rule = exclude.match_rule(child)
                    dirs.append(
                        {
                            "name": name,
                            "path": child,
                            "excluded": rule is not None,
                            "direct": rule is not None and rule.lower() == child.lower(),
                            "rule": rule,
                        }
                    )
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"无法读取文件夹：{exc}") from exc
        dirs.sort(key=lambda item: str(item["name"]).lower())
        parent = ""
        if relative:
            parent = relative.rsplit("/", 1)[0] if "/" in relative else ""
        return {
            "path": relative,
            "parent": parent if relative else None,
            "dirs": dirs,
            "folders": exclude.current(),
        }

    @app.get("/api/inbox", response_model=list[InboxFile])
    def list_inbox() -> list[InboxFile]:
        directory = mounter.inbox_path()
        if not directory.is_dir():
            return []
        try:
            entries = list(directory.iterdir())
        except OSError as exc:
            logger.warning("cannot list inbox %s: %s", directory, exc)
            return []
        active_paths = manager.store.active_input_paths()
        skipped_paths = manager.store.skipped_latest_input_paths()
        seen_paths: set[str] = set()
        entries_info: list[tuple[Path, os.stat_result, str]] = []
        for path in entries:
            if path.name.startswith(".") or not settings.is_allowed_video(path.name):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if not stat_mod.S_ISREG(stat.st_mode):
                continue
            resolved = str(path.resolve())
            if resolved in active_paths:
                continue
            entries_info.append((path, stat, resolved))
        if entries_info:
            processed_paths = manager.processed_input_paths(
                {resolved: stat for _, stat, resolved in entries_info}
            )
            if processed_paths:
                entries_info = [
                    item for item in entries_info if item[2] not in processed_paths
                ]
        if not entries_info:
            return []
        files: list[InboxFile] = []
        for path, stat, resolved in entries_info:
            known, duration = cached_duration_lookup(
                path, stat.st_size, stat.st_mtime
            )
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            files.append(
                InboxFile(
                    name=path.name,
                    size=stat.st_size,
                    modified_at=stat.st_mtime,
                    duration=duration if known else None,
                    duration_pending=not known,
                    skipped=resolved in skipped_paths,
                )
            )
        files.sort(key=lambda item: item.modified_at, reverse=True)
        return files

    @app.get("/api/inbox/duration", response_model=InboxDuration)
    def inbox_duration(name: str = Query(..., min_length=1)) -> InboxDuration:
        """Probe one inbox file's duration on demand (called progressively)."""
        path, relative = resolve_inbox_path(name)
        try:
            stat = path.stat()
        except OSError as exc:
            raise HTTPException(status_code=404, detail="本地视频文件夹中找不到该文件") from exc
        known, duration = cached_duration_lookup(path, stat.st_size, stat.st_mtime)
        if not known:
            duration = cached_duration(path, stat.st_size, stat.st_mtime)
            known = True
        return InboxDuration(
            name=relative,
            duration=duration,
            duration_pending=not known,
        )

    @app.post("/api/jobs", response_model=JobOut)
    def submit_inbox(req: SubmitRequest):
        path, relative = resolve_inbox_path(req.filename)
        if not req.confirm_existing:
            existing = manager.existing_subtitles(path, req.options.target_lang)
            if existing:
                return _existing_subtitle_conflict(existing, req.options.target_lang)
        record = manager.submit(req.options, path, relative)
        return job_out(record)

    @app.post("/api/jobs/batch", response_model=BatchResponse)
    def submit_batch(req: BatchRequest) -> BatchResponse:
        root = mounter.inbox_path().resolve()
        if not root.is_dir():
            raise HTTPException(status_code=404, detail="本地视频文件夹不存在")
        found: list[Path] = []
        for path in iter_inbox_videos(req.recursive):
            found.append(path)
            if len(found) > req.limit:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"匹配到的视频超过上限 {req.limit} 个，"
                        "请缩小目录范围或提高 batch limit。"
                    ),
                )
        if not found:
            raise HTTPException(status_code=404, detail="本地视频文件夹中没有找到可处理的视频")
        jobs = []
        skipped: list[SkippedFile] = []
        siblings_by_parent: dict[Path, set[str]] = {}
        for path in found:
            parent = path.parent
            if parent not in siblings_by_parent:
                try:
                    siblings_by_parent[parent] = {
                        entry.name for entry in parent.iterdir()
                    }
                except OSError:
                    siblings_by_parent[parent] = set()
        existing_by_path: dict[Path, list[str]] = {}
        if not req.confirm_existing and found:
            with ThreadPoolExecutor(max_workers=min(4, len(found))) as pool:
                checks = list(
                    pool.map(
                        lambda path: manager.existing_subtitles(
                            path,
                            req.options.target_lang,
                            sibling_names=siblings_by_parent.get(path.parent),
                        ),
                        found,
                    )
                )
            existing_by_path = dict(zip(found, checks))
        for path in found:
            relative = path.relative_to(root).as_posix()
            record, reason = manager.submit_or_skip(
                req.options,
                path,
                relative,
                skip_processed=req.skip_processed,
                confirm_existing=req.confirm_existing,
                existing=(
                    existing_by_path.get(path) if not req.confirm_existing else None
                ),
                sibling_names=siblings_by_parent.get(path.parent),
            )
            if record is None:
                skipped.append(SkippedFile(name=relative, reason=reason or "done"))
            else:
                jobs.append(job_out(record))
        return BatchResponse(jobs=jobs, skipped=skipped)

    @app.post("/api/jobs/upload", response_model=UploadResponse)
    async def upload_jobs(
        files: list[UploadFile] = File(...),
        options: str = Form("{}"),
        confirm_existing: bool = Form(False),
    ) -> UploadResponse:
        try:
            params = JobParams.model_validate_json(options or "{}")
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_validation_message(exc)) from exc
        if not files:
            raise HTTPException(status_code=400, detail="没有收到文件")

        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        saved: list[tuple[Path, str]] = []
        upload_dirs: list[Path] = []
        keep_files = False
        try:
            for upload in files:
                original = clean_filename(upload.filename or "video")
                if not settings.is_allowed_video(original):
                    raise HTTPException(status_code=400, detail=f"不支持的视频格式：{original}")
                # One directory per upload keeps the original filename intact,
                # so generated subtitles get a readable name.
                upload_dir = settings.uploads_dir / uuid.uuid4().hex[:12]
                upload_dir.mkdir(parents=True, exist_ok=True)
                upload_dirs.append(upload_dir)
                target = upload_dir / original
                size = 0
                try:
                    with target.open("wb") as sink:
                        while True:
                            chunk = await upload.read(1024 * 1024)
                            if not chunk:
                                break
                            size += len(chunk)
                            if size > settings.max_upload_bytes:
                                raise HTTPException(
                                    status_code=413,
                                    detail=(
                                        f"文件超过上传上限 {settings.max_upload_mb} MB：{original}。"
                                        "大文件可以先放入 inbox 文件夹再提交。"
                                    ),
                                )
                            sink.write(chunk)
                finally:
                    await upload.close()
                if size == 0:
                    raise HTTPException(status_code=400, detail=f"文件为空：{original}")
                saved.append((target, original))

            if not confirm_existing:
                conflicts: list[str] = []
                for path, original in saved:
                    existing = manager.existing_subtitles(path, params.target_lang)
                    if existing:
                        conflicts.append(f"{original}：" + "；".join(existing))
                if conflicts:
                    return _existing_subtitle_conflict(conflicts, params.target_lang)

            # Ownership of the successfully saved files is transferred to jobs.
            keep_files = True
            jobs = [job_out(manager.submit(params, path, original)) for path, original in saved]
            return UploadResponse(jobs=jobs)
        finally:
            if not keep_files:
                for directory in upload_dirs:
                    shutil.rmtree(directory, ignore_errors=True)

    @app.get("/api/jobs", response_model=list[JobOut])
    def list_jobs(limit: int = Query(default=50, ge=1, le=5000)) -> list[JobOut]:
        # Display order: running jobs first (most progress on top), then
        # waiting jobs in queue order, then finished jobs newest first. Active
        # jobs are always included even if they fall outside the newest
        # ``limit`` records.
        active = manager.store.active_records()
        positions = manager.queue_positions()
        active_ids = {record.id for record in active}
        active.sort(
            key=lambda record: (
                0 if record.status == JobStatus.RUNNING else 1,
                -float(record.progress or 0.0)
                if record.status == JobStatus.RUNNING
                else positions.get(record.id, 10**9),
            )
        )
        active = active[:limit]
        remaining = max(0, limit - len(active))
        records = list(active)
        if remaining:
            for record in manager.store.list(limit=limit + len(active_ids)):
                if record.id in active_ids:
                    continue
                records.append(record)
                if len(records) >= limit:
                    break
        return [job_out(record) for record in records]

    @app.get("/api/jobs/page", response_model=JobPageOut)
    def list_jobs_page(
        limit: int = Query(default=100, ge=1, le=5000),
        offset: int = Query(default=0, ge=0),
        status: str = Query(default="all"),
        q: str = Query(default=""),
    ) -> JobPageOut:
        """Paginated job list with global status counts and search.

        Ordering matches ``/api/jobs``: running jobs by progress, then queued
        jobs by queue position, then finished jobs newest first. The heavy
        stage of loading full records is limited to the requested page while
        ordering only needs lightweight summary rows.
        """
        if status in {"", "all"}:
            status_filter: str | None = None
        elif status in {item.value for item in JobStatus}:
            status_filter = status
        else:
            raise HTTPException(status_code=400, detail="无效的任务状态")
        summaries = manager.store.summary_rows(status_filter, q)
        positions = manager.queue_positions()

        def sort_key(item: tuple[int, tuple[int, str, str, float]]) -> tuple[int, float, int]:
            index, (_, job_id, job_status, progress) = item
            if job_status == JobStatus.RUNNING.value:
                return (0, -progress, index)
            if job_status == JobStatus.QUEUED.value:
                return (1, float(positions.get(job_id, 10**9)), index)
            return (2, 0.0, index)

        ordered = sorted(enumerate(summaries), key=sort_key)
        page_ids = [row[1] for _, row in ordered[offset : offset + limit]]
        records = manager.store.get_many(page_ids)
        for record in records:
            ensure_preview_lines(record)
        jobs = [
            to_job_out(
                record,
                queue_position=(
                    positions.get(record.id)
                    if record.status == JobStatus.QUEUED
                    else None
                ),
                video_url=job_video_url(record),
            )
            for record in records
        ]
        return JobPageOut(
            jobs=jobs,
            total=len(summaries),
            offset=offset,
            limit=limit,
            counts=manager.store.status_counts(),
            active_ids=manager.store.active_ids(),
        )

    @app.post("/api/jobs/cancel-all")
    def cancel_all_jobs() -> dict:
        records = manager.cancel_all()
        return {"canceled": len(records), "ids": [record.id for record in records]}

    @app.post("/api/jobs/{job_id}/retry", response_model=RetryOut)
    def retry_job(job_id: str) -> RetryOut:
        record, action, reused = manager.retry_failed_job(job_id)
        if record is None or action == "missing":
            raise HTTPException(status_code=404, detail="任务不存在")
        if action == "not_failed":
            raise HTTPException(status_code=409, detail="只有失败或已取消的任务可以重试")
        if action == "source_missing":
            raise HTTPException(
                status_code=400,
                detail="源视频文件不存在（上传副本可能已被清理），请重新提交该视频",
            )
        return RetryOut(job=job_out(record), transcript_reused=reused)

    @app.post("/api/jobs/{job_id}/retranslate", response_model=RetryOut)
    def retranslate_job(job_id: str) -> RetryOut:
        record, action = manager.retranslate_job(job_id)
        if record is None or action == "missing":
            raise HTTPException(status_code=404, detail="任务不存在")
        if action == "active":
            raise HTTPException(status_code=409, detail="任务正在排队或运行中，无法重新翻译")
        if action == "not_allowed":
            raise HTTPException(status_code=409, detail="该任务没有可复用的语音识别结果")
        if action == "source_missing":
            raise HTTPException(
                status_code=400,
                detail="源视频文件不存在，无法重新封装或替换，请确认 NAS 已挂载后重试",
            )
        if action == "no_transcript":
            raise HTTPException(
                status_code=409,
                detail="找不到与该任务参数匹配的识别转录，只能重新识别",
            )
        if action == "error":
            raise HTTPException(status_code=500, detail="准备识别转录失败，请稍后再试")
        return RetryOut(job=job_out(record), transcript_reused=True)

    @app.post("/api/jobs/retry-failed", response_model=RetryFailedOut)
    def retry_failed_jobs() -> RetryFailedOut:
        retried, reused, skipped = manager.retry_failed_jobs()
        return RetryFailedOut(
            retried=retried,
            reused_transcript=reused,
            skipped=skipped,
        )

    @app.post("/api/jobs/clear-failed")
    def clear_failed_jobs() -> dict:
        return {"deleted": manager.clear_failed()}

    @app.post("/api/jobs/clear-canceled")
    def clear_canceled_jobs() -> dict:
        return {"deleted": manager.clear_canceled()}

    @app.post("/api/jobs/clear-skipped")
    def clear_skipped_jobs() -> dict:
        return {"deleted": manager.clear_skipped()}

    @app.post("/api/pause")
    def pause_jobs() -> dict:
        changed = manager.pause()
        return {
            "paused": manager.is_paused,
            "changed": changed,
            "paused_at": manager.paused_at,
        }

    @app.post("/api/resume")
    def resume_jobs() -> dict:
        changed = manager.resume()
        return {
            "paused": manager.is_paused,
            "changed": changed,
            "paused_at": manager.paused_at,
        }

    @app.get("/api/jobs/{job_id}", response_model=JobOut)
    def get_job(job_id: str) -> JobOut:
        record = manager.store.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return job_out(record)

    @app.patch("/api/jobs/{job_id}", response_model=JobOut)
    def update_job(job_id: str, req: JobUpdateRequest) -> JobOut:
        record, action = manager.update_params(job_id, req.options)
        if record is None or action == "missing":
            raise HTTPException(status_code=404, detail="任务不存在")
        return job_out(record)

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        try:
            record = manager.delete(job_id)
        except JobActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"deleted": job_id}

    @app.post("/api/jobs/{job_id}/move-to-top", response_model=JobOut)
    def move_job_to_top(job_id: str) -> JobOut:
        try:
            record = manager.move_to_top(job_id)
        except JobActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return job_out(record)

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobOut)
    def cancel_job(job_id: str) -> JobOut:
        record = manager.cancel(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return job_out(record)

    @app.post("/api/jobs/{job_id}/skip", response_model=JobOut)
    def skip_job(job_id: str) -> JobOut:
        record, action = manager.skip(job_id)
        if record is None or action == "missing":
            raise HTTPException(status_code=404, detail="任务不存在")
        if action == "terminal":
            raise HTTPException(status_code=409, detail="任务已经结束，无法跳过。")
        return job_out(record)

    @app.get("/api/jobs/{job_id}/video")
    def open_job_video(job_id: str) -> FileResponse:
        """Stream the task's video inline for playback in a browser tab."""
        record = manager.store.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        path = job_video_path(record)
        if path is None:
            raise HTTPException(status_code=404, detail="视频文件不存在或已被清理")
        return FileResponse(
            path,
            media_type=_video_media_type(path),
            filename=path.name,
            content_disposition_type="inline",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/jobs/{job_id}/artifacts/{name}")
    def download_artifact(job_id: str, name: str) -> FileResponse:
        record = manager.store.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        artifact = next((item for item in record.artifacts if item.name == name), None)
        if artifact is None:
            raise HTTPException(status_code=404, detail="产物不存在")
        path = _artifact_path(settings, record, artifact)
        if path is None:
            raise HTTPException(status_code=404, detail="产物不存在")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="产物文件已不存在")
        suffix = path.suffix.lower()
        if suffix == ".srt":
            media_type = "application/x-subrip"
        elif suffix == ".json":
            media_type = "application/json"
        elif suffix in VIDEO_MEDIA_TYPES:
            media_type = _video_media_type(path)
        else:
            media_type = "application/octet-stream"
        return FileResponse(path, media_type=media_type, filename=artifact.name)

    return app


app = create_app()
