from __future__ import annotations

import json
import shutil
import time

from fastapi.testclient import TestClient

from conftest import requires_ffmpeg

from subtitledock.jobs import JobManager, JobRecord, utc_now_iso
from subtitledock.schemas import JobParams, JobStatus, Stage
from subtitledock.types import Artifact, PipelineResult
from subtitledock.web import create_app


def _wait_job(client: TestClient, job_id: str, timeout: float = 6.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        data = response.json()
        if data["status"] in {"done", "failed", "canceled", "skipped"}:
            return data
        time.sleep(0.02)
    raise AssertionError("job did not finish in time")


def _runner(input_path, params, settings, work_dir, output_dir, report, check_cancel):
    report(
        Stage.EXTRACTING,
        20.0,
        latest_source_text="live source",
        latest_translation_text="live translation",
        latest_start=12.5,
        latest_end=15.0,
    )
    report(Stage.RENDERING, 80.0)
    check_cancel()
    srt = output_dir / "result.zh.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    artifacts = [Artifact("result.zh.srt", "subtitle", srt.stat().st_size)]
    if params.mux:
        mp4 = output_dir / "result.zh.mp4"
        mp4.write_bytes(b"fake-mp4-data")
        artifacts.insert(0, Artifact("result.zh.mp4", "video", mp4.stat().st_size))
    return PipelineResult(
        artifacts=artifacts,
        warnings=["提示"],
        detected_language="zh",
        translated=False,
        llm_prompt_tokens=120,
        llm_completion_tokens=30,
        llm_total_tokens=150,
        llm_cached_tokens=80,
        llm_requests=2,
    )


def _client(settings) -> TestClient:
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager)
    return TestClient(app)


def test_health_root_and_upload_flow(settings):
    settings.ensure_dirs()
    with _client(settings) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        data = health.json()
        assert data["status"] == "ok"
        assert data["llm_has_api_key"] is True
        assert data["preview_translation"] is True
        assert data["preview_translation_segments"] >= 1
        assert "static" not in data

        root = client.get("/")
        assert root.status_code == 200
        assert "SubtitleDock" in root.text
        assert "no-store" in root.headers["cache-control"]
        assert client.get("/static/app.js").headers["cache-control"].startswith("no-cache")

        options = json.dumps({"target_lang": "zh", "source_lang": "zh", "mux": True})
        response = client.post(
            "/api/jobs/upload",
            files=[("files", ("测试 视频.mp4", b"fake video bytes", "video/mp4"))],
            data={"options": options},
        )
        assert response.status_code == 200, response.text
        jobs = response.json()["jobs"]
        assert len(jobs) == 1
        job_id = jobs[0]["id"]
        finished = _wait_job(client, job_id)
        assert finished["status"] == "done", finished
        assert finished["progress"] == 100.0
        assert finished["params"]["target_lang"] == "zh"
        assert finished["warnings"] == ["提示"]
        assert finished["latest_source_text"] == "live source"
        assert finished["latest_translation_text"] == "live translation"
        assert finished["latest_start"] == 12.5
        assert finished["latest_end"] == 15.0
        assert finished["preview_lines"]["source"] == [
            {"text": "live source", "start": 12.5, "end": 15.0}
        ]
        assert finished["preview_lines"]["translation"] == [
            {"text": "live translation", "start": 12.5, "end": 15.0}
        ]
        assert finished["stage_started_at"]
        assert finished["waiting_for"] is None
        assert finished["llm_prompt_tokens"] == 120
        assert finished["llm_completion_tokens"] == 30
        assert finished["llm_total_tokens"] == 150
        assert finished["llm_cached_tokens"] == 80
        assert finished["llm_requests"] == 2
        kinds = {artifact["kind"] for artifact in finished["artifacts"]}
        assert kinds == {"subtitle", "video"}
        subtitle = next(a for a in finished["artifacts"] if a["kind"] == "subtitle")
        download = client.get(subtitle["url"])
        assert download.status_code == 200
        assert "你好" in download.content.decode("utf-8")
        video = next(a for a in finished["artifacts"] if a["kind"] == "video")
        assert client.get(video["url"]).content == b"fake-mp4-data"

        listing = client.get("/api/jobs?limit=10").json()
        assert listing[0]["id"] == job_id
        # The uploaded source copy is removed once the job reaches a terminal
        # state; generated artifacts stay downloadable from data/output.
        assert not list(settings.uploads_dir.rglob("*.mp4"))
        assert not any(settings.uploads_dir.iterdir())


def test_upload_rejects_bad_extension_and_cleans_up(settings):
    settings.ensure_dirs()
    with _client(settings) as client:
        response = client.post(
            "/api/jobs/upload",
            files=[("files", ("evil.exe", b"x", "application/octet-stream"))],
            data={"options": "{}"},
        )
        assert response.status_code == 400
        assert list(settings.uploads_dir.iterdir()) == []
        assert not any(settings.uploads_dir.rglob("*.exe"))


def test_inbox_hides_completed_sidecar_job_until_output_is_gone(settings):
    settings.ensure_dirs()
    video = settings.inbox_dir / "done.mp4"
    video.write_bytes(b"done video")

    def sidecar_runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        text = "1\n00:00:00,000 --> 00:00:01,000\n你好\n"
        sidecar = input_path.parent / "done.zh.srt"
        sidecar.write_text(text, encoding="utf-8")
        artifact = output_dir / "done.zh.srt"
        artifact.write_text(text, encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("done.zh.srt", "subtitle", artifact.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=sidecar_runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        assert [item["name"] for item in client.get("/api/inbox").json()] == ["done.mp4"]
        job_id = client.post(
            "/api/jobs",
            json={
                "filename": "done.mp4",
                "options": {"target_lang": "zh", "source_lang": "ja", "output_mode": "sidecar"},
            },
        ).json()["id"]
        assert _wait_job(client, job_id)["status"] == "done"
        assert client.get("/api/inbox").json() == []

        # If the produced subtitle disappears, the video becomes processable again.
        (settings.inbox_dir / "done.zh.srt").unlink()
        assert [item["name"] for item in client.get("/api/inbox").json()] == ["done.mp4"]


def test_inbox_submission_and_path_validation(settings):
    settings.ensure_dirs()
    sample = settings.inbox_dir / "inbox video.mp4"
    sample.write_bytes(b"inbox video bytes")
    with _client(settings) as client:
        inbox = client.get("/api/inbox")
        assert inbox.status_code == 200
        names = [item["name"] for item in inbox.json()]
        assert "inbox video.mp4" in names

        response = client.post(
            "/api/jobs",
            json={
                "filename": "inbox video.mp4",
                "options": {"target_lang": "en", "source_lang": "zh", "mux": True},
            },
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["id"]
        finished = _wait_job(client, job_id)
        assert finished["status"] == "done"
        assert {a["kind"] for a in finished["artifacts"]} == {"subtitle", "video"}
        # A completed job whose output is still valid stays hidden from the
        # candidate list instead of reappearing once it leaves the queue.
        assert "inbox video.mp4" not in [item["name"] for item in client.get("/api/inbox").json()]
        # Deleting the completed record makes the source video a candidate again.
        assert client.delete(f"/api/jobs/{job_id}").status_code == 200
        remaining_names = [item["name"] for item in client.get("/api/inbox").json()]
        assert "inbox video.mp4" in remaining_names

        bad = client.post(
            "/api/jobs",
            json={"filename": "../inbox video.mp4", "options": {}},
        )
        assert bad.status_code == 400
        missing = client.post(
            "/api/jobs",
            json={"filename": "missing.mp4", "options": {}},
        )
        assert missing.status_code == 404


def test_missing_job_and_artifact_return_404(settings):
    settings.ensure_dirs()
    with _client(settings) as client:
        assert client.get("/api/jobs/nope").status_code == 404
        assert client.get("/api/jobs/nope/artifacts/whatever.srt").status_code == 404


def test_recursive_batch_and_nested_paths(settings):
    settings.ensure_dirs()
    nested = settings.inbox_dir / "folder A" / "sub"
    nested.mkdir(parents=True)
    (nested / "video one.mp4").write_bytes(b"video")
    (settings.inbox_dir / "folder A" / "video two.MKV").write_bytes(b"video")
    (settings.inbox_dir / "folder A" / "notes.txt").write_text("ignore", encoding="utf-8")
    hidden = settings.inbox_dir / ".hidden"
    hidden.mkdir()
    (hidden / "hidden.mp4").write_bytes(b"video")

    with _client(settings) as client:
        response = client.post(
            "/api/jobs/batch",
            json={
                "options": {
                    "target_lang": "en",
                    "source_lang": "en",
                    "output_mode": "sidecar",
                    "mux": True,
                },
                "recursive": True,
                "limit": 10,
            },
        )
        assert response.status_code == 200, response.text
        jobs = response.json()["jobs"]
        names = {job["input_name"] for job in jobs}
        assert names == {"folder A/sub/video one.mp4", "folder A/video two.MKV"}
        for job in jobs:
            finished = _wait_job(client, job["id"])
            assert finished["status"] == "done"
            assert finished["params"]["output_mode"] == "sidecar"

        nested_response = client.post(
            "/api/jobs",
            json={
                "filename": "folder A/sub/video one.mp4",
                "options": {"target_lang": "en", "source_lang": "en"},
            },
        )
        assert nested_response.status_code == 200, nested_response.text
        assert nested_response.json()["input_name"] == "folder A/sub/video one.mp4"
        assert _wait_job(client, nested_response.json()["id"])["status"] == "done"

        too_many = client.post(
            "/api/jobs/batch",
            json={"options": {}, "recursive": True, "limit": 1},
        )
        assert too_many.status_code == 413


def test_explicit_source_and_target_languages(settings):
    settings.ensure_dirs()
    (settings.inbox_dir / "multi.mp4").write_bytes(b"video")
    with _client(settings) as client:
        response = client.post(
            "/api/jobs",
            json={
                "filename": "multi.mp4",
                "options": {
                    "source_lang": "ja",
                    "target_lang": "ko",
                    "mux": False,
                },
            },
        )
        assert response.status_code == 200, response.text
        job = _wait_job(client, response.json()["id"])
        assert job["status"] == "done"
        assert job["params"]["source_lang"] == "ja"
        assert job["params"]["target_lang"] == "ko"

        invalid = client.post(
            "/api/jobs",
            json={
                "filename": "multi.mp4",
                "options": {"source_lang": "xx", "target_lang": "zh"},
            },
        )
        assert invalid.status_code == 422


def test_cancel_all_rejects_deleting_active_job(settings):
    import threading

    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    started = threading.Event()
    release = threading.Event()

    def slow_runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        report(Stage.TRANSCRIBING, 30.0, latest_source_text="Hello", latest_start=0.0, latest_end=1.0)
        started.set()
        while not release.is_set():
            check_cancel()
            time.sleep(0.01)
        raise AssertionError("cancel should have been requested")

    (settings.inbox_dir / "busy.mp4").write_bytes(b"x")
    manager = JobManager(settings, runner=slow_runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        first = client.post(
            "/api/jobs", json={"filename": "busy.mp4", "options": {"source_lang": "en"}}
        )
        assert first.status_code == 200
        first_id = first.json()["id"]
        assert started.wait(3.0)
        second = client.post("/api/jobs", json={"filename": "busy.mp4", "options": {}})
        second_id = second.json()["id"]

        refused = client.delete(f"/api/jobs/{first_id}")
        assert refused.status_code == 409
        assert "停止" in refused.json()["detail"]

        cancel_all = client.post("/api/jobs/cancel-all")
        assert cancel_all.status_code == 200
        body = cancel_all.json()
        assert body["canceled"] == 2
        assert set(body["ids"]) == {first_id, second_id}

        assert _wait_job(client, first_id)["status"] == "canceled"
        assert _wait_job(client, second_id)["status"] == "canceled"

        removed = client.delete(f"/api/jobs/{second_id}")
        assert removed.status_code == 200
        assert client.get(f"/api/jobs/{second_id}").status_code == 404
        assert client.delete(f"/api/jobs/{second_id}").status_code == 404


def test_inbox_hides_active_jobs_until_they_leave_the_queue(settings):
    import threading

    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    started = threading.Event()

    def blocking_runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        report(Stage.TRANSCRIBING, 30.0)
        started.set()
        while True:
            check_cancel()
            time.sleep(0.01)

    (settings.inbox_dir / "first.mp4").write_bytes(b"first")
    (settings.inbox_dir / "second.mp4").write_bytes(b"second")
    manager = JobManager(settings, runner=blocking_runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        before = {item["name"] for item in client.get("/api/inbox").json()}
        assert before == {"first.mp4", "second.mp4"}

        first = client.post("/api/jobs", json={"filename": "first.mp4", "options": {}})
        assert first.status_code == 200, first.text
        first_id = first.json()["id"]
        assert started.wait(3.0)
        second = client.post("/api/jobs", json={"filename": "second.mp4", "options": {}})
        assert second.status_code == 200, second.text
        second_id = second.json()["id"]

        # Both the running and the queued video are hidden from the inbox.
        assert client.get("/api/inbox").json() == []

        assert client.post("/api/jobs/cancel-all").status_code == 200
        assert _wait_job(client, first_id)["status"] == "canceled"
        assert _wait_job(client, second_id)["status"] == "canceled"

        # Leaving the queue (even as canceled) makes the candidates visible again.
        after = {item["name"] for item in client.get("/api/inbox").json()}
        assert after == {"first.mp4", "second.mp4"}

        # Deleting the records keeps them listed.
        assert client.delete(f"/api/jobs/{first_id}").status_code == 200
        assert client.delete(f"/api/jobs/{second_id}").status_code == 200
        remaining = {item["name"] for item in client.get("/api/inbox").json()}
        assert remaining == {"first.mp4", "second.mp4"}


def test_running_job_first_and_queued_job_can_move_to_top(settings):
    import threading

    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    started = threading.Event()
    release = threading.Event()
    starts: list[str] = []

    def slow_runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        starts.append(input_path.name)
        report(Stage.TRANSCRIBING, 30.0)
        started.set()
        while not release.is_set():
            check_cancel()
            time.sleep(0.01)
        raise AssertionError("cancel should have been requested")

    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (settings.inbox_dir / name).write_bytes(name.encode())
    manager = JobManager(settings, runner=slow_runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        first = client.post("/api/jobs", json={"filename": "a.mp4", "options": {}})
        assert first.status_code == 200, first.text
        first_id = first.json()["id"]
        assert started.wait(3.0)

        second_id = client.post(
            "/api/jobs", json={"filename": "b.mp4", "options": {}}
        ).json()["id"]
        third_id = client.post(
            "/api/jobs", json={"filename": "c.mp4", "options": {}}
        ).json()["id"]

        jobs = client.get("/api/jobs").json()
        assert [job["id"] for job in jobs] == [first_id, second_id, third_id]
        assert jobs[0]["status"] == "running"
        assert jobs[0]["queue_position"] is None
        assert [job["queue_position"] for job in jobs[1:]] == [1, 2]

        moved = client.post(f"/api/jobs/{third_id}/move-to-top")
        assert moved.status_code == 200, moved.text
        assert moved.json()["queue_position"] == 1
        jobs = client.get("/api/jobs").json()
        assert [job["id"] for job in jobs] == [first_id, third_id, second_id]
        assert [job["queue_position"] for job in jobs[1:]] == [1, 2]

        again = client.post(f"/api/jobs/{third_id}/move-to-top")
        assert again.status_code == 200
        assert again.json()["queue_position"] == 1
        assert client.post(f"/api/jobs/{first_id}/move-to-top").status_code == 409
        assert client.post("/api/jobs/missing/move-to-top").status_code == 404

        # Cancel the running job: the promoted job must be picked up next.
        assert client.post(f"/api/jobs/{first_id}/cancel").status_code == 200
        assert _wait_job(client, first_id)["status"] == "canceled"
        deadline = time.time() + 4.0
        while time.time() < deadline and (len(starts) < 2 or starts[-1] != "c.mp4"):
            time.sleep(0.02)
        assert starts == ["a.mp4", "c.mp4"]
        jobs = client.get("/api/jobs").json()
        assert [(job["id"], job["status"]) for job in jobs] == [
            (third_id, "running"),
            (second_id, "queued"),
            (first_id, "canceled"),
        ]
        assert jobs[1]["queue_position"] == 1
        assert jobs[2]["queue_position"] is None

        # Canceled queued jobs disappear from waiting positions immediately.
        assert client.post(f"/api/jobs/{second_id}/cancel").status_code == 200
        jobs = client.get("/api/jobs").json()
        assert [(job["id"], job["queue_position"]) for job in jobs] == [
            (third_id, None),
            (second_id, None),
            (first_id, None),
        ]

        assert client.post("/api/jobs/cancel-all").status_code == 200
        assert _wait_job(client, third_id)["status"] == "canceled"


def test_running_jobs_sorted_by_progress_desc(settings):
    import threading

    settings.ensure_dirs()
    settings.max_concurrent_jobs = 2
    progress = {"high.mp4": 62.5, "low.mp4": 18.0}
    started: list[str] = []
    lock = threading.Lock()
    both = threading.Event()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        # Report a stage past ASR so both jobs can run at once without
        # competing for the serialized speech-recognition slot.
        report(Stage.TRANSLATING, progress[input_path.name])
        with lock:
            started.append(input_path.name)
            if len(started) >= 2:
                both.set()
        while True:
            check_cancel()
            time.sleep(0.01)

    for name in progress:
        (settings.inbox_dir / name).write_bytes(name.encode())
    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        # Submit the higher-progress job first and the lower-progress job
        # second, so creation order alone would put the low one on top.
        high_id = client.post(
            "/api/jobs", json={"filename": "high.mp4", "options": {}}
        ).json()["id"]
        low_id = client.post(
            "/api/jobs", json={"filename": "low.mp4", "options": {}}
        ).json()["id"]
        assert both.wait(4.0)

        jobs = client.get("/api/jobs").json()
        assert [(job["input_name"], job["status"]) for job in jobs[:2]] == [
            ("high.mp4", "running"),
            ("low.mp4", "running"),
        ]
        assert [job["progress"] for job in jobs[:2]] == [62.5, 18.0]

        assert client.post("/api/jobs/cancel-all").status_code == 200
        for job_id in (high_id, low_id):
            assert _wait_job(client, job_id)["status"] == "canceled"


def test_skip_job_returns_video_to_inbox_marked_skipped(settings):
    import threading

    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    started_a = threading.Event()
    started_c = threading.Event()
    starts: list[str] = []

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        name = input_path.name
        starts.append(name)
        report(Stage.TRANSCRIBING, 25.0)
        if name == "a.mp4":
            started_a.set()
        if name == "c.mp4":
            started_c.set()
        while True:
            check_cancel()
            time.sleep(0.01)

    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (settings.inbox_dir / name).write_bytes(b"x")
    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        a_id = client.post(
            "/api/jobs", json={"filename": "a.mp4", "options": {}}
        ).json()["id"]
        assert started_a.wait(3.0)
        b_id = client.post(
            "/api/jobs", json={"filename": "b.mp4", "options": {}}
        ).json()["id"]

        # Skipping a queued job is immediate and returns its video to the inbox
        # with an explicit skipped marker while the running job stays hidden.
        skipped = client.post(f"/api/jobs/{b_id}/skip")
        assert skipped.status_code == 200, skipped.text
        assert skipped.json()["status"] == "skipped"
        assert skipped.json()["stage"] == "skipped"
        inbox = {item["name"]: item for item in client.get("/api/inbox").json()}
        assert "a.mp4" not in inbox
        assert inbox["b.mp4"]["skipped"] is True
        assert inbox["c.mp4"]["skipped"] is False

        # Skipping a running job stops it cooperatively and lets the next queued
        # job start; the interrupted video returns to the inbox marked skipped.
        c_id = client.post(
            "/api/jobs", json={"filename": "c.mp4", "options": {}}
        ).json()["id"]
        assert client.get(f"/api/jobs/{c_id}").json()["queue_position"] == 1
        assert client.post(f"/api/jobs/{a_id}/skip").status_code == 200
        finished_a = _wait_job(client, a_id)
        assert finished_a["status"] == "skipped"
        assert finished_a["finished_at"]
        assert started_c.wait(4.0)
        assert starts == ["a.mp4", "c.mp4"]
        inbox = {item["name"]: item for item in client.get("/api/inbox").json()}
        assert inbox["a.mp4"]["skipped"] is True
        assert "c.mp4" not in inbox

        assert client.post(f"/api/jobs/{a_id}/skip").status_code == 409
        assert client.post("/api/jobs/missing/skip").status_code == 404

        cleared = client.post("/api/jobs/clear-skipped")
        assert cleared.status_code == 200
        assert cleared.json()["deleted"] == 2
        inbox = {item["name"]: item for item in client.get("/api/inbox").json()}
        assert inbox["a.mp4"]["skipped"] is False
        assert inbox["b.mp4"]["skipped"] is False
        assert client.get(f"/api/jobs/{a_id}").status_code == 404

        assert client.post(f"/api/jobs/{c_id}/skip").status_code == 200
        assert _wait_job(client, c_id)["status"] == "skipped"


def test_clear_failed_endpoint(settings):
    from subtitledock.errors import PipelineError
    settings.ensure_dirs()
    (settings.inbox_dir / "bad.mp4").write_bytes(b"x")

    def failing_runner(*args, **kwargs):
        raise PipelineError("识别失败")

    manager = JobManager(settings, runner=failing_runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        for _ in range(2):
            response = client.post("/api/jobs", json={"filename": "bad.mp4", "options": {}})
            assert response.status_code == 200
            assert _wait_job(client, response.json()["id"])["status"] == "failed"

        cleared = client.post("/api/jobs/clear-failed")
        assert cleared.status_code == 200
        assert cleared.json()["deleted"] == 2
        assert client.get("/api/jobs").json() == []


class _FakeMounter:
    def __init__(self, required: bool = True, settings=None):
        self.required = required
        self.host = "192.168.1.10" if required else ""
        self.unc = "//192.168.1.10/share/--NOT YET" if required else ""
        self.share_root = "//192.168.1.10/share" if required else ""
        self.vers = "3.0" if required else ""
        self.inbox_relative = "--NOT YET" if required else ""
        self.inbox_exists = True
        self._inbox_dir = settings.inbox_dir if settings is not None else None
        self.mounted_state = False
        self.calls: list[tuple] = []

    def mounted(self) -> bool:
        return self.mounted_state

    def set_host(self, host):
        self.host = host

    def inbox_path(self):
        return self._inbox_dir

    @property
    def selected_subpath(self):
        return self.inbox_relative

    def mount(self, username, password, domain="", vers=None):
        from subtitledock.nas import NasError

        self.calls.append((username, password, domain, vers))
        if password != "good":
            raise NasError("用户名或密码错误，或该账号没有访问该共享的权限。")
        self.mounted_state = True


def test_nas_login_gate_and_unlock(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    (settings.inbox_dir / "sample.mp4").write_bytes(b"x")
    mounter = _FakeMounter(settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        status = client.get("/api/nas/status").json()
        assert status["required"] is True
        assert status["mounted"] is False
        assert status["unc"].startswith("//192.168.1.10")
        assert client.get("/api/health").status_code == 200
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/api/jobs").status_code == 423
        assert client.get("/api/inbox").status_code == 423
        blocked = client.post("/api/jobs", json={"filename": "sample.mp4", "options": {}})
        assert blocked.status_code == 423
        assert manager.nas_ready is False

        bad = client.post("/api/nas/mount", json={"username": "alice", "password": "wrong"})
        assert bad.status_code == 400
        assert "用户名或密码错误" in bad.json()["detail"]
        assert "wrong" not in bad.text
        assert client.get("/api/jobs").status_code == 423
        assert manager.nas_ready is False

        malformed = client.post(
            "/api/nas/mount", json={"username": 123, "password": "topsecret"}
        )
        assert malformed.status_code == 400
        assert "topsecret" not in malformed.text

        ok = client.post(
            "/api/nas/mount",
            json={"username": "alice", "password": "good", "domain": "WORKGROUP", "vers": "2.1"},
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["mounted"] is True
        assert mounter.calls[-1] == ("alice", "good", "WORKGROUP", "2.1")
        assert client.get("/api/nas/status").json()["mounted"] is True
        assert manager.nas_ready is True
        assert client.get("/api/jobs").status_code == 200

        queued = client.post("/api/jobs", json={"filename": "sample.mp4", "options": {}})
        assert queued.status_code == 200, queued.text
        done = _wait_job(client, queued.json()["id"])
        assert done["status"] == "done"


class _RememberMounter(_FakeMounter):
    """Fake mounter with the optional encrypted-credential capability."""

    remember_supported = True

    def __init__(self, required: bool = True, settings=None, saved=None):
        super().__init__(required=required, settings=settings)
        self.saved = dict(saved) if saved else None
        self.auto_mounting = False
        self.auto_mount_error = ""

    @property
    def remembered(self) -> bool:
        return bool(self.saved)

    def has_saved_credentials(self) -> bool:
        return self.remembered

    def save_credentials(self, username, password, domain="", vers=None) -> bool:
        self.saved = {
            "username": username,
            "password": password,
            "domain": domain,
            "vers": vers,
        }
        return True

    def clear_credentials(self) -> bool:
        existed = bool(self.saved)
        self.saved = None
        return existed

    def auto_mount(self):
        if not self.saved:
            return False, None
        from subtitledock.nas import NasError

        try:
            self.mount(
                self.saved["username"],
                self.saved["password"],
                self.saved.get("domain", ""),
                self.saved.get("vers"),
            )
            self.auto_mount_error = ""
            return True, None
        except NasError as exc:
            self.auto_mount_error = str(exc)
            return False, self.auto_mount_error


def test_nas_remember_and_forget_credentials(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    (settings.inbox_dir / "sample.mp4").write_bytes(b"x")
    mounter = _RememberMounter(settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        status = client.get("/api/nas/status").json()
        assert status["remember_supported"] is True
        assert status["remembered"] is False

        ok = client.post(
            "/api/nas/mount",
            json={
                "username": "alice",
                "password": "good",
                "domain": "WORKGROUP",
                "vers": "2.1",
                "remember": True,
            },
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["mounted"] is True
        assert ok.json()["remembered"] is True
        assert mounter.saved == {
            "username": "alice",
            "password": "good",
            "domain": "WORKGROUP",
            "vers": "2.1",
        }
        assert client.get("/api/nas/status").json()["remembered"] is True

        forgot = client.post("/api/nas/forget")
        assert forgot.status_code == 200, forgot.text
        assert forgot.json() == {"cleared": True, "remembered": False}
        assert mounter.saved is None
        assert client.get("/api/nas/status").json()["remembered"] is False

    # Logging in with the checkbox unchecked clears a previously saved password.
    fresh = _RememberMounter(settings=settings)
    manager2 = JobManager(settings, runner=_runner)
    app2 = create_app(settings=settings, manager=manager2, mounter=fresh)
    with TestClient(app2) as client:
        fresh.saved = {
            "username": "old",
            "password": "good",
            "domain": "",
            "vers": "3.0",
        }
        ok = client.post(
            "/api/nas/mount",
            json={"username": "alice", "password": "good", "remember": False},
        )
        assert ok.status_code == 200, ok.text
        assert fresh.saved is None


def test_nas_rejects_remember_when_unsupported(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    mounter = _FakeMounter(settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        refused = client.post(
            "/api/nas/mount",
            json={"username": "alice", "password": "good", "remember": True},
        )
        assert refused.status_code == 400
        assert client.get("/api/nas/status").json()["remembered"] is False


def test_nas_auto_mounts_saved_credentials_on_startup(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    mounter = _RememberMounter(
        settings=settings,
        saved={
            "username": "alice",
            "password": "good",
            "domain": "WORKGROUP",
            "vers": "3.0",
        },
    )
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        status = None
        deadline = time.time() + 5.0
        while time.time() < deadline:
            status = client.get("/api/nas/status").json()
            if status["mounted"] and manager.nas_ready:
                break
            time.sleep(0.02)
        assert status is not None and status["mounted"] is True
        assert status["remembered"] is True
        assert status["auto_mount_error"] == ""
        assert manager.nas_ready is True
        assert mounter.calls[-1] == ("alice", "good", "WORKGROUP", "3.0")
        assert client.get("/api/jobs").status_code == 200


def test_nas_not_configured_has_no_login_gate(settings):
    settings.ensure_dirs()
    settings.nas_unc = ""
    mounter = _FakeMounter(required=False, settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        assert client.get("/api/nas/status").json() == {
            "required": False,
            "mounted": False,
            "unc": "",
            "host": "",
            "share_root": "",
            "vers": "",
            "inbox_relative": "",
            "inbox_exists": True,
            "remember_supported": False,
            "remembered": False,
            "auto_mounting": False,
            "auto_mount_error": "",
        }
        assert client.post("/api/nas/forget").json() == {
            "cleared": False,
            "remembered": False,
        }
        assert manager.nas_ready is True
        assert client.get("/api/jobs").status_code == 200
        refused = client.post("/api/nas/mount", json={"username": "a", "password": "b"})
        assert refused.status_code == 400
        assert "未配置" in refused.json()["detail"]


class _FakeMounter:
    def __init__(self, required: bool = True, settings=None):
        self.required = required
        self.host = "192.168.1.10" if required else ""
        self.unc = "//192.168.1.10/share/--NOT YET" if required else ""
        self.share_root = "//192.168.1.10/share" if required else ""
        self.vers = "3.0" if required else ""
        self.inbox_relative = "--NOT YET" if required else ""
        self.inbox_exists = True
        self._inbox_dir = settings.inbox_dir if settings is not None else None
        self.mounted_state = False
        self.calls: list[tuple] = []

    def mounted(self) -> bool:
        return self.mounted_state

    def set_host(self, host):
        self.host = host

    def inbox_path(self):
        return self._inbox_dir

    @property
    def selected_subpath(self):
        return self.inbox_relative

    def mount(self, username, password, domain="", vers=None):
        from subtitledock.nas import NasError

        self.calls.append((username, password, domain, vers))
        if password != "good":
            raise NasError("用户名或密码错误，或该账号没有访问该共享的权限。")
        self.mounted_state = True


def test_nas_login_gate_and_unlock(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    (settings.inbox_dir / "sample.mp4").write_bytes(b"x")
    mounter = _FakeMounter(settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        status = client.get("/api/nas/status").json()
        assert status["required"] is True
        assert status["mounted"] is False
        assert status["unc"].startswith("//192.168.1.10")
        assert client.get("/api/health").status_code == 200
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/api/jobs").status_code == 423
        assert client.get("/api/inbox").status_code == 423
        blocked = client.post("/api/jobs", json={"filename": "sample.mp4", "options": {}})
        assert blocked.status_code == 423
        assert manager.nas_ready is False

        bad = client.post("/api/nas/mount", json={"username": "alice", "password": "wrong"})
        assert bad.status_code == 400
        assert "用户名或密码错误" in bad.json()["detail"]
        assert "wrong" not in bad.text
        assert client.get("/api/jobs").status_code == 423
        assert manager.nas_ready is False

        malformed = client.post(
            "/api/nas/mount", json={"username": 123, "password": "topsecret"}
        )
        assert malformed.status_code == 400
        assert "topsecret" not in malformed.text

        ok = client.post(
            "/api/nas/mount",
            json={"username": "alice", "password": "good", "domain": "WORKGROUP", "vers": "2.1"},
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["mounted"] is True
        assert mounter.calls[-1] == ("alice", "good", "WORKGROUP", "2.1")
        assert client.get("/api/nas/status").json()["mounted"] is True
        assert manager.nas_ready is True
        assert client.get("/api/jobs").status_code == 200

        queued = client.post("/api/jobs", json={"filename": "sample.mp4", "options": {}})
        assert queued.status_code == 200, queued.text
        done = _wait_job(client, queued.json()["id"])
        assert done["status"] == "done"


def test_nas_not_configured_has_no_login_gate(settings):
    settings.ensure_dirs()
    settings.nas_unc = ""
    mounter = _FakeMounter(required=False, settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        assert client.get("/api/nas/status").json() == {
            "required": False,
            "mounted": False,
            "unc": "",
            "host": "",
            "share_root": "",
            "vers": "",
            "inbox_relative": "",
            "inbox_exists": True,
            "remember_supported": False,
            "remembered": False,
            "auto_mounting": False,
            "auto_mount_error": "",
        }
        assert client.post("/api/nas/forget").json() == {
            "cleared": False,
            "remembered": False,
        }
        assert manager.nas_ready is True
        assert client.get("/api/jobs").status_code == 200
        refused = client.post("/api/nas/mount", json={"username": "a", "password": "b"})
        assert refused.status_code == 400
        assert "未配置" in refused.json()["detail"]


def test_inbox_mode_local_skips_nas_gate_even_with_nas_unc(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    settings.inbox_mode = "local"
    mounter = _FakeMounter(required=False, settings=settings)
    manager = JobManager(settings, runner=_runner)
    with TestClient(create_app(settings=settings, manager=manager, mounter=mounter)) as client:
        assert manager.nas_ready is True
        assert client.get("/api/nas/status").json()["required"] is False
        assert client.get("/api/jobs").status_code == 200


def test_cancel_and_delete_work_while_nas_locked(settings):
    from subtitledock.schemas import JobParams

    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    (settings.inbox_dir / "sample.mp4").write_bytes(b"x")
    mounter = _FakeMounter(settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        record = manager.submit(
            JobParams(), settings.inbox_dir / "sample.mp4", "sample.mp4"
        )
        assert client.get(f"/api/jobs/{record.id}").status_code == 423
        cancelled = client.post(f"/api/jobs/{record.id}/cancel")
        assert cancelled.status_code == 200, cancelled.text
        assert cancelled.json()["status"] == "canceled"
        removed = client.delete(f"/api/jobs/{record.id}")
        assert removed.status_code == 200, removed.text
        assert manager.nas_ready is False


@requires_ffmpeg
def test_inbox_lists_video_duration(settings, sample_video):
    settings.ensure_dirs()
    shutil.copyfile(sample_video, settings.inbox_dir / "sample video.mp4")
    manager = JobManager(settings, runner=_runner)
    with TestClient(create_app(settings=settings, manager=manager)) as client:
        inbox = client.get("/api/inbox")
        assert inbox.status_code == 200
        data = inbox.json()
        assert len(data) == 1
        assert data[0]["name"] == "sample video.mp4"
        # Listing never probes over SMB: duration is filled in on demand.
        assert data[0]["duration"] is None
        assert data[0]["duration_pending"] is True
        probed = client.get("/api/inbox/duration", params={"name": "sample video.mp4"})
        assert probed.status_code == 200, probed.text
        assert probed.json()["duration_pending"] is False
        assert probed.json()["duration"] is not None
        assert 1.5 < probed.json()["duration"] < 2.5
        refreshed = client.get("/api/inbox").json()
        assert refreshed[0]["duration_pending"] is False
        assert 1.5 < refreshed[0]["duration"] < 2.5
        missing = client.get("/api/inbox/duration", params={"name": "missing.mp4"})
        assert missing.status_code == 404
        invalid = client.get("/api/inbox/duration", params={"name": "../sample.mp4"})
        assert invalid.status_code == 400


def test_batch_skips_processed_videos_and_can_be_forced(settings):
    from pathlib import Path

    from subtitledock.types import Artifact, PipelineResult

    settings.ensure_dirs()
    video = settings.inbox_dir / "done.mp4"
    video.write_bytes(b"video-data")
    calls: list[tuple[str, str]] = []

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        calls.append((Path(input_path).name, params.target_lang))
        stem = Path(input_path).stem
        srt = output_dir / f"{stem}.{params.target_lang}.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")
        sidecar = Path(input_path).parent / f"{stem}.{params.target_lang}.srt"
        sidecar.write_text(srt.read_text(encoding="utf-8"), encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact(srt.name, "subtitle", srt.stat().st_size)],
            warnings=[],
            detected_language="en",
            translated=False,
            output_mode_actual="sidecar",
        )

    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    options = {"target_lang": "en", "source_lang": "en", "output_mode": "sidecar"}
    with TestClient(app) as client:
        first = client.post("/api/jobs/batch", json={"options": options})
        assert first.status_code == 200, first.text
        first_data = first.json()
        assert len(first_data["jobs"]) == 1
        assert first_data["skipped"] == []
        assert _wait_job(client, first_data["jobs"][0]["id"])["status"] == "done"
        assert len(calls) == 1

        second = client.post("/api/jobs/batch", json={"options": options})
        assert second.status_code == 200, second.text
        second_data = second.json()
        assert second_data["jobs"] == []
        assert second_data["skipped"] == [{"name": "done.mp4", "reason": "done"}]
        assert len(calls) == 1

        forced = client.post(
            "/api/jobs/batch", json={"options": options, "skip_processed": False}
        )
        assert forced.status_code == 200, forced.text
        forced_data = forced.json()
        assert forced_data["jobs"] == []
        assert forced_data["skipped"] == [{"name": "done.mp4", "reason": "existing"}]

        forced = client.post(
            "/api/jobs/batch",
            json={"options": options, "skip_processed": False, "confirm_existing": True},
        )
        assert forced.status_code == 200, forced.text
        forced_data = forced.json()
        assert len(forced_data["jobs"]) == 1
        assert forced_data["skipped"] == []
        assert _wait_job(client, forced_data["jobs"][0]["id"])["status"] == "done"
        assert len(calls) == 2

        changed = dict(options, target_lang="ja")
        other = client.post("/api/jobs/batch", json={"options": changed})
        assert other.status_code == 200, other.text
        assert len(other.json()["jobs"]) == 1
        assert other.json()["skipped"] == []
        assert _wait_job(client, other.json()["jobs"][0]["id"])["status"] == "done"
        assert len(calls) == 3


def test_single_submit_skips_existing_target_subtitle_until_confirmed(settings):
    settings.ensure_dirs()
    video = settings.inbox_dir / "existing.mp4"
    video.write_bytes(b"video")
    (settings.inbox_dir / "existing.zh.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8"
    )
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        blocked = client.post(
            "/api/jobs",
            json={
                "filename": "existing.mp4",
                "options": {"target_lang": "zh", "source_lang": "en"},
            },
        )
        assert blocked.status_code == 409
        body = blocked.json()
        assert body["code"] == "existing_subtitle"
        assert "existing.zh.srt" in body["detail"]
        assert client.get("/api/jobs").json() == []

        # A different target language is not blocked by the zh sidecar.
        other = client.post(
            "/api/jobs",
            json={
                "filename": "existing.mp4",
                "options": {"target_lang": "ja", "source_lang": "en"},
            },
        )
        assert other.status_code == 200, other.text
        assert _wait_job(client, other.json()["id"])["status"] == "done"

        accepted = client.post(
            "/api/jobs",
            json={
                "filename": "existing.mp4",
                "options": {"target_lang": "zh", "source_lang": "en"},
                "confirm_existing": True,
            },
        )
        assert accepted.status_code == 200, accepted.text
        assert _wait_job(client, accepted.json()["id"])["status"] == "done"


@requires_ffmpeg
def test_upload_embedded_target_subtitle_requires_confirmation(
    settings, sample_video, tmp_path
):
    from subtitledock.media import EmbedSubtitleTrack, mux_subtitles_into_mp4, probe_media

    settings.ensure_dirs()
    srt = tmp_path / "embedded.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    embedded = tmp_path / "embedded.mp4"
    info = probe_media(sample_video)
    mux_subtitles_into_mp4(
        sample_video,
        [EmbedSubtitleTrack(srt, "zh", "translation", "译文 · 简体中文", True)],
        embedded,
        info,
    )
    payload = embedded.read_bytes()
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager)
    options = json.dumps({"target_lang": "zh", "source_lang": "en"})
    with TestClient(app) as client:
        blocked = client.post(
            "/api/jobs/upload",
            files=[("files", ("embedded.mp4", payload, "video/mp4"))],
            data={"options": options},
        )
        assert blocked.status_code == 409
        body = blocked.json()
        assert body["code"] == "existing_subtitle"
        assert "内嵌字幕轨" in body["detail"]
        assert not list(settings.uploads_dir.rglob("*.mp4"))

        accepted = client.post(
            "/api/jobs/upload",
            files=[("files", ("embedded.mp4", payload, "video/mp4"))],
            data={"options": options, "confirm_existing": "true"},
        )
        assert accepted.status_code == 200, accepted.text
        job_id = accepted.json()["jobs"][0]["id"]
        assert _wait_job(client, job_id)["status"] == "done"


def test_batch_skips_existing_target_subtitles_until_confirmed(settings):
    settings.ensure_dirs()
    (settings.inbox_dir / "with-sub.mp4").write_bytes(b"a")
    (settings.inbox_dir / "with-sub.zh.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8"
    )
    (settings.inbox_dir / "fresh.mp4").write_bytes(b"b")
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager)
    options = {"target_lang": "zh", "source_lang": "en"}
    with TestClient(app) as client:
        first = client.post("/api/jobs/batch", json={"options": options})
        assert first.status_code == 200, first.text
        data = first.json()
        assert [job["input_name"] for job in data["jobs"]] == ["fresh.mp4"]
        assert data["skipped"] == [{"name": "with-sub.mp4", "reason": "existing"}]
        assert _wait_job(client, data["jobs"][0]["id"])["status"] == "done"

        second = client.post(
            "/api/jobs/batch", json={"options": options, "confirm_existing": True}
        )
        assert second.status_code == 200, second.text
        data2 = second.json()
        assert [job["input_name"] for job in data2["jobs"]] == ["with-sub.mp4"]
        assert data2["skipped"] == [{"name": "fresh.mp4", "reason": "done"}]
        assert _wait_job(client, data2["jobs"][0]["id"])["status"] == "done"


def test_uploaded_video_replaced_locally_is_kept_in_outputs(settings):
    from pathlib import Path

    from subtitledock.types import PipelineResult

    settings.ensure_dirs()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        target = Path(input_path)
        target.write_bytes(b"replaced-upload-video")
        stat = target.stat()
        return PipelineResult(
            artifacts=[],
            warnings=[],
            detected_language="en",
            translated=False,
            output_mode_actual="replace",
            result_size=stat.st_size,
            result_mtime_ns=stat.st_mtime_ns,
        )

    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    options = json.dumps({"target_lang": "zh", "source_lang": "en", "output_mode": "replace"})
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs/upload",
            files=[("files", ("uploaded.mp4", b"original", "video/mp4"))],
            data={"options": options},
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["jobs"][0]["id"]
        finished = _wait_job(client, job_id)
        assert finished["status"] == "done", finished
        assert finished["output_mode_actual"] == "replace"
        video = next(a for a in finished["artifacts"] if a["kind"] == "video")
        download = client.get(video["url"])
        assert download.status_code == 200
        assert download.content == b"replaced-upload-video"
        assert not list(settings.uploads_dir.rglob("*.mp4"))


def test_clear_canceled_endpoint(settings):
    from subtitledock.schemas import JobParams, JobStatus

    settings.ensure_dirs()
    video = settings.inbox_dir / "canceled.mp4"
    video.write_bytes(b"x")
    manager = JobManager(settings, runner=_runner)
    manager.store.initialize()
    for _ in range(2):
        record = manager.submit(JobParams(), video, "canceled.mp4")
        manager.store.update(
            record.id, status=JobStatus.CANCELED, stage=Stage.CANCELED
        )
    with TestClient(create_app(settings=settings, manager=manager)) as client:
        assert len(client.get("/api/jobs").json()) == 2
        cleared = client.post("/api/jobs/clear-canceled")
        assert cleared.status_code == 200
        assert cleared.json()["deleted"] == 2
        assert client.get("/api/jobs").json() == []
        assert client.post("/api/jobs/clear-canceled").json()["deleted"] == 0


def test_patch_job_options_and_preview_only_edit(settings):
    settings.ensure_dirs()
    video = settings.inbox_dir / "editable.mp4"
    video.write_bytes(b"x")
    with _client(settings) as client:
        submitted = client.post(
            "/api/jobs",
            json={
                "filename": "editable.mp4",
                "options": {"target_lang": "zh", "source_lang": "en", "preview_translation": True},
            },
        )
        assert submitted.status_code == 200, submitted.text
        job_id = submitted.json()["id"]
        assert _wait_job(client, job_id)["status"] == "done"

        # Changing only preview translation on a finished job keeps it done.
        preview = client.patch(
            f"/api/jobs/{job_id}",
            json={"options": {"target_lang": "zh", "source_lang": "en", "preview_translation": False}},
        )
        assert preview.status_code == 200, preview.text
        assert preview.json()["status"] == "done"
        assert preview.json()["params"]["preview_translation"] is False

        # A real option change re-queues the finished job and runs it again.
        changed = client.patch(
            f"/api/jobs/{job_id}",
            json={"options": {"target_lang": "ja", "source_lang": "en", "output_mode": "sidecar"}},
        )
        assert changed.status_code == 200, changed.text
        assert changed.json()["params"]["target_lang"] == "ja"
        finished = _wait_job(client, job_id)
        assert finished["status"] == "done"
        assert finished["params"]["target_lang"] == "ja"

        missing = client.patch(
            "/api/jobs/nope", json={"options": {"target_lang": "ja"}}
        )
        assert missing.status_code == 404


def test_nas_folder_browser_and_inbox_selection(settings, tmp_path, monkeypatch):
    from subtitledock import nas as nas_mod
    from subtitledock.nas import NasMounter

    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    (settings.inbox_dir / "videos" / "batch").mkdir(parents=True)
    (settings.inbox_dir / "videos" / "batch" / "clip.mp4").write_bytes(b"x")
    (settings.inbox_dir / "videos" / "empty").mkdir()
    state_path = tmp_path / "nas_state.json"
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm", state_path=state_path)
    monkeypatch.setattr(nas_mod, "is_cifs_mounted", lambda path: True)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        root = client.get("/api/nas/dirs")
        assert root.status_code == 200, root.text
        root_data = root.json()
        assert root_data["path"] == ""
        assert root_data["parent"] is None
        assert [item["name"] for item in root_data["dirs"]] == ["videos"]

        videos = client.get("/api/nas/dirs?path=videos")
        assert videos.status_code == 200
        assert [item["path"] for item in videos.json()["dirs"]] == [
            "videos/batch",
            "videos/empty",
        ]
        assert videos.json()["parent"] == ""

        traversal = client.get("/api/nas/dirs?path=../secret")
        assert traversal.status_code == 400

        chosen = client.post("/api/nas/inbox", json={"path": "videos/batch"})
        assert chosen.status_code == 200, chosen.text
        assert chosen.json()["inbox_relative"] == "videos/batch"
        status = client.get("/api/nas/status").json()
        assert status["inbox_relative"] == "videos/batch"
        assert status["inbox_exists"] is True
        inbox = client.get("/api/inbox").json()
        assert [item["name"] for item in inbox] == ["clip.mp4"]

        missing = client.post("/api/nas/inbox", json={"path": "videos/nope"})
        assert missing.status_code == 400
        assert mounter.selected_subpath == "videos/batch"


def test_ui_preferences_backup_roundtrip(settings):
    settings.ensure_dirs()
    prefs = {
        "targetLang": "ja",
        "sourceLang": "en",
        "outputMode": "replace",
        "model": "large-v3",
        "vadFilter": True,
        "glossary": "术语A=Glossary A",
        "asr": {"beam_size": 3},
        "previewTranslation": False,
        "skipProcessed": True,
    }
    with _client(settings) as client:
        first = client.get("/api/preferences")
        assert first.status_code == 200
        assert first.json() == {"preferences": {}}
        client_id = client.cookies.get("sd_pref_id")
        assert client_id and len(client_id) == 32

        saved = client.put("/api/preferences", json={"preferences": prefs})
        assert saved.status_code == 200
        assert saved.json() == {"saved": True}
        assert client.get("/api/preferences").json()["preferences"] == prefs

        assert client.put("/api/preferences", json={"bad": 1}).status_code == 400
        too_big = client.put(
            "/api/preferences", json={"preferences": {"glossary": "x" * 70000}}
        )
        assert too_big.status_code == 413

    # A fresh app instance with the retained browser cookie still reads the
    # backup (this covers localStorage being cleared or not flushed).
    with _client(settings) as second:
        assert second.get("/api/preferences").json() == {"preferences": {}}
        restored = second.get(
            "/api/preferences", headers={"Cookie": f"sd_pref_id={client_id}"}
        )
        assert restored.status_code == 200
        assert restored.json()["preferences"] == prefs


def test_open_job_video_streams_output_or_source(settings):
    settings.ensure_dirs()
    source_bytes = b"0123456789"
    (settings.inbox_dir / "play me.mp4").write_bytes(source_bytes)

    with _client(settings) as client:
        # sidecar: no video artifact, so the source video itself is opened inline
        sidecar = client.post(
            "/api/jobs",
            json={
                "filename": "play me.mp4",
                "options": {"target_lang": "zh", "source_lang": "en", "mux": False},
            },
        )
        assert sidecar.status_code == 200, sidecar.text
        sidecar_job = sidecar.json()
        assert sidecar_job["video_url"] == f"/api/jobs/{sidecar_job['id']}/video"
        finished = _wait_job(client, sidecar_job["id"])
        assert finished["status"] == "done"
        assert finished["video_url"] == sidecar_job["video_url"]

        response = client.get(sidecar_job["video_url"])
        assert response.status_code == 200
        assert response.content == source_bytes
        assert response.headers["content-type"].startswith("video/mp4")
        assert response.headers["content-disposition"].startswith("inline")
        assert response.headers["accept-ranges"] == "bytes"

        partial = client.get(sidecar_job["video_url"], headers={"Range": "bytes=2-5"})
        assert partial.status_code == 206
        assert partial.content == b"2345"
        assert partial.headers["content-range"] == "bytes 2-5/10"

        # mp4 output: the task card opens the newly generated (subtitled) MP4.
        muxed = client.post(
            "/api/jobs",
            json={
                "filename": "play me.mp4",
                "options": {"target_lang": "zh", "source_lang": "en", "mux": True},
            },
        )
        assert muxed.status_code == 200, muxed.text
        muxed_job = muxed.json()
        finished = _wait_job(client, muxed_job["id"])
        assert finished["status"] == "done"
        assert finished["video_url"] == f"/api/jobs/{finished['id']}/video"
        artifact_response = client.get(finished["video_url"])
        assert artifact_response.status_code == 200
        assert artifact_response.content == b"fake-mp4-data"
        assert artifact_response.headers["content-type"].startswith("video/mp4")
        assert artifact_response.headers["content-disposition"].startswith("inline")

        # Once the source video is gone, source-based links return 404 while
        # generated video artifacts in the output directory remain openable.
        (settings.inbox_dir / "play me.mp4").unlink()
        assert client.get(finished["video_url"]).content == b"fake-mp4-data"
        assert client.get(sidecar_job["video_url"]).status_code == 404
        assert client.get("/api/jobs/nope/video").status_code == 404


def test_open_video_hidden_after_upload_sidecar_cleanup(settings):
    settings.ensure_dirs()
    with _client(settings) as client:
        upload = client.post(
            "/api/jobs/upload",
            files={"files": ("upload.mp4", b"uploaded-bytes", "video/mp4")},
            data={"options": json.dumps({"target_lang": "zh", "source_lang": "en", "mux": False})},
        )
        assert upload.status_code == 200, upload.text
        job = upload.json()["jobs"][0]
        finished = _wait_job(client, job["id"])
        assert finished["status"] == "done"
        # The temporary upload copy is cleaned up and no video artifact exists.
        assert finished["video_url"] is None
        assert client.get(f"/api/jobs/{job['id']}/video").status_code == 404

        upload_mp4 = client.post(
            "/api/jobs/upload",
            files={"files": ("upload2.mp4", b"uploaded-bytes-2", "video/mp4")},
            data={"options": json.dumps({"target_lang": "zh", "source_lang": "en", "mux": True})},
        )
        assert upload_mp4.status_code == 200, upload_mp4.text
        job2 = upload_mp4.json()["jobs"][0]
        finished2 = _wait_job(client, job2["id"])
        assert finished2["status"] == "done"
        assert finished2["video_url"] == f"/api/jobs/{job2['id']}/video"
        assert client.get(finished2["video_url"]).content == b"fake-mp4-data"


def test_job_out_preserves_subtitle_track(settings):
    settings.ensure_dirs()
    (settings.inbox_dir / "tracks.mp4").write_bytes(b"video")
    runner_artifacts = [
        Artifact("tracks.ja.srt", "subtitle", 3, track="source"),
        Artifact("tracks.zh.srt", "subtitle", 4, track="translation"),
        Artifact("tracks.zh.bilingual.srt", "subtitle", 5, track="bilingual"),
        Artifact("tracks.transcript.json", "transcript", 2),
    ]

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        for artifact in runner_artifacts:
            out = output_dir / artifact.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x" * artifact.size)
        return PipelineResult(
            artifacts=runner_artifacts, warnings=[], detected_language="ja", translated=True
        )

    settings.ensure_dirs()
    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        job = client.post(
            "/api/jobs",
            json={"filename": "tracks.mp4", "options": {"target_lang": "zh", "source_lang": "ja"}},
        ).json()
        finished = _wait_job(client, job["id"])
        assert finished["status"] == "done"
        tracks = {
            artifact["name"]: artifact["track"]
            for artifact in finished["artifacts"]
            if artifact["kind"] == "subtitle"
        }
        assert tracks == {
            "tracks.ja.srt": "source",
            "tracks.zh.srt": "translation",
            "tracks.zh.bilingual.srt": "bilingual",
        }
        listed = client.get("/api/jobs?limit=5").json()
        assert listed[0]["artifacts"] == finished["artifacts"]


def test_done_job_preview_backfilled_from_srt(settings):
    settings.ensure_dirs()
    (settings.inbox_dir / "old.mp4").write_bytes(b"video")
    artifacts = [
        Artifact("old.ja.srt", "subtitle", 1, track="source"),
        Artifact("old.zh.srt", "subtitle", 1, track="translation"),
    ]
    source_srt = (
        "1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n\n"
        "2\n00:00:01,500 --> 00:00:02,000\nさようなら\n"
    )
    target_srt = (
        "1\n00:00:00,000 --> 00:00:01,000\n你好\n\n"
        "2\n00:00:01,500 --> 00:00:02,000\n再见\n"
    )

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        (output_dir / "old.ja.srt").write_text(source_srt, encoding="utf-8")
        (output_dir / "old.zh.srt").write_text(target_srt, encoding="utf-8")
        return PipelineResult(
            artifacts=artifacts, warnings=[], detected_language="ja", translated=True
        )

    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        created = client.post(
            "/api/jobs",
            json={"filename": "old.mp4", "options": {"target_lang": "zh", "source_lang": "ja"}},
        ).json()
        finished = _wait_job(client, created["id"])
        assert finished["status"] == "done"
        # Simulate a job finished before preview history was persisted.
        manager.store.update(created["id"], preview_lines=None)
        listed = client.get("/api/jobs?limit=5").json()
        entry = next(item for item in listed if item["id"] == created["id"])
        assert entry["preview_lines"]["source"] == [
            {"text": "こんにちは", "start": 0.0, "end": 1.0},
            {"text": "さようなら", "start": 1.5, "end": 2.0},
        ]
        assert entry["preview_lines"]["translation"] == [
            {"text": "你好", "start": 0.0, "end": 1.0},
            {"text": "再见", "start": 1.5, "end": 2.0},
        ]
        cached = manager.store.get(created["id"])
        assert cached is not None
        assert cached.preview_lines["source"][-1]["text"] == "さようなら"


def test_retry_failed_job_endpoints_reuse_transcript(settings):
    from subtitledock.files import safe_output_stem
    from subtitledock.pipeline import _asr_signature

    settings.ensure_dirs()
    video = settings.inbox_dir / "retry video.mp4"
    video.write_bytes(b"source bytes")
    params = {"target_lang": "zh", "source_lang": "ja"}
    signature = _asr_signature(settings.asr_model, JobParams(**params), settings)
    calls: list[str] = []

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        calls.append(params_arg.model or "")
        if len(calls) == 1:
            payload = {
                "input": "retry video.mp4",
                "model": settings.asr_model,
                "detected_language": "ja",
                "language_probability": 0.9,
                "duration": 2.0,
                "segments": [{"start": 0.0, "end": 1.0, "text": "こんにちは", "words": []}],
                "asr_signature": signature,
            }
            stem = safe_output_stem("retry video.mp4")
            (output_dir / f"{stem}.transcript.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            (work_dir / "transcript.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            (work_dir / "translate_checkpoint.json").write_text("{}", encoding="utf-8")
            raise RuntimeError("LLM 请求失败：ConnectError")
        assert (work_dir / "transcript.json").is_file()
        assert (work_dir / "translate_checkpoint.json").is_file()
        srt = output_dir / "retry video.zh.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact(srt.name, "subtitle", srt.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        created = client.post("/api/jobs", json={"filename": video.name, "options": params})
        assert created.status_code == 200, created.text
        job_id = created.json()["id"]
        failed = _wait_job(client, job_id)
        assert failed["status"] == "failed"
        assert "LLM 请求失败" in failed["error"]

        retried = client.post(f"/api/jobs/{job_id}/retry")
        assert retried.status_code == 200, retried.text
        body = retried.json()
        assert body["transcript_reused"] is True
        assert body["job"]["status"] == "queued"
        assert body["job"]["error"] is None
        done = _wait_job(client, job_id)
        assert done["status"] == "done", done
        assert len(calls) == 2
        assert client.post(f"/api/jobs/{job_id}/retry").status_code == 409
        assert client.post("/api/jobs/missing/retry").status_code == 404
        empty = client.post("/api/jobs/retry-failed")
        assert empty.status_code == 200
        assert empty.json() == {"retried": 0, "reused_transcript": 0, "skipped": 0}


def test_retry_failed_jobs_bulk_endpoint(settings):
    from pathlib import Path

    from subtitledock.files import safe_output_stem
    from subtitledock.pipeline import _asr_signature

    settings.ensure_dirs()
    videos = []
    for name in ("one.mp4", "two.mp4"):
        path = settings.inbox_dir / name
        path.write_bytes(b"video")
        videos.append(path)
    params = JobParams(target_lang="zh", source_lang="ja")
    signature = _asr_signature(settings.asr_model, params, settings)
    attempts = 0

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            input_name = Path(input_path).name
            payload = {
                "input": input_name,
                "model": settings.asr_model,
                "detected_language": "ja",
                "language_probability": 0.9,
                "duration": 2.0,
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello", "words": []}],
                "asr_signature": signature,
            }
            stem = safe_output_stem(input_name)
            (output_dir / f"{stem}.transcript.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            (work_dir / "transcript.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            raise RuntimeError("LLM 请求失败")
        assert (work_dir / "transcript.json").is_file()
        srt = output_dir / "ok.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact(srt.name, "subtitle", srt.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        job_ids = []
        for video in videos:
            response = client.post(
                "/api/jobs", json={"filename": video.name, "options": params.model_dump()}
            )
            assert response.status_code == 200, response.text
            job_ids.append(response.json()["id"])
        for job_id in job_ids:
            assert _wait_job(client, job_id)["status"] == "failed"

        bulk = client.post("/api/jobs/retry-failed")
        assert bulk.status_code == 200, bulk.text
        assert bulk.json() == {"retried": 2, "reused_transcript": 2, "skipped": 0}
        for job_id in job_ids:
            assert _wait_job(client, job_id)["status"] == "done"
        assert attempts == 4


def test_system_status_endpoint_available_even_when_nas_locked(settings, monkeypatch):
    from subtitledock import sysmon

    monkeypatch.setattr(
        sysmon.SystemMonitor,
        "sample",
        lambda self: {
            "cpu": {"percent": 12.5, "cores": 12},
            "gpus": [
                {
                    "index": 0,
                    "name": "Test GPU",
                    "utilization_percent": 40.0,
                    "memory_used_mb": 1024.0,
                    "memory_total_mb": 8192.0,
                    "power_draw_w": 80.0,
                    "power_limit_w": 220.0,
                    "temperature_c": 55.0,
                }
            ],
            "gpu_error": "",
        },
    )
    settings.ensure_dirs()
    with _client(settings) as client:
        response = client.get("/api/system")
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["cpu"]["percent"] == 12.5
        assert data["gpus"][0]["utilization_percent"] == 40.0

    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    mounter = _FakeMounter(settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        assert client.get("/api/system").status_code == 200
        assert client.get("/api/jobs").status_code == 423


def test_retry_canceled_job_endpoint_reuses_transcript(settings):
    from subtitledock.files import safe_output_stem
    from subtitledock.pipeline import _asr_signature

    settings.ensure_dirs()
    video = settings.inbox_dir / "cancel retry.mp4"
    video.write_bytes(b"source bytes")
    params = {"target_lang": "zh", "source_lang": "ja"}
    signature = _asr_signature(settings.asr_model, JobParams(**params), settings)
    attempts = 0

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            payload = {
                "input": "cancel retry.mp4",
                "model": settings.asr_model,
                "detected_language": "ja",
                "language_probability": 0.9,
                "duration": 2.0,
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "こんにちは", "words": []}
                ],
                "asr_signature": signature,
            }
            stem = safe_output_stem("cancel retry.mp4")
            raw = json.dumps(payload, ensure_ascii=False)
            (output_dir / f"{stem}.transcript.json").write_text(raw, encoding="utf-8")
            (work_dir / "transcript.json").write_text(raw, encoding="utf-8")
            while True:
                check_cancel()
                time.sleep(0.01)
        assert (work_dir / "transcript.json").is_file()
        srt = output_dir / "cancel retry.zh.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact(srt.name, "subtitle", srt.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        created = client.post("/api/jobs", json={"filename": video.name, "options": params})
        assert created.status_code == 200, created.text
        job_id = created.json()["id"]
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if (settings.work_dir / job_id / "transcript.json").is_file():
                break
            time.sleep(0.02)
        assert (settings.work_dir / job_id / "transcript.json").is_file()

        canceled = client.post(f"/api/jobs/{job_id}/cancel")
        assert canceled.status_code == 200
        assert _wait_job(client, job_id)["status"] == "canceled"

        retried = client.post(f"/api/jobs/{job_id}/retry")
        assert retried.status_code == 200, retried.text
        body = retried.json()
        assert body["transcript_reused"] is True
        assert body["job"]["status"] == "queued"
        assert body["job"]["progress"] == 65.0
        done = _wait_job(client, job_id)
        assert done["status"] == "done", done
        assert attempts == 2
        assert client.post(f"/api/jobs/{job_id}/retry").status_code == 409


def test_job_out_exposes_wait_timing_fields(settings, tmp_path):
    from subtitledock.jobs import JobRecord, JobStore, job_options_key
    from subtitledock.schemas import JobStatus, Stage

    settings.ensure_dirs()
    store = JobStore(settings.db_path)
    store.initialize()
    now = "2026-12-19T17:00:00+00:00"
    params = JobParams(target_lang="zh", source_lang="ja")
    store.create(
        JobRecord(
            id="waittiming01",
            status=JobStatus.DONE,
            stage=Stage.DONE,
            progress=100.0,
            input_name="video.mp4",
            input_path=str(tmp_path / "video.mp4"),
            params=params,
            options_key=job_options_key(params),
            created_at=now,
            updated_at=now,
            started_at=now,
            stage_started_at=now,
            finished_at="2026-12-19T17:00:20+00:00",
            waited_ms=4500,
            stage_waited_ms=1500,
        )
    )
    manager = JobManager(settings, runner=lambda *args, **kwargs: None)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        job = client.get("/api/jobs/waittiming01").json()
    assert job["waited_ms"] == 4500
    assert job["stage_waited_ms"] == 1500
    assert job["wait_started_at"] is None


def test_uploaded_remuxed_video_is_kept_in_outputs(settings):
    from pathlib import Path

    settings.ensure_dirs()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        source = Path(input_path)
        target = source.with_suffix(".mp4")
        target.write_bytes(b"remuxed-upload-video")
        source.unlink()
        stat = target.stat()
        return PipelineResult(
            artifacts=[],
            warnings=["已将 .avi 转封装为 MP4 并内嵌字幕"],
            detected_language="en",
            translated=False,
            output_mode_actual="replace",
            result_size=stat.st_size,
            result_mtime_ns=stat.st_mtime_ns,
            result_path=str(target),
        )

    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    options = json.dumps(
        {"target_lang": "zh", "source_lang": "en", "output_mode": "replace"}
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs/upload",
            files=[("files", ("uploaded.avi", b"original", "video/x-msvideo"))],
            data={"options": options},
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["jobs"][0]["id"]
        finished = _wait_job(client, job_id)
        assert finished["status"] == "done", finished
        assert finished["output_mode_actual"] == "replace"
        video = next(a for a in finished["artifacts"] if a["kind"] == "video")
        assert video["name"].endswith(".mp4")
        download = client.get(video["url"])
        assert download.status_code == 200
        assert download.content == b"remuxed-upload-video"
        assert not list(settings.uploads_dir.rglob("*"))


def test_jobs_page_paginates_filters_searches_and_counts(settings):
    settings.ensure_dirs()
    manager = JobManager(settings, runner=_runner)
    manager.store.initialize()
    now = utc_now_iso()

    def add(job_id: str, status: JobStatus, stage: Stage, name: str, progress: float = 0.0):
        manager.store.create(
            JobRecord(
                id=job_id,
                status=status,
                stage=stage,
                progress=progress,
                input_name=name,
                input_path=f"/tmp/{job_id}.mp4",
                params=JobParams(),
                created_at=now,
                updated_at=now,
            )
        )

    for number in range(1, 6):
        add(
            f"done-{number}",
            JobStatus.DONE,
            Stage.DONE,
            f"Action {number}.mp4",
            100.0,
        )
    add("done-special", JobStatus.DONE, Stage.DONE, "100%_match.mp4", 100.0)
    add("run-low", JobStatus.RUNNING, Stage.MUXING, "run-low.mp4", 20.0)
    add("run-high", JobStatus.RUNNING, Stage.MUXING, "run-high.mp4", 80.0)
    add("q1", JobStatus.QUEUED, Stage.QUEUED, "queued-one.mp4")
    add("q2", JobStatus.QUEUED, Stage.QUEUED, "queued-two.mp4")
    manager._queue.put("q1")
    manager._queue.put("q2")
    add("failed-1", JobStatus.FAILED, Stage.FAILED, "failed-one.mp4")
    add("canceled-1", JobStatus.CANCELED, Stage.CANCELED, "canceled-one.mp4")

    app = create_app(settings=settings, manager=manager)
    client = TestClient(app)

    first = client.get("/api/jobs/page?limit=3").json()
    assert first["total"] == 12
    assert first["counts"] == {
        "all": 12,
        "running": 2,
        "queued": 2,
        "done": 6,
        "failed": 1,
        "canceled": 1,
        "skipped": 0,
    }
    assert [job["id"] for job in first["jobs"]] == ["run-high", "run-low", "q1"]
    assert [job["queue_position"] for job in first["jobs"]] == [None, None, 1]
    assert set(first["active_ids"]) == {"run-high", "run-low", "q1", "q2"}

    second = client.get("/api/jobs/page?limit=3&offset=3").json()
    assert [job["id"] for job in second["jobs"]] == ["q2", "canceled-1", "failed-1"]
    assert second["jobs"][0]["queue_position"] == 2

    done = client.get("/api/jobs/page?status=done&limit=2").json()
    assert done["total"] == 6
    assert done["counts"]["all"] == 12
    assert [job["id"] for job in done["jobs"]] == ["done-special", "done-5"]

    searched = client.get("/api/jobs/page?q=ACTION&limit=2").json()
    assert searched["total"] == 5
    assert [job["id"] for job in searched["jobs"]] == ["done-5", "done-4"]

    literal = client.get("/api/jobs/page?q=100%25_").json()
    assert literal["total"] == 1
    assert [job["id"] for job in literal["jobs"]] == ["done-special"]

    assert client.get("/api/jobs/page?status=bogus").status_code == 400


def test_pause_resume_endpoints(settings):
    settings.ensure_dirs()
    with _client(settings) as client:
        # Not paused on a fresh manager; /api/system exposes the state.
        assert client.get("/api/system").json()["paused"] is False

        first = client.post("/api/pause")
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["paused"] is True
        assert first_body["changed"] is True
        assert first_body["paused_at"]
        system = client.get("/api/system").json()
        assert system["paused"] is True
        assert system["paused_at"] == first_body["paused_at"]

        # Pausing again is idempotent and keeps the original pause start.
        again = client.post("/api/pause").json()
        assert again == {
            "paused": True,
            "changed": False,
            "paused_at": first_body["paused_at"],
        }

        resume = client.post("/api/resume")
        assert resume.status_code == 200
        assert resume.json() == {"paused": False, "changed": True, "paused_at": None}
        system = client.get("/api/system").json()
        assert system["paused"] is False
        assert system["paused_at"] is None

        # Resuming again is idempotent.
        assert client.post("/api/resume").json() == {
            "paused": False,
            "changed": False,
            "paused_at": None,
        }


def test_exclude_folders_api_and_batch_scan(settings):
    settings.ensure_dirs()
    inbox = settings.inbox_dir
    (inbox / "keep").mkdir()
    (inbox / "backup").mkdir()
    (inbox / "tv" / "done").mkdir(parents=True)
    (inbox / "keep" / "a.mp4").write_bytes(b"video")
    (inbox / "backup" / "b.mp4").write_bytes(b"video")
    (inbox / "tv" / "done" / "c.mp4").write_bytes(b"video")
    (inbox / "tv" / "d.mp4").write_bytes(b"video")
    options = {"target_lang": "en", "source_lang": "en", "output_mode": "sidecar"}
    with _client(settings) as client:
        assert client.get("/api/exclude").json() == {"folders": [], "enabled": False}
        assert client.get("/api/system").json()["exclude_folders"] == []
        saved = client.post(
            "/api/exclude", json={"folders": [" backup ", "tv/done", "backup"]}
        )
        assert saved.status_code == 200
        assert saved.json() == {"folders": ["backup", "tv/done"], "enabled": True}
        assert client.get("/api/system").json()["exclude_folders"] == [
            "backup",
            "tv/done",
        ]
        assert client.post("/api/exclude", json={"folders": ["../x"]}).status_code == 400
        response = client.post(
            "/api/jobs/batch",
            json={"options": options, "recursive": True, "limit": 10},
        )
        assert response.status_code == 200, response.text
        names = {job["input_name"] for job in response.json()["jobs"]}
        assert names == {"keep/a.mp4", "tv/d.mp4"}
        for job in response.json()["jobs"]:
            assert _wait_job(client, job["id"])["status"] == "done"
        blocked = client.post(
            "/api/jobs", json={"filename": "backup/b.mp4", "options": options}
        )
        assert blocked.status_code == 400
    # A new app instance (simulating a restart) restores the saved excludes.
    with _client(settings) as client:
        assert client.get("/api/exclude").json() == {
            "folders": ["backup", "tv/done"],
            "enabled": True,
        }
        cleared = client.post("/api/exclude", json={"folders": []})
        assert cleared.json() == {"folders": [], "enabled": False}
    # An explicitly saved empty list must win over the env default after restart.
    (settings.data_dir / "exclude_dirs.txt").write_text("", encoding="utf-8")
    with _client(settings) as client:
        assert client.get("/api/exclude").json()["folders"] == []


def test_bandwidth_limit_api_is_runtime_adjustable_and_persisted(settings):
    settings.ensure_dirs()
    with _client(settings) as client:
        assert client.get("/api/bandwidth").json() == {
            "limit_mbps": 0.0,
            "enabled": False,
        }
        assert client.get("/api/system").json()["bandwidth_limit_mbps"] == 0.0
        updated = client.post("/api/bandwidth", json={"limit_mbps": 250})
        assert updated.status_code == 200
        assert updated.json() == {"limit_mbps": 250.0, "enabled": True}
        assert client.get("/api/system").json()["bandwidth_limit_mbps"] == 250.0
        assert client.post("/api/bandwidth", json={"limit_mbps": -1}).status_code == 422
        disabled = client.post("/api/bandwidth", json={"limit_mbps": 0})
        assert disabled.json() == {"limit_mbps": 0.0, "enabled": False}
        assert client.post("/api/bandwidth", json={"limit_mbps": 120.5}).status_code == 200
    # A new app instance (simulating a restart) restores the saved runtime limit.
    with _client(settings) as client:
        assert client.get("/api/bandwidth").json() == {
            "limit_mbps": 120.5,
            "enabled": True,
        }
        assert client.get("/api/system").json()["bandwidth_limit_mbps"] == 120.5


def test_inbox_dirs_lists_subfolders_with_exclusion_state(settings):
    settings.ensure_dirs()
    inbox = settings.inbox_dir
    (inbox / "tv" / "done").mkdir(parents=True)
    (inbox / "keep").mkdir()
    (inbox / "backup").mkdir()
    (inbox / ".hidden").mkdir()
    with _client(settings) as client:
        assert client.post("/api/exclude", json={"folders": ["backup"]}).status_code == 200
        data = client.get("/api/inbox/dirs").json()
        assert data["path"] == ""
        assert data["parent"] is None
        assert data["folders"] == ["backup"]
        by_name = {item["name"]: item for item in data["dirs"]}
        assert sorted(by_name) == ["backup", "keep", "tv"]
        assert by_name["backup"] == {
            "name": "backup",
            "path": "backup",
            "excluded": True,
            "direct": True,
            "rule": "backup",
        }
        assert by_name["keep"]["excluded"] is False
        assert by_name["keep"]["direct"] is False
        child = client.get("/api/inbox/dirs?path=tv").json()
        assert child["path"] == "tv"
        assert child["parent"] == ""
        assert child["dirs"][0]["path"] == "tv/done"
        # A parent rule marks children as covered but not directly excluded.
        assert client.post("/api/exclude", json={"folders": ["tv"]}).status_code == 200
        covered = client.get("/api/inbox/dirs?path=tv").json()["dirs"][0]
        assert covered["excluded"] is True
        assert covered["direct"] is False
        assert covered["rule"] == "tv"
        assert client.get("/api/inbox/dirs?path=../x").status_code == 400
        assert client.get("/api/inbox/dirs?path=missing").status_code == 404


def test_skip_chinese_source_api_is_persisted(settings):
    settings.ensure_dirs()
    with _client(settings) as client:
        assert client.get("/api/skip-zh").json() == {"enabled": False}
        assert client.get("/api/system").json()["skip_chinese_source"] is False
        saved = client.post("/api/skip-zh", json={"enabled": True})
        assert saved.status_code == 200
        assert saved.json() == {"enabled": True}
        assert client.get("/api/system").json()["skip_chinese_source"] is True
    # A new app instance (simulating a restart) restores the saved setting.
    with _client(settings) as client:
        assert client.get("/api/skip-zh").json() == {"enabled": True}
        cleared = client.post("/api/skip-zh", json={"enabled": False})
        assert cleared.json() == {"enabled": False}
        assert client.get("/api/system").json()["skip_chinese_source"] is False


def test_nas_mount_can_change_host(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/--NOT YET"
    mounter = _FakeMounter(settings=settings)
    manager = JobManager(settings, runner=_runner)
    app = create_app(settings=settings, manager=manager, mounter=mounter)
    with TestClient(app) as client:
        status = client.get("/api/nas/status").json()
        assert status["host"] == "192.168.1.10"

        bad_type = client.post(
            "/api/nas/mount",
            json={"host": 123, "username": "alice", "password": "good"},
        )
        assert bad_type.status_code == 400

        ok = client.post(
            "/api/nas/mount",
            json={"host": "192.168.1.77", "username": "alice", "password": "good"},
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["mounted"] is True
        assert mounter.host == "192.168.1.77"
        assert client.get("/api/nas/status").json()["host"] == "192.168.1.77"
        assert manager.nas_ready is True

        # Re-posting the same host while already mounted is a no-op unlock.
        again = client.post(
            "/api/nas/mount",
            json={"host": "192.168.1.77", "username": "alice", "password": "good"},
        )
        assert again.status_code == 200
        assert again.json()["mounted"] is True
        assert mounter.calls.count(("alice", "good", "", None)) == 1


def test_retranslate_endpoint_reuses_saved_transcript_without_asr(settings):
    from subtitledock.files import safe_output_stem
    from subtitledock.pipeline import _asr_signature

    settings.ensure_dirs()
    video = settings.inbox_dir / "retranslate video.mp4"
    video.write_bytes(b"source bytes")
    params = {"target_lang": "zh", "source_lang": "ja"}
    signature = _asr_signature(settings.asr_model, JobParams(**params), settings)
    calls: list[str] = []

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        calls.append(params_arg.target_lang)
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        if getattr(input_path, "name", "") == "retranslate video.mp4":
            if len(calls) == 1:
                payload = {
                    "input": "retranslate video.mp4",
                    "model": settings.asr_model,
                    "detected_language": "ja",
                    "language_probability": 0.9,
                    "duration": 2.0,
                    "segments": [{"start": 0.0, "end": 1.0, "text": "こんにちは", "words": []}],
                    "asr_signature": signature,
                }
                stem = safe_output_stem("retranslate video.mp4")
                (output_dir / f"{stem}.transcript.json").write_text(
                    json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                )
                (work_dir / "translate_checkpoint.json").write_text("{}", encoding="utf-8")
            else:
                # The cached transcript is staged fresh; no stale translation
                # checkpoint or old subtitle artifact survives.
                assert (work_dir / "transcript.json").is_file()
                assert (work_dir / "transcript.signature").is_file()
                assert not (work_dir / "translate_checkpoint.json").exists()
                assert not (output_dir / "retranslate video.zh.srt").exists()
        srt = output_dir / "retranslate video.zh.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact(srt.name, "subtitle", srt.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    app = create_app(settings=settings, manager=manager)
    with TestClient(app) as client:
        created = client.post("/api/jobs", json={"filename": video.name, "options": params})
        assert created.status_code == 200, created.text
        job_id = created.json()["id"]
        done = _wait_job(client, job_id)
        assert done["status"] == "done", done
        assert len(calls) == 1

        response = client.post(f"/api/jobs/{job_id}/retranslate")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["transcript_reused"] is True
        assert body["job"]["status"] in {"queued", "running", "done"}
        finished = _wait_job(client, job_id)
        assert finished["status"] == "done", finished
        assert len(calls) == 2
        assert client.post("/api/jobs/missing/retranslate").status_code == 404

        # A job without a matching saved transcript cannot skip ASR.
        (settings.inbox_dir / "no-cache.mp4").write_bytes(b"source bytes")
        other = client.post(
            "/api/jobs", json={"filename": "no-cache.mp4", "options": params}
        )
        assert other.status_code == 200, other.text
        other_id = other.json()["id"]
        _wait_job(client, other_id)
        # The runner above wrote a transcript for every job, so remove it to
        # exercise the missing-cache path.
        shutil.rmtree(settings.output_dir / other_id, ignore_errors=True)
        shutil.rmtree(settings.work_dir / other_id, ignore_errors=True)
        missing_cache = client.post(f"/api/jobs/{other_id}/retranslate")
        assert missing_cache.status_code == 409
        assert "识别转录" in missing_cache.json()["detail"]
