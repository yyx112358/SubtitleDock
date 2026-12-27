from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from subtitledock.errors import JobActiveError, JobCancelled, PipelineError
from subtitledock.jobs import JobManager, JobRecord, JobStore, utc_now_iso
from subtitledock.schemas import JobParams, JobStatus, Stage
from subtitledock.types import Artifact, PipelineResult


def _wait_for(predicate, timeout: float = 6.0, interval: float = 0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition was not met in time")


def test_job_store_roundtrip_and_interrupted_recovery(settings):
    store = JobStore(settings.db_path)
    store.initialize()
    now = utc_now_iso()
    running = JobRecord(
        id="running1",
        status=JobStatus.RUNNING,
        stage=Stage.TRANSCRIBING,
        progress=42.0,
        input_name="a.mp4",
        input_path="/tmp/a.mp4",
        params=JobParams(target_lang="ja", glossary="A=B"),
        created_at=now,
        updated_at=now,
    )
    queued = JobRecord(
        id="queued1",
        status=JobStatus.QUEUED,
        stage=Stage.QUEUED,
        progress=0.0,
        input_name="b.mp4",
        input_path="/tmp/b.mp4",
        params=JobParams(),
        created_at=now,
        updated_at=now,
    )
    store.create(running)
    store.create(queued)
    store.update(
        "running1",
        artifacts=[Artifact("a.srt", "subtitle", 12, track="source")],
        warnings=["w"],
        translated=True,
        detected_language="en",
        latest_source_text="こんにちは",
        latest_translation_text="你好",
        latest_start=1.5,
        latest_end=3.25,
        latest_translation_start=1.8,
        latest_translation_end=3.25,
        preview_lines={
            "source": [
                {"text": "こんにちは", "start": 1.5, "end": 2.0},
                {"text": "こんにちは2", "start": 2.0, "end": 3.25},
            ],
            "translation": [
                {"text": "你好", "start": 1.8, "end": 2.5},
                {"text": "你好2", "start": 2.5, "end": 3.25},
            ],
        },
        duration=42.5,
        waiting_for="transcribing",
        llm_prompt_tokens=120,
        llm_completion_tokens=30,
        llm_total_tokens=150,
        llm_cached_tokens=80,
        llm_requests=2,
    )

    loaded = JobStore(settings.db_path).get("running1")
    assert loaded is not None
    assert loaded.params.target_lang == "ja"
    assert loaded.params.glossary == "A=B"
    assert loaded.artifacts == [Artifact("a.srt", "subtitle", 12, track="source")]
    assert loaded.warnings == ["w"]
    assert loaded.translated is True
    assert loaded.detected_language == "en"
    assert loaded.latest_start == 1.5
    assert loaded.latest_end == 3.25
    assert loaded.latest_translation_start == 1.8
    assert loaded.latest_translation_end == 3.25
    assert [line["text"] for line in loaded.preview_lines["source"]] == ["こんにちは", "こんにちは2"]
    assert [line["text"] for line in loaded.preview_lines["translation"]] == ["你好", "你好2"]
    assert loaded.duration == 42.5
    assert loaded.waiting_for == "transcribing"
    assert loaded.llm_prompt_tokens == 120
    assert loaded.llm_completion_tokens == 30
    assert loaded.llm_total_tokens == 150
    assert loaded.llm_cached_tokens == 80
    assert loaded.llm_requests == 2
    assert store.ids_by_status(JobStatus.QUEUED) == ["queued1"]
    assert set(store.ids_by_status(JobStatus.RUNNING, JobStatus.QUEUED)) == {
        "running1",
        "queued1",
    }

    assert store.requeue_interrupted() == 1
    recovered = store.get("running1")
    assert recovered is not None
    assert recovered.status == JobStatus.QUEUED
    assert recovered.stage == Stage.QUEUED
    assert recovered.progress == 0.0
    assert recovered.error is None
    assert recovered.started_at is None
    assert recovered.latest_source_text is None
    assert recovered.latest_translation_start is None
    assert recovered.preview_lines == {"source": [], "translation": []}
    assert recovered.duration == 42.5
    assert recovered.waiting_for is None
    assert recovered.llm_total_tokens == 150
    assert recovered.llm_requests == 2
    assert store.get("queued1").status == JobStatus.QUEUED
    assert store.queued_ids() == ["running1", "queued1"]
    assert [item.id for item in store.list(limit=10)] == ["queued1", "running1"]


def _fake_runner(input_path, params, settings, work_dir, output_dir, report, check_cancel):
    report(Stage.PROBING, 10.0)
    report(
        Stage.TRANSCRIBING,
        30.0,
        latest_source_text="live source",
        latest_translation_text="live translation",
    )
    report(Stage.TRANSLATING, 60.0)
    check_cancel()
    output = output_dir / "result.srt"
    output.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    return PipelineResult(
        artifacts=[Artifact("result.srt", "subtitle", output.stat().st_size)],
        warnings=["layout warning"],
        detected_language="zh",
        translated=False,
    )


def test_manager_runs_job_and_cleans_work_dir(settings, tmp_path):
    settings.ensure_dirs()
    input_file = tmp_path / "input.mp4"
    input_file.write_bytes(b"not really a video")
    manager = JobManager(settings, runner=_fake_runner)
    manager.start()
    try:
        record = manager.submit(
            JobParams(target_lang="zh", source_lang="zh"), input_file, "input.mp4"
        )
        done = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id)) and job.status == JobStatus.DONE
                else None
            )
        )
        assert done.progress == 100.0
        assert done.stage == Stage.DONE
        assert done.detected_language == "zh"
        assert done.translated is False
        assert done.warnings == ["layout warning"]
        assert done.latest_source_text == "live source"
        assert done.latest_translation_text == "live translation"
        assert done.stage_started_at
        assert len(done.artifacts) == 1
        output = settings.output_dir / record.id / "result.srt"
        assert output.is_file()
        assert not (settings.work_dir / record.id).exists()
    finally:
        manager.shutdown()


def test_manager_runs_multiple_jobs_concurrently(settings, tmp_path):
    settings.ensure_dirs()
    settings.max_concurrent_jobs = 2
    input_file = tmp_path / "input.mp4"
    input_file.write_bytes(b"fake")
    barrier = threading.Barrier(2, timeout=4.0)

    def parallel_runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        # Moving past the ASR phases releases the serialized recognition slot
        # so a second worker may start the other job.
        report(Stage.TRANSLATING, 60.0)
        barrier.wait()
        report(Stage.RENDERING, 80.0)
        check_cancel()
        output = output_dir / "result.srt"
        output.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("result.srt", "subtitle", output.stat().st_size)],
            warnings=[],
            detected_language="zh",
            translated=False,
        )

    manager = JobManager(settings, runner=parallel_runner)
    manager.start()
    try:
        first = manager.submit(JobParams(source_lang="zh", target_lang="zh"), input_file, "one.mp4")
        second = manager.submit(JobParams(source_lang="zh", target_lang="zh"), input_file, "two.mp4")
        for record in (first, second):
            done = _wait_for(
                lambda job_id=record.id: (
                    job
                    if (job := manager.store.get(job_id)) and job.status == JobStatus.DONE
                    else None
                )
            )
            assert done.status == JobStatus.DONE
    finally:
        manager.shutdown()


def test_manager_marks_failed_job_with_message(settings, tmp_path):
    settings.ensure_dirs()
    input_file = tmp_path / "input.mp4"
    input_file.write_bytes(b"x")

    def failing_runner(*args, **kwargs):
        raise PipelineError("识别失败了")

    manager = JobManager(settings, runner=failing_runner)
    manager.start()
    try:
        record = manager.submit(JobParams(source_lang="zh", target_lang="zh"), input_file, "input.mp4")
        failed = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id)) and job.status == JobStatus.FAILED
                else None
            )
        )
        assert failed.error == "识别失败了"
        assert failed.stage == Stage.FAILED
    finally:
        manager.shutdown()


def test_manager_cooperatively_cancels_running_job(settings, tmp_path):
    settings.ensure_dirs()
    input_file = tmp_path / "input.mp4"
    input_file.write_bytes(b"x")
    started = threading.Event()

    def slow_runner(input_path, params, settings, work_dir, output_dir, report, check_cancel):
        started.set()
        deadline = time.time() + 5
        while time.time() < deadline:
            check_cancel()
            time.sleep(0.01)
        raise AssertionError("cancellation was not noticed")

    manager = JobManager(settings, runner=slow_runner)
    manager.start()
    try:
        record = manager.submit(JobParams(source_lang="zh", target_lang="zh"), input_file, "input.mp4")
        assert started.wait(3.0)
        cancelled = manager.cancel(record.id)
        assert cancelled is not None
        final = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id)) and job.status == JobStatus.CANCELED
                else None
            )
        )
        assert final.stage == Stage.CANCELED
    finally:
        manager.shutdown()


def test_manager_delete_and_clear_failed_cleanup(settings, tmp_path):
    settings.ensure_dirs()
    inbox_video = settings.inbox_dir / "original.mp4"
    inbox_video.write_bytes(b"original")
    upload_dir = settings.uploads_dir / "uploadabc"
    upload_dir.mkdir(parents=True)
    uploaded = upload_dir / "movie.mp4"
    uploaded.write_bytes(b"uploaded")

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        report(Stage.TRANSCRIBING, 30.0, latest_source_text="こんにちは", latest_start=1.0, latest_end=2.0)
        if params.glossary == "fail":
            raise PipelineError("boom")
        output = output_dir / "movie.zh.srt"
        output.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("movie.zh.srt", "subtitle", output.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=False,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        ok = manager.submit(
            JobParams(source_lang="ja", target_lang="zh"), uploaded, "movie.mp4"
        )
        _wait_for(
            lambda: (
                job
                if (job := manager.store.get(ok.id)) and job.status == JobStatus.DONE
                else None
            )
        )
        assert (settings.output_dir / ok.id / "movie.zh.srt").is_file()
        deleted = manager.delete(ok.id)
        assert deleted is not None and deleted.id == ok.id
        assert manager.store.get(ok.id) is None
        assert not (settings.output_dir / ok.id).exists()
        assert not upload_dir.exists()
        assert inbox_video.is_file()

        for _ in range(2):
            failed = manager.submit(JobParams(glossary="fail"), inbox_video, "original.mp4")
            _wait_for(
                lambda job_id=failed.id: (
                    job
                    if (job := manager.store.get(job_id)) and job.status == JobStatus.FAILED
                    else None
                )
            )
        assert manager.clear_failed() == 2
        assert manager.store.list() == []
        assert inbox_video.is_file()
        assert manager.clear_failed() == 0
    finally:
        manager.shutdown()


def test_manager_records_rolling_preview_lines(settings, tmp_path):
    settings.ensure_dirs()
    input_file = tmp_path / "preview.mp4"
    input_file.write_bytes(b"x")

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        report(Stage.TRANSCRIBING, 20.0, latest_source_text="一", latest_start=0.0, latest_end=1.0)
        report(
            Stage.TRANSCRIBING,
            25.0,
            latest_source_text="二",
            latest_start=1.0,
            latest_end=2.0,
            latest_translation_text="one",
            latest_translation_start=0.0,
            latest_translation_end=1.0,
        )
        report(
            Stage.TRANSLATING,
            70.0,
            latest_source_text="二",
            latest_start=1.0,
            latest_end=2.0,
            latest_translation_text="two",
            latest_translation_start=1.0,
            latest_translation_end=2.0,
        )
        # Repeated reports must not duplicate preview history.
        report(
            Stage.TRANSLATING,
            70.0,
            latest_source_text="二",
            latest_start=1.0,
            latest_end=2.0,
            latest_translation_text="two",
            latest_translation_start=1.0,
            latest_translation_end=2.0,
        )
        return PipelineResult(artifacts=[], warnings=[], detected_language="ja", translated=True)

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        job = manager.submit(JobParams(source_lang="ja", target_lang="zh"), input_file, "preview.mp4")
        job_id = job.id
        done = _wait_for(
            lambda: (
                row
                if (row := manager.store.get(job_id)) and row.status == JobStatus.DONE
                else None
            )
        )
        assert done.preview_lines["source"] == [
            {"text": "一", "start": 0.0, "end": 1.0},
            {"text": "二", "start": 1.0, "end": 2.0},
        ]
        assert done.preview_lines["translation"] == [
            {"text": "one", "start": 0.0, "end": 1.0},
            {"text": "two", "start": 1.0, "end": 2.0},
        ]
    finally:
        manager.shutdown()


def test_manager_refuses_to_delete_active_job(settings, tmp_path):
    settings.ensure_dirs()
    input_file = tmp_path / "input.mp4"
    input_file.write_bytes(b"x")
    started = threading.Event()
    release = threading.Event()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        started.set()
        while not release.is_set():
            check_cancel()
            time.sleep(0.01)
        output = output_dir / "ok.srt"
        output.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("ok.srt", "subtitle", output.stat().st_size)],
            warnings=[],
            detected_language="zh",
            translated=False,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        record = manager.submit(JobParams(source_lang="zh", target_lang="zh"), input_file, "input.mp4")
        assert started.wait(3.0)
        with pytest.raises(JobActiveError):
            manager.delete(record.id)
        release.set()
        _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id)) and job.status == JobStatus.DONE
                else None
            )
        )
        assert manager.delete(record.id) is not None
    finally:
        release.set()
        manager.shutdown()


def test_queued_job_waits_for_nas_unlock_and_rebases_legacy_inbox_path(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/old"
    selected = settings.inbox_dir / "share" / "selected"
    selected.mkdir(parents=True)
    (selected / "legacy.mp4").write_bytes(b"video")
    old_path = settings.inbox_dir / "legacy.mp4"
    assert not old_path.exists()

    store = JobStore(settings.db_path)
    store.initialize()
    now = utc_now_iso()
    store.create(
        JobRecord(
            id="legacy1",
            status=JobStatus.QUEUED,
            stage=Stage.QUEUED,
            progress=0.0,
            input_name="legacy.mp4",
            input_path=str(old_path),
            params=JobParams(),
            created_at=now,
            updated_at=now,
        )
    )
    seen: list[Path] = []

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        seen.append(Path(input_path))
        return PipelineResult(
            artifacts=[], warnings=[], detected_language="en", translated=False
        )

    manager = JobManager(settings, store=store, runner=runner)
    manager.inbox_path_resolver = lambda: selected
    manager.start()
    try:
        time.sleep(0.35)
        # Locked NAS: the queued job must not be touched or failed yet.
        assert seen == []
        assert store.get("legacy1").status == JobStatus.QUEUED

        manager.mark_nas_ready()
        done = _wait_for(
            lambda: (
                job
                if (job := store.get("legacy1")) and job.status == JobStatus.DONE
                else None
            )
        )
        expected = (selected / "legacy.mp4").resolve()
        assert seen == [expected]
        assert done.input_path == str(expected)
    finally:
        manager.shutdown()


def test_failed_legacy_inbox_job_is_requeued_after_nas_unlock(settings):
    settings.ensure_dirs()
    settings.nas_unc = "//192.168.1.10/share/old"
    selected = settings.inbox_dir / "share" / "selected"
    selected.mkdir(parents=True)
    (selected / "legacy.mp4").write_bytes(b"video")
    old_path = settings.inbox_dir / "legacy.mp4"

    store = JobStore(settings.db_path)
    store.initialize()
    now = utc_now_iso()
    store.create(
        JobRecord(
            id="legacyfailed",
            status=JobStatus.FAILED,
            stage=Stage.FAILED,
            progress=1.0,
            input_name="legacy.mp4",
            input_path=str(old_path),
            params=JobParams(),
            error=f"输入文件不存在：{old_path}",
            created_at=now,
            updated_at=now,
            started_at=now,
            finished_at=now,
        )
    )
    seen: list[Path] = []

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        seen.append(Path(input_path))
        return PipelineResult(
            artifacts=[], warnings=[], detected_language="en", translated=False
        )

    manager = JobManager(settings, store=store, runner=runner)
    manager.inbox_path_resolver = lambda: selected
    manager.start()
    try:
        time.sleep(0.35)
        assert seen == []
        assert store.get("legacyfailed").status == JobStatus.FAILED

        manager.mark_nas_ready()
        done = _wait_for(
            lambda: (
                job
                if (job := store.get("legacyfailed")) and job.status == JobStatus.DONE
                else None
            )
        )
        expected = (selected / "legacy.mp4").resolve()
        assert seen == [expected]
        assert done.input_path == str(expected)
        assert done.error is None
        assert done.finished_at is not None
    finally:
        manager.shutdown()


def test_manager_requeues_interrupted_job_and_keeps_work_dir(settings, tmp_path):
    settings.ensure_dirs()
    store = JobStore(settings.db_path)
    store.initialize()
    input_file = tmp_path / "input.mp4"
    input_file.write_bytes(b"x")
    work_dir = settings.work_dir / "resume1"
    work_dir.mkdir(parents=True)
    (work_dir / "marker.txt").write_text("keep", encoding="utf-8")
    now = utc_now_iso()
    store.create(
        JobRecord(
            id="resume1",
            status=JobStatus.RUNNING,
            stage=Stage.TRANSCRIBING,
            progress=44.0,
            input_name="input.mp4",
            input_path=str(input_file),
            params=JobParams(),
            created_at=now,
            updated_at=now,
            started_at=now,
            stage_started_at=now,
        )
    )
    seen: dict[str, str] = {}

    def runner(input_path, params, settings_arg, work_dir_arg, output_dir, report, check_cancel):
        seen["marker"] = (work_dir_arg / "marker.txt").read_text(encoding="utf-8")
        output = output_dir / "resume1.srt"
        output.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("resume1.srt", "subtitle", output.stat().st_size)],
            warnings=[],
            detected_language="zh",
            translated=False,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        done = _wait_for(
            lambda: (
                job
                if (job := manager.store.get("resume1")) and job.status == JobStatus.DONE
                else None
            )
        )
        assert done.id == "resume1"
        assert seen["marker"] == "keep"
    finally:
        manager.shutdown()


def test_manager_removes_upload_copy_when_job_reaches_terminal_state(settings):
    settings.ensure_dirs()
    upload_dir = settings.uploads_dir / "uploaddone"
    upload_dir.mkdir(parents=True)
    upload = upload_dir / "movie.mp4"
    upload.write_bytes(b"uploaded")

    def ok_runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        output = output_dir / "movie.zh.srt"
        output.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("movie.zh.srt", "subtitle", output.stat().st_size)],
            warnings=[],
            detected_language="zh",
            translated=False,
        )

    def fail_runner(*args, **kwargs):
        raise PipelineError("boom")

    manager = JobManager(settings, runner=ok_runner)
    manager.start()
    try:
        record = manager.submit(
            JobParams(source_lang="zh", target_lang="zh"), upload, "movie.mp4"
        )
        done = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id)) and job.status == JobStatus.DONE
                else None
            )
        )
        assert done.status == JobStatus.DONE
        assert not upload_dir.exists()
        assert (settings.output_dir / record.id / "movie.zh.srt").is_file()
    finally:
        manager.shutdown()

    failed_dir = settings.uploads_dir / "uploadfail"
    failed_dir.mkdir(parents=True)
    failed_upload = failed_dir / "bad.mp4"
    failed_upload.write_bytes(b"bad")
    manager = JobManager(settings, runner=fail_runner)
    manager.start()
    try:
        record = manager.submit(
            JobParams(source_lang="zh", target_lang="zh"), failed_upload, "bad.mp4"
        )
        failed = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id)) and job.status == JobStatus.FAILED
                else None
            )
        )
        assert failed.status == JobStatus.FAILED
        assert not failed_dir.exists()
    finally:
        manager.shutdown()


def test_manager_canceling_queued_job_removes_upload_copy(settings, tmp_path):
    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    started = threading.Event()
    release = threading.Event()

    def blocker(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        started.set()
        while not release.is_set():
            check_cancel()
            time.sleep(0.01)
        raise PipelineError("done")

    upload_dir = settings.uploads_dir / "queuedup"
    upload_dir.mkdir(parents=True)
    upload = upload_dir / "queued.mp4"
    upload.write_bytes(b"queued")
    blocker_input = tmp_path / "blocker.mp4"
    blocker_input.write_bytes(b"x")

    manager = JobManager(settings, runner=blocker)
    manager.start()
    try:
        running = manager.submit(
            JobParams(source_lang="zh", target_lang="zh"), blocker_input, "blocker.mp4"
        )
        assert started.wait(3.0)
        queued = manager.submit(
            JobParams(source_lang="zh", target_lang="zh"), upload, "queued.mp4"
        )
        cancelled = manager.cancel(queued.id)
        assert cancelled is not None and cancelled.status == JobStatus.CANCELED
        assert not upload_dir.exists()
        release.set()
        _wait_for(
            lambda: (
                job
                if (job := manager.store.get(running.id)) and job.status == JobStatus.FAILED
                else None
            )
        )
    finally:
        release.set()
        manager.shutdown()


def test_manager_start_removes_orphan_uploads(settings):
    settings.ensure_dirs()
    stale = settings.uploads_dir / "staleabc"
    stale.mkdir(parents=True)
    (stale / "old.mp4").write_bytes(b"old")
    (settings.uploads_dir / "loose.mp4").write_bytes(b"loose")

    manager = JobManager(settings, runner=lambda *args, **kwargs: None)
    manager.start()
    try:
        assert not stale.exists()
        assert not (settings.uploads_dir / "loose.mp4").exists()
    finally:
        manager.shutdown()


def test_submit_or_skip_detects_active_done_and_replaced_results(settings):
    settings.ensure_dirs()
    video = settings.inbox_dir / "replaced.mkv"
    video.write_bytes(b"original-video")
    params = JobParams(target_lang="zh", source_lang="en", output_mode="replace", mux=True)
    manager = JobManager(settings)
    manager.store.initialize()
    record = manager.submit(params, video, "replaced.mkv")
    # The queued job is active, so another submission with the same options is skipped.
    again, reason = manager.submit_or_skip(params, video, "replaced.mkv", skip_processed=True)
    assert again is None and reason == "active"
    # Different output options are not considered duplicates.
    other, reason = manager.submit_or_skip(
        params.model_copy(update={"output_mode": "sidecar"}),
        video,
        "replaced.mkv",
        skip_processed=True,
    )
    assert other is not None and reason is None

    # Simulate a finished atomic replacement: the file now has a new stat fingerprint.
    video.write_bytes(b"replaced-video-with-subtitle-track")
    stat = video.stat()
    manager.store.update(
        record.id,
        status=JobStatus.DONE,
        stage=Stage.DONE,
        output_mode_actual="replace",
        result_size=stat.st_size,
        result_mtime_ns=stat.st_mtime_ns,
    )
    again, reason = manager.submit_or_skip(params, video, "replaced.mkv", skip_processed=True)
    assert again is None and reason == "done"

    # If the user replaces the video afterwards, it is treated as a new file.
    time.sleep(0.01)
    video.write_bytes(b"different-video")
    new_job, reason = manager.submit_or_skip(params, video, "replaced.mkv", skip_processed=True)
    assert new_job is not None and reason is None

    # skip_processed=False always submits a new job.
    forced, reason = manager.submit_or_skip(
        params, video, "replaced.mkv", skip_processed=False
    )
    assert forced is not None and reason is None


def test_submit_or_skip_skips_only_when_sidecar_still_exists(settings):
    settings.ensure_dirs()
    video = settings.inbox_dir / "clip.mp4"
    video.write_bytes(b"video")
    params = JobParams(target_lang="zh", source_lang="en", output_mode="sidecar")
    manager = JobManager(settings)
    manager.store.initialize()
    record = manager.submit(params, video, "clip.mp4")
    stat = video.stat()
    sidecar = settings.inbox_dir / "clip.zh.srt"
    sidecar.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    manager.store.update(
        record.id,
        status=JobStatus.DONE,
        stage=Stage.DONE,
        output_mode_actual="sidecar",
    )
    skipped, reason = manager.submit_or_skip(params, video, "clip.mp4", skip_processed=True)
    assert skipped is None and reason == "done"

    sidecar.unlink()
    new_job, reason = manager.submit_or_skip(params, video, "clip.mp4", skip_processed=True)
    assert new_job is not None and reason is None
    manager.cancel(new_job.id)

    # Editing the source file invalidates the old record too, but the existing
    # target sidecar then requires explicit confirmation.
    sidecar.write_text("subtitle", encoding="utf-8")
    video.write_bytes(b"video changed")
    assert video.stat().st_size != stat.st_size
    blocked, reason = manager.submit_or_skip(params, video, "clip.mp4", skip_processed=True)
    assert blocked is None and reason == "existing"
    new_job2, reason = manager.submit_or_skip(
        params,
        video,
        "clip.mp4",
        skip_processed=True,
        confirm_existing=True,
    )
    assert new_job2 is not None and reason is None


def test_update_params_running_restarts_and_reuses_unaffected_caches(settings):
    settings.ensure_dirs()
    video = settings.inbox_dir / "edit-running.mp4"
    video.write_bytes(b"video")
    started = threading.Event()
    calls: list[str] = []
    second_snapshot: dict[str, bool] = {}

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, cancel_check):
        calls.append(params.target_lang)
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            (work_dir / "audio16k.wav").write_bytes(b"wav" * 1000)
            (work_dir / "transcript.json").write_text("{}", encoding="utf-8")
            (work_dir / "transcript.signature").write_text("sig", encoding="utf-8")
            (work_dir / "asr_checkpoint.jsonl").write_text("{}\n", encoding="utf-8")
            (work_dir / "translate_checkpoint.json").write_text("{}", encoding="utf-8")
            (output_dir / "old.txt").write_text("old", encoding="utf-8")
            started.set()
            while True:
                cancel_check()
                time.sleep(0.02)
        second_snapshot.update(
            {
                "audio": (work_dir / "audio16k.wav").is_file(),
                "transcript": (work_dir / "transcript.json").is_file(),
                "signature": (work_dir / "transcript.signature").is_file(),
                "asr_checkpoint": (work_dir / "asr_checkpoint.jsonl").is_file(),
                "translate_checkpoint": (work_dir / "translate_checkpoint.json").is_file(),
                "old_output": (output_dir / "old.txt").is_file(),
            }
        )
        report(Stage.RENDERING, 90.0)
        cancel_check()
        return PipelineResult(
            artifacts=[], warnings=[], detected_language="en", translated=True
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        record = manager.submit(
            JobParams(target_lang="zh", source_lang="en", output_mode="sidecar"),
            video,
            "edit-running.mp4",
        )
        assert started.wait(3.0)
        updated, action = manager.update_params(
            record.id,
            JobParams(target_lang="ja", source_lang="en", output_mode="sidecar"),
        )
        assert action == "restart"
        assert updated is not None and updated.status == JobStatus.RUNNING
        done = _wait_for(
            lambda: (
                current
                if (current := manager.store.get(record.id)) is not None
                and current.status == JobStatus.DONE
                else None
            )
        )
        assert done.params.target_lang == "ja"
        assert calls == ["zh", "ja"]
        # Changing target language only invalidates translation checkpoint and
        # old output; extraction, transcript and ASR checkpoint are preserved.
        assert second_snapshot == {
            "audio": True,
            "transcript": True,
            "signature": True,
            "asr_checkpoint": True,
            "translate_checkpoint": False,
            "old_output": False,
        }
    finally:
        manager.shutdown()


def test_update_params_terminal_requeues_but_preview_only_does_not_rerun(settings):
    settings.ensure_dirs()
    video = settings.inbox_dir / "edit-done.mp4"
    video.write_bytes(b"video")
    calls: list[tuple[str, bool | None]] = []

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, cancel_check):
        calls.append((params.target_lang, params.preview_translation))
        return PipelineResult(
            artifacts=[], warnings=[], detected_language="en", translated=True
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        record = manager.submit(
            JobParams(target_lang="zh", source_lang="en", preview_translation=True),
            video,
            "edit-done.mp4",
        )
        _wait_for(
            lambda: manager.store.get(record.id).status == JobStatus.DONE
        )
        assert calls == [("zh", True)]

        unchanged, action = manager.update_params(
            record.id,
            JobParams(target_lang="zh", source_lang="en", preview_translation=False),
        )
        assert action == "updated"
        assert unchanged is not None and unchanged.status == JobStatus.DONE
        assert calls == [("zh", True)]

        requeued, action = manager.update_params(
            record.id,
            JobParams(target_lang="ja", source_lang="en", preview_translation=False),
        )
        assert action == "queued"
        assert requeued is not None and requeued.status in {
            JobStatus.QUEUED,
            JobStatus.RUNNING,
        }
        _wait_for(
            lambda: manager.store.get(record.id).status == JobStatus.DONE
            and len(calls) == 2
        )
        assert calls[-1] == ("ja", False)
    finally:
        manager.shutdown()


def test_param_change_scopes_are_specific():
    from subtitledock.jobs import param_change_scopes

    base = JobParams(target_lang="zh", source_lang="en", output_mode="replace")
    assert param_change_scopes(base, base) == set()
    assert param_change_scopes(base, base.model_copy(update={"target_lang": "ja"})) == {
        "translation"
    }
    assert param_change_scopes(base, base.model_copy(update={"glossary": "A=B"})) == {
        "translation"
    }
    assert "asr" in param_change_scopes(
        base, base.model_copy(update={"vad_filter": True})
    )
    assert param_change_scopes(
        base, base.model_copy(update={"output_mode": "sidecar"})
    ) == {"output"}
    assert param_change_scopes(
        base, base.model_copy(update={"preview_translation": False})
    ) == {"preview"}


def test_retry_failed_job_reuses_transcript_and_checkpoints(settings, tmp_path):
    from subtitledock.files import safe_output_stem
    from subtitledock.pipeline import _asr_signature

    settings.ensure_dirs()
    input_file = tmp_path / "input.mp4"
    input_file.write_bytes(b"x")
    params = JobParams(target_lang="zh", source_lang="ja")
    signature = _asr_signature(
        (params.model or settings.asr_model).strip(), params, settings
    )
    calls: list[int] = []

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        calls.append(1)
        if len(calls) == 1:
            payload = {
                "input": "input.mp4",
                "model": "large-v3",
                "detected_language": "ja",
                "language_probability": 0.9,
                "duration": 2.0,
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "こんにちは", "words": []}
                ],
                "asr_signature": signature,
            }
            stem = safe_output_stem("input.mp4")
            (output_dir / f"{stem}.transcript.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            (work_dir / "transcript.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            (work_dir / "asr_checkpoint.jsonl").write_text(
                '{"type":"meta"}\n', encoding="utf-8"
            )
            (work_dir / "translate_checkpoint.json").write_text(
                '{"fingerprint":"fp","translated":{},"usage":{}}', encoding="utf-8"
            )
            raise PipelineError("LLM 请求失败：ConnectError")
        assert (work_dir / "transcript.json").is_file()
        assert (work_dir / "transcript.signature").read_text(encoding="utf-8") == signature
        assert (work_dir / "asr_checkpoint.jsonl").is_file()
        assert (work_dir / "translate_checkpoint.json").is_file()
        output = output_dir / "result.srt"
        output.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("result.srt", "subtitle", output.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        record = manager.submit(params, input_file, "input.mp4")
        failed = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id)) and job.status == JobStatus.FAILED
                else None
            )
        )
        assert failed.error and "LLM 请求失败" in failed.error
        retry_dir = settings.output_dir / record.id / "retry"
        assert (retry_dir / "asr_checkpoint.jsonl").is_file()
        assert (retry_dir / "translate_checkpoint.json").is_file()
        assert (retry_dir / "transcript.json").is_file()
        assert not (settings.work_dir / record.id).exists()

        retried, action, reused = manager.retry_failed_job(record.id)
        assert action == "queued"
        assert reused is True
        assert retried is not None and retried.status == JobStatus.QUEUED
        assert retried.error is None
        # Reusing the transcript keeps the progress already earned by ASR.
        assert retried.progress == 65.0
        done = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id)) and job.status == JobStatus.DONE
                else None
            )
        )
        assert done.status == JobStatus.DONE
        assert len(calls) == 2

        _, action, _ = manager.retry_failed_job(record.id)
        assert action == "not_failed"
        _, action, _ = manager.retry_failed_job("missing")
        assert action == "missing"
    finally:
        manager.shutdown()


def test_retried_job_with_cached_transcript_runs_while_asr_slot_busy(settings, tmp_path):
    from subtitledock.pipeline import _asr_signature

    settings.ensure_dirs()
    settings.max_concurrent_jobs = 2
    for name in ("long.mp4", "waiting.mp4", "cached.mp4"):
        (tmp_path / name).write_bytes(b"source")

    long_started = threading.Event()
    release_long = threading.Event()
    cached_ran = threading.Event()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        name = input_path.name
        if name == "long.mp4":
            report(Stage.TRANSCRIBING, 20.0)
            long_started.set()
            while not release_long.is_set():
                check_cancel()
                time.sleep(0.01)
        elif name == "cached.mp4":
            assert (work_dir / "transcript.json").is_file()
            cached_ran.set()
        report(Stage.TRANSLATING, 72.0)
        out = output_dir / "out.srt"
        out.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("out.srt", "subtitle", out.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        long_job = manager.submit(
            JobParams(target_lang="zh", source_lang="ja"),
            tmp_path / "long.mp4",
            "long.mp4",
        )
        waiting_job = manager.submit(
            JobParams(target_lang="zh", source_lang="ja"),
            tmp_path / "waiting.mp4",
            "waiting.mp4",
        )
        assert long_started.wait(3.0)

        # The second worker must not start another ASR job while long.mp4 owns
        # the recognition slot; waiting.mp4 stays queued instead of hogging it.
        time.sleep(0.2)
        assert manager.store.get(long_job.id).status == JobStatus.RUNNING
        assert manager.store.get(waiting_job.id).status == JobStatus.QUEUED

        # Fabricate a failed job whose transcript cache was preserved at failure.
        cached_input = tmp_path / "cached.mp4"
        params = JobParams(target_lang="zh", source_lang="ja")
        now = utc_now_iso()
        job_id = "cached01"
        stat = cached_input.stat()
        manager.store.create(
            JobRecord(
                id=job_id,
                status=JobStatus.FAILED,
                stage=Stage.FAILED,
                progress=55.0,
                input_name="cached.mp4",
                input_path=str(cached_input),
                params=params,
                input_size=stat.st_size,
                input_mtime_ns=stat.st_mtime_ns,
                created_at=now,
                updated_at=now,
            )
        )
        retry_dir = settings.output_dir / job_id / "retry"
        retry_dir.mkdir(parents=True, exist_ok=True)
        model_name = (params.model or settings.asr_model).strip()
        signature = _asr_signature(model_name, params, settings)
        (retry_dir / "transcript.json").write_text(
            json.dumps(
                {
                    "input": "cached.mp4",
                    "model": model_name,
                    "detected_language": "ja",
                    "language_probability": 0.9,
                    "duration": 1.0,
                    "segments": [
                        {"start": 0.0, "end": 1.0, "text": "こんにちは", "words": []}
                    ],
                    "asr_signature": signature,
                }
            ),
            encoding="utf-8",
        )

        retried, action, reused = manager.retry_failed_job(job_id)
        assert action == "queued" and reused is True
        assert retried.progress == 65.0
        # The cached-transcript job bypasses the busy ASR slot and completes
        # while long.mp4 is still transcribing.
        assert cached_ran.wait(3.0)
        done = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(job_id)) and job.status == JobStatus.DONE
                else None
            )
        )
        assert done.progress == 100.0
        assert manager.store.get(long_job.id).status == JobStatus.RUNNING
        assert manager.store.get(waiting_job.id).status == JobStatus.QUEUED

        release_long.set()
        for job_id in (long_job.id, waiting_job.id):
            _wait_for(
                lambda jid=job_id: (
                    job
                    if (job := manager.store.get(jid)) and job.status == JobStatus.DONE
                    else None
                )
            )
    finally:
        release_long.set()
        manager.shutdown()


def test_legacy_queued_jobs_inherit_conservative_vad_default(settings):
    from subtitledock.jobs import job_options_key

    store = JobStore(settings.db_path)
    store.initialize()
    now = utc_now_iso()

    def make_record(job_id: str, status: JobStatus, vad: bool) -> JobRecord:
        params = JobParams(target_lang="zh", source_lang="ja", vad_filter=vad)
        return JobRecord(
            id=job_id,
            status=status,
            stage=Stage.QUEUED,
            progress=0.0,
            input_name=f"{job_id}.mp4",
            input_path=f"/tmp/{job_id}.mp4",
            params=params,
            options_key=job_options_key(params),
            created_at=now,
            updated_at=now,
        )

    store.create(make_record("queued-off", JobStatus.QUEUED, False))
    store.create(make_record("queued-on", JobStatus.QUEUED, True))
    store.create(make_record("running-off", JobStatus.RUNNING, False))
    store.create(make_record("done-off", JobStatus.DONE, False))

    assert store.migrate_legacy_vad_defaults() == 1
    assert store.migrate_legacy_vad_defaults() == 0

    queued = store.get("queued-off")
    assert queued.params.vad_filter is None
    assert queued.options_key == job_options_key(queued.params)
    assert store.get("queued-on").params.vad_filter is True
    assert store.get("running-off").params.vad_filter is False
    assert store.get("done-off").params.vad_filter is False


def test_asr_overlaps_next_job_audio_preparation(settings, tmp_path):
    settings.ensure_dirs()
    settings.max_concurrent_jobs = 4
    for name in ("long.mp4", "prefetch.mp4", "blocked.mp4"):
        (tmp_path / name).write_bytes(b"source")

    long_started = threading.Event()
    prefetch_started = threading.Event()
    release = threading.Event()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        name = input_path.name
        if name == "long.mp4":
            report(Stage.TRANSCRIBING, 20.0)
            long_started.set()
            while not release.is_set():
                check_cancel()
                time.sleep(0.01)
        elif name == "prefetch.mp4":
            report(Stage.EXTRACTING, 6.0)
            prefetch_started.set()
            while not release.is_set():
                check_cancel()
                time.sleep(0.01)
        report(Stage.TRANSLATING, 72.0)
        out = output_dir / "out.srt"
        out.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("out.srt", "subtitle", out.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        assert manager._asr_claim_limit == 2
        params = JobParams(target_lang="zh", source_lang="ja")
        long_job = manager.submit(params, tmp_path / "long.mp4", "long.mp4")
        prefetch_job = manager.submit(params, tmp_path / "prefetch.mp4", "prefetch.mp4")
        blocked_job = manager.submit(params, tmp_path / "blocked.mp4", "blocked.mp4")

        assert long_started.wait(3.0)
        assert prefetch_started.wait(3.0)
        long_state = manager.store.get(long_job.id)
        prefetch_state = manager.store.get(prefetch_job.id)
        assert long_state.status == JobStatus.RUNNING
        assert long_state.stage == Stage.TRANSCRIBING
        assert prefetch_state.status == JobStatus.RUNNING
        assert prefetch_state.stage == Stage.EXTRACTING
        time.sleep(0.2)
        assert manager.store.get(blocked_job.id).status == JobStatus.QUEUED

        release.set()
        for job_id in (long_job.id, prefetch_job.id, blocked_job.id):
            _wait_for(
                lambda jid=job_id: (
                    job
                    if (job := manager.store.get(jid)) and job.status == JobStatus.DONE
                    else None
                )
            )
    finally:
        release.set()
        manager.shutdown()


def test_config_defaults_allow_non_asr_stage_parallelism():
    from subtitledock.config import Settings

    fields = Settings.model_fields
    assert fields["max_concurrent_jobs"].default == 8
    assert fields["extract_concurrency"].default == 2
    assert fields["translate_concurrency"].default == 3
    assert fields["mux_concurrency"].default == 2
    assert fields["cache_source_local"].default is False
    assert fields["replace_verify_sha256"].default is True
    assert fields["replace_remux_to_mp4"].default is True


def test_canceled_job_preserves_caches_and_can_restart(settings, tmp_path):
    from subtitledock.files import safe_output_stem
    from subtitledock.pipeline import _asr_signature

    settings.ensure_dirs()
    input_file = tmp_path / "cancel-me.mp4"
    input_file.write_bytes(b"source")
    params = JobParams(target_lang="zh", source_lang="ja")
    signature = _asr_signature(
        (params.model or settings.asr_model).strip(), params, settings
    )
    attempts = 0
    started = threading.Event()

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            payload = {
                "input": "cancel-me.mp4",
                "model": "large-v3",
                "detected_language": "ja",
                "language_probability": 0.9,
                "duration": 2.0,
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "こんにちは", "words": []}
                ],
                "asr_signature": signature,
            }
            stem = safe_output_stem("cancel-me.mp4")
            raw = json.dumps(payload, ensure_ascii=False)
            (output_dir / f"{stem}.transcript.json").write_text(raw, encoding="utf-8")
            (work_dir / "transcript.json").write_text(raw, encoding="utf-8")
            (work_dir / "asr_checkpoint.jsonl").write_text(
                '{"type":"meta"}\n', encoding="utf-8"
            )
            (work_dir / "translate_checkpoint.json").write_text(
                '{"fingerprint":"fp","translated":{},"usage":{}}', encoding="utf-8"
            )
            started.set()
            while True:
                check_cancel()
                time.sleep(0.01)
        assert (work_dir / "transcript.json").read_text(encoding="utf-8")
        assert (work_dir / "transcript.signature").read_text(encoding="utf-8") == signature
        assert (work_dir / "translate_checkpoint.json").is_file()
        output = output_dir / "result.srt"
        output.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("result.srt", "subtitle", output.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        record = manager.submit(params, input_file, "cancel-me.mp4")
        assert started.wait(3.0)
        canceled = manager.cancel(record.id)
        assert canceled is not None
        final = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id))
                and job.status == JobStatus.CANCELED
                else None
            )
        )
        assert final.status == JobStatus.CANCELED
        retry_dir = settings.output_dir / record.id / "retry"
        assert (retry_dir / "asr_checkpoint.jsonl").is_file()
        assert (retry_dir / "transcript.json").is_file()
        assert (retry_dir / "translate_checkpoint.json").is_file()
        assert not (settings.work_dir / record.id).exists()

        restarted, action, reused = manager.retry_failed_job(record.id)
        assert action == "queued"
        assert reused is True
        assert restarted is not None and restarted.status == JobStatus.QUEUED
        assert restarted.progress == 65.0
        done = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id))
                and job.status == JobStatus.DONE
                else None
            )
        )
        assert done.status == JobStatus.DONE
        assert attempts == 2
    finally:
        manager.shutdown()


def test_canceled_queued_job_can_restart_without_cache(settings, tmp_path):
    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    release = threading.Event()
    started = threading.Event()

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        if input_path.name == "blocker.mp4":
            started.set()
            while not release.is_set():
                check_cancel()
                time.sleep(0.01)
        out = output_dir / "out.srt"
        out.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("out.srt", "subtitle", out.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        blocker = tmp_path / "blocker.mp4"
        blocker.write_bytes(b"b")
        queued_file = tmp_path / "queued.mp4"
        queued_file.write_bytes(b"q")
        params = JobParams(target_lang="zh", source_lang="ja")
        manager.submit(params, blocker, "blocker.mp4")
        assert started.wait(3.0)
        queued = manager.submit(params, queued_file, "queued.mp4")
        canceled = manager.cancel(queued.id)
        assert canceled is not None and canceled.status == JobStatus.CANCELED

        restarted, action, reused = manager.retry_failed_job(queued.id)
        assert action == "queued"
        assert reused is False
        assert restarted is not None and restarted.status == JobStatus.QUEUED
        release.set()
        done = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(queued.id))
                and job.status == JobStatus.DONE
                else None
            )
        )
        assert done.status == JobStatus.DONE
    finally:
        release.set()
        manager.shutdown()


def test_stage_lock_wait_is_excluded_from_elapsed_time(settings, tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from subtitledock import jobs as jobs_mod

    settings.ensure_dirs()
    clock = [datetime(2026, 1, 1, tzinfo=timezone.utc)]

    def fake_now_ms() -> str:
        return clock[0].isoformat(timespec="milliseconds")

    monkeypatch.setattr(jobs_mod, "utc_now_iso_ms", fake_now_ms)
    input_file = tmp_path / "waiting.mp4"
    input_file.write_bytes(b"source")
    snapshots: list[dict[str, object]] = []
    mux_wait_reached = threading.Event()
    release_mux_wait = threading.Event()

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        report(Stage.EXTRACTING, 2.0, waiting_for="extracting")
        clock[0] += timedelta(seconds=3)
        report(Stage.EXTRACTING, 2.0, waiting_for="")
        report(Stage.TRANSLATING, 68.0, waiting_for="translating")
        clock[0] += timedelta(seconds=2)
        # A normal progress report during the wait must not end the pause.
        report(Stage.TRANSLATING, 70.0)
        clock[0] += timedelta(seconds=1)
        report(Stage.TRANSLATING, 72.0, waiting_for="")
        report(Stage.MUXING, 92.0, waiting_for="muxing")
        clock[0] += timedelta(milliseconds=500)
        # Hold the job in its transient waiting state until the test inspects
        # the persisted record; polling without this gate is racy on fast CI.
        mux_wait_reached.set()
        assert release_mux_wait.wait(5.0)
        out = output_dir / "out.srt"
        out.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
        return PipelineResult(
            artifacts=[Artifact("out.srt", "subtitle", out.stat().st_size)],
            warnings=[],
            detected_language="ja",
            translated=True,
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        job = manager.submit(
            JobParams(target_lang="zh", source_lang="ja"),
            input_file,
            "waiting.mp4",
        )
        # Inspect the persisted record while the job is still waiting inside
        # its runner: paused time is closed waits only; the open wait start is
        # exposed so clients can freeze their timer.
        assert mux_wait_reached.wait(3.0), "job never reported the muxing wait"
        current = manager.store.get(job.id)
        assert current is not None
        if current.waiting_for == "muxing":
            snapshots.append(
                {
                    "waiting_for": current.waiting_for,
                    "waited_ms": current.waited_ms,
                    "stage_waited_ms": current.stage_waited_ms,
                    "wait_started_at": current.wait_started_at,
                }
            )
        release_mux_wait.set()
        assert snapshots, "job never persisted the muxing wait state"
        assert snapshots[0]["waiting_for"] == "muxing"
        assert snapshots[0]["waited_ms"] == 6000
        assert snapshots[0]["stage_waited_ms"] == 0
        assert str(snapshots[0]["wait_started_at"]).startswith("2026-01-01T00:00:06.000")

        done = _wait_for(
            lambda: (
                job_state
                if (job_state := manager.store.get(job.id))
                and job_state.status == JobStatus.DONE
                else None
            )
        )
        assert done.waiting_for is None
        assert done.wait_started_at is None
        assert done.waited_ms == 6500
        assert done.stage_waited_ms == 500
    finally:
        release_mux_wait.set()
        manager.shutdown()


def test_store_migrates_wait_timing_columns(settings):
    import sqlite3

    store = JobStore(settings.db_path)
    store.initialize()
    with sqlite3.connect(str(settings.db_path)) as conn:
        for column in ("waited_ms", "stage_waited_ms", "wait_started_at"):
            conn.execute(f"ALTER TABLE jobs DROP COLUMN {column}")
        conn.commit()

    migrated = JobStore(settings.db_path)
    migrated.initialize()
    with sqlite3.connect(str(settings.db_path)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
    assert {"waited_ms", "stage_waited_ms", "wait_started_at"} <= columns


def test_remux_replace_updates_job_path_to_new_mp4(settings, tmp_path):
    settings.ensure_dirs()
    input_file = tmp_path / "legacy.avi"
    input_file.write_bytes(b"source")

    def runner(input_path, params_arg, settings_arg, work_dir, output_dir, report, check_cancel):
        mp4 = input_path.with_suffix(".mp4")
        mp4.write_bytes(b"remuxed-video")
        input_path.unlink()
        stat = mp4.stat()
        return PipelineResult(
            artifacts=[],
            warnings=["已将 .avi 转封装为 MP4 并内嵌字幕，替换原文件：" + str(mp4)],
            detected_language="en",
            translated=False,
            output_mode_actual="replace",
            result_size=stat.st_size,
            result_mtime_ns=stat.st_mtime_ns,
            result_path=str(mp4),
        )

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        params = JobParams(target_lang="zh", source_lang="en", output_mode="replace", mux=True)
        record = manager.submit(params, input_file, "legacy.avi")
        done = _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id))
                and job.status == JobStatus.DONE
                else None
            )
        )
        target = tmp_path / "legacy.mp4"
        assert done.input_path == str(target)
        assert done.input_name == "legacy.mp4"
        assert done.result_size == target.stat().st_size
        assert str(target.resolve()) in manager.processed_input_paths()
        again, reason = manager.submit_or_skip(params, target, "legacy.mp4")
        assert again is None
        assert reason == "done"
    finally:
        manager.shutdown()


def test_pause_freezes_running_job_and_holds_queued_jobs(settings, tmp_path):
    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        started.set()
        # Loop on the real check_cancel checkpoint: while paused this blocks
        # until resume(), exercising the freeze behaviour end to end.
        while not release.is_set():
            check_cancel()
            time.sleep(0.01)
        finished.set()
        raise PipelineError("done")

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        first_input = tmp_path / "first.mp4"
        first_input.write_bytes(b"x")
        second_input = tmp_path / "second.mp4"
        second_input.write_bytes(b"y")

        running = manager.submit(JobParams(), first_input, "first.mp4")
        assert started.wait(3.0)

        # Pause with the first job in flight; submit a second job that must not
        # start while the queue is paused.
        assert manager.pause() is True
        assert manager.is_paused is True
        queued = manager.submit(JobParams(), second_input, "second.mp4")
        time.sleep(0.3)
        assert manager.store.get(running.id).status == JobStatus.RUNNING
        assert manager.store.get(queued.id).status == JobStatus.QUEUED
        assert not finished.is_set()

        # Resume: the frozen job unblocks at its checkpoint and finishes; the
        # queued job is then dispatched by the freed worker.
        assert manager.resume() is True
        assert manager.is_paused is False
        release.set()
        assert finished.wait(3.0)
        _wait_for(
            lambda: (
                job
                if (job := manager.store.get(running.id)) and job.status == JobStatus.FAILED
                else None
            )
        )
        assert started.wait(3.0)
    finally:
        release.set()
        manager.resume()
        manager.shutdown()


def test_pause_is_idempotent_and_resume_releases_checkpoint(settings, tmp_path):
    settings.ensure_dirs()
    manager = JobManager(settings, runner=lambda *a, **k: None)
    manager.start()
    try:
        assert manager.is_paused is False
        assert manager.paused_at is None
        assert manager.pause() is True
        pause_started = manager.paused_at
        assert pause_started is not None
        assert manager.pause() is False
        assert manager.is_paused is True
        assert manager.paused_at == pause_started
        assert manager.resume() is True
        assert manager.resume() is False
        assert manager.is_paused is False
        assert manager.paused_at is None
    finally:
        manager.shutdown()


def test_pause_while_waiting_for_stage_does_not_double_count_wait(settings, tmp_path):
    """Pausing while a job already reports waiting_for must not count the
    frozen interval twice: once in wait_while_paused and again when the wait
    is settled from wait_started_at."""
    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    started = threading.Event()
    release = threading.Event()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        report(Stage.MUXING, 50.0, waiting_for=Stage.MUXING.value)
        started.set()
        while not release.is_set():
            check_cancel()
            time.sleep(0.01)
        report(Stage.MUXING, 55.0, waiting_for="")
        raise PipelineError("done")

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        source = tmp_path / "video.mp4"
        source.write_bytes(b"x")
        record = manager.submit(JobParams(), source, "video.mp4")
        assert started.wait(3.0)
        assert manager.pause() is True
        time.sleep(1.0)
        assert manager.resume() is True
        release.set()
        job = _wait_for(
            lambda: (
                item
                if (item := manager.store.get(record.id))
                and item.status == JobStatus.FAILED
                else None
            )
        )
        # The wait ran ~1.0s in total (pause included). Double counting would
        # have produced ~2s; a single settlement stays close to ~1s.
        assert 800 <= job.waited_ms < 1600
    finally:
        release.set()
        manager.resume()
        manager.shutdown()


def test_cancel_interrupts_paused_job(settings, tmp_path):
    settings.ensure_dirs()
    settings.max_concurrent_jobs = 1
    started = threading.Event()

    def runner(input_path, params, settings_arg, work_dir, output_dir, report, check_cancel):
        started.set()
        while True:
            check_cancel()
            time.sleep(0.01)

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        source = tmp_path / "video.mp4"
        source.write_bytes(b"x")
        record = manager.submit(JobParams(), source, "video.mp4")
        assert started.wait(3.0)
        assert manager.pause() is True
        time.sleep(0.1)
        # Cancelling while paused must interrupt the blocked checkpoint rather
        # than waiting for resume(). RUNNING jobs are canceled asynchronously
        # via the event, so wait for the worker to observe it.
        assert manager.cancel(record.id) is not None
        _wait_for(
            lambda: (
                job
                if (job := manager.store.get(record.id))
                and job.status == JobStatus.CANCELED
                else None
            )
        )
    finally:
        manager.resume()
        manager.shutdown()


def test_retry_handles_stale_nas_path_without_crashing(settings, tmp_path, monkeypatch):
    """A broken CIFS mount makes Path.is_file() raise OSError (Errno 112).

    Both retry_failed_job (single) and retry_failed_jobs (batch) must treat
    that as a missing source / skip instead of aborting with an exception —
    otherwise one stale path breaks the entire batch retry.
    """
    settings.ensure_dirs()
    input_file = tmp_path / "stale.mp4"
    input_file.write_bytes(b"x")
    store = JobStore(settings.db_path)
    store.initialize()
    now = utc_now_iso()
    record = JobRecord(
        id="stale-nas-job",
        status=JobStatus.FAILED,
        stage=Stage.PROBING,
        progress=10.0,
        input_path=str(input_file),
        input_name="stale.mp4",
        params=JobParams(),
        error="输入文件不存在：/inbox/stale.mp4",
        created_at=now,
        updated_at=now,
    )
    store.create(record)

    real_is_file = Path.is_file

    def raising_is_file(self):
        if str(self) == str(input_file):
            raise OSError(112, "Host is down")
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", raising_is_file)

    manager = JobManager(settings, runner=lambda *a, **k: None)
    result, action, reused = manager.retry_failed_job(record.id)
    assert action == "source_missing"
    assert result is not None and result.status == JobStatus.FAILED

    # Batch retry must not raise; the stale job is skipped.
    retried, reused_n, skipped = manager.retry_failed_jobs()
    assert retried == 0
    assert skipped >= 1


def test_auto_skipped_chinese_job_is_recorded_as_skipped(settings):
    from subtitledock.errors import SourceLanguageSkipped

    settings.ensure_dirs()
    video = settings.inbox_dir / "cn.mp4"
    video.write_bytes(b"video")

    def runner(*args, **kwargs):
        raise SourceLanguageSkipped("zh", 0.97)

    manager = JobManager(settings, runner=runner)
    manager.start()
    try:
        record = manager.submit(JobParams(target_lang="zh"), video, "cn.mp4")
        skipped = _wait_for(
            lambda: (
                current
                if (current := manager.store.get(record.id)) is not None
                and current.status == JobStatus.SKIPPED
                else None
            )
        )
        assert skipped.stage == Stage.SKIPPED
        assert skipped.detected_language == "zh"
        assert "中文" in (skipped.error or "")
    finally:
        manager.shutdown()
