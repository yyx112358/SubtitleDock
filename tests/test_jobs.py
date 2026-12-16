from __future__ import annotations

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
        artifacts=[Artifact("a.srt", "subtitle", 12)],
        warnings=["w"],
        translated=True,
        detected_language="en",
        latest_source_text="こんにちは",
        latest_translation_text="你好",
        latest_start=1.5,
        latest_end=3.25,
        latest_translation_start=1.8,
        latest_translation_end=3.25,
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
    assert loaded.artifacts == [Artifact("a.srt", "subtitle", 12)]
    assert loaded.warnings == ["w"]
    assert loaded.translated is True
    assert loaded.detected_language == "en"
    assert loaded.latest_start == 1.5
    assert loaded.latest_end == 3.25
    assert loaded.latest_translation_start == 1.8
    assert loaded.latest_translation_end == 3.25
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

    # Editing the source file invalidates the old record too.
    sidecar.write_text("subtitle", encoding="utf-8")
    video.write_bytes(b"video changed")
    assert video.stat().st_size != stat.st_size
    new_job2, reason = manager.submit_or_skip(params, video, "clip.mp4", skip_processed=True)
    assert new_job2 is not None and reason is None
