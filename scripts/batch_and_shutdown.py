"""Submit a recursive batch to the running SubtitleDock service and shut down the host when done.

This helper runs on the Windows host (not inside the container), because a Linux
container cannot safely power off the Windows machine. It only uses the standard
library, so it needs no virtual environment.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ACTIVE_STATUSES = {"queued", "running"}
TERMINAL_STATUSES = {"done", "failed", "canceled"}


def make_api(base_url: str):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(method: str, path: str, payload: object | None = None, timeout: float = 30.0):
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            base_url.rstrip("/") + path, data=data, headers=headers, method=method
        )
        try:
            with opener.open(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
                detail = data.get("detail", data) if isinstance(data, dict) else data
            except json.JSONDecodeError:
                detail = raw
            if not isinstance(detail, str):
                detail = json.dumps(detail, ensure_ascii=False)
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接 SubtitleDock 服务：{exc.reason}") from exc

    return call


def wait_for_service(api, base_url: str, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    last_error = "服务未响应"
    while time.time() < deadline:
        try:
            return api("GET", "/api/health", timeout=3.0)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            time.sleep(1.0)
    raise RuntimeError(f"SubtitleDock 服务未就绪（{base_url}）：{last_error}")


def confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print("非交互环境需要加 --yes 才会继续。")
        return False
    try:
        answer = input(prompt + " [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def schedule_shutdown(delay_seconds: int) -> None:
    if os.name != "nt":
        raise RuntimeError("自动关机仅支持 Windows 主机。")
    shutdown = os.path.join(
        os.environ.get("SystemRoot", r"C:\Windows"), "System32", "shutdown.exe"
    )
    if not os.path.isfile(shutdown):
        shutdown = shutil.which("shutdown") or "shutdown"
    command = [shutdown, "/s", "/t", str(max(0, delay_seconds))]
    if delay_seconds > 0:
        command += ["/c", "SubtitleDock batch finished"]
    subprocess.run(command, check=True)
    if delay_seconds > 0:
        print(f"Windows 将在 {delay_seconds} 秒后关机。取消请立即运行：shutdown /a")
    else:
        print("Windows 正在关机。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="递归提交本地视频文件夹中的全部视频；全部完成后关闭 Windows 主机。",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:18000")
    parser.add_argument(
        "--target",
        choices=["zh", "en", "ja", "ko", "es", "fr", "de", "ru", "pt", "it"],
        default="zh",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "zh", "en", "ja", "ko", "es", "fr", "de", "ru", "pt", "it"],
        default="auto",
    )
    parser.add_argument("--model", default=None, help="Whisper 模型；不填使用服务端默认")
    parser.add_argument(
        "--output-mode",
        choices=["sidecar", "mp4", "replace"],
        default="sidecar",
        help=(
            "sidecar=只把 SRT 写到视频同目录（默认），mp4=另生成带字幕视频，"
            "replace=内嵌字幕并原子替换原视频（失败自动回退为外挂 SRT）"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略已处理记录，强制重新处理全部匹配的视频",
    )
    parser.add_argument(
        "--confirm-existing",
        action="store_true",
        help="即使视频同目录或视频内已有目标语言字幕，也重新处理（默认跳过）",
    )
    parser.add_argument("--limit", type=int, default=5000, help="最多提交多少个视频")
    parser.add_argument("--no-recursive", action="store_true", help="只处理顶层目录，不递归子目录")
    parser.add_argument("--glossary", default="", help="术语表文本，每行 source=target")
    parser.add_argument("--glossary-file", default=None, help="术语表文件（UTF-8）")
    parser.add_argument(
        "--shutdown-delay", type=int, default=60, help="任务全部完成后再等待多少秒关机"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只提交、等待并打印结果，不实际执行关机",
    )
    parser.add_argument(
        "--shutdown-on-failure",
        action="store_true",
        help="即使有任务失败/取消也照样关机（默认不关机）",
    )
    parser.add_argument(
        "--watch-only",
        action="store_true",
        help="不提交新批次，只等待当前已排队/运行中的任务完成后关机",
    )
    parser.add_argument("--yes", action="store_true", help="跳过确认提示")
    parser.add_argument("--poll-interval", type=float, default=5.0, help="轮询间隔（秒）")
    args = parser.parse_args(argv)

    if args.limit < 1 or args.limit > 5000:
        print("batch limit 必须在 1..5000 之间。")
        return 2
    if args.poll_interval < 0.2:
        args.poll_interval = 0.2
    if not (0 <= args.shutdown_delay <= 3600):
        print("shutdown-delay 必须在 0..3600 秒之间。")
        return 2

    api = make_api(args.base_url)
    try:
        health = wait_for_service(api, args.base_url)
    except Exception as exc:  # noqa: BLE001
        print(exc)
        return 1
    print(
        "服务正常："
        f"ASR={health.get('asr_device')}/{health.get('asr_model')}，"
        f"LLM={health.get('llm_model')}，Key={'已配置' if health.get('llm_has_api_key') else '未配置'}"
    )

    glossary = args.glossary
    if args.glossary_file:
        try:
            glossary = (glossary + "\n" + Path(args.glossary_file).read_text(encoding="utf-8-sig")).strip()
        except OSError as exc:
            print(f"读取术语表失败：{exc}")
            return 2
    options = {
        "target_lang": args.target,
        "source_lang": args.source,
        "model": args.model or None,
        "mux": args.output_mode in {"mp4", "replace"},
        "output_mode": args.output_mode,
        "glossary": glossary,
    }

    try:
        if args.watch_only:
            existing = api("GET", "/api/jobs?limit=5000")
            active = [job for job in existing if job.get("status") in ACTIVE_STATUSES]
            if not active:
                print("当前没有排队或运行中的任务，不执行关机。")
                return 1
            if not confirm(
                f"将等待当前 {len(active)} 个活动任务全部结束，然后关机。继续？",
                args.yes,
            ):
                print("已取消。")
                return 1
            tracked_ids = {job["id"] for job in active}
            print(f"开始监控 {len(tracked_ids)} 个任务；全部完成后将关机。")
        else:
            if not confirm(
                "将通过 API 递归提交本地视频文件夹里的全部视频，"
                f"全部完成后关机（目标语言 {args.target}，输出 {args.output_mode}）。继续？",
                args.yes,
            ):
                print("已取消。")
                return 1
            payload = {
                "options": options,
                "recursive": not args.no_recursive,
                "limit": args.limit,
                "skip_processed": not args.force,
                "confirm_existing": args.confirm_existing,
            }
            result = api("POST", "/api/jobs/batch", payload, timeout=300.0)
            jobs = result.get("jobs", [])
            skipped = result.get("skipped", [])
            if skipped:
                existing_skipped = sum(
                    1 for item in skipped if item.get("reason") == "existing"
                )
                extra = (
                    f"（其中已有目标语言字幕 {existing_skipped} 个，"
                    "可加 --confirm-existing 强制处理）"
                    if existing_skipped
                    else ""
                )
                print(f"已跳过 {len(skipped)} 个已处理、进行中或已有目标语言字幕的视频{extra}。")
            if not jobs:
                print("没有需要新提交的任务，不执行关机。")
                return 0
            tracked_ids = {job["id"] for job in jobs}
            print(f"已提交 {len(tracked_ids)} 个任务，等待处理完成...")
    except Exception as exc:  # noqa: BLE001
        print(exc)
        return 1

    last_report = 0.0
    final_jobs: dict[str, dict] = {}
    try:
        while True:
            jobs = api("GET", "/api/jobs?limit=5000", timeout=30.0)
            by_id = {job["id"]: job for job in jobs}
            active = [job for job in jobs if job.get("status") in ACTIVE_STATUSES]
            own = [by_id.get(job_id) for job_id in tracked_ids]
            missing = sum(1 for job in own if job is None)
            done = sum(1 for job in own if job is not None and job.get("status") == "done")
            failed = sum(
                1
                for job in own
                if job is not None and job.get("status") in {"failed", "canceled"}
            )
            now = time.time()
            if now - last_report >= 10.0:
                print(
                    f"[{time.strftime('%H:%M:%S')}] 进行中 {len(active)}，"
                    f"等待/运行 {len(tracked_ids) - done - failed - missing}，"
                    f"成功 {done}，失败/取消 {failed}"
                    + (f"，列表中缺失 {missing}" if missing else ""),
                    flush=True,
                )
                last_report = now
            if not active:
                if missing:
                    print("任务列表中没有找到全部批次任务，无法确认结果，不执行关机。")
                    return 2
                if all(job is not None and job.get("status") in TERMINAL_STATUSES for job in own):
                    final_jobs = {job["id"]: job for job in own if job is not None}
                    break
            time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        print("\n已停止监控，不会关机。")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"监控过程中出错，不执行关机：{exc}")
        return 1

    failed_jobs = [job for job in final_jobs.values() if job.get("status") != "done"]
    done_count = len(final_jobs) - len(failed_jobs)
    print(f"批次结束：成功 {done_count}，失败/取消 {len(failed_jobs)}")
    if failed_jobs:
        for job in failed_jobs[:20]:
            print(
                f"  - {job['id']} [{job.get('status')}] {job.get('input_name')}: "
                f"{job.get('error') or '无错误信息'}"
            )
        if len(failed_jobs) > 20:
            print(f"  ... 另有 {len(failed_jobs) - 20} 个失败任务")
        if not args.shutdown_on_failure:
            print("存在失败或取消的任务，默认不关机。")
            return 2
    if args.dry_run:
        print("dry-run：已跳过关机。")
        return 0
    try:
        schedule_shutdown(args.shutdown_delay)
    except Exception as exc:  # noqa: BLE001
        print(f"安排关机失败：{exc}")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
