"""Command line interface: serve, doctor, download-models and batch make."""

from __future__ import annotations

import argparse
import logging
import shutil
import signal
import sys
import threading
import uuid
from pathlib import Path

from . import __version__
from .asr import device_info, download_model_weights
from . import bandwidth, skipzh
from .config import Settings
from .errors import JobCancelled
from .files import safe_output_stem
from .languages import SOURCE_LANGUAGES, TARGET_LANGUAGES
from .schemas import JobParams, Stage
from .pipeline import run_pipeline

STAGE_LABELS = {
    Stage.QUEUED: "排队中",
    Stage.PROBING: "读取媒体信息",
    Stage.EXTRACTING: "提取音频",
    Stage.TRANSCRIBING: "语音识别",
    Stage.SEGMENTING: "切分字幕",
    Stage.TRANSLATING: "翻译",
    Stage.RENDERING: "生成字幕",
    Stage.MUXING: "封装 MP4",
    Stage.DONE: "完成",
    Stage.FAILED: "失败",
    Stage.CANCELED: "已取消",
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subtitledock",
        description="SubtitleDock：Whisper 识别 + OpenAI 兼容 LLM 翻译 + 双语字幕 + 安全内嵌替换原视频",
    )
    parser.add_argument("--version", action="version", version=f"SubtitleDock {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="启动 Web 界面与 API 服务")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    doctor = sub.add_parser("doctor", help="检查 FFmpeg、GPU、模型与配置")
    doctor.add_argument("--verbose", action="store_true")

    download = sub.add_parser("download-models", help="预下载 Whisper 模型")
    download.add_argument(
        "models",
        nargs="*",
        help="模型别名或 owner/repo，如 large-v3、large-v3-turbo；不填则使用 ASR_MODEL",
    )

    make = sub.add_parser("make", help="直接处理一个或多个视频文件（批处理）")
    make.add_argument("inputs", nargs="+", help="输入视频文件路径")
    make.add_argument(
        "--target", choices=list(TARGET_LANGUAGES), default="zh", help="目标语言（如 zh/en/ja/ko/es/fr/de/ru/pt/it）"
    )
    make.add_argument(
        "--source",
        choices=list(SOURCE_LANGUAGES),
        default="auto",
        help="源语言（auto 或 zh/en/ja/ko/es/fr/de/ru/pt/it）",
    )
    make.add_argument("--model", default=None, help="Whisper 模型，如 large-v3")
    make.add_argument("--output-dir", default=None, help="输出目录（默认 data/output/cli）")
    make.add_argument("--no-mux", action="store_true", help="只生成字幕，不封装 MP4")
    make.add_argument(
        "--sidecar",
        action="store_true",
        help="仅生成字幕，并把 SRT 直接写入输入视频同目录（不复制视频）",
    )
    make.add_argument("--glossary", default="", help="术语表文本，每行 source=target")
    make.add_argument("--glossary-file", default=None, help="术语表文件（UTF-8）")
    return parser


def _configure_logging(settings: Settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _cmd_serve(settings: Settings,args: argparse.Namespace) -> int:
    import uvicorn

    from .web import create_app

    app = create_app(settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level=settings.log_level.lower())
    return 0


def _cmd_doctor(settings: Settings, args: argparse.Namespace) -> int:
    ok = True
    print(f"SubtitleDock {__version__}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"ASR_MODEL: {settings.asr_model}")
    print(f"HF_ENDPOINT: {settings.hf_endpoint or '(huggingface.co)'}")
    print(f"LLM_BASE_URL: {settings.llm_base_url}")
    print(f"LLM_MODEL: {settings.llm_model}")
    print(f"LLM_API_KEY: {'已配置' if settings.llm_api_key else '未配置'}")

    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        print(f"{tool}: {path or '未找到'}")
        if not path:
            ok = False

    info = device_info(settings)
    print(
        "ASR 设备: "
        f"{info['device']} / compute_type={info['compute_type']} "
        f"(requested={info['requested_device']}, cuda_devices={info['cuda_device_count']})"
    )
    if info["device"] != "cuda":
        if str(info["requested_device"]).lower() == "cuda":
            print("  错误：指定了 ASR_DEVICE=cuda，但没有检测到可用的 NVIDIA GPU。")
            ok = False
        elif info["cuda_device_count"] == 0:
            print("  提示：当前会使用 CPU 推理（较慢）。若在 Docker 中运行，请检查 GPU 是否传入容器。")
    try:
        import ctranslate2

        print(f"CTranslate2: {ctranslate2.__version__}")
        import faster_whisper

        print(f"faster-whisper: {getattr(faster_whisper, '__version__', '已安装')}")
    except Exception as exc:  # noqa: BLE001
        print(f"ASR 依赖导入失败：{exc}")
        ok = False

    try:
        settings.ensure_dirs()
        for directory in (settings.data_dir, settings.output_dir, settings.inbox_dir):
            directory.mkdir(parents=True, exist_ok=True)
            probe = directory / ".subtitledock_write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        print(f"目录可写: {settings.data_dir}, {settings.output_dir}, {settings.inbox_dir}")
    except Exception as exc:  # noqa: BLE001
        print(f"目录不可写：{exc}")
        ok = False

    print(f"模型缓存目录: {settings.whisper_cache_dir}")
    print(f"数据库: {settings.db_path}")
    print("检查结果：" + ("通过" if ok else "存在问题，请查看以上提示"))
    return 0 if ok else 1


def _cmd_download(settings: Settings, args: argparse.Namespace) -> int:
    settings.ensure_dirs()
    models = args.models or [settings.asr_model]
    failed = 0
    for model in models:
        print(f"下载模型 {model}（源：{settings.hf_endpoint or 'huggingface.co'}）...")
        try:
            path = download_model_weights(settings, model)
            print(f"完成：{path}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"失败：{exc}")
    return 1 if failed else 0


def _unique_output_dir(base: Path, stem: str) -> Path:
    candidate = base / stem
    suffix = 2
    while candidate.exists():
        candidate = base / f"{stem}_{suffix}"
        suffix += 1
    return candidate


def _cmd_make(settings: Settings, args: argparse.Namespace) -> int:
    settings.ensure_dirs()
    glossary_parts = []
    if args.glossary:
        glossary_parts.append(args.glossary)
    if args.glossary_file:
        try:
            glossary_parts.append(Path(args.glossary_file).read_text(encoding="utf-8-sig"))
        except OSError as exc:
            print(f"读取术语表失败：{exc}")
            return 2
    glossary = "\n".join(glossary_parts).strip()

    try:
        params = JobParams(
            target_lang=args.target,
            source_lang=args.source,
            model=args.model or None,
            mux=not args.no_mux,
            output_mode="sidecar" if args.sidecar else None,
            glossary=glossary,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"参数错误：{exc}")
        return 2

    base_output = Path(args.output_dir) if args.output_dir else settings.output_dir / "cli"
    base_output.mkdir(parents=True, exist_ok=True)
    succeeded = 0
    failed = 0
    cancelled = False

    for raw_input in args.inputs:
        if cancelled:
            break
        input_path = Path(raw_input)
        if not input_path.is_file():
            print(f"[跳过] 文件不存在：{input_path}")
            failed += 1
            continue

        stem = safe_output_stem(input_path.name)
        output_dir = _unique_output_dir(base_output, stem)
        output_dir.mkdir(parents=True, exist_ok=True)
        work_dir = settings.work_dir / f"cli-{uuid.uuid4().hex[:8]}"
        work_dir.mkdir(parents=True, exist_ok=True)

        cancel_event = threading.Event()
        previous_handler = signal.getsignal(signal.SIGINT)

        def handle_sigint(_signum, _frame) -> None:
            if not cancel_event.is_set():
                print("\n收到中断信号，正在取消当前任务...")
            cancel_event.set()

        def check_cancel() -> None:
            if cancel_event.is_set():
                raise JobCancelled()

        try:
            signal.signal(signal.SIGINT, handle_sigint)
        except (ValueError, OSError):
            previous_handler = None

        printed_stage = None
        printed_bucket = -1

        def report(stage: Stage, progress: float, **_details: object) -> None:
            nonlocal printed_stage, printed_bucket
            bucket = int(progress // 10)
            if stage != printed_stage or bucket != printed_bucket:
                print(f"  [{progress:5.1f}%] {STAGE_LABELS.get(stage, stage.value)}")
                printed_stage = stage
                printed_bucket = bucket

        print(f"处理：{input_path} -> 目标语言 {params.target_lang}")
        try:
            result = run_pipeline(
                input_path,
                params,
                settings,
                work_dir,
                output_dir,
                report,
                check_cancel,
            )
            succeeded += 1
            print("  完成：")
            for artifact in result.artifacts:
                print(f"    - {artifact.kind}: {output_dir / artifact.name}")
            for warning in result.warnings:
                print(f"    ! {warning}")
        except JobCancelled:
            cancelled = True
            print("  已取消。")
        except KeyboardInterrupt:
            cancelled = True
            print("  已取消。")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  [失败] {exc}")
            logging.getLogger(__name__).debug("pipeline failure", exc_info=True)
        finally:
            if previous_handler is not None:
                try:
                    signal.signal(signal.SIGINT, previous_handler)
                except (ValueError, OSError):
                    pass
            shutil.rmtree(work_dir, ignore_errors=True)

    print(f"批处理结束：成功 {succeeded}，失败 {failed}" + ("，已取消剩余任务" if cancelled else ""))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        settings = Settings()
    except Exception as exc:  # noqa: BLE001
        print(f"配置错误：{exc}")
        return 2
    _configure_logging(settings)
    bandwidth.configure(
        bandwidth.load_limit(settings.data_dir, settings.nas_bandwidth_limit_mbps)
    )
    skipzh.configure(
        skipzh.load_enabled(settings.data_dir, settings.asr_skip_chinese_source)
    )

    try:
        if args.command == "serve":
            return _cmd_serve(settings, args)
        if args.command == "doctor":
            return _cmd_doctor(settings, args)
        if args.command == "download-models":
            return _cmd_download(settings, args)
        if args.command == "make":
            return _cmd_make(settings, args)
    except KeyboardInterrupt:
        return 130
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
