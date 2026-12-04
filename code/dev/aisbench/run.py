"""Run AISBench against an existing inference endpoint."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from .summary import SUMMARY_NAME, write_summary


def build_command(
    config_file: Path,
    *,
    address: str,
    port: int,
    model_name: str,
    tokenizer_path: str,
    work_dir: Path,
    concurrency: int | None,
) -> list[str]:
    """Build one performance or accuracy invocation for a native task config."""
    command = [
        "ais_bench", "--mode", "all" if concurrency is None else "perf",
        "--host-ip", address, "--host-port", str(port),
        "--model-name", model_name, "--path", tokenizer_path,
        "--work-dir", str(work_dir),
    ]
    if concurrency is None:
        command.append("--dump-eval-details")
    else:
        command += ["--batch-size", str(concurrency), "--num-prompts", str(concurrency)]
    return [*command, str(config_file)]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--perf-config", type=Path, help="AISBench 性能任务配置")
    parser.add_argument("--accuracy-config", type=Path, help="AISBench 精度任务配置")
    parser.add_argument("--concurrency", nargs="+", type=int, help="逐档执行，每档请求数等于并发数")
    parser.add_argument("--host-ip", default="127.0.0.1", help="已运行的推理服务地址")
    parser.add_argument("--host-port", required=True, type=int, help="推理服务端口")
    parser.add_argument("--model-name", required=True, help="服务发布的模型名")
    parser.add_argument("--path", required=True, help="AISBench 使用的 tokenizer 路径")
    parser.add_argument("--dataset-cache", type=Path, help="AISBench 数据缓存，默认沿用环境变量")
    parser.add_argument("--output", required=True, type=Path, help="新建的原始结果目录")
    parser.add_argument("--group", default="standalone", help="写入汇总 CSV 的组名")
    parser.add_argument("--dry-run", action="store_true", help="仅打印命令")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not (args.perf_config or args.accuracy_config):
        parser.error("请指定 --perf-config 或 --accuracy-config")
    if bool(args.perf_config) != bool(args.concurrency):
        parser.error("--perf-config 和 --concurrency 必须一起指定")
    concurrency = args.concurrency or []
    if any(n <= 0 for n in concurrency) or len(concurrency) != len(set(concurrency)):
        parser.error("--concurrency 需要互不重复的正整数")
    if not args.group or Path(args.group).name != args.group or args.group in {".", ".."}:
        parser.error("--group 需要一个目录名")
    cache = args.dataset_cache or Path(os.environ.get("AIS_BENCH_DATASETS_CACHE", "aisbench-inputs"))
    environment = {**os.environ, "AIS_BENCH_DATASETS_CACHE": str(cache.expanduser().resolve())}
    output = args.output.expanduser().resolve()
    group_dir = output / args.group
    jobs = [(f"perf-c{n:02}", n, args.perf_config) for n in concurrency]
    if args.accuracy_config:
        jobs.append(("accuracy", None, args.accuracy_config))
    commands = [
        (label, build_command(
            config.expanduser().resolve(), address=args.host_ip, port=args.host_port,
            model_name=args.model_name, tokenizer_path=args.path,
            work_dir=group_dir / label, concurrency=n,
        ))
        for label, n, config in jobs
    ]
    if args.dry_run:
        for _, command in commands:
            print(shlex.join(command))
        return 0

    output.mkdir(parents=True)
    failed = False
    try:
        for label, command in commands:
            # 先建档位目录，异常退出后汇总仍能标出这一档。
            (group_dir / label).mkdir(parents=True)
            failed |= subprocess.run(command, env=environment, check=False).returncode != 0
    finally:
        if concurrency and group_dir.is_dir():
            path = output / SUMMARY_NAME
            if write_summary(output, path):
                print(path)
    return int(failed)
