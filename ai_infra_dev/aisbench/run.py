"""Run AISBench against an existing inference endpoint."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from ai_infra_dev.common.completers import config_tree
from ai_infra_dev.common.remote import resolve_repo_path
from .plan import Stage, option_value, read_plan, stages
from .summary import SUMMARY_NAME, write_summary


def build_command(
    stage: Stage,
    config_file: Path,
    *,
    address: str | None,
    port: int | None,
    model_name: str | None,
    tokenizer_path: str | None,
    work_dir: Path,
) -> list[str]:
    """Build one performance or accuracy invocation for a native task config."""
    command = ["ais_bench", *stage.args]
    for flag, value in (("--host-ip", address), ("--host-port", port), ("--model-name", model_name), ("--path", tokenizer_path)):
        if value is None:
            continue
        native = option_value(stage.args, flag)
        if native is None:
            command.extend((flag, str(value)))
        elif native != str(value):
            raise ValueError(f"{stage.id}: {flag} {native!r} 与指定的端点参数 {value!r} 冲突")
    # A managed option terminates native nargs='+' arguments before the positional config.
    return [*command, "--work-dir", str(work_dir), str(config_file)]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plan", type=Path, help="按顺序执行 Pkl 计划中的所有 AISBench 任务").completer = config_tree("ai_infra_dev/configs/aisbench")
    parser.add_argument("--perf-config", help="AISBench 性能任务配置")
    parser.add_argument("--accuracy-config", help="AISBench 精度任务配置")
    parser.add_argument("--concurrency", nargs="+", type=int, help="逐档执行，每档请求数等于并发数")
    parser.add_argument("--host-ip", help="覆盖原生配置的推理服务地址")
    parser.add_argument("--host-port", type=int, help="覆盖原生配置的服务端口")
    parser.add_argument("--model-name", help="覆盖原生配置的服务模型名")
    parser.add_argument("--path", help="覆盖原生配置的模型/tokenizer 路径")
    parser.add_argument("--dataset-cache", type=Path, help="AISBench 数据缓存，默认沿用环境变量")
    parser.add_argument("--output", required=True, type=Path, help="新建的原始结果目录")
    parser.add_argument("--group", default="standalone", help="写入汇总 CSV 的组名")
    parser.add_argument("--dry-run", action="store_true", help="仅打印命令")


def _task_path(directory: Path, value: str) -> Path:
    return resolve_repo_path(directory, value, label="任务路径")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    directory = Path.cwd()
    try:
        if args.plan:
            if args.perf_config or args.accuracy_config or args.concurrency:
                parser.error("--plan 不能与 --perf-config、--accuracy-config 或 --concurrency 一起使用")
            directory = args.plan.expanduser().resolve().parent
            settings = read_plan(args.plan)
        else:
            if args.host_port is None or not args.model_name or not args.path:
                parser.error("快捷运行需要 --host-port、--model-name 和 --path；也可用 --plan 引用完整原生配置")
            if args.host_ip is None:
                args.host_ip = "127.0.0.1"
            if bool(args.perf_config) != bool(args.concurrency):
                parser.error("--perf-config 和 --concurrency 必须一起指定")
            task_list: list[dict] = []
            if args.perf_config:
                for n in args.concurrency:
                    task_list.append({
                        "name": "perf",
                        "config": args.perf_config,
                        "aisbench_args": ["--mode", "perf", "--batch-size", str(n), "--num-prompts", str(n)],
                    })
            if args.accuracy_config:
                task_list.append({
                    "name": "accuracy",
                    "config": args.accuracy_config,
                    "aisbench_args": ["--mode", "all", "--dump-eval-details"],
                })
            settings = {"tasks": task_list}
        jobs = stages(settings)
    except ValueError as error:
        parser.error(str(error))
    if not jobs:
        parser.error("请配置至少一个测评任务（--plan、--perf-config 或 --accuracy-config）")
    if not args.group or Path(args.group).name != args.group or args.group in {".", ".."}:
        parser.error("--group 需要一个目录名")
    environment = None
    if args.dataset_cache or (not args.plan and "AIS_BENCH_DATASETS_CACHE" not in os.environ):
        cache = (args.dataset_cache or Path("aisbench-inputs")).expanduser().resolve()
        environment = {**os.environ, "AIS_BENCH_DATASETS_CACHE": str(cache)}
    output = args.output.expanduser().resolve()
    group_dir = output / args.group
    commands = [
        (stage.id, build_command(
            stage, _task_path(directory, stage.config), address=args.host_ip, port=args.host_port,
            model_name=args.model_name, tokenizer_path=args.path, work_dir=group_dir / stage.id,
        ))
        for stage in jobs
    ]
    if args.dry_run:
        for _, command in commands:
            print(shlex.join(command))
        return 0

    output.mkdir(parents=True)
    if args.plan:
        plan = {"tasks": settings["tasks"]}
        (output / "benchmark-plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failed = False
    try:
        for label, command in commands:
            # 先建档位目录，异常退出后汇总仍能标出这一档。
            (group_dir / label).mkdir(parents=True)
            failed |= subprocess.run(command, env=environment, check=False).returncode != 0
    finally:
        if group_dir.is_dir() and any(stage.kind == "perf" for stage in jobs):
            path = output / SUMMARY_NAME
            if write_summary(output, path):
                print(path)
    return int(failed)
