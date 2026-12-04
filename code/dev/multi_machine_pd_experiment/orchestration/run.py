"""Deploy configured P/D groups and run selected AISBench stages."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script(path: str, *args: str | Path) -> list[str]:
    return [sys.executable, str(ROOT / path), *map(str, args)]


def _run_source() -> dict:
    from ssh_common.remote import REPO_ROOT

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True, timeout=10).strip()

    return {
        "ai_infra_dev_commit": git("rev-parse", "--verify", "HEAD"),
        "experiment_files_dirty": bool(git("status", "--porcelain", "--", "code/dev", "ssh/ssh2", "ssh/ssh_common")),
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=ROOT / "deployment-a5-128-129.yaml", help="全局部署清单")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--step", type=int, help="从第 N 条 AISBench 测评开始，编号见 --dry-run")
    selection.add_argument("--stage", help="只跑指定测评，如 accuracy 或 perf-c64；编号见 --dry-run")
    parser.add_argument("--group", help="仅执行指定的部署组")
    parser.add_argument("--reuse", type=Path, metavar="RUN_DIR", help="从先前实验的本地输出目录续跑 GPQA")
    parser.add_argument("--output", type=Path, help="新建的本地日志目录")
    parser.add_argument("--dry-run", action="store_true", help="打印部署与测评命令")
    commands = parser.add_subparsers(dest="experiment_action")
    prepare = commands.add_parser(
        "prepare", help="在现有容器和工作树中准备隔离 runtime",
        description="校验模型文件，离线安装缺失的 runtime，再检查 Python 导入和原生算子。"
        "请先准备容器、源码和原生算子。测评数据使用 code/dev aisbench prepare 单独生成。",
    )
    prepare.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="全局部署清单")
    prepare.add_argument("--group", default=argparse.SUPPRESS, help="仅准备指定的部署组")
    prepare.add_argument("--output", type=Path, default=argparse.SUPPRESS, help="新建的本地预检日志目录")
    prepare.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS, help="预览准备计划，无需连接远端")
    prepare.set_defaults(command_parser=prepare)


def _prepare(args: argparse.Namespace, parser: argparse.ArgumentParser, manifest: Path, config: dict) -> int:
    from tempfile import mkdtemp

    from ..deployment import ascend_worktree

    groups = [args.group] if args.group is not None else list(config["groups"])
    worktrees = {}
    for group in groups:
        if not (worktree := ascend_worktree(config, group)):
            parser.error(f"prepare 需要在 {group} 配置 vllm_ascend_worktree")
        worktrees.setdefault(worktree, group)
    if not worktrees:
        parser.error("prepare 需要至少一个部署组")
    output = None
    if not args.dry_run:
        if args.output is None:
            root = Path.home() / "ai-infra-dev-runtime-data"
            root.mkdir(exist_ok=True)
            output = Path(mkdtemp(prefix="pd-prepare-", dir=root))
        else:
            output = args.output.resolve()
            output.mkdir(parents=True)
    for group in worktrees.values():
        command = _script("vllm-ascend/deploy.py", manifest, "--group", group, "--prepare")
        if output is None:
            command.append("--dry-run")
        else:
            command.extend(["--output", str(output / group)])
        if status := subprocess.run(command, check=False).returncode:
            return status
    return 0


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import yaml
    from aisbench.summary import SUMMARY_NAME, write_summary
    from ssh_common.terminal import color

    from .benchmark import group_steps
    from ..deployment import load_deployment
    from ..network import deployment_addresses

    from ..remote_process import (
        CleanupError,
        hold_script,
        interrupt_on_signal,
        run_script,
    )

    manifest = args.config.resolve()
    try:
        config = load_deployment(manifest)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    groups = list(config["groups"])
    if args.group is not None and args.group not in groups:
        parser.error(f"未知部署组：{args.group}")
    if args.experiment_action == "prepare":
        if args.stage or args.step is not None or args.reuse:
            parser.error("prepare 使用 --group 选择部署组")
        return _prepare(args, parser, manifest, config)
    steps = {group: group_steps(config, group) for group in groups}
    total = sum(map(len, steps.values()))
    step = args.step if args.step is not None else 1
    if not 1 <= step <= total:
        parser.error(f"--step 必须在 1 到 {total} 之间")
    if args.reuse and (not args.group or args.stage != "accuracy"):
        parser.error("--reuse 需要指定 --group 和 --stage accuracy")
    stage_options = ["--stage", args.stage] if args.stage else []
    if args.reuse:
        previous = args.reuse.expanduser().resolve() / args.group
        if not args.dry_run and not (previous / "aisbench-results.tar.gz").is_file():
            parser.error(f"未找到 GPQA 续跑归档：{previous / 'aisbench-results.tar.gz'}")
        stage_options += ["--reuse", previous]
    selected = [(index, group) for index, group in enumerate(groups, start=1)
                if (args.group is None or args.group == group)
                and any(n >= step and (args.stage is None or label == args.stage)
                        for n, (label, _, _) in steps[group].items())]
    if not selected:
        parser.error(f"找不到测评 {args.stage or step}，请用 --dry-run 查看可选测评")
    if args.dry_run:
        for index, group in selected:
            print(color(f"{index}. {group}", "1;94"), flush=True)
            subprocess.run(_script("vllm-ascend/deploy.py", manifest, "--group", group, "--dry-run"), check=True)
            subprocess.run(_script("orchestration/benchmark.py", manifest, "run", "--group", group,
                                   "--step", str(step), *stage_options, "--dry-run"), check=True)
        return 0
    if args.output is None:
        parser.error("实跑需要指定 --output")
    source = _run_source()
    try:
        prefill_ip, decode_ip = deployment_addresses(config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    config["prefill"]["address"] = prefill_ip
    config["decode"]["address"] = decode_ip
    print(f"部署地址 P={prefill_ip} D={decode_ip}", flush=True)

    logs = args.output.resolve()
    logs.mkdir(parents=True)
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    snapshot = logs / "deployment.yaml"
    snapshot.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (logs / "run-id").write_text(run_id + "\n", encoding="utf-8")
    (logs / "run-source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    failed = False
    try:
        for index, group in selected:
            group_logs = logs / group
            group_logs.mkdir()
            options = [
                "--group", group, "--output", group_logs,
                "--config-dir", manifest.parent,
            ]
            print(f"{index}. {group}", flush=True)
            try:
                # 断点续跑进入首组、或切换实验组时检查部署依赖；同组测评共用这次检查。
                with hold_script(_script("vllm-ascend/deploy.py", snapshot, *options)) as deployment:
                    benchmark = _script("orchestration/benchmark.py", snapshot, "run", *options,
                                        "--run-id", run_id, "--step", str(step), *stage_options)
                    failed = run_script(benchmark, active=(deployment,)) != 0
            except CleanupError:
                raise
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                failed = True
                (group_logs / "error.txt").write_text(str(error) + "\n", encoding="utf-8")
                print(f"{group} {error}", file=sys.stderr, flush=True)
            finally:
                archive = _script(
                    "orchestration/benchmark.py", snapshot, "archive", "--group", group,
                    "--run-id", run_id, "--output", group_logs,
                )
                failed |= subprocess.run(archive, check=False).returncode != 0
            if failed:
                break
    except KeyboardInterrupt:
        return 130
    finally:
        summary = logs / SUMMARY_NAME
        if write_summary(logs, summary):
            print(summary, flush=True)
    return int(failed)
