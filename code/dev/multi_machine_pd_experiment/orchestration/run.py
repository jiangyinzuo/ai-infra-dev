"""Deploy configured P/D groups and run AISBench within a reserved time window."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script(path: str, *args: str | Path) -> list[str]:
    return [sys.executable, str(ROOT / path), *map(str, args)]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=ROOT / "deployment.yaml", help="全局部署清单")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--step", type=int, default=1, help="从第 N 条 AISBench 测评开始，编号见 --dry-run")
    selection.add_argument("--group", help="仅执行指定的部署组")
    parser.add_argument("--window-start", type=datetime.fromisoformat, help="已预约的开始时间（ISO 8601）")
    parser.add_argument("--window-end", type=datetime.fromisoformat, help="已预约的结束时间（ISO 8601）")
    parser.add_argument("--output", type=Path, help="新建的本地日志目录")
    parser.add_argument("--dry-run", action="store_true", help="打印部署与测评命令")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import yaml
    from aisbench.summary import SUMMARY_NAME, write_summary
    from ssh_common.terminal import color

    from .benchmark import group_steps

    from ..remote_process import (
        CleanupError,
        hold_script,
        interrupt_on_signal,
        run_script,
    )

    manifest = args.config.resolve()
    content = manifest.read_bytes()
    try:
        config = yaml.safe_load(content)
    except yaml.YAMLError as error:
        parser.error(str(error))
    groups = list(config["groups"])
    steps = {group: group_steps(config, group) for group in groups}
    if args.group is not None and args.group not in steps:
        parser.error(f"未知部署组：{args.group}")
    total = sum(map(len, steps.values()))
    if not 1 <= args.step <= total:
        parser.error(f"--step 必须在 1 到 {total} 之间")
    selected = [(index, group) for index, group in enumerate(groups, start=1)
                if (args.group is None or args.group == group) and any(n >= args.step for n in steps[group])]
    if args.dry_run:
        for index, group in selected:
            print(color(f"{index}. {group}", "1;94"), flush=True)
            subprocess.run(_script("vllm-ascend/deploy.py", manifest, "--group", group, "--dry-run"), check=True)
            subprocess.run(_script("orchestration/benchmark.py", manifest, "run", "--group", group,
                                   "--step", str(args.step), "--dry-run"), check=True)
        return 0
    if not all((args.window_start, args.window_end, args.output)):
        parser.error("实跑需要指定 --window-start、--window-end 和 --output")
    start, end = args.window_start.timestamp(), args.window_end.timestamp()
    deadline = end - 90
    if not start <= time.time() < deadline:
        parser.error("Current WSL time is outside the reservation or cleanup interval")

    logs = args.output.resolve()
    logs.mkdir(parents=True)
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    snapshot = logs / "deployment.yaml"
    snapshot.write_bytes(content)
    (logs / "run-id").write_text(run_id + "\n", encoding="utf-8")
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    failed = False
    try:
        for offset, (index, group) in enumerate(selected):
            now = time.time()
            group_end = now + (deadline - now) / (len(selected) - offset)
            group_logs = logs / group
            group_logs.mkdir()
            options = [
                "--group", group, "--output", group_logs, "--stop-at", str(group_end),
                "--config-dir", manifest.parent,
            ]
            print(f"{index}. {group}", flush=True)
            try:
                # 断点续跑进入首组、或切换实验组时检查部署依赖；同组测评共用这次检查。
                with hold_script(_script("vllm-ascend/deploy.py", snapshot, *options),
                                 stop_at=group_end) as deployment:
                    benchmark = _script("orchestration/benchmark.py", snapshot, "run", *options,
                                        "--run-id", run_id, "--step", str(args.step))
                    if run_script(benchmark, stop_at=group_end, active=(deployment,)):
                        failed = True
                        break
            except CleanupError:
                raise
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                failed = True
                (group_logs / "error.txt").write_text(str(error) + "\n", encoding="utf-8")
                print(f"{group} {error}", file=sys.stderr, flush=True)
                if time.time() < group_end:
                    break
            finally:
                archive = _script(
                    "orchestration/benchmark.py", snapshot, "archive", "--group", group,
                    "--run-id", run_id, "--output", group_logs,
                )
                failed |= subprocess.run(archive, check=False).returncode != 0
    except KeyboardInterrupt:
        return 130
    finally:
        summary = logs / SUMMARY_NAME
        if write_summary(logs, summary):
            print(summary, flush=True)
    return int(failed)
