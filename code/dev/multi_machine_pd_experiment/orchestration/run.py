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
    selection.add_argument("--step", type=int, default=1, help="从清单中第 N 个部署组开始执行，默认从 1 开始")
    selection.add_argument("--group", help="仅执行指定的部署组")
    parser.add_argument("--window-start", type=datetime.fromisoformat)
    parser.add_argument("--window-end", type=datetime.fromisoformat)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--coordinator-python")
    parser.add_argument("--dry-run", action="store_true")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import yaml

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
    if args.group is not None:
        if args.group not in groups:
            parser.error(f"Unknown deployment group: {args.group}")
        first = groups.index(args.group) + 1
        groups = [args.group]
    else:
        first = args.step
        if not 1 <= first <= len(groups):
            parser.error(f"--step 必须在 1 到 {len(groups)} 之间")
        groups = groups[first - 1:]
    if args.dry_run:
        for step, group in enumerate(groups, start=first):
            print(f"{step}. {group}", flush=True)
            subprocess.run(_script("vllm-ascend/deploy.py", manifest, "--group", group, "--dry-run"), check=True)
            subprocess.run(_script("aisbench/run.py", manifest, "run", "--group", group, "--dry-run"), check=True)
        return 0
    if not all((args.window_start, args.window_end, args.output, args.coordinator_python)):
        parser.error("Provide the reservation start/end, output directory and coordinator Python")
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
    reserve = _script(
        "orchestration/coordinator.py", snapshot, "--run-id", run_id, "--output", logs,
        "--window-end", str(end), "--coordinator-python", args.coordinator_python,
    )
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    failed = False
    try:
        with hold_script(reserve, stop_at=deadline) as lease:
            for index, group in enumerate(groups):
                now = time.time()
                group_end = now + (deadline - now) / (len(groups) - index)
                group_logs = logs / group
                group_logs.mkdir()
                options = [
                    "--group", group, "--output", group_logs, "--stop-at", str(group_end),
                    "--config-dir", manifest.parent,
                ]
                print(f"{first + index}. {group}", flush=True)
                try:
                    with hold_script(_script("vllm-ascend/deploy.py", snapshot, *options),
                                     stop_at=group_end, active=(lease,)) as deployment:
                        benchmark = _script("aisbench/run.py", snapshot, "run", *options, "--run-id", run_id)
                        failed |= run_script(benchmark, stop_at=group_end, active=(lease, deployment)) != 0
                except CleanupError:
                    raise
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    failed = True
                    (group_logs / "error.txt").write_text(str(error) + "\n", encoding="utf-8")
                    print(f"{group} {error}", file=sys.stderr, flush=True)
                finally:
                    archive = _script(
                        "aisbench/run.py", snapshot, "archive", "--group", group,
                        "--run-id", run_id, "--output", group_logs,
                    )
                    failed |= subprocess.run(archive, check=False).returncode != 0
    except KeyboardInterrupt:
        return 130
    return int(failed)
