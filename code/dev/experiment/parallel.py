"""Run independent host operations in parallel, waiting between stages."""

import os
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path

from .progress import LogWindows


def parallel_map(function, items):
    """Preserve the role order when collecting independent, bounded probes."""
    if len(items) <= 1:
        return list(map(function, items))
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        return list(pool.map(function, items))


@dataclass(frozen=True)
class Command:
    name: str
    host: str
    log: Path
    argv: list[str]


def _stop(process):
    if process.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_commands(phase: str, commands: list[Command], *, timeout: float | None = None, stop_at: float | None = None):
    """Each command has its own process group, so interruption can stop both SSH clients."""
    if not commands:
        return
    if stop_at is not None and time.time() >= stop_at:
        raise TimeoutError(f"{phase}已到截止时间")
    pending = {}
    errors = []
    nodes = [(cmd.name, cmd.host, cmd.log) for cmd in commands]
    with LogWindows(phase, nodes) as windows, ExitStack() as cleanup:
        for cmd in commands:
            with cmd.log.open("wb") as output:
                windows.start(cmd.name)
                process = subprocess.Popen(cmd.argv, stdin=subprocess.DEVNULL, stdout=output,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            cleanup.callback(_stop, process)
            pending[cmd.name] = (cmd.log, process, time.monotonic())
        while pending:
            for name, (log, process, started) in list(pending.items()):
                code = process.poll()
                if code is None:
                    if ((timeout is None or time.monotonic() - started < timeout)
                            and (stop_at is None or time.time() < stop_at)):
                        continue
                    _stop(process)
                    windows.finish(name, "超时")
                    errors.append(TimeoutError(f"{name} {phase}超时，日志 {log}"))
                elif code:
                    windows.finish(name, "失败")
                    errors.append(RuntimeError(f"{name} {phase}失败（{code}），日志 {log}"))
                else:
                    windows.finish(name)
                del pending[name]
            if pending:
                time.sleep(0.2)
    if errors:
        raise errors[0]
