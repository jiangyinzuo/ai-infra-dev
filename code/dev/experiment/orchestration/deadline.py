"""Controller-local return time; does not change a reservation or a frozen manifest."""

import argparse
import fcntl
import json
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

_STATE = "return-time.json"
_CLEANUP_SECONDS = 360


class ReturnTimeReached(Exception):
    """Stop submitting work and unwind the existing archive/cleanup path."""


def parse_return_at(value: str) -> datetime:
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.utcoffset() is not None:
            return stamp
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("需要带时区的 ISO 8601 时间，例如 2026-12-06T18:00:00+08:00")


def _start_time(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except FileNotFoundError:
        return None


def _boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def controller_state(output: Path) -> str:
    """Read the controller lifecycle without confusing a reused PID with the run."""
    try:
        state = json.loads((output / _STATE).read_bytes())
    except FileNotFoundError:
        return "ended"
    status = state["status"]
    if status in {"running", "stopping"}:
        boot_id = state.get("boot_id")
        if boot_id is not None and boot_id != _boot_id():
            return "interrupted"
        start = _start_time(state["pid"])
        if start is None or start != state["start_time"]:
            return "interrupted"
    return status


@contextmanager
def _locked(output: Path) -> Iterator[None]:
    # 同一个输出目录的写入串行化，避免延期与已开始的回收互相覆盖。
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write(path: Path, state: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        scratch = Path(file.name)
        try:
            json.dump(state, file, indent=2)
            file.write("\n")
            file.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def _stop_at(value: str | None) -> float | None:
    return datetime.fromisoformat(value).timestamp() - _CLEANUP_SECONDS if value is not None else None


def _describe(value: str | None) -> str:
    if value is None:
        return "未设置归还时间"
    stamp = datetime.fromisoformat(value)
    stop = datetime.fromtimestamp(stamp.timestamp() - _CLEANUP_SECONDS, stamp.tzinfo)
    return f"归还 {value}；{stop.isoformat()} 起停测、归档并回收"


def return_time(output: Path, at: datetime | None) -> None:
    """Read or update the live controller's local deadline."""
    output = output.expanduser().resolve()
    path = output / _STATE
    with _locked(output):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ValueError(f"{output} 没有在线归还时间记录；须用新版 run 启动") from None
        value = state["return_at"]
        start_time = _start_time(state["pid"])
        live = state["status"] == "running" and start_time is not None and start_time == state["start_time"]
        stop = _stop_at(value)
        if live and stop is not None and stop <= time.time():
            live = False
        if at is not None:
            if not live:
                raise ValueError("运行已到停测时间、已开始回收或已退出，不能修改归还时间")
            if at.timestamp() <= time.time():
                raise ValueError("新的归还时间必须在将来")
            value = state["return_at"] = at.isoformat()
            _write(path, state)
    print(f"{output}：{_describe(value)}" + ("（不可再修改）" if not live else ""), flush=True)


class ReturnDeadline:
    def __init__(self, output: Path, at: datetime | None) -> None:
        self.path = output / _STATE
        self.last = at.isoformat() if at is not None else None
        if at is not None and at.timestamp() <= time.time():
            raise ValueError("归还时间必须在将来")
        pid = os.getpid()
        with _locked(output):
            if self.path.exists():
                raise ValueError(f"归还时间记录已存在：{self.path}")
            _write(self.path, {"return_at": self.last, "status": "running", "pid": pid,
                               "start_time": _start_time(pid), "boot_id": _boot_id()})
        if self.last is not None:
            print(f"【归还时间】{_describe(self.last)}", flush=True)

    def check(self) -> None:
        with _locked(self.path.parent):
            state = json.loads(self.path.read_text(encoding="utf-8"))
            value = state["return_at"]
            stop = _stop_at(value)
            elapsed = stop is not None and stop <= time.time()
            if elapsed:
                state["status"] = "stopping"
                _write(self.path, state)
        if value != self.last:
            self.last = value
            print(f"【归还时间已更新】{_describe(value)}", flush=True)
        if elapsed:
            raise ReturnTimeReached(f"已到停测时间：{_describe(value)}")

    def finish(self) -> None:
        with _locked(self.path.parent):
            state = json.loads(self.path.read_text(encoding="utf-8"))
            state["status"] = "stopped" if state["status"] == "stopping" else "finished"
            _write(self.path, state)
