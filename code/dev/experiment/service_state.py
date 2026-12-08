"""Identify and release services started by the container process wrapper."""

import errno
import fcntl
import json
import os
import signal
import socket
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


_STATE_DIR = Path(tempfile.gettempdir())


def _marker(port: int) -> Path:
    return _STATE_DIR / f"ai-infra-pd-{port}.json"


def _start_time(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def _owner(port: int):
    try:
        owner = json.loads(_marker(port).read_text())
    except FileNotFoundError:
        return None
    return owner if _start_time(owner["pid"]) == owner["start_time"] else None


def _port_state(address: str, port: int) -> str:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((address, port))
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            return "occupied"
    return "free"


def _control(action: str, address: str, port: int, identity: str) -> None:
    owner = _owner(port)
    if action == "inspect":
        print(owner["identity"] if owner else _port_state(address, port), flush=True)
        return
    if owner and owner["identity"] != identity:
        raise RuntimeError(f"{address}:{port} 的服务身份已变化")
    if owner:
        try:
            pidfd = os.pidfd_open(owner["pid"])
            try:
                if _owner(port) == owner:
                    signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            finally:
                os.close(pidfd)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 15
        while _owner(port) == owner and time.monotonic() < deadline:
            time.sleep(0.1)
    if _owner(port) or _port_state(address, port) != "free":
        raise RuntimeError(f"{address}:{port} 未确认释放")


@contextmanager
def record(port: int, identity: str) -> Iterator[None]:
    path = _marker(port)
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"{port} 已有部署进程") from error
        pid = os.getpid()
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
            temporary = Path(file.name)
            try:
                json.dump({"pid": pid, "start_time": _start_time(pid), "identity": identity}, file)
                file.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        try:
            yield
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    action, address, port, identity = sys.argv[1:]
    _control(action, address, int(port), identity)
