"""Standalone stdlib probe for remote systemd controller state.

Executed on the remote controller host via ``python3 -c`` (so it works even before the remote
repo is synced) and imported directly by local unit tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _proc_start_time(pid: Any) -> str | None:
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return stat.rsplit(")", 1)[1].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def _read_boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _query_systemd_unit(unit: str, scope: str) -> tuple[str, str, str, int | None]:
    env = dict(os.environ)
    if scope == "user":
        uid = os.getuid()
        env["XDG_RUNTIME_DIR"] = f"/run/user/{uid}"
        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path=/run/user/{uid}/bus"
    cmd = [
        "systemctl",
        *(["--user"] if scope == "user" else []),
        "show",
        "-p", "LoadState",
        "-p", "ActiveState",
        "-p", "Result",
        "-p", "ExecMainStatus",
        unit,
    ]
    try:
        out = subprocess.check_output(cmd, env=env, text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return "", "", "", None
    props = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    load_state = props.get("LoadState", "")
    unit_active = props.get("ActiveState", "")
    unit_result = props.get("Result", "")
    exec_raw = props.get("ExecMainStatus", "")
    exec_status = int(exec_raw) if load_state == "loaded" and exec_raw.isdigit() else None
    return load_state, unit_active, unit_result, exec_status


def probe_state(remote_dir: Path, unit: str, scope: str) -> dict[str, Any]:
    state_path = remote_dir / "return-time.json"
    info: dict[str, Any] = {}
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                info = loaded
        except (OSError, ValueError):
            info = {}

    status = info.get("status")
    if status in {"running", "stopping"}:
        boot_id = _read_boot_id()
        if info.get("boot_id") and boot_id and info["boot_id"] != boot_id:
            status = "interrupted"
        else:
            start = _proc_start_time(info.get("pid"))
            if start is None or start != str(info.get("start_time")):
                status = "interrupted"

    load_state, unit_active, unit_result, exec_status = _query_systemd_unit(unit, scope)

    exit_code = info.get("exit_code")
    if status is None:
        if unit_active in {"active", "activating"}:
            status = "running"
        else:
            # The controller always writes return-time.json before starting work; if the unit
            # exited without creating it, startup failed (never treat unloaded ExecMainStatus=0 as success).
            status = "failed"
            exit_code = exec_status if exec_status not in (None, 0) else 1
    elif status == "finished" and exit_code not in (None, 0):
        status = "failed"
    elif exit_code is None and status in {"failed", "interrupted"}:
        exit_code = exec_status if exec_status not in (None, 0) else 1

    return {
        "state": status,
        "return_at": info.get("return_at"),
        "exit_code": exit_code,
        "load_state": load_state,
        "unit_active": unit_active,
        "unit_result": unit_result,
    }


if __name__ == "__main__":
    print(json.dumps(probe_state(Path(sys.argv[1]), sys.argv[2], sys.argv[3])))
