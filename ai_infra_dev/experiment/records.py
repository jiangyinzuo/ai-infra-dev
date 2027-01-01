"""Read the on-disk records shared by run, status and inspect."""

import json
from pathlib import Path

from .coordinators import COORDINATOR_NAMES


def launch_services(directory: Path) -> dict[str, dict]:
    entries = json.loads((directory / "launch.json").read_bytes())
    if entries and "role" not in entries[0]:
        # Earlier P/D snapshots wrote the services in this order without their names.
        return dict(zip(("prefill", "decode", "proxy"), entries, strict=False))
    return {entry["role"]: entry for entry in entries}


def service_log_path(directory: Path, role: str, entry: dict, suffix: str = ".log") -> Path:
    """Use launch.json when available, including support for historical proxy.log."""
    path = directory / f"{role}{suffix}"
    if role != "proxy":
        return path
    name = entry.get("coordinator")
    if isinstance(name, str) and name in COORDINATOR_NAMES:
        return directory / f"{name}{suffix}"
    # Paused preparations have no launch.json yet.
    if not path.is_file():
        for name in COORDINATOR_NAMES:
            candidate = directory / f"{name}{suffix}"
            if candidate.is_file():
                return candidate
    return path


def read_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{path} 应为 JSON 对象")
    return value
