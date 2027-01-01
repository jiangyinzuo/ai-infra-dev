"""Filesystem layout for one experiment on the controller and its containers."""

import os
from datetime import datetime
from pathlib import Path


def new_id() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S%f") + f"-{os.getpid()}"


def runtime_root(config: dict, home: Path) -> Path:
    path = Path(config["runtime_dir"])
    return home / (path.relative_to("~") if path.parts[:1] == ("~",) else path)


def experiment_directory(config: dict, home: Path, runtime_id: str) -> Path:
    if not runtime_id or Path(runtime_id).name != runtime_id or runtime_id in {".", ".."}:
        raise ValueError(f"无效的 runtime ID：{runtime_id!r}")
    return runtime_root(config, home) / runtime_id
