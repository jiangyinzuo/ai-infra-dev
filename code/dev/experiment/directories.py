"""Filesystem layout for one experiment on the controller and its containers."""

import os
from datetime import datetime
from pathlib import Path


def new_id() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S%f") + f"-{os.getpid()}"


def runtime_root(config: dict, home: Path) -> Path:
    path = Path(config["runtime_dir"])
    return home / (path.relative_to("~") if path.parts[:1] == ("~",) else path)


def prepared_directory(config: dict, home: Path, preparation_id: str) -> Path:
    return runtime_root(config, home) / "prepared" / preparation_id


def run_directory(config: dict, run_id: str) -> Path:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError(f"无效的 run ID：{run_id!r}")
    return runtime_root(config, Path.home()) / "runs" / run_id
