"""Find experiments from the local registry and historical output roots."""

import os
from pathlib import Path

from ..records import read_object
from .deadline import controller_state


def state_dir() -> Path:
    if directory := os.environ.get("OBSERVABILITY_STATE_DIR"):
        return Path(directory).expanduser().resolve()
    return Path.home() / "ai-infra-dev-runtime-data" / "observability"


def register(run_id: str, output: Path) -> None:
    registry = state_dir() / "runs"
    registry.mkdir(parents=True, exist_ok=True)
    entry = registry / run_id
    if entry.is_symlink():
        if entry.resolve() == output.resolve():
            return
        raise FileExistsError(f"实验登记 {entry} 已指向其他 runtime")
    entry.symlink_to(output, target_is_directory=True)


def _entries(directory: Path):
    return (path for path in (directory / "runs").glob("*") if path.is_symlink() and path.is_dir())


def registered_runs(directory: Path) -> set[Path]:
    return {path.resolve() for path in _entries(directory)}


def historical_runs() -> set[Path]:
    roots = (Path.home() / "ai-infra-dev-runtime-data", Path.home() / "trace-python-log")
    return {marker.parent.resolve() for root in roots for marker in root.rglob("run-id")
            if marker.is_file() and (marker.parent / "deployment.yaml").is_file()}


def _group_link(output: Path) -> str | None:
    try:
        return (output / ".active-group").readlink().name
    except FileNotFoundError:
        return None


def active_group(output: Path) -> str | None:
    return _group_link(output) if controller_state(output) == "running" else None


def discover(unit: str | None, *, system: bool, mode: str, stage=None):
    from .run_source import experiment_sources

    scope = "system" if system else "user"
    if unit and not unit.endswith(".service"):
        unit += ".service"
    reports = []
    # Registry link names are chronological run IDs, independent of output directory names.
    from .remote_controller import (
        is_remote_controller_process,
        load_remote_controller,
        sync_remote_artifacts,
    )

    for entry in sorted(_entries(state_dir()), reverse=True):
        output = entry.resolve()
        remote = None if is_remote_controller_process() else load_remote_controller(output)
        state = controller_state(output)
        running = state in {"running", "stopping"}
        if remote is not None and not (output / ".remote-synced").is_file():
            terminal = state in {"finished", "stopped", "failed", "interrupted"}
            if sync_remote_artifacts(output, include_logs=terminal) and terminal:
                (output / ".remote-synced").write_text(state + "\n", encoding="utf-8")
        group = _group_link(output) if running else None
        if not unit and not group:
            continue
        service = read_object(output / "run-source.json").get("systemd", {})
        if not service and remote is not None:
            service = {"unit": remote.unit, "scope": remote.scope}
        if (unit or system) and service.get("scope") != scope:
            continue
        if unit and service.get("unit") != unit:
            continue
        if group or not running:
            reports.extend(experiment_sources(output, group=group, unit=service.get("unit"), mode=mode, stage=stage))
        if unit:
            if stage and not reports:
                raise ValueError(f"{unit} 最后一次登记的实验中没有测评阶段 {stage}")
            return reports
    if unit:
        raise ValueError(f"没有找到 {scope} 服务 {unit} 的已登记实验，请指定实验目录、预测文件或归档")
    return reports
