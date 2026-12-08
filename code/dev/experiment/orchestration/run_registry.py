"""Find experiments from the local registry and historical output roots."""

import os
from pathlib import Path


def state_dir() -> Path:
    if directory := os.environ.get("OBSERVABILITY_STATE_DIR"):
        return Path(directory).expanduser().resolve()
    return Path.home() / "ai-infra-dev-runtime-data" / "observability"


def register(run_id: str, output: Path) -> None:
    registry = state_dir() / "runs"
    registry.mkdir(parents=True, exist_ok=True)
    (registry / run_id).symlink_to(output, target_is_directory=True)


def registered_runs(directory: Path) -> set[Path]:
    return {path.resolve() for path in (directory / "runs").glob("*") if path.is_symlink() and path.is_dir()}


def historical_runs() -> set[Path]:
    roots = (Path.home() / "ai-infra-dev-runtime-data", Path.home() / "trace-python-log")
    return {marker.parent.resolve() for root in roots for marker in root.rglob("run-id")
            if marker.is_file() and (marker.parent / "deployment.yaml").is_file()}
