"""Read or render the native YAML consumed by vLLM serve."""

from copy import deepcopy
from pathlib import Path

from ai_infra_dev.experiment.yaml_compat import safe_dump, safe_load


def scenario_file(reference: dict | str, directory: Path) -> tuple[dict, Path | bytes]:
    """Return fresh launch options and the YAML to archive or pass to vLLM."""
    if isinstance(reference, str):
        path = (directory / reference).resolve()
        return safe_load(path.read_bytes()), path
    return deepcopy(reference), render_scenario(reference)


def render_scenario(config: dict) -> bytes:
    return safe_dump(config, sort_keys=False, allow_unicode=True).encode()
