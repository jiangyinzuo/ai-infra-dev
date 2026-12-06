"""Load parameterized Python or static YAML vLLM scenario configs."""

import runpy
from copy import deepcopy
from pathlib import Path

import yaml

from .vllm_serve_config_validate import validate_vllm_serve_config


def load_scenario(
    path: Path,
    group: str,
    role: str,
    config_args: dict[str, object] | None = None,
) -> dict:
    """Load one role's YAML config or call build_config(**config_args)."""
    arguments = config_args or {}
    if path.suffix in (".yaml", ".yml"):
        if arguments:
            raise ValueError(f"{path}: config_args 只适用于 Python 场景配置")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif path.suffix == ".py":
        namespace = runpy.run_path(str(path.resolve()))
        factory = namespace.get("build_config")
        if not callable(factory):
            raise TypeError(f"Python 场景配置 {path} 必须定义 build_config(**kwargs)")
        if not isinstance(arguments, dict):
            raise TypeError(f"{path}: config_args 必须是映射")
        config = factory(**arguments)
    else:
        raise ValueError(f"场景配置只支持 .yaml、.yml 或 .py 文件：{path}")

    return validate_vllm_serve_config(deepcopy(config), path, group, role)


def dump_scenario(config: dict) -> str:
    """Serialize a validated scenario mapping in vLLM's native YAML format."""
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
