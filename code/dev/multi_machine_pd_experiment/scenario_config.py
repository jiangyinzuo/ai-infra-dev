"""Load the YAML or Python factory used to define vLLM scenario configs."""

import runpy
from copy import deepcopy
from functools import cache
from pathlib import Path

import yaml

from .vllm_serve_config_validate import (
    validate_python_config_factory,
    validate_vllm_serve_config,
)


@cache
def load_python_configs(path: Path) -> dict[str, dict[str, dict]]:
    namespace = runpy.run_path(str(path))
    factory = namespace.get("build_configs")
    if not callable(factory):
        raise TypeError(f"Python 场景配置 {path} 必须定义 build_configs()")
    return validate_python_config_factory(factory(), path)


def load_scenario(path: Path, group: str, role: str) -> dict:
    """Read one role's vLLM config from YAML or build_configs() in Python."""
    if path.suffix in (".yaml", ".yml"):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif path.suffix == ".py":
        configs = load_python_configs(path.resolve())
        try:
            config = configs[group][role]
        except KeyError as error:
            raise ValueError(f"{path}: build_configs() 未生成 {group!r}/{role!r} 配置") from error
    else:
        raise ValueError(f"场景配置只支持 .yaml、.yml 或 .py 文件：{path}")

    return validate_vllm_serve_config(deepcopy(config), path, group, role)


def dump_scenario(config: dict) -> str:
    """Serialize a validated scenario mapping in vLLM's native YAML format."""
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
