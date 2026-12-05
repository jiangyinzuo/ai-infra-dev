"""Load and merge a chain of YAML deployment manifests."""

import shlex
import sys
from pathlib import Path

import yaml


def _mapping(path: Path) -> dict:
    data = yaml.safe_load(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"{path} 必须是 YAML 映射")
    return data


def _overlay(base: dict, overrides: dict) -> dict:
    merged = base.copy()
    for key, value in overrides.items():
        previous = merged.get(key)
        merged[key] = _overlay(previous, value) if isinstance(previous, dict) and isinstance(value, dict) else value
    return merged


def load_deployment(path: Path) -> dict:
    """Merge ancestors and validate the resulting deployment at the leaf."""
    manifest = path.resolve()
    layers: dict[Path, dict] = {}
    while True:
        path = path.resolve()
        if path in layers:
            chain = " -> ".join(map(str, (*layers, path)))
            raise ValueError(f"部署清单存在 inherited-from 循环：{chain}")
        config = _mapping(path)
        if "defaults" in config:
            raise ValueError(f"{path} 请将 defaults 改为 inherited-from")
        layers[path] = config
        if "inherited-from" not in config:
            break
        parent = config.pop("inherited-from")
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError(f"{path} 的 inherited-from 必须是单个 YAML 文件路径")
        path = path.parent / parent

    configs = iter(reversed(layers.values()))
    merged = next(configs)
    for config in configs:
        merged = _overlay(merged, config)
    try:
        from .deployment_schema import Deployment
    except ImportError as error:
        if error.name != "pydantic":
            raise
        requirements = Path(__file__).resolve().parents[1] / "requirements-dev.txt"
        command = shlex.join([sys.executable, "-m", "pip", "install", "-r", str(requirements)])
        raise ValueError(f"部署清单校验需要 Pydantic v2，请安装开发依赖：\n{command}") from error
    try:
        Deployment.model_validate(merged)
    except ValueError as error:
        raise ValueError(f"{manifest}\n{error}") from error
    return merged


def ascend_worktree(config: dict, group: str) -> str | None:
    """Read the group's worktree override, or its deployment default."""
    return config["groups"][group].get("vllm_ascend_worktree", config.get("vllm_ascend_worktree"))


def core_worktree(config: dict, group: str) -> str | None:
    """Read the group's Core override; omit a worktree to use the image package."""
    return config["groups"][group].get("vllm_worktree", config.get("vllm_worktree"))
