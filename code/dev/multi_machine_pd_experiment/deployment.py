"""Load and merge a chain of YAML deployment manifests."""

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
    """Merge ancestor mappings, keeping scenario paths relative to the leaf manifest."""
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
    return merged


def ascend_worktree(config: dict, group: str) -> str | None:
    """Read the group's worktree override, or its deployment default."""
    settings = config["groups"][group]
    if "worktree" in settings:
        raise ValueError(f"{group} 请将 worktree 改为 vllm_ascend_worktree")
    worktree = settings.get("vllm_ascend_worktree", config.get("vllm_ascend_worktree"))
    if worktree is None:
        return None
    if (not isinstance(worktree, str) or not worktree.strip() or worktree in (".", "..", ".git")
            or "/" in worktree or "\\" in worktree):
        raise ValueError(f"{group} 的 vllm_ascend_worktree 只接受工作区下的单层目录名")
    if not config.get("runtime_dir"):
        raise ValueError(f"{group} 配置 vllm_ascend_worktree 时需要 runtime_dir")
    return worktree
