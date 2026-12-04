"""Load a deployment with an optional, single YAML defaults file."""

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
    """Merge mappings and replace other values; resolve paths at the leaf manifest."""
    config = _mapping(path)
    if "defaults" not in config:
        return config
    defaults = config.pop("defaults")
    if not isinstance(defaults, str) or not defaults:
        raise ValueError(f"{path} 的 defaults 必须是 YAML 文件路径")
    base_path = path.parent / defaults
    base = _mapping(base_path)
    if "defaults" in base:
        raise ValueError(f"{base_path} 不支持嵌套 defaults")
    return _overlay(base, config)
