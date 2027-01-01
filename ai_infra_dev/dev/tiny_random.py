"""Read tiny-random model presets and build their vLLM CLI arguments."""

from __future__ import annotations

import json
from pathlib import Path


def read_tiny_preset(path: Path) -> dict:
    path = path.expanduser()
    return validate_tiny_preset(json.loads(path.read_text(encoding="utf-8")), path)


def validate_tiny_preset(preset: dict, path: Path | str) -> dict:
    if not isinstance(preset, dict) or preset.get("load_format") != "dummy":
        raise ValueError(f"{path} 必须指定 load_format 为 dummy")
    for key in ("served_model_name", "dtype"):
        if not isinstance(preset.get(key), str) or not preset[key].strip():
            raise ValueError(f"{path} 的 {key} 必须为非空字符串")
    overrides = preset.get("hf_overrides")
    if not isinstance(overrides, dict) or not overrides:
        raise ValueError(f"{path} 必须通过 hf_overrides 定义小模型")
    return preset


def tiny_model_args(preset: dict) -> list[str]:
    return [
        "--served-model-name",
        preset["served_model_name"],
        "--load-format",
        preset["load_format"],
        "--dtype",
        preset["dtype"],
        "--hf-overrides",
        json.dumps(preset["hf_overrides"]),
    ]
