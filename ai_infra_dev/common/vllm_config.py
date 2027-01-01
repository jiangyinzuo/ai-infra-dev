"""Shared pure-stdlib helpers for vLLM native YAML and parallel topology."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import prod
from pathlib import Path

from ai_infra_dev.common.yaml_compat import safe_dump, safe_load


def parallelism(config: Mapping, context: str) -> dict[str, int]:
    values = {}
    for key in (
        "tensor-parallel-size",
        "data-parallel-size",
        "pipeline-parallel-size",
        "prefill-context-parallel-size",
        "decode-context-parallel-size",
    ):
        value = config.get(key, 1)
        if type(value) is not int or value < 1:
            raise ValueError(f"{context}: {key} 必须是正整数")
        values[key] = value
    tp = values["tensor-parallel-size"]
    pcp = values["prefill-context-parallel-size"]
    dcp = values["decode-context-parallel-size"]
    if pcp == 1 and tp % dcp:
        raise ValueError(f"{context}: TP={tp} 必须能被 DCP={dcp} 整除")
    if pcp > 1 and dcp not in (1, pcp, tp * pcp):
        raise ValueError(f"{context}: PCP={pcp} 时 DCP={dcp} 必须为 1、PCP 或 TP×PCP")
    return values


def device_count(sizes: Mapping[str, int]) -> int:
    # DCP partitions existing TP ranks.
    return prod(
        sizes[key]
        for key in (
            "tensor-parallel-size",
            "pipeline-parallel-size",
            "prefill-context-parallel-size",
            "data-parallel-size",
        )
    )


def scenario_file(reference: dict | str, directory: Path) -> tuple[dict, Path | bytes]:
    """Return fresh launch options and the YAML to archive or pass to vLLM."""
    if isinstance(reference, str):
        path = (directory / reference).resolve()
        return safe_load(path.read_bytes()), path
    return deepcopy(reference), render_scenario(reference)


def render_scenario(config: dict) -> bytes:
    return safe_dump(config, sort_keys=False, allow_unicode=True).encode()
