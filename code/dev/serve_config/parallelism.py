"""Single-host vLLM parallel topology shared by device selection and experiment validation."""

from collections.abc import Mapping
from math import prod


def parallelism(config: Mapping, context: str) -> dict[str, int]:
    values = {}
    for key in ("tensor-parallel-size", "data-parallel-size", "pipeline-parallel-size",
                "prefill-context-parallel-size", "decode-context-parallel-size"):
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
    return prod(sizes[key] for key in ("tensor-parallel-size", "pipeline-parallel-size",
                                       "prefill-context-parallel-size", "data-parallel-size"))
