"""Generate A5 P-DCP variants while keeping the D-side HiSparse config shared."""

from copy import deepcopy
from pathlib import Path

import yaml

_DIRECTORY = Path(__file__).resolve().parent
_VARIANTS = ((2, 4, 2), (4, 2, 4), (8, 1, 8))


def _load(name: str) -> dict:
    with (_DIRECTORY / name).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def _set_parallelism(config: dict, tp: int, dp: int) -> None:
    config["tensor-parallel-size"] = tp
    config["data-parallel-size"] = dp
    connectors = config["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
    mooncake = [connector for connector in connectors if connector["kv_connector"] == "MooncakeConnectorV2"]
    if len(mooncake) != 1:
        raise ValueError("每个 P/D 配置都必须有一个 MooncakeConnectorV2 子连接器")
    topology = mooncake[0]["kv_connector_extra_config"]
    topology["prefill"].update(tp_size=tp, dp_size=dp)
    topology["decode"].update(tp_size=tp, dp_size=dp, dcp_size=1)


def build_configs() -> dict[str, dict[str, dict]]:
    """Build P and D YAML mappings for DCP 2/4/8 with eight cards per host."""
    prefill_base = _load("dcp-prefill.yaml")
    decode_base = _load("dcp-decode.yaml")
    configs = {}
    for tp, dp, dcp in _VARIANTS:
        prefill, decode = deepcopy(prefill_base), deepcopy(decode_base)
        _set_parallelism(prefill, tp, dp)
        prefill["decode-context-parallel-size"] = dcp
        _set_parallelism(decode, tp, dp)
        configs[f"dcp-{dcp}"] = {"prefill": prefill, "decode": decode}
    return configs
