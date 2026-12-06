"""Validate vLLM serve mappings and their P/D parallel topology before launch."""

from collections.abc import Mapping
from copy import deepcopy
from math import prod
from pathlib import Path

import yaml

_PARALLEL_KEYS = {
    "tensor-parallel-size": 1,
    "data-parallel-size": 1,
    "pipeline-parallel-size": 1,
    "prefill-context-parallel-size": 1,
    "decode-context-parallel-size": 1,
}


def _context(source: Path | str, group: str, role: str) -> str:
    return f"{source} [{group}/{role}]"


def _parallelism(config: Mapping, context: str) -> dict[str, int]:
    values = {}
    for key, default in _PARALLEL_KEYS.items():
        value = config.get(key, default)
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


def _connector_rows(config: Mapping, context: str) -> list[Mapping]:
    transfer = config.get("kv-transfer-config")
    if not isinstance(transfer, Mapping):
        raise TypeError(f"{context}: kv-transfer-config 必须是映射")
    if not isinstance(transfer.get("kv_connector"), str):
        raise ValueError(f"{context}: 缺少有效的 kv-transfer-config.kv_connector")
    extra = transfer.get("kv_connector_extra_config")
    if extra is not None and not isinstance(extra, Mapping):
        raise ValueError(f"{context}: kv_connector_extra_config 必须是映射")
    if transfer["kv_connector"] != "MultiConnector":
        return [transfer]
    connectors = extra.get("connectors") if isinstance(extra, Mapping) else None
    if not isinstance(connectors, list) or not connectors:
        raise ValueError(f"{context}: MultiConnector 必须包含非空 connectors 列表")
    if any(not isinstance(row, Mapping) or not isinstance(row.get("kv_connector"), str) for row in connectors):
        raise ValueError(f"{context}: MultiConnector 子项必须指定 kv_connector")
    if any(row.get("kv_connector_extra_config") is not None
           and not isinstance(row.get("kv_connector_extra_config"), Mapping) for row in connectors):
        raise ValueError(f"{context}: MultiConnector 子项的 kv_connector_extra_config 必须是映射")
    return connectors


def validate_vllm_serve_config(config: object, source: Path | str, group: str, role: str) -> dict:
    """Validate one YAML-serializable vLLM serve config without importing vLLM."""
    context = _context(source, group, role)
    if not isinstance(config, dict) or not config:
        raise ValueError(f"{context}: 场景配置必须是非空 YAML 映射")
    try:
        yaml.safe_dump(config, sort_keys=False)
    except yaml.YAMLError as error:
        raise ValueError(f"{context}: 配置不能序列化为 YAML：{error}") from error
    _parallelism(config, context)
    _connector_rows(config, context)
    return config


def _check_mooncake_topology(configs: Mapping[str, dict], sizes: Mapping[str, dict], source: Path | str,
                             group: str) -> None:
    prefill = sizes["prefill"]
    decode = sizes["decode"]
    expected = {
        "prefill": {
            "tp_size": prefill["tensor-parallel-size"],
            "dp_size": prefill["data-parallel-size"],
            "pcp_size": prefill["prefill-context-parallel-size"],
            "pp_size": prefill["pipeline-parallel-size"],
        },
        "decode": {
            "tp_size": decode["tensor-parallel-size"],
            "dp_size": decode["data-parallel-size"],
            "dcp_size": decode["decode-context-parallel-size"],
            "pp_size": decode["pipeline-parallel-size"],
        },
    }
    for role, config in configs.items():
        context = _context(source, group, role)
        for connector in _connector_rows(config, context):
            if connector["kv_connector"] != "MooncakeConnectorV2":
                continue
            extra = connector.get("kv_connector_extra_config", {})
            for side, values in expected.items():
                metadata = extra.get(side) if isinstance(extra, Mapping) else None
                if not isinstance(metadata, Mapping):
                    continue
                for key, value in values.items():
                    if key in metadata and metadata[key] != value:
                        raise ValueError(
                            f"{context}: Mooncake {side}.{key}={metadata[key]} 与 vLLM 拓扑值 {value} 不一致"
                        )


def validate_vllm_serve_group(configs: Mapping[str, dict], source: Path | str, group: str,
                              device_counts: Mapping[str, int] | None = None) -> None:
    """Validate P/D configs, card counts, and any declared Mooncake topology metadata."""
    if not isinstance(configs, Mapping) or set(configs) != {"prefill", "decode"}:
        raise ValueError(f"{source} [{group}]: 必须同时提供 prefill 和 decode 配置")
    sizes = {
        role: _parallelism(validate_vllm_serve_config(configs[role], source, group, role), _context(source, group, role))
        for role in ("prefill", "decode")
    }
    if device_counts is not None:
        for role, count in device_counts.items():
            parallel = sizes[role]
            world_size = prod(parallel[key] for key in (
                "tensor-parallel-size", "pipeline-parallel-size", "prefill-context-parallel-size",
                "data-parallel-size",
            ))
            if world_size != count:
                raise ValueError(f"{_context(source, group, role)}: TP×PP×PCP×DP={world_size}，但选择了 {count} 张 NPU")
    _check_mooncake_topology(configs, sizes, source, group)


def validate_python_config_factory(configs: object, source: Path | str) -> dict[str, dict[str, dict]]:
    """Validate the build_configs() result and all returned P/D scenario pairs."""
    if not isinstance(configs, Mapping) or not configs:
        raise ValueError(f"{source}: build_configs() 必须返回非空 group -> role -> config 映射")
    result = {}
    for group, scenarios in configs.items():
        if not isinstance(group, str):
            raise TypeError(f"{source}: 配置组名称必须是字符串")
        if not isinstance(scenarios, Mapping):
            raise TypeError(f"{source}: {group!r} 必须映射到 prefill/decode 配置")
        validate_vllm_serve_group(scenarios, source, group)
        result[group] = {role: deepcopy(scenarios[role]) for role in ("prefill", "decode")}
    return result
