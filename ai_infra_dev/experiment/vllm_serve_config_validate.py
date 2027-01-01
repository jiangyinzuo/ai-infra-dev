"""Validate vLLM serve mappings and their parallel topology before launch."""

from collections.abc import Mapping
from pathlib import Path

from ai_infra_dev.dev.serve_config.parallelism import device_count, parallelism


def _context(source: Path | str, group: str, role: str) -> str:
    return f"{source} [{group}/{role}]"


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
                              devices: Mapping[str, int | list[int]] | None = None) -> None:
    """Validate card counts and, for P/D, any declared Mooncake topology metadata."""
    if not isinstance(configs, Mapping) or set(configs) not in ({"server"}, {"prefill", "decode"}):
        raise ValueError(f"{source} [{group}]: 必须提供 server 或同时提供 prefill 和 decode 配置")
    sizes = {}
    for role, config in configs.items():
        context = _context(source, group, role)
        if not isinstance(config, dict) or (role != "server" and not config):
            requirement = "映射" if role == "server" else "非空映射"
            raise ValueError(f"{context}: 场景配置必须是{requirement}")
        sizes[role] = parallelism(config, context)
    if devices is not None:
        for role, selection in devices.items():
            count = len(selection) if isinstance(selection, list) else selection
            world_size = device_count(sizes[role])
            if world_size != count:
                raise ValueError(f"{_context(source, group, role)}: TP×PP×PCP×DP={world_size}，但选择了 {count} 张 NPU")
    if "prefill" in configs:
        _check_mooncake_topology(configs, sizes, source, group)


