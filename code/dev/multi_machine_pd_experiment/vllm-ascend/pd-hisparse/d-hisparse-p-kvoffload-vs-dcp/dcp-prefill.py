"""Build the P-side GLM-5.3 DCP vLLM serve config."""

from copy import deepcopy

_BASE_CONFIG: dict = {
    "quantization": "ascend",
    "kv-cache-dtype": "fp8",
    "no-enable-prefix-caching": True,
    "enable-expert-parallel": True,
    "api-server-count": 1,
    "max-model-len": 73728,
    "max-num-batched-tokens": 8192,
    "max-num-seqs": 20,
    "gpu-memory-utilization": 0.9,
    "reasoning-parser": "glm47",
    "model-loader-extra-config": {"enable_multithread_load": True},
    "tensor-parallel-size": 2,
    "data-parallel-size": 4,
    "block-size": 128,
    "cp-kv-cache-interleave-size": 128,
    "decode-context-parallel-size": 2,
    "enforce-eager": True,
    "attention-config": {"indexer_kv_dtype": "fp8"},
    "kv-transfer-config": {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_connector_extra_config": {
                        "transfer_backend": "memfabric",
                        # HiSparse Push 要求 P/D 的 DCP 都为 1，实验组走 Pull。
                        "prefill": {"dp_size": 4, "tp_size": 2, "pcp_size": 1, "pp_size": 1},
                        "decode": {"tp_size": 2, "dp_size": 4, "dcp_size": 1},
                    },
                },
            ],
        },
    },
}


def build_config(*, tp_size: int, dp_size: int, dcp_size: int) -> dict:
    """Set P TP/DP/DCP and keep the remote D topology at DCP=1."""
    config = deepcopy(_BASE_CONFIG)
    config["tensor-parallel-size"] = tp_size
    config["data-parallel-size"] = dp_size
    config["decode-context-parallel-size"] = dcp_size
    mooncake = config["kv-transfer-config"]["kv_connector_extra_config"]["connectors"][0][
        "kv_connector_extra_config"
    ]
    mooncake["prefill"].update(tp_size=tp_size, dp_size=dp_size)
    mooncake["decode"].update(tp_size=tp_size, dp_size=dp_size, dcp_size=1)
    return config
