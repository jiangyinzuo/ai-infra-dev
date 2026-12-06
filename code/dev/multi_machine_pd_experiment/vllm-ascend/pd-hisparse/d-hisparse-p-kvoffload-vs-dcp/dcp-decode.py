"""Build the D-side GLM-5.3 HiSparse vLLM serve config."""

from copy import deepcopy

_BASE_CONFIG = {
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
    "compilation-config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
    "attention-config": {"indexer_kv_dtype": "fp8", "hisparse_config": {}},
    "kv-transfer-config": {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"host_pool_gib": 64, "transfer_backend": "memfabric"},
                },
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                        "transfer_backend": "memfabric",
                        "use_layerwise": True,
                        "prefill": {"dp_size": 4, "tp_size": 2, "pcp_size": 1, "pp_size": 1},
                        "decode": {"tp_size": 2, "dp_size": 4, "dcp_size": 1},
                    },
                },
            ],
        },
    },
}


def build_config(*, tp_size: int, dp_size: int) -> dict:
    """Set D TP/DP and the remote P topology; D itself stays at DCP=1."""
    config = deepcopy(_BASE_CONFIG)
    config["tensor-parallel-size"] = tp_size
    config["data-parallel-size"] = dp_size
    mooncake = config["kv-transfer-config"]["kv_connector_extra_config"]["connectors"][1][
        "kv_connector_extra_config"
    ]
    mooncake["prefill"].update(tp_size=tp_size, dp_size=dp_size)
    mooncake["decode"].update(tp_size=tp_size, dp_size=dp_size, dcp_size=1)
    return config
