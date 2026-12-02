"""Full GLM-5.3 W4A4C8/MXFP4 on eight Ascend950DT devices."""

import json

from serve_config import ServeConfig

TP_SIZE = 8

config = ServeConfig(
    device_count=TP_SIZE,
    serve_command=[
        "env",
        "HCCL_OP_EXPANSION_MODE=AIV",
        "HCCL_BUFFSIZE=400",
        "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True",
        "TASK_QUEUE_ENABLE=1",
        "VLLM_USE_V2_MODEL_RUNNER=1",
        "vllm", "serve", "{model}",
        "--host", "127.0.0.1",
        "--port", "8000",
        "--api-server-count", "1",
        "--data-parallel-size", "1",
        "--tensor-parallel-size", str(TP_SIZE),
        "--enable-expert-parallel",
        "--max-model-len", "135000",
        "--max-num-batched-tokens", "16384",
        "--max-num-seqs", "20",
        "--served-model-name", "glm",
        "--gpu-memory-utilization", "0.9",
        "--enable-prefix-caching",
        "--trust-remote-code",
        "--quantization", "ascend",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "glm47",
        "--reasoning-parser", "glm47",
        "--kv-cache-dtype", "fp8",
        "--attention_config.indexer_kv_dtype", "fp8",
        "--additional-config", json.dumps({
            "enable_flashcomm1": True,
            "enable_cpu_binding": True,
            "multistream_overlap_shared_expert": True,
        }),
    ],
)
