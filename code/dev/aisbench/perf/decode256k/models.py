"""Native AISBench vLLM API model declaration for 256K long-output Decode HiSparse tests."""

_base_ = []

from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.models.vllm_api import vllm_api_stream_chat  # noqa: E402

INPUT_TOKENS = 262144
OUTPUT_TOKENS = 2048
models = deepcopy(vllm_api_stream_chat.models)
models[0].update(
    max_out_len=OUTPUT_TOKENS,
    generation_kwargs={
        "ignore_eos": True,
        "truncate_prompt_tokens": INPUT_TOKENS,
        "truncation_side": "right",
    },
)
