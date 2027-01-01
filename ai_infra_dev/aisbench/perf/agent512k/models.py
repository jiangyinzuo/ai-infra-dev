"""Native AISBench vLLM API model declaration for 512K multi-turn agent throughput tests."""

_base_ = []

from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.models.vllm_api import vllm_api_stream_chat  # noqa: E402

INPUT_TOKENS = 512000
OUTPUT_TOKENS = 16
models = deepcopy(vllm_api_stream_chat.models)
models[0].update(
    max_out_len=OUTPUT_TOKENS,
    generation_kwargs={
        "ignore_eos": True,
        "truncate_prompt_tokens": INPUT_TOKENS,
        "truncation_side": "right",
    },
)
