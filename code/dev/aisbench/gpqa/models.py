"""Native AISBench vLLM API model declaration for GPQA."""

# MMEngine's Config loader evaluates this file as a base config.
_base_ = []

from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.models.vllm_api import vllm_api_stream_chat  # noqa: E402

models = deepcopy(vllm_api_stream_chat.models)
models[0].update(max_out_len=65536, batch_size=4)
models[0]["generation_kwargs"].update(temperature=1, top_p=0.95)
