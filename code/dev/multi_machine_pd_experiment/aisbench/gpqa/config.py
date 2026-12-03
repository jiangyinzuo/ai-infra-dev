"""AISBench accuracy task using the stock GPQA Diamond prompt and evaluator."""

# MMEngine needs eager loading to edit imported preset lists.
_base_ = []

from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.datasets.gpqa import gpqa_gen_0_shot_cot_chat_prompt  # noqa: E402
from ais_bench.benchmark.configs.models.vllm_api import vllm_api_stream_chat  # noqa: E402
from ais_bench.benchmark.configs.summarizers import example  # noqa: E402

datasets = deepcopy(gpqa_gen_0_shot_cot_chat_prompt.gpqa_datasets)
models = deepcopy(vllm_api_stream_chat.models)
summarizer = deepcopy(example.summarizer)

models[0].update(
    request_rate=0,
    retry=1,
    max_out_len=65536,
    batch_size=32,
    generation_kwargs=dict(seed=1024, temperature=1, top_p=0.95, ignore_eos=False),
)
