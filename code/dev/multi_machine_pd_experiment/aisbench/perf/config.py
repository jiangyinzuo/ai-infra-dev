"""AISBench performance task for a fixed set of synthetic input texts."""

# MMEngine needs eager loading to edit imported preset lists.
_base_ = []

import os  # noqa: E402
from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.datasets.synthetic import synthetic_gen_tokenid  # noqa: E402
from ais_bench.benchmark.configs.models.vllm_api import vllm_api_stream_chat  # noqa: E402

datasets = deepcopy(synthetic_gen_tokenid.synthetic_datasets)
models = deepcopy(vllm_api_stream_chat.models)

# Keep the native prompt and inferencer while replaying the same input texts.
datasets[0]["type"] = "ais_bench.benchmark.datasets.custom.CustomDataset"
datasets[0]["path"] = os.path.join(os.environ["AIS_BENCH_DATASETS_CACHE"], "synthetic.jsonl")
del datasets[0]["config"]

models[0].update(
    request_rate=0,
    retry=1,
    max_out_len=1024,
    generation_kwargs=dict(seed=1024, ignore_eos=True, truncate_prompt_tokens=32768),
)
