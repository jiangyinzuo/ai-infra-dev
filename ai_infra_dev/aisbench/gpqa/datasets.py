"""Native AISBench GPQA Diamond dataset declaration."""

# MMEngine's Config loader evaluates this file as a base config.
_base_ = []

import os  # noqa: E402
from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.datasets.gpqa import (  # noqa: E402
    gpqa_gen_0_shot_cot_chat_prompt,
)

datasets = deepcopy(gpqa_gen_0_shot_cot_chat_prompt.gpqa_datasets)
datasets[0]["path"] = os.path.abspath(os.path.join(
    os.environ.get("AIS_BENCH_DATASETS_CACHE", "aisbench-inputs"), "ais_bench/datasets/gpqa/",
))
