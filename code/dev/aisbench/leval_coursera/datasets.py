"""Native AISBench L-Eval Coursera dataset declaration."""

# MMEngine's Config loader evaluates this file as a base config.
_base_ = []

import os  # noqa: E402
from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.datasets.leval.coursera import (  # noqa: E402
    leval_coursera_gen,
)

datasets = deepcopy(leval_coursera_gen.LEval_coursera_datasets)
datasets[0]["path"] = os.path.abspath(os.path.join(
    os.environ.get("AIS_BENCH_DATASETS_CACHE", "aisbench-inputs"),
    "ais_bench/datasets/LEval/LEval/Exam/coursera.jsonl",
))
