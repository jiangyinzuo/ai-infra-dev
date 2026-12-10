"""Native AISBench dataset declaration for fixed synthetic performance inputs."""

# MMEngine's Config loader evaluates this file as a base config.
_base_ = []

import os  # noqa: E402
from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.datasets.synthetic import synthetic_gen_tokenid  # noqa: E402

datasets = deepcopy(synthetic_gen_tokenid.synthetic_datasets)
datasets[0]["type"] = "ais_bench.benchmark.datasets.custom.CustomDataset"
datasets[0]["path"] = os.path.abspath(os.path.join(
    os.environ.get("AIS_BENCH_DATASETS_CACHE", "aisbench-inputs"), "synthetic.jsonl",
))
del datasets[0]["config"]
