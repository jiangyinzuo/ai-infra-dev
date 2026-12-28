"""512K multi-turn agent hit c=8 (rows 1-8)."""

_base_ = ["models.py"]

import os  # noqa: E402
from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.datasets.synthetic import synthetic_gen_tokenid  # noqa: E402

datasets = deepcopy(synthetic_gen_tokenid.synthetic_datasets)
datasets[0]["type"] = "ais_bench.benchmark.datasets.custom.CustomDataset"
datasets[0]["path"] = os.path.abspath(os.path.join(
    os.environ.get("AIS_BENCH_DATASETS_CACHE", "aisbench-inputs"), "synthetic_512k_agent_c08.jsonl",
))
del datasets[0]["config"]
