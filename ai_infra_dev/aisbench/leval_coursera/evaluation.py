"""Native AISBench L-Eval Coursera evaluator declaration."""

# MMEngine's Config loader evaluates this file as a base config.
_base_ = []

from copy import deepcopy  # noqa: E402

from ais_bench.benchmark.configs.summarizers import example  # noqa: E402

summarizer = deepcopy(example.summarizer)
