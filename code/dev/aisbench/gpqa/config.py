"""AISBench accuracy task using the stock GPQA Diamond prompt and evaluator."""

# MMEngine 先检查 _base_，再决定是否按惰性方式解析导入。
_base_ = []

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
from copy import deepcopy  # noqa: E402


def prepare(parser: argparse.ArgumentParser, argv: list[str]) -> pathlib.Path:
    parser.add_argument("--source", type=pathlib.Path, required=True, help="GPQA JSONL 数据源")
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ("Question", "Correct Answer", *(f"Incorrect Answer {i}" for i in range(1, 4)))
    with args.source.open(encoding="utf-8") as inputs, args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        # AISBench 的 GPQA 读取器按固定偏移读取题目与答案列。
        writer.writerow([""] * 7 + list(columns))
        for line in inputs:
            if line.strip():
                row = json.loads(line)
                writer.writerow([""] * 7 + [row[key] for key in columns])
    return args.output


# 生成 CSV 只需要标准库，AISBench 加载任务时再导入评测预设。
if __name__ != "_aisbench_prepare":
    from ais_bench.benchmark.configs.datasets.gpqa import (
        gpqa_gen_0_shot_cot_chat_prompt,
    )
    from ais_bench.benchmark.configs.models.vllm_api import vllm_api_stream_chat
    from ais_bench.benchmark.configs.summarizers import example

    datasets = deepcopy(gpqa_gen_0_shot_cot_chat_prompt.gpqa_datasets)
    models = deepcopy(vllm_api_stream_chat.models)
    summarizer = deepcopy(example.summarizer)

    models[0].update(max_out_len=65536, batch_size=4)
    models[0]["generation_kwargs"].update(temperature=1, top_p=0.95)
