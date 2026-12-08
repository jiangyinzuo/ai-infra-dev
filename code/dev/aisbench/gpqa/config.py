"""AISBench accuracy task using the stock GPQA Diamond prompt and evaluator."""

# MMEngine 先检查 _base_，再决定是否按惰性方式解析导入。
_base_ = []

import csv  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
from copy import deepcopy  # noqa: E402


def prepare(source: pathlib.Path, output: pathlib.Path) -> None:
    columns = ("Question", "Correct Answer", *(f"Incorrect Answer {i}" for i in range(1, 4)))
    with source.open(encoding="utf-8") as inputs, output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        # AISBench 的 GPQA 读取器按固定偏移读取题目与答案列。
        writer.writerow([""] * 7 + list(columns))
        for line in inputs:
            if line.strip():
                row = json.loads(line)
                writer.writerow([""] * 7 + [row[key] for key in columns])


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
