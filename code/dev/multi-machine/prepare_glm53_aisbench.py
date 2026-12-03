"""Prepare the fixed AISBench inputs using the software already in the A5 image."""

import csv
import hashlib
import json
import sys
from pathlib import Path

OUTPUT = 1024
INPUT = 32768
REQUESTS = 64
SEED = 1024
BENCH_ROOT = Path("/vllm-workspace/vllm-ascend/benchmark")
GPQA = Path("/mnt/share/datasets/gpqa_diamond/train.jsonl")


def prepare(root, model):
    import torch
    from ais_bench.benchmark.datasets import SyntheticDataset
    from transformers import AutoTokenizer

    rows = [json.loads(line) for line in GPQA.read_text().splitlines() if line.strip()]
    if len(rows) != 198 or len({row["Question"] for row in rows}) != 198:
        raise ValueError(f"Expected 198 GPQA Diamond questions at {GPQA}")
    gpqa = root / "ais_bench/datasets/gpqa/gpqa_diamond.csv"
    gpqa.parent.mkdir(parents=True, exist_ok=True)
    columns = ("Question", "Correct Answer", *(f"Incorrect Answer {i}" for i in range(1, 4)))
    with gpqa.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([""] * 7 + list(columns))
        writer.writerows([""] * 7 + [row[key] for key in columns] for row in rows)

    tokens = {"RequestSize": INPUT, "PrefixLen": 0}
    torch.manual_seed(SEED)
    dataset = SyntheticDataset.load(
        SyntheticDataset, {"Type": "tokenid", "RequestCount": REQUESTS, "TokenIdConfig": tokens},
        model_path=model, trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    synthetic = root / "synthetic.jsonl"
    with synthetic.open("w", encoding="utf-8") as file:
        for row in dataset:
            chat = [{"role": "user", "content": row["question"]}]
            encoded = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
            if len(encoded.input_ids) < INPUT:
                raise ValueError("Synthetic chat prompt is shorter than the configured truncation length")
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Keep the stock inferencer and prompt template, with a fixed set of input texts.
    configs = root / "configs/datasets"
    configs.mkdir(parents=True, exist_ok=True)
    source = (BENCH_ROOT / "ais_bench/benchmark/configs/datasets/synthetic/synthetic_gen_tokenid.py").read_text()
    source = source.replace("from ais_bench.benchmark.datasets import SyntheticDataset,", "from ais_bench.benchmark.datasets import")
    source = source.replace("        type=SyntheticDataset,\n        config=synthetic_config,", f"        type=CustomDataset,\n        path={str(synthetic)!r},")
    if "type=CustomDataset" not in source:
        raise ValueError("Unexpected AISBench synthetic dataset config")
    (configs / "glm53_fixed_tokenid.py").write_text(
        "from ais_bench.benchmark.datasets.custom import CustomDataset\n" + source
    )
    for path in (gpqa, synthetic):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])
