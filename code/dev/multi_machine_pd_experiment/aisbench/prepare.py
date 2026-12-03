"""Prepare reusable AISBench inputs without starting an inference service."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def _prepare_gpqa(source: Path, output: Path) -> None:
    columns = ("Question", "Correct Answer", *(f"Incorrect Answer {i}" for i in range(1, 4)))
    with source.open(encoding="utf-8") as inputs, output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        # AISBench's GPQA reader expects these seven leading metadata columns.
        writer.writerow([""] * 7 + list(columns))
        for line in inputs:
            if line.strip():
                row = json.loads(line)
                writer.writerow([""] * 7 + [row[key] for key in columns])


def _prepare_synthetic(
    output: Path, *, model: str, input_tokens: int, requests: int,
    prefix_tokens: int, seed: int, trust_remote_code: bool,
) -> None:
    import torch
    from ais_bench.benchmark.datasets import SyntheticDataset
    from transformers import AutoTokenizer

    tokens = {"RequestSize": input_tokens, "PrefixLen": prefix_tokens}
    torch.manual_seed(seed)
    dataset = SyntheticDataset.load(
        SyntheticDataset, {"Type": "tokenid", "RequestCount": requests, "TokenIdConfig": tokens},
        model_path=model, trust_remote_code=trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=trust_remote_code)
    with output.open("w", encoding="utf-8") as file:
        for row in dataset:
            chat = [{"role": "user", "content": row["question"]}]
            encoded = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
            token_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
            if len(token_ids) < input_tokens:
                raise ValueError("Synthetic chat prompt is shorter than the configured truncation length")
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    synthetic = commands.add_parser("synthetic", help="Generate fixed token-ID inputs using AISBench")
    synthetic.add_argument("--model", required=True, help="Local tokenizer/model directory")
    synthetic.add_argument("--input-tokens", type=int, required=True)
    synthetic.add_argument("--requests", type=int, required=True)
    synthetic.add_argument("--prefix-tokens", type=int, default=0)
    synthetic.add_argument("--seed", type=int, default=1024)
    synthetic.add_argument("--trust-remote-code", action="store_true")
    gpqa = commands.add_parser("gpqa", help="Convert GPQA JSONL to AISBench CSV; any question count")
    gpqa.add_argument("--source", type=Path, required=True)
    for command in (synthetic, gpqa):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    match args.kind:
        case "synthetic":
            _prepare_synthetic(
                args.output, model=args.model, input_tokens=args.input_tokens, requests=args.requests,
                prefix_tokens=args.prefix_tokens, seed=args.seed, trust_remote_code=args.trust_remote_code,
            )
        case "gpqa":
            _prepare_gpqa(args.source, args.output)
    with args.output.open("rb") as file:
        print(hashlib.file_digest(file, "sha256").hexdigest(), args.output)


if __name__ == "__main__":
    main()
