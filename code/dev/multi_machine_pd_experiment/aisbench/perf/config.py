"""AISBench performance task for a fixed set of synthetic input texts."""

# MMEngine 先检查 _base_，再决定是否按惰性方式解析导入。
_base_ = []

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
from copy import deepcopy  # noqa: E402

INPUT_TOKENS = 32768


def prepare(parser: argparse.ArgumentParser, argv: list[str]) -> pathlib.Path:
    parser.add_argument("--model", required=True, help="本地 tokenizer 或模型目录")
    parser.add_argument("--input-tokens", type=int, default=INPUT_TOKENS)
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--prefix-tokens", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)

    import torch
    from ais_bench.benchmark.datasets import SyntheticDataset
    from transformers import AutoTokenizer

    tokens = {"RequestSize": args.input_tokens, "PrefixLen": args.prefix_tokens}
    torch.manual_seed(args.seed)
    dataset = SyntheticDataset.load(
        SyntheticDataset,
        {"Type": "tokenid", "RequestCount": args.requests, "TokenIdConfig": tokens},
        model_path=args.model, trust_remote_code=args.trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=args.trust_remote_code,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in dataset:
            chat = [{"role": "user", "content": row["question"]}]
            encoded = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
            token_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
            if len(token_ids) < args.input_tokens:
                raise ValueError("Synthetic chat prompt is shorter than the configured truncation length")
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return args.output


# 数据准备可以先指定输出位置，测评时再从 AISBench 的数据目录读取。
if __name__ != "_aisbench_prepare":
    from ais_bench.benchmark.configs.datasets.synthetic import synthetic_gen_tokenid
    from ais_bench.benchmark.configs.models.vllm_api import vllm_api_stream_chat

    datasets = deepcopy(synthetic_gen_tokenid.synthetic_datasets)
    models = deepcopy(vllm_api_stream_chat.models)

    # 保留原生 prompt 和推理器，两组读取同一批样本。
    datasets[0]["type"] = "ais_bench.benchmark.datasets.custom.CustomDataset"
    datasets[0]["path"] = os.path.join(os.environ["AIS_BENCH_DATASETS_CACHE"], "synthetic.jsonl")
    del datasets[0]["config"]

    models[0].update(
        max_out_len=1024,
        generation_kwargs=dict(ignore_eos=True, truncate_prompt_tokens=INPUT_TOKENS),
    )
