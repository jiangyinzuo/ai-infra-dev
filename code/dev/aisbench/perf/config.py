"""AISBench performance task for a fixed set of synthetic input texts."""

# MMEngine 先检查 _base_，再决定是否按惰性方式解析导入。
_base_ = []

import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
from copy import deepcopy  # noqa: E402

INPUT_TOKENS = 32768
SYNTHETIC_CONFIG = {
    "Type": "tokenid",
    "RequestCount": 64,
    "TokenIdConfig": {"RequestSize": INPUT_TOKENS, "PrefixLen": 0},
}
SEED = 1024
TRUST_REMOTE_CODE = False
# experiment prepare 可用清单中的 tokenizer 生成该任务的缓存文件。
prepare_from_tokenizer = True


def prepare(model: pathlib.Path, output: pathlib.Path) -> None:
    import torch
    from ais_bench.benchmark.datasets import SyntheticDataset
    from transformers import AutoTokenizer

    torch.manual_seed(SEED)
    dataset = SyntheticDataset.load(
        SyntheticDataset, SYNTHETIC_CONFIG, model_path=str(model), trust_remote_code=TRUST_REMOTE_CODE,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(model), local_files_only=True, trust_remote_code=TRUST_REMOTE_CODE,
    )
    with output.open("w", encoding="utf-8") as file:
        for row in dataset:
            chat = [{"role": "user", "content": row["question"]}]
            encoded = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
            token_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
            if len(token_ids) < INPUT_TOKENS:
                raise ValueError("Synthetic chat prompt is shorter than the configured truncation length")
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


# 数据准备可以先指定输出位置，测评时再从 AISBench 的数据目录读取。
if __name__ != "_aisbench_prepare":
    from ais_bench.benchmark.configs.datasets.synthetic import synthetic_gen_tokenid
    from ais_bench.benchmark.configs.models.vllm_api import vllm_api_stream_chat

    datasets = deepcopy(synthetic_gen_tokenid.synthetic_datasets)
    models = deepcopy(vllm_api_stream_chat.models)

    # 保留原生 prompt 和推理器，两组读取同一批样本。
    datasets[0]["type"] = "ais_bench.benchmark.datasets.custom.CustomDataset"
    datasets[0]["path"] = os.path.abspath(os.path.join(os.environ.get("AIS_BENCH_DATASETS_CACHE", "aisbench-inputs"), "synthetic.jsonl"))
    del datasets[0]["config"]

    models[0].update(
        max_out_len=1024,
        generation_kwargs=dict(ignore_eos=True, truncate_prompt_tokens=INPUT_TOKENS),
    )
