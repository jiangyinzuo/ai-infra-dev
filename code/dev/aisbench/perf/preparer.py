"""Generate the fixed synthetic token-id dataset from a local tokenizer."""

import json
from pathlib import Path

from aisbench.perf.preparation_config import CONFIG
from aisbench.preparation import DatasetPreparer


class SyntheticTokenIdPreparer(DatasetPreparer):
    input_kind = "tokenizer"

    def prepare(self, source: Path, output: Path) -> None:
        import torch
        from ais_bench.benchmark.datasets import SyntheticDataset
        from transformers import AutoTokenizer

        torch.manual_seed(CONFIG.seed)
        dataset = SyntheticDataset.load(
            SyntheticDataset,
            {"Type": "tokenid", "RequestCount": CONFIG.request_count,
             "TokenIdConfig": {"RequestSize": CONFIG.request_size, "PrefixLen": CONFIG.prefix_len}},
            model_path=str(source),
            trust_remote_code=CONFIG.trust_remote_code,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(source), local_files_only=True, trust_remote_code=CONFIG.trust_remote_code,
        )
        with output.open("w", encoding="utf-8") as rows:
            for row in dataset:
                chat = [{"role": "user", "content": row["question"]}]
                encoded = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
                token_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
                if len(token_ids) < CONFIG.request_size:
                    raise ValueError("Synthetic chat prompt is shorter than the configured token-id request size")
                rows.write(json.dumps(row, ensure_ascii=False) + "\n")


preparer = SyntheticTokenIdPreparer()
