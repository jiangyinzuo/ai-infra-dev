"""Generate fixed synthetic token-id datasets from a local tokenizer."""

import json
from collections.abc import Mapping
from pathlib import Path

from ai_infra_dev.aisbench.perf.preparation_config import CONFIG, SyntheticPreparationConfig
from ai_infra_dev.aisbench.preparation import DatasetPreparer


def _encode_chat_prompt(tokenizer, question: str) -> list[int]:
    chat = [{"role": "user", "content": question}]
    encoded = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
    return list(encoded.input_ids if hasattr(encoded, "input_ids") else encoded)


def _generate_synthetic(config: SyntheticPreparationConfig, source: Path, output: Path) -> None:
    import torch
    from ais_bench.benchmark.datasets import SyntheticDataset
    from transformers import AutoTokenizer

    torch.manual_seed(config.seed)
    total_count = config.row_offset + config.request_count
    dataset = SyntheticDataset.load(
        SyntheticDataset,
        {"Type": "tokenid", "RequestCount": total_count,
         "TokenIdConfig": {"RequestSize": config.request_size, "PrefixLen": config.prefix_len}},
        model_path=str(source),
        trust_remote_code=config.trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(source), local_files_only=True, trust_remote_code=config.trust_remote_code,
    )
    all_rows = list(dataset)
    selected = all_rows[config.row_offset : config.row_offset + config.request_count]
    reference_prefix = _encode_chat_prompt(tokenizer, all_rows[0]["question"]) if config.prefix_len > 0 else None
    with output.open("w", encoding="utf-8") as rows:
        for row in selected:
            token_ids = _encode_chat_prompt(tokenizer, row["question"])
            if len(token_ids) < config.request_size:
                raise ValueError("Synthetic chat prompt is shorter than the configured token-id request size")
            if (
                reference_prefix is not None
                and token_ids[: config.prefix_len] != reference_prefix[: config.prefix_len]
            ):
                raise ValueError(
                    f"Synthetic chat prompt shares fewer than {config.prefix_len} prefix tokens with row 0"
                )
            rows.write(json.dumps(row, ensure_ascii=False) + "\n")


class SyntheticTokenIdPreparer(DatasetPreparer):
    input_kind = "tokenizer"

    def __init__(self, config: SyntheticPreparationConfig = CONFIG) -> None:
        self.config = config

    def prepare(self, source: Path, output: Path) -> None:
        _generate_synthetic(self.config, source, output)


class SlicedSyntheticTokenIdPreparer(DatasetPreparer):
    """Select one fixed synthetic preparation slice based on the target filename."""

    input_kind = "tokenizer"

    def __init__(self, configs: Mapping[str, SyntheticPreparationConfig]) -> None:
        self.configs = dict(configs)

    def prepare(self, source: Path, output: Path) -> None:
        config = self.configs.get(output.name)
        if config is None:
            known = ", ".join(sorted(self.configs))
            raise ValueError(f"未知的合成数据切片文件名 {output.name}，预期为：{known}")
        _generate_synthetic(config, source, output)


preparer = SyntheticTokenIdPreparer()
