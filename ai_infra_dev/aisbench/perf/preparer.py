"""Generate fixed synthetic token-id datasets from a local tokenizer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ai_infra_dev.aisbench.prepare import DatasetPreparer


@dataclass(frozen=True)
class SyntheticPreparationConfig:
    seed: int
    request_count: int
    request_size: int
    prefix_len: int
    row_offset: int = 0
    trust_remote_code: bool = False


def _sequential(
    template: str, *, seed: int, request_size: int, prefix_len: int, counts: Sequence[tuple[str, int]]
) -> dict[str, SyntheticPreparationConfig]:
    """Allocate non-overlapping row slices from one deterministic stream."""
    slices: dict[str, SyntheticPreparationConfig] = {}
    offset = 0
    for tag, count in counts:
        slices[template.format(tag)] = SyntheticPreparationConfig(
            seed=seed, request_count=count, request_size=request_size, prefix_len=prefix_len, row_offset=offset,
        )
        offset += count
    return slices


def _seeded(
    template: str, *, request_size: int, tiers: Sequence[tuple[str, int, int]]
) -> dict[str, SyntheticPreparationConfig]:
    """Allocate cold slices with distinct seeds per concurrency tier."""
    return {
        template.format(tag): SyntheticPreparationConfig(
            seed=seed, request_count=count, request_size=request_size, prefix_len=0, row_offset=0,
        )
        for tag, seed, count in tiers
    }


DEFAULT_CONFIG = SyntheticPreparationConfig(seed=1024, request_count=64, request_size=32768, prefix_len=0)

WORKLOAD_SLICES: dict[str, dict[str, SyntheticPreparationConfig]] = {
    "cold32k": _sequential(
        "synthetic_32k_cold_{}.jsonl", seed=1024, request_size=32768, prefix_len=0,
        counts=[("warmup", 1), ("c01", 1), ("c08", 8), ("c16", 16), ("c32", 32), ("c48", 48), ("c64", 64)],
    ),
    "cold64k": _sequential(
        "synthetic_64k_cold_{}.jsonl", seed=3072, request_size=65536, prefix_len=0,
        counts=[("c01", 1), ("c04", 4), ("c08", 8), ("c16", 16), ("c32", 32)],
    ),
    "prefix24k": _sequential(
        "synthetic_32k_prefix24k_{}.jsonl", seed=2048, request_size=32768, prefix_len=24576,
        counts=[("warm", 1), ("c01", 1), ("c08", 8), ("c16", 16), ("c32", 32)],
    ),
    "warmup": _seeded("synthetic_warmup_512_{}.jsonl", request_size=512, tiers=[("c16", 9001, 16)]),
    "cold256k": _seeded(
        "synthetic_256k_cold_{}.jsonl", request_size=262144,
        tiers=[("c01", 4101, 1), ("c04", 4104, 4), ("c08", 4108, 8), ("c16", 4116, 16)],
    ),
    "cold512k": _seeded(
        "synthetic_512k_cold_{}.jsonl", request_size=524288,
        tiers=[("c01", 5101, 1), ("c04", 5104, 4), ("c08", 5108, 8)],
    ),
    "prefix192k": _sequential(
        "synthetic_256k_prefix192k_{}.jsonl", seed=6100, request_size=262144, prefix_len=196608,
        counts=[("warm", 1), ("c01", 1), ("c04", 4), ("c08", 8)],
    ),
    "cold768k": _seeded(
        "synthetic_768k_cold_{}.jsonl", request_size=786432,
        tiers=[("c01", 7101, 1), ("c02", 7102, 2), ("c04", 7104, 4)],
    ),
    "cold1m": _seeded(
        "synthetic_1m_cold_{}.jsonl", request_size=1024000,
        tiers=[("c01", 8101, 1), ("c02", 8102, 2)],
    ),
    "prefix768k": _sequential(
        "synthetic_1m_prefix768k_{}.jsonl", seed=8200, request_size=1024000, prefix_len=786432,
        counts=[("warm", 1), ("c01", 1), ("c02", 2)],
    ),
    "agent512k": _sequential(
        "synthetic_512k_agent_{}.jsonl", seed=8300, request_size=512000, prefix_len=507904,
        counts=[("warm", 1), ("c08", 8), ("c16", 32)],
    ),
    "agent1m": _sequential(
        "synthetic_1m_agent_{}.jsonl", seed=8400, request_size=1019904, prefix_len=1015808,
        counts=[("warm", 1), ("c04", 4), ("c08", 16)],
    ),
    "decode256k": _sequential(
        "synthetic_256k_decode_{}.jsonl", seed=8500, request_size=262144, prefix_len=253952,
        counts=[("warm", 1), ("c01", 1), ("c08", 8), ("c16", 32), ("c24", 24)],
    ),
}

SLICES: dict[str, SyntheticPreparationConfig] = {
    name: cfg for group in WORKLOAD_SLICES.values() for name, cfg in group.items()
}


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
    """Generate default or named synthetic token-id slices keyed by output filename."""

    input_kind = "tokenizer"
    configs = SLICES

    def prepare(self, source: Path, output: Path) -> None:
        config = SLICES.get(output.name)
        if config is None:
            if output.name.startswith("synthetic_"):
                known = ", ".join(sorted(SLICES))
                raise ValueError(f"未知的合成数据切片文件名 {output.name}，预期为：{known}")
            config = DEFAULT_CONFIG
        _generate_synthetic(config, source, output)


preparer = SyntheticTokenIdPreparer()
