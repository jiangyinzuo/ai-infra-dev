"""Fixed input parameters for synthetic performance datasets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SyntheticPreparationConfig:
    seed: int
    trust_remote_code: bool
    request_count: int
    request_size: int
    prefix_len: int
    row_offset: int = 0


CONFIG = SyntheticPreparationConfig(
    seed=1024,
    trust_remote_code=False,
    request_count=64,
    request_size=32768,
    prefix_len=0,
)

# Disjoint 32K cold-context slices (seed=1024, prefix_len=0) so each concurrency tier measures
# 0% MemCache prefix reuse even when AscendStoreConnector is enabled on Prefill.
COLD32K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_32k_cold_warmup.jsonl": SyntheticPreparationConfig(
        seed=1024, trust_remote_code=False, request_count=1, request_size=32768, prefix_len=0, row_offset=0,
    ),
    "synthetic_32k_cold_c01.jsonl": SyntheticPreparationConfig(
        seed=1024, trust_remote_code=False, request_count=1, request_size=32768, prefix_len=0, row_offset=1,
    ),
    "synthetic_32k_cold_c08.jsonl": SyntheticPreparationConfig(
        seed=1024, trust_remote_code=False, request_count=8, request_size=32768, prefix_len=0, row_offset=2,
    ),
    "synthetic_32k_cold_c16.jsonl": SyntheticPreparationConfig(
        seed=1024, trust_remote_code=False, request_count=16, request_size=32768, prefix_len=0, row_offset=10,
    ),
    "synthetic_32k_cold_c32.jsonl": SyntheticPreparationConfig(
        seed=1024, trust_remote_code=False, request_count=32, request_size=32768, prefix_len=0, row_offset=26,
    ),
    "synthetic_32k_cold_c48.jsonl": SyntheticPreparationConfig(
        seed=1024, trust_remote_code=False, request_count=48, request_size=32768, prefix_len=0, row_offset=58,
    ),
    "synthetic_32k_cold_c64.jsonl": SyntheticPreparationConfig(
        seed=1024, trust_remote_code=False, request_count=64, request_size=32768, prefix_len=0, row_offset=106,
    ),
}

# Disjoint 64K cold-context slices (seed=3072, prefix_len=0) to expose Prefill HBM KV wall
# without cross-stage MemCache hits.
COLD64K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_64k_cold_c01.jsonl": SyntheticPreparationConfig(
        seed=3072, trust_remote_code=False, request_count=1, request_size=65536, prefix_len=0, row_offset=0,
    ),
    "synthetic_64k_cold_c04.jsonl": SyntheticPreparationConfig(
        seed=3072, trust_remote_code=False, request_count=4, request_size=65536, prefix_len=0, row_offset=1,
    ),
    "synthetic_64k_cold_c08.jsonl": SyntheticPreparationConfig(
        seed=3072, trust_remote_code=False, request_count=8, request_size=65536, prefix_len=0, row_offset=5,
    ),
    "synthetic_64k_cold_c16.jsonl": SyntheticPreparationConfig(
        seed=3072, trust_remote_code=False, request_count=16, request_size=65536, prefix_len=0, row_offset=13,
    ),
    "synthetic_64k_cold_c32.jsonl": SyntheticPreparationConfig(
        seed=3072, trust_remote_code=False, request_count=32, request_size=65536, prefix_len=0, row_offset=29,
    ),
}

# Shared 24K prefix (seed=2048) with disjoint 8K suffixes per concurrency tier so every hit
# stage exercises the exact same MemCache prefix hit ratio (~75-78%) without reusing suffixes
# cached by earlier concurrency stages.
PREFIX24K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_32k_prefix24k_warm.jsonl": SyntheticPreparationConfig(
        seed=2048, trust_remote_code=False, request_count=1, request_size=32768, prefix_len=24576, row_offset=0,
    ),
    "synthetic_32k_prefix24k_c01.jsonl": SyntheticPreparationConfig(
        seed=2048, trust_remote_code=False, request_count=1, request_size=32768, prefix_len=24576, row_offset=1,
    ),
    "synthetic_32k_prefix24k_c08.jsonl": SyntheticPreparationConfig(
        seed=2048, trust_remote_code=False, request_count=8, request_size=32768, prefix_len=24576, row_offset=2,
    ),
    "synthetic_32k_prefix24k_c16.jsonl": SyntheticPreparationConfig(
        seed=2048, trust_remote_code=False, request_count=16, request_size=32768, prefix_len=24576, row_offset=10,
    ),
    "synthetic_32k_prefix24k_c32.jsonl": SyntheticPreparationConfig(
        seed=2048, trust_remote_code=False, request_count=32, request_size=32768, prefix_len=24576, row_offset=26,
    ),
}
