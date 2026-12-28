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

# Fast short-prompt full-mesh warmup (512 tokens, c=16) to establish all P<->D SMEM lazy links
# before timed concurrency stages begin.
WARMUP_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_warmup_512_c16.jsonl": SyntheticPreparationConfig(
        seed=9001, trust_remote_code=False, request_count=16, request_size=512, prefix_len=0, row_offset=0,
    ),
}

# Disjoint 256K cold-context slices (distinct seeds per tier for fast generation and 0% MemCache hit).
COLD256K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_256k_cold_c01.jsonl": SyntheticPreparationConfig(
        seed=4101, trust_remote_code=False, request_count=1, request_size=262144, prefix_len=0, row_offset=0,
    ),
    "synthetic_256k_cold_c04.jsonl": SyntheticPreparationConfig(
        seed=4104, trust_remote_code=False, request_count=4, request_size=262144, prefix_len=0, row_offset=0,
    ),
    "synthetic_256k_cold_c08.jsonl": SyntheticPreparationConfig(
        seed=4108, trust_remote_code=False, request_count=8, request_size=262144, prefix_len=0, row_offset=0,
    ),
    "synthetic_256k_cold_c16.jsonl": SyntheticPreparationConfig(
        seed=4116, trust_remote_code=False, request_count=16, request_size=262144, prefix_len=0, row_offset=0,
    ),
}

# Disjoint 512K cold-context slices (distinct seeds per tier).
COLD512K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_512k_cold_c01.jsonl": SyntheticPreparationConfig(
        seed=5101, trust_remote_code=False, request_count=1, request_size=524288, prefix_len=0, row_offset=0,
    ),
    "synthetic_512k_cold_c04.jsonl": SyntheticPreparationConfig(
        seed=5104, trust_remote_code=False, request_count=4, request_size=524288, prefix_len=0, row_offset=0,
    ),
    "synthetic_512k_cold_c08.jsonl": SyntheticPreparationConfig(
        seed=5108, trust_remote_code=False, request_count=8, request_size=524288, prefix_len=0, row_offset=0,
    ),
}

# Shared 192K prefix inside 256K prompts (~75% MemCache hit) with disjoint 64K suffixes.
PREFIX192K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_256k_prefix192k_warm.jsonl": SyntheticPreparationConfig(
        seed=6100, trust_remote_code=False, request_count=1, request_size=262144, prefix_len=196608, row_offset=0,
    ),
    "synthetic_256k_prefix192k_c01.jsonl": SyntheticPreparationConfig(
        seed=6100, trust_remote_code=False, request_count=1, request_size=262144, prefix_len=196608, row_offset=1,
    ),
    "synthetic_256k_prefix192k_c04.jsonl": SyntheticPreparationConfig(
        seed=6100, trust_remote_code=False, request_count=4, request_size=262144, prefix_len=196608, row_offset=2,
    ),
    "synthetic_256k_prefix192k_c08.jsonl": SyntheticPreparationConfig(
        seed=6100, trust_remote_code=False, request_count=8, request_size=262144, prefix_len=196608, row_offset=6,
    ),
}

# Disjoint 768K cold-context slices (exceeds TP2 no-offload 718K HBM ceiling).
COLD768K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_768k_cold_c01.jsonl": SyntheticPreparationConfig(
        seed=7101, trust_remote_code=False, request_count=1, request_size=786432, prefix_len=0, row_offset=0,
    ),
    "synthetic_768k_cold_c02.jsonl": SyntheticPreparationConfig(
        seed=7102, trust_remote_code=False, request_count=2, request_size=786432, prefix_len=0, row_offset=0,
    ),
    "synthetic_768k_cold_c04.jsonl": SyntheticPreparationConfig(
        seed=7104, trust_remote_code=False, request_count=4, request_size=786432, prefix_len=0, row_offset=0,
    ),
}

# Disjoint 1M (1,024,000 tokens = 8000 x 128 blocks, leaving 24K headroom under 1,048,576) cold slices.
COLD1M_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_1m_cold_c01.jsonl": SyntheticPreparationConfig(
        seed=8101, trust_remote_code=False, request_count=1, request_size=1024000, prefix_len=0, row_offset=0,
    ),
    "synthetic_1m_cold_c02.jsonl": SyntheticPreparationConfig(
        seed=8102, trust_remote_code=False, request_count=2, request_size=1024000, prefix_len=0, row_offset=0,
    ),
}

# Shared 768K prefix inside 1,024,000-token prompts (~76.8% MemCache hit) with disjoint 256K suffixes.
PREFIX768K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_1m_prefix768k_warm.jsonl": SyntheticPreparationConfig(
        seed=8200, trust_remote_code=False, request_count=1, request_size=1024000, prefix_len=786432, row_offset=0,
    ),
    "synthetic_1m_prefix768k_c01.jsonl": SyntheticPreparationConfig(
        seed=8200, trust_remote_code=False, request_count=1, request_size=1024000, prefix_len=786432, row_offset=1,
    ),
    "synthetic_1m_prefix768k_c02.jsonl": SyntheticPreparationConfig(
        seed=8200, trust_remote_code=False, request_count=2, request_size=1024000, prefix_len=786432, row_offset=2,
    ),
}

# Multi-turn 512K agent workload: 496Ki (507,904) shared prefix + 4Ki (4,096) unique turn = 512,000 tokens
# (exact multiple of 512 for DCP=1/2/4 alignment), sustained steady-state c=16 (32 prompts).
AGENT512K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_512k_agent_warm.jsonl": SyntheticPreparationConfig(
        seed=8300, trust_remote_code=False, request_count=1, request_size=512000, prefix_len=507904, row_offset=0,
    ),
    "synthetic_512k_agent_c08.jsonl": SyntheticPreparationConfig(
        seed=8300, trust_remote_code=False, request_count=8, request_size=512000, prefix_len=507904, row_offset=1,
    ),
    "synthetic_512k_agent_c16.jsonl": SyntheticPreparationConfig(
        seed=8300, trust_remote_code=False, request_count=32, request_size=512000, prefix_len=507904, row_offset=9,
    ),
}

# Multi-turn 1M agent workload: 992Ki (1,015,808) shared prefix + 4Ki (4,096) unique turn = 1,019,904 tokens
# (exact multiple of 512 under 1,048,576), sustained steady-state c=8 (16 prompts).
AGENT1M_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_1m_agent_warm.jsonl": SyntheticPreparationConfig(
        seed=8400, trust_remote_code=False, request_count=1, request_size=1019904, prefix_len=1015808, row_offset=0,
    ),
    "synthetic_1m_agent_c04.jsonl": SyntheticPreparationConfig(
        seed=8400, trust_remote_code=False, request_count=4, request_size=1019904, prefix_len=1015808, row_offset=1,
    ),
    "synthetic_1m_agent_c08.jsonl": SyntheticPreparationConfig(
        seed=8400, trust_remote_code=False, request_count=16, request_size=1019904, prefix_len=1015808, row_offset=5,
    ),
}

# Decode-bound 256K long-output workload: 248Ki (253,952) shared prefix + 8Ki (8,192) unique turn = 262,144 tokens
# (exact multiple of 512 for DCP=4 alignment, 96.9% MemCache hit), paired with 2,048-token output to shift the
# bottleneck onto Decode and expose HiSparse's 7x-10x Decode concurrency advantage over pure HBM (4 reqs max).
DECODE256K_SLICES: dict[str, SyntheticPreparationConfig] = {
    "synthetic_256k_decode_warm.jsonl": SyntheticPreparationConfig(
        seed=8500, trust_remote_code=False, request_count=1, request_size=262144, prefix_len=253952, row_offset=0,
    ),
    "synthetic_256k_decode_c01.jsonl": SyntheticPreparationConfig(
        seed=8500, trust_remote_code=False, request_count=1, request_size=262144, prefix_len=253952, row_offset=1,
    ),
    "synthetic_256k_decode_c08.jsonl": SyntheticPreparationConfig(
        seed=8500, trust_remote_code=False, request_count=8, request_size=262144, prefix_len=253952, row_offset=2,
    ),
    "synthetic_256k_decode_c16.jsonl": SyntheticPreparationConfig(
        seed=8500, trust_remote_code=False, request_count=32, request_size=262144, prefix_len=253952, row_offset=10,
    ),
    "synthetic_256k_decode_c24.jsonl": SyntheticPreparationConfig(
        seed=8500, trust_remote_code=False, request_count=24, request_size=262144, prefix_len=253952, row_offset=42,
    ),
}
