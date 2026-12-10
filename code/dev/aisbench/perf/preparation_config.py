"""Fixed input parameters for the synthetic performance dataset."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SyntheticPreparationConfig:
    seed: int
    trust_remote_code: bool
    request_count: int
    request_size: int
    prefix_len: int


CONFIG = SyntheticPreparationConfig(
    seed=1024,
    trust_remote_code=False,
    request_count=64,
    request_size=32768,
    prefix_len=0,
)
