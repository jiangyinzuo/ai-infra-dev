"""Generate 256K long-output Decode benchmark synthetic token-id slices from a local tokenizer."""

from ai_infra_dev.aisbench.perf.preparation_config import DECODE256K_SLICES
from ai_infra_dev.aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(DECODE256K_SLICES)
