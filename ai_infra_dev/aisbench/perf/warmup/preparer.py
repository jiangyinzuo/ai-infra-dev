"""Generate warmup synthetic token-id slices from a local tokenizer."""

from ai_infra_dev.aisbench.perf.preparation_config import WARMUP_SLICES
from ai_infra_dev.aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(WARMUP_SLICES)
