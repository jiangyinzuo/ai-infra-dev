"""Generate warmup synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import WARMUP_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(WARMUP_SLICES)
