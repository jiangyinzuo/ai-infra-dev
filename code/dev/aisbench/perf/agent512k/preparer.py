"""Generate 512K multi-turn agent synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import AGENT512K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(AGENT512K_SLICES)
