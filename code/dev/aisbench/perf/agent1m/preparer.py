"""Generate 1M multi-turn agent synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import AGENT1M_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(AGENT1M_SLICES)
