"""Generate cold512k synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import COLD512K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD512K_SLICES)
