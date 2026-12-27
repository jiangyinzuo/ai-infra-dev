"""Generate cold768k synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import COLD768K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD768K_SLICES)
