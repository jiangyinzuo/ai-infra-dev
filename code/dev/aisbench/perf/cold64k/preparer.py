"""Generate disjoint 64K cold-context synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import COLD64K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD64K_SLICES)
