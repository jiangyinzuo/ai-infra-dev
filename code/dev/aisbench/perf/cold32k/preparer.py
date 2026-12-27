"""Generate disjoint 32K cold-context synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import COLD32K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD32K_SLICES)
