"""Generate disjoint shared-prefix synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import PREFIX24K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(PREFIX24K_SLICES)
