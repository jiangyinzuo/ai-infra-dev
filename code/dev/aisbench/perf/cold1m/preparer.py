"""Generate cold1m synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import COLD1M_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD1M_SLICES)
