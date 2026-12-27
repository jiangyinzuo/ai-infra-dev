"""Generate prefix768k synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import PREFIX768K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(PREFIX768K_SLICES)
