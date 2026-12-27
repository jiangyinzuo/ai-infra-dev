"""Generate prefix192k synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import PREFIX192K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(PREFIX192K_SLICES)
