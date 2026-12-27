"""Generate cold256k synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import COLD256K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD256K_SLICES)
