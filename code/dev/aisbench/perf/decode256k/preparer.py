"""Generate 256K long-output Decode benchmark synthetic token-id slices from a local tokenizer."""

from aisbench.perf.preparation_config import DECODE256K_SLICES
from aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(DECODE256K_SLICES)
