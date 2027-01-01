"""Generate cold256k synthetic token-id slices from a local tokenizer."""

from ai_infra_dev.aisbench.perf.preparation_config import COLD256K_SLICES
from ai_infra_dev.aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD256K_SLICES)
