"""Generate prefix192k synthetic token-id slices from a local tokenizer."""

from ai_infra_dev.aisbench.perf.preparation_config import PREFIX192K_SLICES
from ai_infra_dev.aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(PREFIX192K_SLICES)
