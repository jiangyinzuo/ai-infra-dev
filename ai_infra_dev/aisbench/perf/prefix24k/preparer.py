"""Generate disjoint shared-prefix synthetic token-id slices from a local tokenizer."""

from ai_infra_dev.aisbench.perf.preparation_config import PREFIX24K_SLICES
from ai_infra_dev.aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(PREFIX24K_SLICES)
