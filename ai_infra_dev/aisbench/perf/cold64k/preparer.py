"""Generate disjoint 64K cold-context synthetic token-id slices from a local tokenizer."""

from ai_infra_dev.aisbench.perf.preparation_config import COLD64K_SLICES
from ai_infra_dev.aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD64K_SLICES)
