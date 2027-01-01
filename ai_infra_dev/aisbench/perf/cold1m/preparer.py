"""Generate cold1m synthetic token-id slices from a local tokenizer."""

from ai_infra_dev.aisbench.perf.preparation_config import COLD1M_SLICES
from ai_infra_dev.aisbench.perf.preparer import SlicedSyntheticTokenIdPreparer

preparer = SlicedSyntheticTokenIdPreparer(COLD1M_SLICES)
