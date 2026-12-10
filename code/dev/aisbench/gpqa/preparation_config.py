"""Fixed JSONL-to-GPQA CSV field mapping."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GpqaJsonlPreparationConfig:
    columns: tuple[str, str, str, str, str]
    # The native GPQA loader reads question and answer columns from offsets 7–11.
    column_offset: int


CONFIG = GpqaJsonlPreparationConfig(
    columns=(
        "Question",
        "Correct Answer",
        "Incorrect Answer 1",
        "Incorrect Answer 2",
        "Incorrect Answer 3",
    ),
    column_offset=7,
)
