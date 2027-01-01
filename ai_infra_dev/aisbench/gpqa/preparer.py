"""Convert source GPQA Diamond JSONL into AISBench's native CSV layout."""

import csv
import json
from pathlib import Path

from ai_infra_dev.aisbench.prepare import DatasetPreparer

# The native GPQA loader reads question and answer columns from offsets 7–11.
_COLUMN_OFFSET = 7
_COLUMNS = (
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)


class GpqaJsonlPreparer(DatasetPreparer):
    input_kind = "file"

    def prepare(self, source: Path, output: Path) -> None:
        padding = ("",) * _COLUMN_OFFSET
        with source.open(encoding="utf-8") as inputs, output.open("w", encoding="utf-8", newline="") as rows:
            writer = csv.writer(rows)
            writer.writerow(padding + _COLUMNS)
            for line in inputs:
                if line.strip():
                    row = json.loads(line)
                    writer.writerow((*padding, *(row[key] for key in _COLUMNS)))


preparer = GpqaJsonlPreparer()
