"""Convert source GPQA Diamond JSONL into AISBench's native CSV layout."""

import csv
import json
from pathlib import Path

from ai_infra_dev.aisbench.gpqa.preparation_config import CONFIG
from ai_infra_dev.aisbench.preparation import DatasetPreparer


class GpqaJsonlPreparer(DatasetPreparer):
    input_kind = "file"

    def prepare(self, source: Path, output: Path) -> None:
        padding = ("",) * CONFIG.column_offset
        with source.open(encoding="utf-8") as inputs, output.open("w", encoding="utf-8", newline="") as rows:
            writer = csv.writer(rows)
            writer.writerow(padding + CONFIG.columns)
            for line in inputs:
                if line.strip():
                    row = json.loads(line)
                    writer.writerow((*padding, *(row[key] for key in CONFIG.columns)))


preparer = GpqaJsonlPreparer()
