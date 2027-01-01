"""Validate and stage source L-Eval Coursera JSONL into AISBench's native cache."""

import json
import shutil
from pathlib import Path

from ai_infra_dev.aisbench.preparation import DatasetPreparer


class LevalCourseraPreparer(DatasetPreparer):
    input_kind = "file"

    def prepare(self, source: Path, output: Path) -> None:
        count = 0
        with source.open(encoding="utf-8") as inputs:
            for line in inputs:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row.get("input"), str) or not row.get("instructions") or not row.get("outputs"):
                    raise ValueError(f"无效的 L-Eval Coursera 样本：{source}")
                count += 1
        if not count:
            raise ValueError(f"L-Eval Coursera 源文件为空：{source}")
        shutil.copyfile(source, output)


preparer = LevalCourseraPreparer()
