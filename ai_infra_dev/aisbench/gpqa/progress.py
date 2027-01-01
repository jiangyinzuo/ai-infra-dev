"""Read AISBench GPQA Diamond predictions and compute accuracy progress."""

import json
import os
import re
import sys
import tarfile
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from ai_infra_dev.aisbench import integrity

_DATASET = "GPQA_diamond"
# 与 AISBench 的 GPQA_Simple_Eval_postprocess 一致，取最后一个匹配。
_ANSWER = re.compile(r"(?i)ANSWER\s*:\s*\$?([A-D])\$?")


class NoPredictions(ValueError):
    """The run has not produced any GPQA prediction files."""


def _read_predictions(stream: Iterable[bytes], source: str, outcomes: dict[str, bool | None],
                      predictions: dict[str, str] | None = None,
                      output_tokens: dict[str, int] | None = None) -> None:
    failure_file = Path(source).name == f"{_DATASET}_failed.jsonl"
    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            if not line.endswith(b"\n"):
                # 实时读取时，生产者可能还没写完最后一条记录。
                break
            raise ValueError(f"{source} 第 {line_number} 行 JSON 无效") from error
        if not isinstance(row, dict):
            raise ValueError(f"{source} 第 {line_number} 行应为预测对象")
        if row.get("data_abbr", _DATASET) != _DATASET:
            continue
        question = row.get("id")
        success = row.get("success", False if failure_file else None)
        if type(question) not in (int, str) or type(success) is not bool:
            raise ValueError(f"{source} 第 {line_number} 行缺少有效的 id 或 success")
        question = str(question)
        if not success:
            outcomes.setdefault(question, None)
            continue
        if outcomes.get(question) is not None:
            continue
        prediction, gold = row.get("prediction"), row.get("gold")
        if not isinstance(prediction, str) or gold not in ("A", "B", "C", "D"):
            raise ValueError(f"{source} 第 {line_number} 行缺少有效的 prediction 或 gold")
        answers = _ANSWER.findall(prediction)
        outcomes[question] = bool(answers and answers[-1] == gold)
        if predictions is not None:
            predictions[question] = prediction
        if output_tokens is not None and type(tokens := row.get("output_tokens")) is int:
            output_tokens[question] = tokens


def _model_directory(path: Path) -> Path | None:
    if path.parent.name == "tmp" and path.name.startswith("tmp_") and path.suffix == ".jsonl":
        model = path.parent.parent
        return model if model.parent.name == "predictions" else None
    if path.name in (f"{_DATASET}.jsonl", f"{_DATASET}_failed.jsonl"):
        return path.parent
    return None


def _single_model(files_by_model, source):
    if not files_by_model:
        raise NoPredictions(f"{source} 中没有 GPQA 预测文件")
    if len(files_by_model) > 1:
        raise ValueError(f"{source} 中有多个预测目录，请指定一个模型的目录或单个文件")
    return next(iter(files_by_model.values()))


def _matches_stage(model: Path, stage: str | None) -> bool:
    # Experiment archives and standalone runs use <stage>/<run>/predictions/<model>.
    return stage is None or (model.parent.name == "predictions" and model.parent.parent.parent.name == stage)


def _prediction_files(directory: Path, stage: str | None) -> list[Path]:
    by_model: dict[Path, list[Path]] = {}
    for path in directory.rglob("*.jsonl"):
        if (model := _model_directory(path)) is not None and _matches_stage(model, stage):
            by_model.setdefault(model, []).append(path)
    return sorted(_single_model(by_model, directory), key=lambda path: (path.parent.name == "tmp", path))


def archive_snapshot(archive: tarfile.TarFile, source: str, *, stage: str | None = None,
                     collected: dict | None = None
                     ) -> tuple[dict[str, bool | None], datetime]:
    by_model = {}
    config_by_run: dict[Path, tuple[str, int]] = {}
    for member in archive:
        if not member.isfile():
            continue
        path = Path(member.name)
        if collected is not None and path.parent.name == "configs" and path.suffix == ".py":
            run_root = path.parent.parent
            if stage is None or run_root.parent.name == stage:
                prev = config_by_run.get(run_root)
                if prev is None or path.name > prev[0]:
                    stream = archive.extractfile(member)
                    if stream is not None:
                        with stream:
                            limit = integrity.extract_max_out_len(stream.read())
                        if limit is not None:
                            config_by_run[run_root] = (path.name, limit)
            continue
        if (model := _model_directory(path)) is None or not _matches_stage(model, stage):
            continue
        stream = archive.extractfile(member)
        assert stream is not None
        outcomes: dict[str, bool | None] = {}
        preds: dict[str, str] | None = {} if collected is not None else None
        tokens: dict[str, int] | None = {} if collected is not None else None
        with stream:
            _read_predictions(stream, str(path), outcomes, preds, tokens)
        by_model.setdefault(model, []).append((path, member.mtime, outcomes, preds, tokens))
    files = _single_model(by_model, source)
    model_dir = next(iter(by_model))
    merged: dict[str, bool | None] = {}
    merged_preds: dict[str, str] | None = {} if collected is not None else None
    merged_tokens: dict[str, int] | None = {} if collected is not None else None
    for _, _, rows, preds, tokens in sorted(files, key=lambda entry: (entry[0].parent.name == "tmp", entry[0])):
        for question, grade in rows.items():
            if merged.get(question) is None:
                merged[question] = grade
                if merged_preds is not None and preds is not None and question in preds:
                    merged_preds[question] = preds[question]
                if merged_tokens is not None and tokens is not None and question in tokens:
                    merged_tokens[question] = tokens[question]
    if collected is not None:
        collected["predictions"] = merged_preds
        collected["output_tokens"] = merged_tokens
        run_root = model_dir.parent.parent if model_dir.parent.name == "predictions" else None
        if run_root is not None and run_root in config_by_run:
            collected["max_out_len"] = config_by_run[run_root][1]
    return merged, datetime.fromtimestamp(max(mtime for _, mtime, _, _, _ in files), timezone.utc)


def _snapshot_lines(stream: BinaryIO, remaining: int) -> Iterator[bytes]:
    # Read only the bytes reflected in the snapshot's mtime.
    while remaining and (line := stream.readline(remaining)):
        remaining -= len(line)
        yield line


def snapshot(source: str, *, stage: str | None = None, collected: dict | None = None
             ) -> tuple[dict[str, bool | None], datetime | None]:
    outcomes: dict[str, bool | None] = {}
    predictions: dict[str, str] | None = {} if collected is not None else None
    output_tokens: dict[str, int] | None = {} if collected is not None else None
    if source == "-":
        _read_predictions(sys.stdin.buffer, "stdin", outcomes, predictions, output_tokens)
        if collected is not None:
            collected["predictions"] = predictions
            collected["output_tokens"] = output_tokens
        return outcomes, None
    path = Path(source).expanduser()
    if path.name.endswith((".tar", ".tar.gz", ".tgz")) and path.is_file():
        with tarfile.open(path, "r|*") as archive:
            outcomes, write_time = archive_snapshot(archive, str(path), stage=stage, collected=collected)
        return outcomes, write_time
    files = _prediction_files(path, stage) if path.is_dir() else [path]
    latest_write = 0.0
    for file in files:
        with file.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            _read_predictions(_snapshot_lines(stream, stat.st_size), str(file), outcomes, predictions, output_tokens)
            latest_write = max(latest_write, stat.st_mtime)
    if collected is not None:
        collected["predictions"] = predictions
        collected["output_tokens"] = output_tokens
        if files and (model := _model_directory(files[0])) is not None and model.parent.name == "predictions":
            if (limit := integrity.max_out_len_in_dir(model.parent.parent)) is not None:
                collected["max_out_len"] = limit
    return outcomes, datetime.fromtimestamp(latest_write, timezone.utc)


def report(rows: dict[str, bool | None], observed_at: datetime | None, *, total: int = 198) -> dict:
    if len(rows) > total:
        raise ValueError("预测题数超过题目总数，请核对输入")
    correct = sum(grade is True for grade in rows.values())
    failed = sum(grade is None for grade in rows.values())
    successful = len(rows) - failed
    return {
        "total": total,
        "completed": len(rows),
        "successful": successful,
        "failed": failed,
        "correct": correct,
        "accuracy_percent": round(100 * correct / successful, 2) if successful else None,
        "observed_at": observed_at.isoformat() if observed_at else None,
    }
