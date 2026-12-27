"""Inspect AISBench prediction integrity and generic accuracy snapshots.

Uses only the Python standard library so it can also run directly inside remote containers.
"""

from __future__ import annotations

import json
import re
import sys
import tarfile
import zlib
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ANOMALY_KINDS = ("truncated_think", "repetition_loop", "garbled", "empty")
_GARBLED_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")
_WS_RE = re.compile(r"\s+")
_REPETITION_MIN_BYTES = 256
_REPETITION_WINDOW = 1024
_REPETITION_MAX_RATIO = 0.18


def _has_repetition_loop(text: str) -> bool:
    raw = _WS_RE.sub(" ", text).strip().encode("utf-8", errors="ignore")
    length = len(raw)
    if length < _REPETITION_MIN_BYTES:
        return False
    if length <= _REPETITION_WINDOW:
        return len(zlib.compress(raw, 1)) / length < _REPETITION_MAX_RATIO
    for offset in range(0, length - _REPETITION_WINDOW + 1, _REPETITION_WINDOW):
        chunk = raw[offset:offset + _REPETITION_WINDOW]
        if len(zlib.compress(chunk, 1)) / _REPETITION_WINDOW < _REPETITION_MAX_RATIO:
            return True
    tail = raw[-_REPETITION_WINDOW:]
    return len(zlib.compress(tail, 1)) / _REPETITION_WINDOW < _REPETITION_MAX_RATIO


def _normalize_id(question_id: int | str) -> int | str:
    if isinstance(question_id, str) and question_id.isdigit():
        return int(question_id)
    return question_id


def _id_sort_key(question_id: int | str) -> tuple[int, int | str]:
    normalized = _normalize_id(question_id)
    return (0, normalized) if isinstance(normalized, int) else (1, str(normalized))


def summarize(predictions: Mapping[int | str, str]) -> dict:
    """Summarize output-integrity anomalies across successful predictions."""
    has_think_mode = any("<think>" in text or "</think>" in text for text in predictions.values())
    buckets: dict[str, list[int | str]] = {kind: [] for kind in ANOMALY_KINDS}
    for question_id in sorted(predictions, key=_id_sort_key):
        text = predictions[question_id]
        normalized = _normalize_id(question_id)
        if not text.strip() or ("</think>" in text and not text.rsplit("</think>", 1)[1].strip()):
            buckets["empty"].append(normalized)
        if ("<think>" in text and "</think>" not in text) or (has_think_mode and "</think>" not in text):
            buckets["truncated_think"].append(normalized)
        if _has_repetition_loop(text):
            buckets["repetition_loop"].append(normalized)
        if _GARBLED_RE.search(text):
            buckets["garbled"].append(normalized)
    return {
        "checked": len(predictions),
        "counts": {kind: len(ids) for kind, ids in buckets.items()},
        "anomalous_ids": {kind: ids for kind, ids in buckets.items() if ids},
    }


def merge_dataset_integrity(datasets: Mapping[str, Mapping]) -> dict | None:
    """Return top-level integrity summary from per-dataset status entries."""
    entries = [(name, info["integrity"]) for name, info in sorted(datasets.items()) if isinstance(info.get("integrity"), dict)]
    if not entries:
        return None
    if len(entries) == 1:
        return dict(entries[0][1])
    counts = {kind: 0 for kind in ANOMALY_KINDS}
    anomalous_ids: dict[str, list[str]] = {}
    checked = 0
    for dataset, item in entries:
        checked += int(item.get("checked", 0))
        for kind in ANOMALY_KINDS:
            counts[kind] += int((item.get("counts") or {}).get(kind, 0))
            if ids := (item.get("anomalous_ids") or {}).get(kind):
                anomalous_ids.setdefault(kind, []).extend(f"{dataset}:{qid}" for qid in ids)
    return {"checked": checked, "counts": counts, "anomalous_ids": anomalous_ids}


def _collect_prediction_lines(
    lines: Iterable[str],
    *,
    failed_file: bool,
    fallback_ds: str | None,
    rows_by_ds: dict[str, dict[int | str, tuple[bool, str | None]]],
) -> None:
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        dataset = row.get("data_abbr") or fallback_ds
        idx = row.get("id")
        success = False if failed_file and "success" not in row else row.get("success")
        if not isinstance(dataset, str) or not dataset or type(idx) not in (int, str) or type(success) is not bool:
            continue
        prediction = row.get("prediction") if success and isinstance(row.get("prediction"), str) else None
        bucket = rows_by_ds.setdefault(dataset, {})
        previous = bucket.get(idx)
        if previous is None or (success and not previous[0]):
            bucket[idx] = (success, prediction)


def _finalize_datasets(rows_by_ds: Mapping[str, Mapping[int | str, tuple[bool, str | None]]]) -> dict[str, dict]:
    datasets: dict[str, dict] = {}
    for dataset, bucket in rows_by_ds.items():
        successful = sum(1 for ok, _ in bucket.values() if ok)
        entry: dict = {
            "completed": len(bucket),
            "successful": successful,
            "failed": len(bucket) - successful,
        }
        predictions = {idx: text for idx, (ok, text) in bucket.items() if ok and text is not None}
        if predictions:
            entry["integrity"] = summarize(predictions)
        datasets[dataset] = entry
    return datasets


def generic_directory_snapshot(root: Path, reuse: str = "") -> dict:
    """Read live or local native generic AISBench predictions, scores and integrity."""
    base = root / reuse if reuse else root
    if (base / "predictions").is_dir() or (base / "results").is_dir():
        candidates = [base]
    elif base.is_dir():
        candidates = sorted(
            (p for p in base.iterdir() if p.is_dir() and ((p / "predictions").is_dir() or (p / "results").is_dir())),
            reverse=True,
        )[:1]
    else:
        candidates = []

    datasets: dict[str, dict] = {}
    scores: dict[str, dict] = {}
    latest_mtime: float | None = None

    def note_time(path: Path) -> None:
        nonlocal latest_mtime
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return
        if latest_mtime is None or mtime > latest_mtime:
            latest_mtime = mtime

    for run in candidates:
        pred_root = run / "predictions"
        if pred_root.is_dir():
            rows_by_ds: dict[str, dict[int | str, tuple[bool, str | None]]] = {}
            for model_dir in sorted(p for p in pred_root.iterdir() if p.is_dir()):
                files = sorted(model_dir.glob("*.jsonl")) + sorted(model_dir.glob("tmp/tmp_*.jsonl"))
                for file in files:
                    note_time(file)
                    failed_file = file.name.endswith("_failed.jsonl")
                    fallback_ds = file.stem.removesuffix("_failed") if file.parent == model_dir else None
                    try:
                        lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
                    except OSError:
                        continue
                    _collect_prediction_lines(lines, failed_file=failed_file, fallback_ds=fallback_ds, rows_by_ds=rows_by_ds)
            datasets.update(_finalize_datasets(rows_by_ds))

        res_root = run / "results"
        if res_root.is_dir():
            for res_file in sorted(res_root.glob("*/*.json")):
                note_time(res_file)
                dataset = res_file.stem
                key = f"{res_file.parent.name}/{dataset}"
                try:
                    data = json.loads(res_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(data, dict) and not data.get("error"):
                    metrics = {k: v for k, v in data.items() if k != "details" and type(v) in (int, float)}
                    if metrics:
                        scores[key] = metrics
                        datasets.setdefault(dataset, {})["scores"] = metrics

    observed_at = datetime.fromtimestamp(latest_mtime, tz=timezone.utc).isoformat() if latest_mtime else None
    return {"datasets": datasets, "scores": scores, "observed_at": observed_at}


def generic_archive_snapshot(archive_path: Path, *, stage: str | None = None, group: str | None = None) -> dict:
    """Read archived generic AISBench predictions and integrity from aisbench-results.tar.gz."""
    by_run: dict[tuple[str, ...], list[tuple[bool, str, float, list[str]]]] = {}
    with tarfile.open(archive_path, "r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            parts = PurePosixPath(member.name).parts
            if "predictions" not in parts:
                continue
            pred_idx = parts.index("predictions")
            if stage is not None and (pred_idx < 2 or parts[pred_idx - 2] != stage):
                continue
            if group is not None and (pred_idx < 3 or parts[pred_idx - 3] != group):
                continue
            rest = parts[pred_idx + 1:]
            if len(rest) == 2 and rest[1].endswith(".jsonl"):
                is_tmp, filename = False, rest[1]
            elif len(rest) == 3 and rest[1] == "tmp" and rest[2].startswith("tmp_") and rest[2].endswith(".jsonl"):
                is_tmp, filename = True, rest[2]
            else:
                continue
            stream = archive.extractfile(member)
            if stream is None:
                continue
            with stream:
                lines = stream.read().decode("utf-8", errors="replace").splitlines()
            by_run.setdefault(parts[:pred_idx], []).append((is_tmp, filename, member.mtime, lines))
    if not by_run:
        return {}
    latest_run = max(by_run)
    entries = sorted(by_run[latest_run], key=lambda item: (item[0], item[1]))
    rows_by_ds: dict[str, dict[int | str, tuple[bool, str | None]]] = {}
    latest_mtime = max(item[2] for item in entries)
    for is_tmp, filename, _, lines in entries:
        failed_file = filename.endswith("_failed.jsonl")
        fallback_ds = None if is_tmp else Path(filename).stem.removesuffix("_failed")
        _collect_prediction_lines(lines, failed_file=failed_file, fallback_ds=fallback_ds, rows_by_ds=rows_by_ds)
    return {
        "datasets": _finalize_datasets(rows_by_ds),
        "observed_at": datetime.fromtimestamp(latest_mtime, tz=timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    print(json.dumps(generic_directory_snapshot(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")))
