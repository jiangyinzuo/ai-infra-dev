"""Read a single native AISBench performance run. Also invoked in the decode container."""

from __future__ import annotations

import ast
import json
import os
import sys
import tarfile
from datetime import datetime
from pathlib import Path

COUNTS = ("total", "completed", "successful", "failed", "posted", "received")


def _count(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def _task(name, status, **counts):
    model, sep, dataset = name.partition("/")
    return {"task_name": name, "model": model if sep else None, "dataset": dataset if sep else None,
            "status": status, **{key: _count(counts.get(key)) for key in COUNTS}}


def _status(row, pressure):
    other = row.get("other_kwargs") or {}
    # FINISH counts requests. finish_count counts cases (seconds in pressure mode).
    total = None if pressure or row.get("progress_description") == "[s]" else row.get("total_count")
    return _task(row["task_name"], row.get("status"), total=total, completed=other.get("FINISH"),
                 successful=other.get("RECV"), failed=other.get("FAIL"), posted=other.get("POST"),
                 received=other.get("RECV"))


def _summary(name, row):
    def metric(key):
        return _count(row.get(key, {}).get("total"))

    total, good, bad = (metric(key) for key in ("Total Requests", "Success Requests", "Failed Requests"))
    if all(value is None for value in (total, good, bad)):
        return None
    completed = good + bad if good is not None and bad is not None else None
    return _task(name, "finished", total=total, completed=completed, successful=good, failed=bad)


def _json(stream):
    try:
        return json.load(stream)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # AISBench truncates the old file before writing the new snapshot.
        return None


def _details(stream, model, dataset, requests, known):
    for line in stream:
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not line.endswith(b"\n"):
                break
            raise
        key = f"{model}/{row.get('data_abbr') or dataset}"
        if key not in known and type(row.get("success")) is bool:
            requests.setdefault(key, {})[row["id"]] = row["success"]


def native_options(directory: Path) -> dict:
    # mmengine dumps CLI overrides as cli_args = dict(...) or a dictionary literal.
    # Read only literal scalars; never import a run's config.
    for path in sorted(directory.glob("configs/*.py"), reverse=True):
        try:
            assignments = ast.parse(path.read_bytes()).body
        except (FileNotFoundError, SyntaxError):
            continue
        for stmt in assignments:
            if not (isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "cli_args"
                                                         for t in stmt.targets)):
                continue
            node = stmt.value
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
                fields = ((k.arg, k.value) for k in node.keywords)
            elif isinstance(node, ast.Dict):
                fields = ((k.value, v) for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant))
            else:
                continue
            return {key: val.value for key, val in fields if key in {"batch_size", "mode"} and isinstance(val, ast.Constant)}
    return {}


def terminal_status(report: dict) -> str:
    rows = report["tasks"]
    if not rows:
        return "completed_without_results"
    if any(row["status"] in {"error", "failed", "Warmup failed"} or row["failed"] for row in rows):
        return "failed"
    if report["total"] is not None and all(row["total"] == row["successful"] == row["completed"]
                                           and row["failed"] == 0 for row in rows):
        return "finished"
    return "incomplete"


def _snapshot(tasks, timestamps, *, concurrency=None, partial=False):
    rows = list(tasks.values())
    counts = {key: sum(row[key] for row in rows) if rows and not partial and all(row[key] is not None for row in rows)
              else None for key in COUNTS}
    states = {row["status"] for row in rows}
    status = "running" if rows else "waiting"
    if states and states <= {"finish", "finished"} and not partial:
        status = terminal_status({"tasks": rows, **counts})
    elif "error" in states:
        status = "failed"
    observed = datetime.fromtimestamp(max(timestamps)).astimezone().isoformat() if timestamps else None
    return {**counts, "tasks": rows, "observed_at": observed, "status": status, "concurrency": concurrency}


def _add_saved(tasks, requests):
    for name, rows in requests.items():
        if name not in tasks:
            good = sum(rows.values())
            tasks[name] = _task(name, "saved", completed=len(rows), successful=good, failed=len(rows) - good)


def snapshot(directory: Path, *, pressure=False) -> dict:
    options = native_options(directory)
    if not (directory.is_dir() and (options.get("mode") in {"perf", "pressure", "perf_viz"}
            or (directory / "status_tmp").is_dir() or (directory / "performances").is_dir())):
        raise ValueError(f"{directory} 中没有 AISBench 性能运行目录或原生状态/汇总")
    pressure |= options.get("mode") == "pressure"
    tasks, requests, timestamps = {}, {}, []
    partial = False
    patterns = ("status_tmp/tmp_*.json", "performances/*/*.json", "performances/*/*_details.jsonl", "performances/*/tmp/*.jsonl")
    for pattern in patterns:
        for path in sorted(directory.glob(pattern)):
            try:
                stream = path.open("rb")
            except FileNotFoundError:
                continue
            with stream:
                if path.parent.name == "status_tmp":
                    row = _json(stream)
                    # AISBench 的状态队列属于单个任务，最后一条是该任务的最新快照。
                    if isinstance(row, list):
                        row = row[-1] if row else None
                    if not isinstance(row, dict) or not row.get("task_name"):
                        partial = True
                        continue
                    tasks[row["task_name"]] = _status(row, pressure)
                elif path.suffix == ".json":
                    name = f"{path.parent.name}/{path.stem}"
                    if (row := _json(stream)) and (task := _summary(name, row)):
                        tasks[name] = task
                    else:
                        continue
                else:
                    tmp = path.parent.name == "tmp"
                    model = path.parent.parent.name if tmp else path.parent.name
                    dataset = None if tmp else path.stem.removesuffix("_details")
                    if dataset is not None and f"{model}/{dataset}" in tasks:
                        continue
                    _details(stream, model, dataset, requests, tasks)
                timestamps.append(os.fstat(stream.fileno()).st_mtime)
    _add_saved(tasks, requests)
    return _snapshot(tasks, timestamps, concurrency=_count(options.get("batch_size")), partial=partial)


def archived_snapshot(path: Path, group: str, stage: str, run: str | None) -> dict:
    tasks, requests, timestamps = {}, {}, []
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            parts = Path(member.name).parts
            if (len(parts) not in (7, 8) or parts[1:3] != (group, stage) or (run and parts[3] != run)
                    or parts[4] != "performances" or not member.isfile()):
                continue
            model, filename = parts[5], parts[-1]
            if len(parts) == 7 and filename.endswith(".json"):
                name = f"{model}/{Path(filename).stem}"
                with archive.extractfile(member) as stream:
                    row = _json(stream)
                if not row or not (task := _summary(name, row)):
                    continue
                tasks[name] = task
            elif (len(parts) == 7 and filename.endswith("_details.jsonl")) or (
                    len(parts) == 8 and parts[6] == "tmp" and filename.endswith(".jsonl")):
                dataset = filename.removesuffix("_details.jsonl") if len(parts) == 7 else None
                if dataset and f"{model}/{dataset}" in tasks:
                    continue
                with archive.extractfile(member) as stream:
                    _details(stream, model, dataset, requests, tasks)
            else:
                continue
            timestamps.append(member.mtime)
    _add_saved(tasks, requests)
    return _snapshot(tasks, timestamps)


if __name__ == "__main__":
    print(json.dumps(snapshot(Path(sys.argv[1]), pressure=sys.argv[2] == "pressure")))
