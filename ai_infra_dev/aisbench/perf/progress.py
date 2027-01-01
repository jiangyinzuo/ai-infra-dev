"""Read a single native AISBench performance run. Also invoked in the decode container."""

from __future__ import annotations

import ast
import json
import os
import sys
import tarfile
from dataclasses import dataclass, field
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
            outcomes = requests.setdefault(key, {})
            request = row["id"]
            outcomes[request] = row["success"] or outcomes.get(request, False)


def _config_fields(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        return {kw.arg: kw.value for kw in node.keywords}
    if isinstance(node, ast.Dict):
        return {key.value: value for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant)}
    return {}


def _literal(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) == 1:
        return _literal(node.elts[0])
    return None


def config_options(content: bytes) -> dict:
    # MMEngine dumps a flattened run config. Read literals without importing it.
    try:
        assignments = ast.parse(content).body
    except SyntaxError:
        return {}
    fields = {target.id: stmt.value for stmt in assignments if isinstance(stmt, ast.Assign)
              for target in stmt.targets if isinstance(target, ast.Name)}
    cli = _config_fields(fields.get("cli_args"))
    options = {key: _literal(cli.get(key)) for key in ("batch_size", "num_prompts", "mode")}
    models = fields.get("models")
    if isinstance(models, (ast.List, ast.Tuple)) and models.elts:
        batches = {_count(_literal(_config_fields(model).get("batch_size"))) for model in models.elts}
        if len(batches) == 1 and (batch := next(iter(batches))):
            options["batch_size"] = batch
        elif len(batches) > 1:
            options["batch_size"] = None
    return {key: value for key, value in options.items() if value is not None}


def native_options(directory: Path) -> dict:
    for path in sorted(directory.glob("configs/*.py"), reverse=True):
        try:
            options = config_options(path.read_bytes())
        except OSError:
            continue
        if options:
            return options
    return {}


def _status_row(stream):
    row = _json(stream)
    # AISBench can store the task's status queue as well as a single latest row.
    if isinstance(row, list):
        row = row[-1] if row else None
    return row if isinstance(row, dict) and row.get("task_name") else None


def native_request_total(directory: Path, options: dict) -> int | None:
    if options.get("mode") == "pressure":
        return None
    if count := _count(options.get("num_prompts")):
        return count
    states = list(directory.glob("status_tmp/tmp_*.json"))
    # The summary exporter recovers single-task attempts.
    if len(states) == 1:
        with states[0].open("rb") as stream:
            if row := _status_row(stream):
                return _status(row, False)["total"]
    return None


def terminal_status(report: dict) -> str:
    rows = report["tasks"]
    if not rows:
        return "completed_without_results"
    if any(row["status"] in {"error", "failed", "Warmup failed"} or row["failed"] for row in rows):
        return "failed"
    if report["total"] and all(row["total"] == row["successful"] == row["completed"]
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


def snapshot(directory: Path, *, pressure=False, known=False, managed=False) -> dict:
    if managed and directory.is_dir() and not ((directory / "status_tmp").is_dir()
                                               or (directory / "performances").is_dir()):
        candidates = [path for path in directory.iterdir() if path.is_dir()
                      and ((path / "status_tmp").is_dir() or (path / "performances").is_dir())]
        if candidates:
            directory = max(candidates, key=lambda path: path.name)
    options = native_options(directory)
    if not (known or (directory.is_dir() and (options.get("mode") in {"perf", "pressure", "perf_viz"}
            or (directory / "status_tmp").is_dir() or (directory / "performances").is_dir()))):
        raise ValueError(f"{directory} 中没有 AISBench 性能运行目录或原生状态/汇总")
    pressure |= options.get("mode") == "pressure"
    tasks, requests, timestamps = {}, {}, []
    partial = False
    patterns = ("status_tmp/tmp_*.json", "performances/*/*.json", "performances/*/*_details.jsonl",
                "performances/*/tmp/*.jsonl")
    for path in sorted(path for pattern in patterns for path in directory.glob(pattern)):
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            continue
        with stream:
            if path.parent.name == "status_tmp":
                if (row := _status_row(stream)) is None:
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
    report = _snapshot(tasks, timestamps, concurrency=_count(options.get("batch_size")), partial=partial)
    if not pressure and (expected := _count(options.get("num_prompts"))):
        report["expected"] = expected
        if not partial and report["total"] is None:
            report["total"] = expected
    return report


@dataclass
class _ArchivedPerf:
    tasks: dict = field(default_factory=dict)
    states: dict = field(default_factory=dict)
    requests: dict = field(default_factory=dict)
    csv_names: set = field(default_factory=set)
    timestamps: list = field(default_factory=list)
    config: str = ""
    options: dict = field(default_factory=dict)

    def report(self) -> dict:
        pressure = self.options.get("mode") == "pressure"
        tasks = {**{name: _status(row, pressure) for name, row in self.states.items()}, **self.tasks}
        _add_saved(tasks, self.requests)
        report = _snapshot(tasks, self.timestamps, concurrency=_count(self.options.get("batch_size")))
        if not pressure and (expected := _count(self.options.get("num_prompts"))):
            report["expected"] = expected
            if report["total"] is None:
                report["total"] = expected
        return report


def _archived_runs(path: Path, group: str | None, stage: str | None = None, run: str | None = None):
    from ai_infra_dev.aisbench.plan import perf_stage_parts

    runs: dict[tuple[str, str], _ArchivedPerf] = {}
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            parts = Path(member.name).parts
            if (len(parts) not in (6, 7, 8) or (group is not None and parts[1] != group)
                    or not perf_stage_parts(parts[2]) or (stage and parts[2] != stage) or (run and parts[3] != run)
                    or parts[4] not in {"configs", "performances", "status_tmp"} or not member.isfile()):
                continue
            key = parts[2], parts[3]
            if key not in runs:
                runs[key] = _ArchivedPerf()
            result = runs[key]
            if parts[4] == "configs":
                if len(parts) == 6 and parts[5].endswith(".py") and parts[5] > result.config:
                    with archive.extractfile(member) as stream:
                        if options := config_options(stream.read()):
                            result.config, result.options = parts[5], options
                continue
            if parts[4] == "status_tmp":
                if len(parts) == 6 and parts[5].startswith("tmp_") and parts[5].endswith(".json"):
                    with archive.extractfile(member) as stream:
                        if row := _status_row(stream):
                            result.states[row["task_name"]] = row
                            result.timestamps.append(member.mtime)
                continue
            if len(parts) < 7:
                continue
            model, filename = parts[5], parts[-1]
            if len(parts) == 7 and filename.endswith(".csv"):
                result.csv_names.add(f"{model}/{Path(filename).stem}")
                continue
            if len(parts) == 7 and filename.endswith(".json"):
                name = f"{model}/{Path(filename).stem}"
                with archive.extractfile(member) as stream:
                    row = _json(stream)
                if not row or not (task := _summary(name, row)):
                    continue
                result.tasks[name] = task
            elif (len(parts) == 7 and filename.endswith("_details.jsonl")) or (
                    len(parts) == 8 and parts[6] == "tmp" and filename.endswith(".jsonl")):
                dataset = filename.removesuffix("_details.jsonl") if len(parts) == 7 else None
                if dataset and f"{model}/{dataset}" in result.tasks:
                    continue
                with archive.extractfile(member) as stream:
                    _details(stream, model, dataset, result.requests, result.tasks)
            else:
                continue
            result.timestamps.append(member.mtime)
    return runs


def archived_snapshot(path: Path, group: str, stage: str, run: str | None) -> dict:
    runs = _archived_runs(path, group, stage, run)
    if len(runs) == 1:
        return next(iter(runs.values())).report()
    # Older logs can omit the native run name. Preserve the per-task view for status.
    merged = _ArchivedPerf()
    for result in runs.values():
        merged.tasks.update(result.tasks)
        merged.states.update(result.states)
        for task, outcomes in result.requests.items():
            merged.requests.setdefault(task, {}).update(outcomes)
        merged.timestamps.extend(result.timestamps)
    batches = {_count(result.options.get("batch_size")) for result in runs.values()}
    if len(batches) == 1:
        merged.options["batch_size"] = next(iter(batches))
    return merged.report()


def archived_stages(path: Path, group: str) -> dict[str, list[tuple[dict, bool]]]:
    """Read all saved stages in one pass. Flag attempts with paired native summaries."""
    stages: dict[str, list[tuple[dict, bool]]] = {}
    for (stage, _), result in _archived_runs(path, group).items():
        report = result.report()
        paired = bool(report["tasks"]) and all(row["task_name"] in result.tasks and row["task_name"] in result.csv_names
                                               for row in report["tasks"])
        stages.setdefault(stage, []).append((report, paired))
    return stages


if __name__ == "__main__":
    print(json.dumps(snapshot(Path(sys.argv[1]), pressure=sys.argv[2] == "pressure", known=True,
                             managed=len(sys.argv) > 3 and sys.argv[3] == "1")))
