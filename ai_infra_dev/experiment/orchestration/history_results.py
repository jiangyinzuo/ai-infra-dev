"""Count locally saved AISBench results for one P/D experiment group."""

import csv
import re
import sys
import tarfile
from pathlib import Path

from ai_infra_dev.aisbench.gpqa import progress as gpqa
from ai_infra_dev.aisbench.perf.progress import archived_stages
from ai_infra_dev.aisbench.plan import perf_stage_parts, stage_kind, stages, tasks
from ai_infra_dev.aisbench.summary import SUMMARY_NAME

from ..records import read_object
from .results import native_accuracy
from .run_source import accuracy_input, gpqa_result

_ARCHIVE = "aisbench-results.tar.gz"
Load = tuple[str, int | None]
_ARTIFACT_ERRORS = (OSError, ValueError, TypeError, KeyError, tarfile.TarError, EOFError)


def _count(value) -> int | None:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def summary_rows(output: Path) -> dict[str, dict[Load, dict]]:
    """Index the exported CSV once per experiment, with blank rows kept as attempts."""
    by_group: dict[str, dict[Load, dict]] = {}
    try:
        with (output / SUMMARY_NAME).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                concurrency = _count(row.get("concurrency")) or None
                key = perf_stage_parts(row["stage"]) if row.get("stage") else None
                key = key or (row.get("task") or "perf", concurrency)
                stages = by_group.setdefault(row["group"], {})
                if key in stages:
                    raise ValueError(f"{row['group']} 重复汇总 {key}")
                stages[key] = row
    except FileNotFoundError:
        pass
    return by_group


def _performance(directory, summary, attempted, expected, perf_names):
    loads = {load for stage in attempted if (load := perf_stage_parts(stage))} | summary.keys()
    counts = {load: tuple(_count(row.get(key)) for key in ("total_requests", "successful_requests", "failed_requests"))
              for load, row in summary.items()}

    def complete(load, total, good, bad, native_expected=None):
        target = expected.get(load) or native_expected
        return bool(total and (target is None or total == target) and total == good and bad == 0)

    native = {}
    archive = directory / _ARCHIVE
    if archive.is_file() and (not expected or not expected.keys() <= loads or any(
        not complete(load, *counts.get(load, (None, None, None))) for load in loads
    )):
        for stage, attempts in archived_stages(archive, directory.name).items():
            load = perf_stage_parts(stage)
            loads.add(load)
            native[load] = attempts
    ordered = sorted(loads, key=lambda load: (load[0], load[1] or 0))
    results = {name: {"complete_concurrencies": [], "complete_requests": 0, "incomplete": {}}
               for name in dict.fromkeys([*perf_names, *(name for name, _ in ordered)])}
    for load in ordered:
        name, declared_batch = load
        total, good, bad = counts.get(load, (None, None, None))
        attempts = native.get(load, [])
        batch = _count(summary.get(load, {}).get("concurrency")) or declared_batch
        finished = complete(load, total, good, bad)
        if len(attempts) == 1:
            report, paired = attempts[0]
            batch = report["concurrency"] or batch
            if not finished:
                total = report["total"]
                good = report["successful"] if report["successful"] is not None else good
                bad = report["failed"] if report["failed"] is not None else bad
                finished = paired and complete(load, total, report["successful"], report["failed"], report.get("expected"))
        result = results[name]
        if finished:
            if batch is None:
                result["completed_with_unknown_concurrency"] = True
            elif batch not in result["complete_concurrencies"]:
                result["complete_concurrencies"].append(batch)
            result["complete_requests"] += total
        else:
            entry = {"successful_requests": good, "failed_requests": bad}
            if declared_batch is None and batch is not None:
                entry["concurrency"] = batch
            if len(attempts) > 1:
                entry["archived_attempts"] = len(attempts)
            result["incomplete"][declared_batch if declared_batch is not None else "auto"] = entry
    for result in results.values():
        result["complete_concurrencies"].sort()
    return results


def _gpqa_rows(directory: Path, stage: str) -> dict[str, bool | None]:
    archive = directory / _ARCHIVE
    source = archive if archive.is_file() else directory / stage
    if not source.exists():
        return {}
    try:
        rows, _ = gpqa.snapshot(str(source), None, stage=stage if archive.is_file() else None)
    except gpqa.NoPredictions:
        return {}
    return rows


def _accuracy(directory: Path, stage: str, metadata: dict) -> dict:
    expected = _count(metadata.get("expected")) or _count(metadata.get("expected_questions"))
    rows = _gpqa_rows(directory, stage)
    successful = {question for question, grade in rows.items() if grade is not None}
    correct = sum(grade is True for grade in rows.values())
    reused = _count(metadata.get("reused"))
    reused_saved = 0
    if reused and successful:
        reused_saved = None
        previous_path = metadata.get("reused_from")
        try:
            previous = _gpqa_rows(Path(previous_path), stage) if previous_path else {}
        except _ARTIFACT_ERRORS as error:
            print(f"{previous_path}: {error}", file=sys.stderr)
            previous = {}
        prior = {question for question, grade in previous.items() if grade is not None}
        prior -= {str(qid) for qid in (metadata.get("reused_dropped_premature_ids") or ())}
        overlap = successful & prior
        if len(prior) == reused and all(rows[i] == previous[i] for i in overlap):
            reused_saved = len(overlap)
        elif expected is not None and reused <= expected and successful == set(map(str, range(expected))):
            # A fully saved dataset necessarily contains every validated reused question.
            reused_saved = reused
    elif successful and reused is None and (log := directory / f"{stage}.log").is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            if re.search(r"(?:^|\s)--reuse(?:[=\s]|$)", stream.readline()):
                reused_saved = None
    return {
        "expected_questions": expected,
        "successful_questions": len(successful),
        "new_successful_questions": None if reused_saved is None else len(successful) - reused_saved,
        "reused_questions": reused_saved,
        "failed_questions": len(rows) - len(successful),
        "correct_questions": correct,
        "accuracy_percent": round(100 * correct / len(successful), 2) if successful else None,
    }


def group_results(directory: Path, mode: str, benchmark: dict, summary: dict[Load, dict]) -> dict:
    results = {}
    plan = {s.id: s for s in stages(benchmark)} if "tasks" in benchmark else {}
    attempted = {path.stem for path in directory.glob("*.log") if stage_kind(path.stem)}
    saved = {}
    try:
        saved = read_object(directory / "benchmark-results.json")
        attempted.update(saved)
        attempted.update(read_object(directory / "benchmark-exits.json"))
    except _ARTIFACT_ERRORS as error:
        print(f"{directory}: {error}", file=sys.stderr)
    perf_names = [t["name"] for t in tasks(benchmark) if t["kind"] == "perf"]
    if mode != "accuracy" and (perf_names or summary or any(perf_stage_parts(stage) for stage in attempted)):
        expected = {perf_stage_parts(s.id): s.num_prompts for s in plan.values() if s.kind == "perf"}
        expected.update({load: count for stage, row in saved.items() if (load := perf_stage_parts(stage))
                         and (count := _count(row.get("expected"))) is not None})
        try:
            results.update(_performance(directory, summary, attempted, expected, perf_names))
        except _ARTIFACT_ERRORS as error:
            results.update({name: {"error": str(error)} for name in perf_names or ["perf"]})
    if mode != "perf":
        selected = {s.id for s in plan.values() if s.kind == "accuracy"}
        selected.update(stage for stage in attempted if stage_kind(stage) == "accuracy")
        selected.update(path.name.removesuffix("-input.json") for path in directory.glob("accuracy-*-input.json"))
        if benchmark.get("accuracy_config") or (directory / "gpqa-input.json").is_file():
            selected.add("accuracy")
        for stage in sorted(selected):
            name = stage.removeprefix("accuracy-")
            config = plan.get(stage)
            result = saved.get(stage, {})
            input_path = accuracy_input(directory, stage)
            try:
                known_gpqa = (bool(config and config.gpqa_dataset) or gpqa_result(result) or input_path.is_file()
                              or (not plan and stage == "accuracy" and "scores" not in result))
                if not known_gpqa and "scores" not in result:
                    archive = directory / _ARCHIVE
                    if archive.is_file():
                        known_gpqa, native_result = native_accuracy(archive, stage=stage, group=directory.name)
                        result = native_result or result
                    elif (stage_dir := directory / stage).is_dir():
                        run = max((p for p in stage_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime_ns,
                                  default=None)
                        if run:
                            known_gpqa, native_result = native_accuracy(run)
                            result = native_result or result
                results[name] = (_accuracy(directory, stage, {**result, **read_object(input_path)}) if known_gpqa
                                 else result or {"status": "no_results"})
            except _ARTIFACT_ERRORS as error:
                results[name] = {"error": str(error)}
    return results
