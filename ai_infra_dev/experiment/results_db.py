"""WSL-local DuckDB experiment results ledger and SQL query CLI.

Derived, rebuildable index over local experiment directories (runs, run_groups,
perf_results, accuracy_results). Imports ``duckdb`` lazily so remote pure-stdlib
controllers never require third-party packages.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import tarfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, get_type_hints

from ai_infra_dev.aisbench import integrity
from ai_infra_dev.aisbench.gpqa import progress as gpqa_progress
from ai_infra_dev.aisbench.plan import perf_stage_parts, stage_kind, tasks
from ai_infra_dev.aisbench.summary import SUMMARY_NAME
from ai_infra_dev.aisbench.summary import archive_rows as archived_perf_rows
from ai_infra_dev.common.remote import REPO_ROOT
from ai_infra_dev.common.yaml_compat import YAMLError
from ai_infra_dev.dev.process_identity import process_identity

from .deployment import ascend_worktree, core_worktree, load_snapshot
from .orchestration.run_registry import historical_runs, registered_runs, state_dir
from .orchestration.run_source import accuracy_input, gpqa_result
from .records import launch_services, read_object
from .topology import backend_roles, client_role

DB_PATH_ENV = "AI_INFRA_RESULTS_DB"
SCHEMA_VERSION = 1
_ARCHIVE_NAME = "aisbench-results.tar.gz"


def default_db_path() -> Path:
    if configured := os.environ.get(DB_PATH_ENV):
        return Path(configured).expanduser().resolve()
    return Path.home() / "ai-infra-dev-runtime-data" / "experiments.duckdb"


@dataclass(frozen=True)
class RunRecord:
    output_dir: str
    run_id: str
    status: str
    site: str | None
    model: str | None
    served_model: str | None
    manifest: str | None
    ai_infra_dev_commit: str | None
    image_tag: str | None
    prefill_host: str | None
    decode_host: str | None
    server_host: str | None
    groups_count: int
    source_fingerprint: str


@dataclass(frozen=True)
class GroupRecord:
    output_dir: str
    run_id: str
    group_name: str
    worktree: str | None
    core_worktree: str | None
    ascend_commit: str | None
    core_commit: str | None
    startup_status: str | None
    startup_elapsed_s: float | None
    startup_started_at: str | None
    startup_finished_at: str | None


@dataclass(frozen=True)
class PerfRecord:
    output_dir: str
    run_id: str
    group_name: str
    model: str | None
    worktree: str | None
    task: str
    stage: str
    concurrency: int | None
    complete: bool | None
    benchmark_duration_ms: float | None
    total_requests: int | None
    successful_requests: int | None
    failed_requests: int | None
    mean_concurrency: float | None
    max_concurrency: float | None
    request_throughput_req_s: float | None
    total_input_tokens: int | None
    total_output_tokens: int | None
    input_throughput_tok_s: float | None
    output_throughput_tok_s: float | None
    total_throughput_tok_s: float | None
    ttft_mean_ms: float | None
    ttft_median_ms: float | None
    ttft_p90_ms: float | None
    ttft_p99_ms: float | None
    tpot_mean_ms: float | None
    tpot_median_ms: float | None
    tpot_p90_ms: float | None
    tpot_p99_ms: float | None
    itl_mean_ms: float | None
    itl_median_ms: float | None
    itl_p90_ms: float | None
    itl_p99_ms: float | None
    e2el_mean_ms: float | None
    e2el_median_ms: float | None
    e2el_p90_ms: float | None
    e2el_p99_ms: float | None
    input_tokens_mean: float | None
    output_tokens_mean: float | None
    request_output_throughput_mean_tok_s: float | None
    request_output_throughput_p90_tok_s: float | None
    request_prefill_throughput_mean_tok_s: float | None
    request_prefill_throughput_p90_tok_s: float | None


@dataclass(frozen=True)
class AccuracyRecord:
    output_dir: str
    run_id: str
    group_name: str
    model: str | None
    worktree: str | None
    stage: str
    dataset: str
    expected: int | None
    completed: int | None
    successful: int | None
    failed: int | None
    correct: int | None
    accuracy_percent: float | None
    complete: bool | None
    scored: bool | None
    truncated_max_len: int | None
    truncated_premature: int | None
    repetition_loop: int | None
    garbled: int | None
    empty: int | None
    output_tokens_mean: float | None
    output_tokens_p95: int | None
    output_tokens_max: int | None
    max_out_len: int | None


@dataclass(frozen=True)
class ParsedRun:
    run: RunRecord
    groups: list[GroupRecord]
    perf: list[PerfRecord]
    accuracy: list[AccuracyRecord]


@dataclass(frozen=True)
class SyncReport:
    db_path: Path
    total_runs: int
    updated_runs: int
    unchanged_runs: int
    removed_runs: int
    skipped_runs: int
    groups_count: int
    perf_count: int
    accuracy_count: int
    rebuilt: bool


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: list[tuple[Any, ...]]


_TABLES: tuple[tuple[str, type, tuple[str, ...]], ...] = (
    ("runs", RunRecord, ("output_dir",)),
    ("run_groups", GroupRecord, ("output_dir", "group_name")),
    ("perf_results", PerfRecord, ("output_dir", "group_name", "task", "stage")),
    ("accuracy_results", AccuracyRecord, ("output_dir", "group_name", "stage", "dataset")),
)
_PERF_INT_METRICS = frozenset({"total_requests", "successful_requests", "failed_requests", "total_input_tokens", "total_output_tokens"})
_PERF_HEADER_FIELDS = frozenset({"output_dir", "run_id", "group_name", "model", "worktree", "task", "stage", "concurrency", "complete"})
_PERF_FLOAT_METRICS = tuple(
    item.name for item in fields(PerfRecord)
    if item.name not in _PERF_HEADER_FIELDS and item.name not in _PERF_INT_METRICS
)


def _sql_column_type(hint: Any, name: str) -> str:
    """Derive DuckDB column DDL from a dataclass field type annotation."""
    nullable = False
    base = hint
    args = getattr(hint, "__args__", ())
    if type(None) in args:
        nullable = True
        base = next(arg for arg in args if arg is not type(None))
    if base is bool:
        sql_type = "BOOLEAN"
    elif base is int:
        sql_type = "BIGINT" if name in _PERF_INT_METRICS else "INTEGER"
    elif base is float:
        sql_type = "DOUBLE"
    else:
        sql_type = "VARCHAR"
    return f"{name} {sql_type}" if nullable else f"{name} {sql_type} NOT NULL"


def _create_schema(conn: Any) -> None:
    conn.execute("CREATE TABLE _meta (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)")
    for table, record_type, pk in _TABLES:
        hints = get_type_hints(record_type)
        cols = [_sql_column_type(hints[item.name], item.name) for item in fields(record_type)]
        cols.append(f"PRIMARY KEY ({', '.join(pk)})")
        conn.execute(f"CREATE TABLE {table} ({', '.join(cols)})")


def _import_duckdb():
    try:
        import duckdb
    except ImportError as error:
        raise RuntimeError(
            "未安装 duckdb。请在 WSL 控制端执行：pip install --break-system-packages duckdb"
        ) from error
    return duckdb


def _opt_float(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _opt_int(value: Any) -> int | None:
    if type(value) is int:
        return value
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.isdecimal() or (text.startswith("-") and text[1:].isdecimal()):
            return int(text)
    number = _opt_float(value)
    return int(number) if number is not None and number.is_integer() else None


def _opt_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _accuracy_score_value(metrics: Any) -> float | None:
    if not isinstance(metrics, Mapping):
        return None
    for key in ("accuracy", "exact_match", "score"):
        if (value := _opt_float(metrics.get(key))) is not None:
            return value
    for value in metrics.values():
        if (number := _opt_float(value)) is not None:
            return number
    return None


def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _offline_status(output: Path) -> str:
    """Determine experiment lifecycle status purely from local files without SSH."""
    synced = output / ".remote-synced"
    if synced.is_file():
        if text := synced.read_text(encoding="utf-8", errors="replace").strip():
            return text
    state_path = output / "return-time.json"
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_bytes())
        except (OSError, ValueError):
            return "unknown"
        status = str(state.get("status") or "unknown")
        if status in {"running", "stopping"}:
            if (output / "remote-controller.json").is_file():
                return status
            boot_id = state.get("boot_id")
            if boot_id is not None and boot_id != _boot_id():
                return "interrupted"
            pid = state.get("pid")
            start = process_identity(pid) if type(pid) is int else None
            if start is None or start != state.get("start_time"):
                return "interrupted"
        return status
    if (output / "remote-controller.json").is_file():
        return "running"
    if (output / "runtime.json").is_file() and not (output / "run-source.json").is_file():
        return "paused"
    return "ended"


def _hash_stat(digest: Any, label: str, path: Path) -> None:
    try:
        st = path.stat()
    except OSError:
        return
    digest.update(f"{label}:{st.st_mtime_ns}:{st.st_size}\n".encode())


def _fingerprint(output: Path, status: str) -> str:
    """Compute a fast stat-only fingerprint of local artifacts for incremental sync."""
    digest = hashlib.sha256(f"status={status}\n".encode())
    for name in ("run-id", "deployment.yaml", "run-source.json", "runtime.json", "return-time.json", ".remote-synced", SUMMARY_NAME):
        _hash_stat(digest, name, output / name)
    try:
        children = sorted(p for p in output.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        children = []
    for child in children:
        for name in ("launch.json", "startup.json", "benchmark-results.json", "benchmark-exits.json", "gpqa-input.json", _ARCHIVE_NAME):
            _hash_stat(digest, f"{child.name}/{name}", child / name)
        for input_file in sorted(child.glob("accuracy-*-input.json")):
            _hash_stat(digest, f"{child.name}/{input_file.name}", input_file)
    return digest.hexdigest()[:24]


def _compact_manifest(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value)
    try:
        resolved = path.resolve()
        if resolved.is_relative_to(REPO_ROOT):
            return resolved.relative_to(REPO_ROOT).as_posix()
    except OSError:
        pass
    parts = path.parts
    return "/".join(parts[parts.index("manifests"):]) if "manifests" in parts else path.name


def _extract_image_tag(config: Mapping[str, Any], *sources: Mapping[str, Any]) -> str | None:
    for src in (*sources, config):
        selection = src.get("image_selection")
        if isinstance(selection, Mapping) and isinstance(tag := selection.get("tag"), str) and tag:
            return tag
    for role in backend_roles(config):
        image = (config.get(role) or {}).get("image")
        if isinstance(image, str) and image:
            return image.rsplit(":", 1)[-1] if ":" in image else image.rsplit("/", 1)[-1]
    return None


def _extract_model(config: Mapping[str, Any]) -> str | None:
    for role in backend_roles(config):
        model_path = (config.get(role) or {}).get("model")
        if isinstance(model_path, str) and model_path:
            return Path(model_path).name
    served = config.get("served_model")
    return str(served) if served else None


def _extract_site(config: Mapping[str, Any]) -> str | None:
    try:
        host = (config.get(client_role(config)) or {}).get("host")
    except (KeyError, ValueError):
        host = None
    if not isinstance(host, str) or not host:
        return None
    site = host.partition("-")[0]
    return "hidevlab" if site.lower() == "hidevlab" else site


def _extract_group_commits(group_dir: Path) -> tuple[str | None, str | None]:
    if not (group_dir / "launch.json").is_file():
        return None, None
    try:
        services = launch_services(group_dir)
    except (OSError, ValueError, KeyError, TypeError):
        return None, None
    ascend_commit = core_commit = None
    for role, node in services.items():
        if role == "proxy" or not isinstance(node, Mapping):
            continue
        if ascend_commit is None and isinstance(c := node.get("commit"), str) and c:
            ascend_commit = c
        if core_commit is None and isinstance(c := node.get("core_commit"), str) and c:
            core_commit = c
    return ascend_commit, core_commit


def _normalize_perf_row(
    row: Mapping[str, Any],
    *,
    output_dir: str,
    run_id: str,
    group_name: str,
    model: str | None,
    worktree: str | None,
    saved_results: Mapping[str, Any],
) -> PerfRecord:
    concurrency = _opt_int(row.get("concurrency"))
    stage = str(row.get("stage") or "").strip()
    task = str(row.get("task") or "").strip()
    if stage and (parts := perf_stage_parts(stage)):
        task = task or parts[0]
        if concurrency is None:
            concurrency = parts[1]
    task = task or "perf"
    if not stage:
        if task == "perf" and concurrency is not None:
            stage = f"perf-c{concurrency:02d}"
        elif concurrency is not None:
            stage = f"perf-{task}-c{concurrency:02d}"
        else:
            stage = f"perf-{task}"

    int_vals = {col: _opt_int(row.get(col)) for col in _PERF_INT_METRICS}
    float_vals = {col: _opt_float(row.get(col)) for col in _PERF_FLOAT_METRICS}

    saved_entry = saved_results.get(stage)
    complete: bool | None = None
    if isinstance(saved_entry, Mapping):
        if isinstance(saved_entry.get("complete"), bool):
            complete = saved_entry["complete"]
        int_vals["successful_requests"] = int_vals["successful_requests"] if int_vals["successful_requests"] is not None else _opt_int(saved_entry.get("successful"))
        int_vals["failed_requests"] = int_vals["failed_requests"] if int_vals["failed_requests"] is not None else _opt_int(saved_entry.get("failed"))
        int_vals["total_requests"] = int_vals["total_requests"] if int_vals["total_requests"] is not None else _opt_int(saved_entry.get("expected"))
    total_req, succ_req, fail_req = int_vals["total_requests"], int_vals["successful_requests"], int_vals["failed_requests"]
    if complete is None and total_req is not None and succ_req is not None:
        complete = total_req > 0 and total_req == succ_req and (fail_req or 0) == 0

    return PerfRecord(
        output_dir=output_dir,
        run_id=run_id,
        group_name=group_name,
        model=model,
        worktree=worktree,
        task=task,
        stage=stage,
        concurrency=concurrency,
        complete=complete,
        **int_vals,
        **float_vals,
    )


def _archive_accuracy_details(archive: Path, stage: str, group_name: str, *, is_gpqa: bool) -> dict[str, dict[str, Any]]:
    try:
        if is_gpqa:
            collected: dict[str, Any] = {}
            outcomes, _ = gpqa_progress.snapshot(str(archive), stage=stage, collected=collected)
            preds = collected.get("predictions") or {}
            summary = (
                integrity.summarize(preds, output_tokens=collected.get("output_tokens"), max_out_len=collected.get("max_out_len"))
                if preds
                else {}
            )
            failed = sum(grade is None for grade in outcomes.values())
            counts = (
                {"completed": len(outcomes), "successful": len(outcomes) - failed, "failed": failed,
                 "correct": sum(grade is True for grade in outcomes.values())}
                if outcomes
                else {}
            )
            if not (counts or summary):
                return {}
            return {"GPQA_diamond": {
                "counts": counts, "anomalies": summary.get("counts") or {},
                "output_tokens": summary.get("output_tokens") or {}, "max_out_len": summary.get("max_out_len"),
            }}
        snapshot = integrity.generic_archive_snapshot(archive, stage=stage, group=group_name)
        return {
            ds_name: {
                "counts": {k: int(info[k]) for k in ("completed", "successful", "failed") if info.get(k) is not None},
                "anomalies": (info.get("integrity") or {}).get("counts") or {},
                "output_tokens": (info.get("integrity") or {}).get("output_tokens") or {},
                "max_out_len": (info.get("integrity") or {}).get("max_out_len"),
            }
            for ds_name, info in (snapshot.get("datasets") or {}).items()
        }
    except (OSError, ValueError, tarfile.TarError, EOFError, gpqa_progress.NoPredictions):
        return {}


def _build_accuracy_record(
    *,
    output_dir: str,
    run_id: str,
    group_name: str,
    model: str | None,
    worktree: str | None,
    stage: str,
    dataset: str,
    expected: int | None,
    completed: int | None,
    successful: int | None,
    failed: int | None,
    correct: int | None,
    accuracy_percent: float | None,
    entry: Mapping[str, Any],
    archive_info: Mapping[str, Any],
) -> AccuracyRecord:
    anomalies = archive_info.get("anomalies") or {}
    out_toks = archive_info.get("output_tokens") or {}
    return AccuracyRecord(
        output_dir=output_dir,
        run_id=run_id,
        group_name=group_name,
        model=model,
        worktree=worktree,
        stage=stage,
        dataset=dataset,
        expected=expected,
        completed=completed,
        successful=successful,
        failed=failed,
        correct=correct,
        accuracy_percent=accuracy_percent,
        complete=_opt_bool(entry.get("complete")),
        scored=_opt_bool(entry.get("scored")),
        truncated_max_len=_opt_int(anomalies.get("truncated_think_max_len")),
        truncated_premature=_opt_int(anomalies.get("truncated_think_premature")),
        repetition_loop=_opt_int(anomalies.get("repetition_loop")),
        garbled=_opt_int(anomalies.get("garbled")),
        empty=_opt_int(anomalies.get("empty")),
        output_tokens_mean=_opt_float(out_toks.get("mean")),
        output_tokens_p95=_opt_int(out_toks.get("p95")),
        output_tokens_max=_opt_int(out_toks.get("max")),
        max_out_len=_opt_int(archive_info.get("max_out_len")),
    )


def _extract_group_accuracy(
    group_dir: Path,
    *,
    output_dir: str,
    run_id: str,
    group_name: str,
    model: str | None,
    worktree: str | None,
    saved_results: Mapping[str, Any],
    legacy_accuracy: bool = False,
) -> list[AccuracyRecord]:
    archive = group_dir / _ARCHIVE_NAME
    stages_found: dict[str, Mapping[str, Any]] = {
        stage: entry for stage, entry in saved_results.items()
        if stage_kind(stage) == "accuracy" and isinstance(entry, Mapping)
    }
    if (group_dir / "gpqa-input.json").is_file() or (legacy_accuracy and archive.is_file()):
        stages_found.setdefault("accuracy", {})
    for input_path in sorted(group_dir.glob("accuracy-*-input.json")):
        stages_found.setdefault(input_path.name.removesuffix("-input.json"), {})

    records: list[AccuracyRecord] = []
    common = dict(output_dir=output_dir, run_id=run_id, group_name=group_name, model=model, worktree=worktree)
    for stage in sorted(stages_found):
        entry = stages_found[stage]
        input_meta = read_object(accuracy_input(group_dir, stage))
        is_gpqa = gpqa_result(dict(entry)) or bool(input_meta) or (legacy_accuracy and stage == "accuracy" and "scores" not in entry)
        details_by_ds = _archive_accuracy_details(archive, stage, group_name, is_gpqa=is_gpqa) if archive.is_file() else {}
        if is_gpqa:
            info = details_by_ds.get("GPQA_diamond") or {}
            counts = info.get("counts") or {}
            expected = _opt_int(entry.get("expected")) or _opt_int(input_meta.get("expected"))
            successful = _opt_int(entry.get("successful")) if entry.get("successful") is not None else _opt_int(counts.get("successful"))
            failed = _opt_int(entry.get("failed")) if entry.get("failed") is not None else _opt_int(counts.get("failed"))
            completed = _opt_int(counts.get("completed"))
            if completed is None and successful is not None and failed is not None:
                completed = successful + failed
            correct = _opt_int(counts.get("correct"))
            accuracy = _opt_float(entry.get("accuracy_percent"))
            if accuracy is None and correct is not None and successful:
                accuracy = round(100.0 * correct / successful, 2)
            if correct is None and accuracy is not None and (denom := successful or expected):
                correct = round(accuracy * denom / 100.0)
            if expected is None and completed is None and accuracy is None:
                continue
            records.append(_build_accuracy_record(
                **common, stage=stage, dataset="GPQA_diamond",
                expected=expected, completed=completed, successful=successful, failed=failed,
                correct=correct, accuracy_percent=accuracy, entry=entry, archive_info=info,
            ))
            continue

        scores = entry.get("scores") if isinstance(entry.get("scores"), Mapping) else {}
        ds_scores: dict[str, float | None] = {
            str(key).rsplit("/", 1)[-1]: _accuracy_score_value(metrics) for key, metrics in sorted(scores.items())
        }
        for ds_name in sorted(details_by_ds):
            ds_scores.setdefault(ds_name, None)
        for ds_name, accuracy in sorted(ds_scores.items()):
            info = details_by_ds.get(ds_name) or {}
            counts = info.get("counts") or {}
            completed = _opt_int(counts.get("completed"))
            expected = _opt_int(entry.get("expected")) or completed
            correct = round(accuracy * denom / 100.0) if (accuracy is not None and 0.0 <= accuracy <= 100.0 and (denom := completed or expected)) else None
            records.append(_build_accuracy_record(
                **common, stage=stage, dataset=ds_name,
                expected=expected, completed=completed,
                successful=_opt_int(counts.get("successful")), failed=_opt_int(counts.get("failed")),
                correct=correct, accuracy_percent=accuracy, entry=entry, archive_info=info,
            ))
    return records


def _parse_run(output: Path, status: str, fingerprint: str) -> ParsedRun:
    output_dir = str(output)
    run_id = (output / "run-id").read_text(encoding="utf-8").strip()
    config = load_snapshot(output / "deployment.yaml")
    run_source = read_object(output / "run-source.json")
    runtime = read_object(output / "runtime.json")

    model = _extract_model(config)
    served_model = str(config["served_model"]) if config.get("served_model") else None
    manifest = _compact_manifest(run_source.get("source_manifest") or runtime.get("source_manifest"))
    commit = run_source.get("ai_infra_dev_commit") or runtime.get("ai_infra_dev_commit")
    image_tag = _extract_image_tag(config, run_source, runtime)

    csv_by_group: dict[str, list[dict[str, Any]]] = {}
    if (summary_path := output / SUMMARY_NAME).is_file():
        with summary_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if group := row.get("group"):
                    csv_by_group.setdefault(group, []).append(row)

    benchmark = config.get("benchmark") or {}
    has_perf_config = any(task["kind"] == "perf" for task in tasks(benchmark))
    has_legacy_accuracy = bool(benchmark.get("accuracy_config"))
    declared_groups = config.get("groups") or {}
    group_names = list(dict.fromkeys([*declared_groups.keys(), *csv_by_group.keys()]))

    group_records: list[GroupRecord] = []
    perf_records: list[PerfRecord] = []
    accuracy_records: list[AccuracyRecord] = []

    for group_name in group_names:
        group_dir = output / group_name
        group_exists = group_dir.is_dir()
        if not group_exists and group_name not in csv_by_group:
            continue

        wt = ascend_worktree(config, group_name) if group_name in declared_groups else None
        core_wt = core_worktree(config, group_name) if group_name in declared_groups else None
        ascend_commit, core_commit = _extract_group_commits(group_dir) if group_exists else (None, None)
        startup = read_object(group_dir / "startup.json") if group_exists else {}

        group_records.append(GroupRecord(
            output_dir=output_dir,
            run_id=run_id,
            group_name=group_name,
            worktree=wt,
            core_worktree=core_wt,
            ascend_commit=ascend_commit,
            core_commit=core_commit,
            startup_status=str(startup["status"]) if startup.get("status") else None,
            startup_elapsed_s=_opt_float(startup.get("elapsed_seconds")),
            startup_started_at=str(startup["started_at"]) if startup.get("started_at") else None,
            startup_finished_at=str(startup["finished_at"]) if startup.get("finished_at") else None,
        ))

        saved_results = read_object(group_dir / "benchmark-results.json") if group_exists else {}
        raw_perf_rows = list(csv_by_group.get(group_name, ()))
        if not raw_perf_rows and group_exists and (archive := group_dir / _ARCHIVE_NAME).is_file():
            if has_perf_config or any(perf_stage_parts(s) for s in saved_results):
                try:
                    raw_perf_rows = [row for row in archived_perf_rows(archive) if row.get("group") == group_name]
                except (OSError, ValueError, tarfile.TarError, EOFError):
                    raw_perf_rows = []

        seen_perf_keys: set[tuple[str, str]] = set()
        for raw_row in raw_perf_rows:
            rec = _normalize_perf_row(
                raw_row, output_dir=output_dir, run_id=run_id, group_name=group_name,
                model=model, worktree=wt, saved_results=saved_results,
            )
            if (rec.task, rec.stage) not in seen_perf_keys:
                seen_perf_keys.add((rec.task, rec.stage))
                perf_records.append(rec)

        if group_exists:
            accuracy_records.extend(_extract_group_accuracy(
                group_dir, output_dir=output_dir, run_id=run_id, group_name=group_name,
                model=model, worktree=wt, saved_results=saved_results, legacy_accuracy=has_legacy_accuracy,
            ))

    run_record = RunRecord(
        output_dir=output_dir,
        run_id=run_id,
        status=status,
        site=_extract_site(config),
        model=model,
        served_model=served_model,
        manifest=manifest,
        ai_infra_dev_commit=str(commit) if commit else None,
        image_tag=image_tag,
        prefill_host=(config.get("prefill") or {}).get("host"),
        decode_host=(config.get("decode") or {}).get("host"),
        server_host=(config.get("server") or {}).get("host"),
        groups_count=len(group_records),
        source_fingerprint=fingerprint,
    )
    return ParsedRun(run=run_record, groups=group_records, perf=perf_records, accuracy=accuracy_records)


def _insert_parsed_runs(conn: Any, parsed_runs: Sequence[ParsedRun]) -> None:
    batches = (
        ("runs", RunRecord, [item.run for item in parsed_runs]),
        ("run_groups", GroupRecord, [g for item in parsed_runs for g in item.groups]),
        ("perf_results", PerfRecord, [p for item in parsed_runs for p in item.perf]),
        ("accuracy_results", AccuracyRecord, [a for item in parsed_runs for a in item.accuracy]),
    )
    for table, record_type, rows in batches:
        if not rows:
            continue
        cols = [item.name for item in fields(record_type)]
        placeholders = ", ".join("?" for _ in cols)
        sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})"
        conn.executemany(sql, [tuple(getattr(row, c) for c in cols) for row in rows])


def _table_counts(conn: Any) -> tuple[int, int, int, int]:
    return tuple(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name, _, _ in _TABLES)  # type: ignore[return-value]


def _read_existing_state(db_path: Path) -> tuple[int | None, dict[str, str], tuple[int, int, int, int]] | None:
    if not db_path.is_file():
        return None
    duckdb = _import_duckdb()
    try:
        conn = duckdb.connect(str(db_path), read_only=True)
    except Exception:
        return None
    try:
        row = conn.execute("SELECT value FROM _meta WHERE key = 'schema_version'").fetchone()
        version = int(row[0]) if row else None
        if version != SCHEMA_VERSION:
            return version, {}, (0, 0, 0, 0)
        fingerprints = dict(conn.execute("SELECT output_dir, source_fingerprint FROM runs").fetchall())
        return version, fingerprints, _table_counts(conn)
    except Exception:
        return None
    finally:
        conn.close()


def _parse_batch(keys: Iterable[str], meta: Mapping[str, tuple[Path, str, str]]) -> tuple[list[ParsedRun], int]:
    parsed: list[ParsedRun] = []
    skipped = 0
    for key in sorted(keys):
        output, status, fp = meta[key]
        try:
            parsed.append(_parse_run(output, status, fp))
        except (OSError, ValueError, TypeError, KeyError, YAMLError) as error:
            skipped += 1
            print(f"results sync: skip {output}: {error}", file=sys.stderr)
    return parsed, skipped


def discover_runs(roots: Iterable[Path] | None = None) -> list[Path]:
    if roots is not None:
        return sorted({
            marker.parent.resolve()
            for root in roots if root.is_dir()
            for marker in root.rglob("run-id")
            if marker.is_file() and (marker.parent / "deployment.yaml").is_file()
        })
    return sorted(historical_runs() | registered_runs(state_dir()))


def sync_database(
    db_path: Path | None = None,
    *,
    run_dirs: Iterable[Path] | None = None,
    rebuild: bool = False,
) -> SyncReport:
    """Incrementally sync (or atomically rebuild) the DuckDB ledger from local experiment directories."""
    target = (db_path or default_db_path()).expanduser().resolve()
    discovered = sorted({path.resolve() for path in run_dirs}) if run_dirs is not None else discover_runs()

    current_meta: dict[str, tuple[Path, str, str]] = {}
    for output in discovered:
        status = _offline_status(output)
        current_meta[str(output)] = (output, status, _fingerprint(output, status))

    existing = None if rebuild else _read_existing_state(target)
    if existing is not None and existing[0] == SCHEMA_VERSION:
        _, old_fingerprints, old_counts = existing
        removed = sorted(old_fingerprints.keys() - current_meta.keys())
        changed = [key for key, (_, _, fp) in current_meta.items() if old_fingerprints.get(key) != fp]
        if not removed and not changed:
            return SyncReport(target, old_counts[0], 0, old_counts[0], 0, 0, old_counts[1], old_counts[2], old_counts[3], False)

        parsed, skipped = _parse_batch(changed, current_meta)
        conn = _import_duckdb().connect(str(target))
        try:
            conn.begin()
            stale = sorted(set(removed) | {item.run.output_dir for item in parsed})
            if stale:
                for table, _, _ in reversed(_TABLES):
                    conn.executemany(f"DELETE FROM {table} WHERE output_dir = ?", [(k,) for k in stale])
            _insert_parsed_runs(conn, parsed)
            conn.commit()
            counts = _table_counts(conn)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return SyncReport(target, counts[0], len(parsed), len(current_meta) - len(changed), len(removed), skipped,
                          counts[1], counts[2], counts[3], False)

    parsed, skipped = _parse_batch(current_meta.keys(), current_meta)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    staging.unlink(missing_ok=True)
    Path(f"{staging}.wal").unlink(missing_ok=True)
    try:
        conn = _import_duckdb().connect(str(staging))
        try:
            _create_schema(conn)
            conn.execute("INSERT INTO _meta (key, value) VALUES ('schema_version', ?)", [str(SCHEMA_VERSION)])
            _insert_parsed_runs(conn, parsed)
            counts = _table_counts(conn)
        finally:
            conn.close()
        os.replace(staging, target)
        Path(f"{target}.wal").unlink(missing_ok=True)
    finally:
        staging.unlink(missing_ok=True)
        Path(f"{staging}.wal").unlink(missing_ok=True)
    return SyncReport(target, counts[0], len(parsed), 0, 0, skipped, counts[1], counts[2], counts[3], True)


def run_sql(db_path: Path, query: str, params: Sequence[Any] = ()) -> QueryResult:
    """Execute a read-only SQL query against the DuckDB experiment ledger."""
    conn = _import_duckdb().connect(str(db_path), read_only=True)
    try:
        cursor = conn.execute(query, list(params))
        columns = tuple(desc[0] for desc in (cursor.description or ()))
        return QueryResult(columns=columns, rows=cursor.fetchall() if columns else [])
    finally:
        conn.close()


def _format_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.2f}" if abs(value) < 10000 else f"{value:.1f}"
    return str(value)


def _render_rich_table(
    title: str | None,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    right_align: set[int] | None = None,
) -> None:
    from rich import box
    from rich.console import Console
    from rich.table import Table

    console = Console(markup=False, width=None if sys.stdout.isatty() else 200)
    table = Table(title=title, box=box.SIMPLE_HEAVY, show_lines=False, pad_edge=False)
    aligned = right_align or set()
    for idx, col in enumerate(columns):
        table.add_column(str(col), justify="right" if idx in aligned else "left", no_wrap=idx in aligned, overflow="fold")
    for row in rows:
        table.add_row(*(_format_cell(cell) for cell in row))
    console.print(table)


def _render_query_result(result: QueryResult, *, as_csv: bool, as_json: bool) -> None:
    if as_json:
        print(json.dumps([dict(zip(result.columns, row)) for row in result.rows], ensure_ascii=False, indent=2, default=str))
        return
    if as_csv:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(result.columns)
        writer.writerows(["" if cell is None else cell for cell in row] for row in result.rows)
        sys.stdout.write(buf.getvalue())
        return
    if not result.columns:
        return
    if not result.rows:
        print("(0 rows)")
        return
    _render_rich_table(None, result.columns, result.rows)


def _format_anomalies(counts: Sequence[int | None]) -> str:
    labels = ("max", "prem", "loop", "garb", "empty")
    parts = [f"{name}:{count}" for name, count in zip(labels, counts) if isinstance(count, int) and count > 0]
    if parts:
        return " ".join(parts)
    return "clean" if any(isinstance(count, int) for count in counts) else "-"


def _short_run_id(run_id: str) -> str:
    head = run_id.split("-", 1)[0]
    return head[:15] if len(head) >= 15 and "T" in head else run_id


def _fmt_num(value: float | None, digits: int = 1) -> str:
    return f"{value:.{digits}f}" if value is not None else "-"


def _filter_clauses(args: argparse.Namespace, *, has_group: bool = True) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    for attr, col, allowed in (("model", "model", True), ("group", "group_name", has_group), ("worktree", "worktree", has_group)):
        if allowed and (value := getattr(args, attr, None)):
            clauses.append(f"LOWER(COALESCE({col}, '')) LIKE ?")
            params.append(f"%{value.lower()}%")
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


def _print_overview(report: SyncReport, args: argparse.Namespace) -> None:
    limit = args.limit
    sync_note = (
        f"rebuilt {report.total_runs} runs" if report.rebuilt
        else (f"synced +{report.updated_runs} -{report.removed_runs}" if (report.updated_runs or report.removed_runs) else "up to date")
    )
    print(f"Ledger: {report.db_path} ({sync_note} | {report.total_runs} runs, {report.groups_count} groups, {report.perf_count} perf, {report.accuracy_count} accuracy)")

    where, params = _filter_clauses(args, has_group=True)
    perf_res = run_sql(
        report.db_path,
        f"SELECT run_id, group_name, model, task, concurrency, ttft_median_ms, tpot_median_ms, output_throughput_tok_s, "
        f"successful_requests, total_requests, complete FROM perf_results {where} "
        f"ORDER BY run_id DESC, group_name, task, concurrency NULLS LAST LIMIT ?",
        [*params, limit],
    )
    if perf_res.rows:
        display_rows = [
            (_short_run_id(r[0]), r[1], r[2] or "-", r[3], r[4], _fmt_num(r[5]), _fmt_num(r[6]), _fmt_num(r[7]),
             f"{r[8] if r[8] is not None else '?'}/{r[9] if r[9] is not None else '?'}" + ("" if r[10] is not False else " !"))
            for r in perf_res.rows
        ]
        _render_rich_table(
            f"性能结果 Perf (top {len(display_rows)})",
            ("run", "group", "model", "task", "c", "TTFT p50", "TPOT p50", "tok/s", "ok/tot"),
            display_rows, right_align={4, 5, 6, 7, 8},
        )

    acc_res = run_sql(
        report.db_path,
        f"SELECT run_id, group_name, model, dataset, accuracy_percent, successful, expected, "
        f"truncated_max_len, truncated_premature, repetition_loop, garbled, empty FROM accuracy_results {where} "
        f"ORDER BY run_id DESC, group_name, dataset LIMIT ?",
        [*params, limit],
    )
    if acc_res.rows:
        display_rows = [
            (_short_run_id(r[0]), r[1], r[2] or "-", r[3], f"{r[4]:.2f}%" if r[4] is not None else "-",
             f"{r[5] if r[5] is not None else '?'}/{r[6] if r[6] is not None else '?'}", _format_anomalies(r[7:12]))
            for r in acc_res.rows
        ]
        _render_rich_table(
            f"精度结果 Accuracy (top {len(display_rows)})",
            ("run", "group", "model", "dataset", "acc", "ok/exp", "integrity"),
            display_rows, right_align={4, 5},
        )

    if not perf_res.rows and not acc_res.rows:
        run_where, run_params = _filter_clauses(args, has_group=False)
        runs_res = run_sql(
            report.db_path,
            f"SELECT run_id, status, site, model, groups_count, image_tag FROM runs {run_where} ORDER BY run_id DESC LIMIT ?",
            [*run_params, limit],
        )
        if runs_res.rows:
            _render_rich_table(
                f"实验记录 Runs (top {len(runs_res.rows)})",
                ("run", "status", "site", "model", "groups", "image_tag"),
                [(_short_run_id(r[0]), *r[1:]) for r in runs_res.rows],
            )
        else:
            print("(没有匹配的实验结果)")

    print('SQL: python3 ~/ai-infra-dev experiment results sql "SELECT * FROM perf_results LIMIT 10"')


def _print_schema(db_path: Path) -> None:
    res = run_sql(
        db_path,
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'main' AND table_name != '_meta' "
        "ORDER BY CASE table_name WHEN 'runs' THEN 1 WHEN 'run_groups' THEN 2 "
        "WHEN 'perf_results' THEN 3 WHEN 'accuracy_results' THEN 4 ELSE 5 END, ordinal_position",
    )
    grouped: dict[str, list[str]] = {}
    for table_name, col_name, data_type in res.rows:
        grouped.setdefault(table_name, []).append(f"{col_name} {data_type}")
    for table_name, cols in grouped.items():
        print(f"{table_name} ({len(cols)} cols):\n  " + ", ".join(cols))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", type=Path, default=None, help=f"DuckDB 文件路径，默认 {default_db_path()}")
    parser.add_argument("--rebuild", action="store_true", help="忽略增量缓存，全量重建 DuckDB 索引")
    parser.add_argument("--limit", type=int, default=15, help="总览每张表最多展示的行数（默认 15）")
    parser.add_argument("--model", help="总览按模型名子串筛选")
    parser.add_argument("--group", help="总览按实验组名子串筛选")
    parser.add_argument("--worktree", help="总览按 worktree 名子串筛选")

    sub = parser.add_subparsers(dest="results_action")

    sync_cmd = sub.add_parser("sync", help="将本地历史实验目录增量同步到 DuckDB（纯离线，不连 SSH）")
    sync_cmd.add_argument("--db", type=Path, default=argparse.SUPPRESS, help="DuckDB 文件路径")
    sync_cmd.add_argument("--rebuild", action="store_true", default=argparse.SUPPRESS, help="全量重建 DuckDB 索引")

    sql_cmd = sub.add_parser("sql", help="对 DuckDB 实验账本执行只读 SQL 查询")
    sql_cmd.add_argument("query", help="SQL 查询语句（表：runs, run_groups, perf_results, accuracy_results）")
    sql_cmd.add_argument("--db", type=Path, default=argparse.SUPPRESS, help="DuckDB 文件路径")
    sql_cmd.add_argument("--no-sync", action="store_true", help="跳过自动增量同步，直接查询现有 DuckDB")
    fmt = sql_cmd.add_mutually_exclusive_group()
    fmt.add_argument("--csv", action="store_true", help="以 CSV 格式输出")
    fmt.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    schema_cmd = sub.add_parser("schema", help="打印 DuckDB 实验账本的表结构与字段名")
    schema_cmd.add_argument("--db", type=Path, default=argparse.SUPPRESS, help="DuckDB 文件路径")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    db_path = (args.db or default_db_path()).expanduser().resolve()
    action = getattr(args, "results_action", None)
    try:
        if action == "sync":
            report = sync_database(db_path, rebuild=bool(getattr(args, "rebuild", False)))
            mode = "rebuilt" if report.rebuilt else "synced"
            print(
                f"{report.db_path} ({mode}): {report.total_runs} runs "
                f"(updated={report.updated_runs}, unchanged={report.unchanged_runs}, "
                f"removed={report.removed_runs}, skipped={report.skipped_runs}), "
                f"{report.groups_count} groups, {report.perf_count} perf, {report.accuracy_count} accuracy"
            )
            return 0
        if action == "sql":
            if not args.no_sync or not db_path.is_file():
                sync_database(db_path)
            _render_query_result(run_sql(db_path, args.query), as_csv=args.csv, as_json=args.json)
            return 0
        if action == "schema":
            if not db_path.is_file():
                sync_database(db_path)
            _print_schema(db_path)
            return 0
        _print_overview(sync_database(db_path, rebuild=bool(getattr(args, "rebuild", False))), args)
        return 0
    except Exception as error:
        parser.error(str(error))
        return 2
