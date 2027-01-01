#!/usr/bin/env python3
"""Auto-discover local P/D runs and expose their metrics to Prometheus."""

import argparse
import csv
import hashlib
import http.server
import json
import math
import pathlib
import re
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache, partial
from ipaddress import IPv4Address
from typing import Any

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai_infra_dev.aisbench import integrity
from ai_infra_dev.aisbench.gpqa import progress as gpqa_progress
from ai_infra_dev.aisbench.plan import perf_stage_parts, stage_kind, stages, tasks
from ai_infra_dev.aisbench.summary import archive_rows as _archived_perf_rows
from ai_infra_dev.aisbench.summary import stage_row as _live_perf_stage_row
from ai_infra_dev.experiment.deployment import load_snapshot
from ai_infra_dev.experiment.orchestration.run_registry import (
    active_group,
    historical_runs,
    registered_runs,
    state_dir,
)
from ai_infra_dev.experiment.orchestration.run_source import accuracy_input, gpqa_result
from ai_infra_dev.experiment.records import launch_services, read_object
from ai_infra_dev.experiment.remote_process import on_host
from ai_infra_dev.experiment.topology import backend_roles, client_role
from ai_infra_dev.common.yaml_compat import YAMLError


def _read(*command: str, timeout: int = 5) -> bytes:
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=timeout, check=True).stdout


def _metrics(node: dict) -> bytes:
    if "address" in node:
        address, port = node["address"], node["port"]
    else:  # Historical launch.json only recorded the command.
        argv = node["command"]
        address, port = argv[argv.index("--host") + 1], argv[argv.index("--port") + 1]
    return _remote_metrics(node["host"], IPv4Address(address), int(port), container=node.get("container"))


def _remote_metrics(host: str, address: IPv4Address, port: int, *, timeout: int = 8, container: str | None = None) -> bytes:
    url = f"http://{address}:{port}/metrics"
    # 固定为 GET /metrics；慢速 exporter 可加大有界超时，不转发请求体。
    command = ["curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout - 3), url]
    if container is not None:
        command = ["docker", "exec", "--", container, *command]
    return _read(*on_host(host, *command), timeout=timeout)


def _status(group_dir: pathlib.Path, mode: str, *options: str) -> dict:
    return json.loads(_read(sys.executable, "-B", str(_ROOT), "experiment", "status",
                            str(group_dir), "--mode", mode, *options, timeout=35))


def _prom_label(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _accuracy_score_value(metrics: dict) -> float | None:
    if not isinstance(metrics, dict):
        return None
    for key in ("accuracy", "exact_match", "score"):
        value = metrics.get(key)
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    for value in metrics.values():
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    return None


def _render_accuracy_lines(
    dataset: str,
    *,
    counts: dict[str, int] | None = None,
    accuracy: float | None = None,
    anomalies: dict[str, int] | None = None,
    output_tokens: dict[str, float | int] | None = None,
    observed_at: str | None = None,
    emit_legacy_gpqa: bool = False,
    declared_types: set[str] | None = None,
) -> list[str]:
    ds_label = f"dataset={_prom_label(dataset)}"
    rows: list[str] = []
    seen = declared_types if declared_types is not None else set()

    def declare(metric: str) -> None:
        if metric not in seen:
            seen.add(metric)
            rows.append(f"# TYPE {metric} gauge")

    if counts:
        declare("aisbench_accuracy_questions")
        rows.extend(f'aisbench_accuracy_questions{{{ds_label},state="{state}"}} {int(value)}'
                    for state, value in counts.items())
    if accuracy is not None:
        declare("aisbench_accuracy_percent")
        rows.append(f"aisbench_accuracy_percent{{{ds_label}}} {float(accuracy)}")
    if anomalies:
        declare("aisbench_accuracy_anomalies")
        rows.extend(f'aisbench_accuracy_anomalies{{{ds_label},kind="{kind}"}} {int(value)}'
                    for kind, value in anomalies.items())
    if output_tokens:
        declare("aisbench_accuracy_output_tokens")
        rows.extend(f'aisbench_accuracy_output_tokens{{{ds_label},stat="{stat}"}} {value}'
                    for stat, value in output_tokens.items() if type(value) in (int, float) and math.isfinite(value))
    if observed_at:
        ts = datetime.fromisoformat(observed_at).timestamp()
        declare("aisbench_accuracy_observed_timestamp_seconds")
        rows.append(f"aisbench_accuracy_observed_timestamp_seconds{{{ds_label}}} {ts}")
    if emit_legacy_gpqa:
        if counts:
            declare("aisbench_gpqa_questions")
            rows.extend(f'aisbench_gpqa_questions{{state="{state}"}} {int(value)}'
                        for state, value in counts.items())
        if accuracy is not None:
            declare("aisbench_gpqa_accuracy_percent")
            rows.append(f"aisbench_gpqa_accuracy_percent {float(accuracy)}")
        if observed_at:
            ts = datetime.fromisoformat(observed_at).timestamp()
            declare("aisbench_gpqa_prediction_timestamp_seconds")
            rows.append(f"aisbench_gpqa_prediction_timestamp_seconds {ts}")
    return rows


def _progress(group_dir: pathlib.Path, total: int | None, stage: str) -> bytes:
    options = ["--stage", stage]
    if total is not None:
        options += ["--total", str(total)]
    report = _status(group_dir, "accuracy", *options)
    declared: set[str] = set()
    if "correct" in report:
        states = ("total", "completed", "successful", "correct", "failed")
        counts = {state: int(report[state]) for state in states if report.get(state) is not None}
        accuracy = report.get("accuracy_percent")
        integrity_info = report.get("integrity") or {}
        rows = _render_accuracy_lines(
            "GPQA_diamond",
            counts=counts,
            accuracy=float(accuracy) if accuracy is not None else None,
            anomalies=integrity_info.get("counts"),
            output_tokens=integrity_info.get("output_tokens"),
            observed_at=report.get("observed_at"),
            emit_legacy_gpqa=True,
            declared_types=declared,
        )
        return ("\n".join(rows) + "\n").encode()

    datasets = report.get("datasets") or {}
    scores = report.get("scores") or {}
    expected = report.get("total") if report.get("total") is not None else total
    observed_at = report.get("observed_at")
    seen_datasets: dict[str, dict] = {name: dict(info) for name, info in datasets.items()}
    for key, metrics in scores.items():
        ds_name = key.rsplit("/", 1)[-1]
        seen_datasets.setdefault(ds_name, {})["scores"] = metrics
    if not seen_datasets:
        fallback_name = stage.removeprefix("accuracy-") if stage.startswith("accuracy-") else stage
        seen_datasets[fallback_name] = {}

    rows: list[str] = []
    for ds_name, info in sorted(seen_datasets.items()):
        counts: dict[str, int] = {}
        if expected is not None:
            counts["total"] = int(expected)
        for state in ("completed", "successful", "failed"):
            if info.get(state) is not None:
                counts[state] = int(info[state])
        accuracy = _accuracy_score_value(info.get("scores"))
        if accuracy is not None and 0 <= accuracy <= 100:
            denom = counts.get("completed") or counts.get("total")
            if denom:
                counts["correct"] = round(accuracy * denom / 100)
        integrity_info = info.get("integrity") or {}
        rows.extend(_render_accuracy_lines(
            ds_name,
            counts=counts or None,
            accuracy=accuracy,
            anomalies=integrity_info.get("counts"),
            output_tokens=integrity_info.get("output_tokens"),
            observed_at=observed_at,
            declared_types=declared,
        ))
    return ("\n".join(rows) + "\n").encode() if rows else b""


@lru_cache(maxsize=256)
def _archived_details(archive_str: str, mtime_ns: int, stage: str, group: str, is_gpqa: bool) -> dict[str, dict]:
    del mtime_ns
    try:
        if is_gpqa:
            collected: dict = {}
            outcomes, _ = gpqa_progress.snapshot(archive_str, stage=stage, collected=collected)
            preds = collected.get("predictions") or {}
            summary = (
                integrity.summarize(
                    preds,
                    output_tokens=collected.get("output_tokens"),
                    max_out_len=collected.get("max_out_len"),
                )
                if preds
                else {}
            )
            failed = sum(grade is None for grade in outcomes.values())
            counts = {
                "completed": len(outcomes),
                "successful": len(outcomes) - failed,
                "failed": failed,
                "correct": sum(grade is True for grade in outcomes.values()),
            } if outcomes else {}
            if not (counts or summary):
                return {}
            return {"GPQA_diamond": {
                "counts": counts,
                "anomalies": summary.get("counts"),
                "output_tokens": summary.get("output_tokens"),
            }}
        snapshot = integrity.generic_archive_snapshot(pathlib.Path(archive_str), stage=stage, group=group)
        details: dict[str, dict] = {}
        for ds_name, info in (snapshot.get("datasets") or {}).items():
            counts = {
                state: int(info[state])
                for state in ("completed", "successful", "failed")
                if info.get(state) is not None
            }
            if "completed" in counts:
                counts["total"] = counts["completed"]
            integrity_info = info.get("integrity") or {}
            anomalies = integrity_info.get("counts")
            out_tokens = integrity_info.get("output_tokens")
            if counts or anomalies or out_tokens:
                details[ds_name] = {"counts": counts, "anomalies": anomalies, "output_tokens": out_tokens}
        return details
    except (OSError, ValueError, tarfile.TarError, gpqa_progress.NoPredictions):
        return {}


def _archived_accuracy(results_path: pathlib.Path, stage: str) -> bytes:
    entry = read_object(results_path).get(stage)
    if not isinstance(entry, dict):
        return b""
    rows: list[str] = []
    declared: set[str] = set()
    is_gpqa = gpqa_result(entry)
    archive = results_path.parent / "aisbench-results.tar.gz"
    details_by_ds: dict[str, dict] = {}
    if archive.is_file():
        details_by_ds = _archived_details(str(archive), archive.stat().st_mtime_ns, stage,
                                          results_path.parent.name, is_gpqa)
    if is_gpqa:
        archive_entry = details_by_ds.get("GPQA_diamond") or {}
        counts = dict(archive_entry.get("counts") or {})
        for state, key in (("total", "expected"), ("successful", "successful"), ("failed", "failed")):
            if entry.get(key) is not None:
                counts[state] = int(entry[key])
        if "successful" in counts and "failed" in counts:
            counts["completed"] = counts["successful"] + counts["failed"]
        accuracy = entry.get("accuracy_percent")
        if "correct" not in counts and accuracy is not None and (denom := counts.get("successful") or counts.get("total")):
            counts["correct"] = round(float(accuracy) * denom / 100)
        rows.extend(_render_accuracy_lines(
            "GPQA_diamond",
            counts=counts or None,
            accuracy=float(accuracy) if accuracy is not None else None,
            anomalies=archive_entry.get("anomalies"),
            output_tokens=archive_entry.get("output_tokens"),
            declared_types=declared,
        ))
    elif isinstance(scores := entry.get("scores"), dict):
        for key, metrics in sorted(scores.items()):
            ds_name = key.rsplit("/", 1)[-1]
            accuracy = _accuracy_score_value(metrics)
            if accuracy is not None:
                archive_entry = details_by_ds.get(ds_name) or {}
                counts = dict(archive_entry.get("counts") or {})
                if 0 <= accuracy <= 100 and (denom := counts.get("total") or counts.get("completed")):
                    counts["correct"] = round(accuracy * denom / 100)
                rows.extend(_render_accuracy_lines(
                    ds_name,
                    counts=counts or None,
                    accuracy=accuracy,
                    anomalies=archive_entry.get("anomalies"),
                    output_tokens=archive_entry.get("output_tokens"),
                    declared_types=declared,
                ))
    return ("\n".join(rows) + "\n").encode() if rows else b""


@lru_cache(maxsize=64)
def _cached_archived_perf_rows(path: str, mtime_ns: int, size: int) -> tuple[dict[str, Any], ...]:
    del mtime_ns, size
    try:
        return tuple(_archived_perf_rows(pathlib.Path(path)))
    except (OSError, ValueError, tarfile.TarError):
        return ()


def _archived_group_perf_rows(group_dir: pathlib.Path) -> tuple[dict[str, Any], ...]:
    archive = group_dir / "aisbench-results.tar.gz"
    try:
        stat = archive.stat()
    except OSError:
        return ()
    return _cached_archived_perf_rows(str(archive), stat.st_mtime_ns, stat.st_size)


def _live_performance_rows(group_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Read already-completed performance stages for a live group from local AISBench work dirs."""
    metadata_dir = group_dir / ".stage-metadata"
    if not metadata_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(metadata_dir.glob("perf*.json")):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        work_dir = metadata.get("work_dir")
        if not isinstance(work_dir, str) or not work_dir:
            continue
        try:
            row = _live_perf_stage_row(group_dir.name, pathlib.Path(work_dir))
        except (OSError, ValueError):
            continue
        if row is not None:
            rows.append(row)
    return rows


def _performance_summary(
    path: pathlib.Path,
    group: str,
    live_rows: Sequence[Mapping[str, Any]] = (),
) -> bytes:
    samples: dict[str, list[tuple[str, float]]] = {}
    loads: dict[str, bool] = {}

    def ingest(row: Mapping[str, Any]) -> None:
        if row.get("group") != group:
            return
        raw_concurrency = row.get("concurrency")
        concurrency = "" if raw_concurrency is None else str(raw_concurrency)
        if concurrency and not concurrency.isdecimal():
            return
        labels = f'concurrency="{concurrency}"'
        if task := row.get("task"):
            labels += f",task={json.dumps(str(task), ensure_ascii=False)}"
        if (stage := row.get("stage")) and (load := perf_stage_parts(str(stage))) and load[1] is None:
            labels += f",stage={json.dumps(str(stage), ensure_ascii=False)}"
        if labels in loads:
            return
        loads[labels] = False
        for column, value in row.items():
            if column in {"group", "task", "concurrency", "stage"} or value in (None, ""):
                continue
            if not re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", column):
                raise ValueError(f"invalid AISBench summary column: {column!r}")
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                samples.setdefault(f"aisbench_perf_{column}", []).append((labels, number))
                loads[labels] = True

    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                ingest(row)
    for row in live_rows:
        ingest(row)

    lines = ["# TYPE aisbench_perf_summary_available gauge", f"aisbench_perf_summary_available {int(bool(loads))}"]
    if loads:
        lines.append("# TYPE aisbench_perf_summary_load_available gauge")
        lines.extend(f"aisbench_perf_summary_load_available{{{labels}}} {int(available)}"
                     for labels, available in loads.items())
    for metric, values in sorted(samples.items()):
        lines.append(f"# TYPE {metric} gauge")
        lines.extend(f"{metric}{{{labels}}} {value:.15g}" for labels, value in values)
    return ("\n".join(lines) + "\n").encode()


def _performance_progress(group_dir: pathlib.Path) -> bytes:
    report = _status(group_dir, "perf")
    labels = {"stage": report.get("stage") or "", "concurrency": str(report.get("concurrency") or "")}
    context = ",".join(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in labels.items())
    status = json.dumps(report["status"], ensure_ascii=False)
    lines = ["# TYPE aisbench_perf_stage_info gauge", "# TYPE aisbench_perf_requests gauge",
             "# TYPE aisbench_perf_observed_timestamp_seconds gauge",
             f"aisbench_perf_stage_info{{{context},status={status}}} 1"]
    for state in ("total", "completed", "successful", "failed", "posted", "received"):
        if (value := report.get(state)) is not None:
            lines.append(f'aisbench_perf_requests{{{context},state="{state}"}} {int(value)}')
    if timestamp := report.get("observed_at"):
        value = datetime.fromisoformat(timestamp).timestamp()
        lines.append(f"aisbench_perf_observed_timestamp_seconds{{{context}}} {value}")
    return ("\n".join(lines) + "\n").encode()


def _active_stage(group_dir: pathlib.Path, fallback: str | None) -> str | None:
    try:
        return (group_dir / ".active-stage").read_text().strip()
    except FileNotFoundError:
        return fallback


def _performance_metrics(summary: pathlib.Path, group_dir: pathlib.Path, active: Callable[[], bool] | None) -> bytes:
    is_live = active is not None and active()
    extra_rows: Sequence[Mapping[str, Any]] = (
        _live_performance_rows(group_dir) if is_live else _archived_group_perf_rows(group_dir)
    )
    archived = _performance_summary(summary, group_dir.name, extra_rows)
    if is_live:
        try:
            return archived + _performance_progress(group_dir)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if not summary.is_file() and not extra_rows:
                raise
            print(f"{group_dir}: {error}", file=sys.stderr, flush=True)
    return archived


@dataclass
class _Scrape:
    name: str
    fetch: Callable[[], bytes]
    cooldown: int
    active: Callable[[], bool] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    next_at: float = 0
    result: tuple[int, bytes] = (503, b"not collected\n")

    def read(self) -> tuple[int, bytes]:
        with self.lock:
            if self.active is not None and not self.active():
                return 503, b"experiment group ended\n"
            now = time.monotonic()
            if now >= self.next_at:
                self.next_at = now + self.cooldown
                try:
                    self.result = 200, self.fetch()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    print(f"{self.name}: {error}", file=sys.stderr, flush=True)
                    self.result = 503, b"collection failed\n"
            return self.result


def _handler(routes: dict[str, _Scrape]) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if scrape := routes.get(self.path):
                try:
                    status, payload = scrape.read()
                except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                    status, payload = 503, b"experiment state unavailable\n"
            else:
                status, payload = 404, b"not found\n"
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_request(self, code="-", size="-") -> None:
            pass

    return Handler


def _register(runs: set[pathlib.Path], listener: str) -> tuple[dict[str, _Scrape], dict[str, list[dict]]]:
    routes = {}
    jobs = {"vllm": [], "aisbench": [], "aisbench_perf": [], "memcache": []}
    for output in sorted(runs):
        try:
            _register_run(routes, jobs, listener, output)
        except (OSError, ValueError, TypeError, KeyError, YAMLError) as error:
            print(f"{output}: {error}", file=sys.stderr, flush=True)
    return routes, jobs


def _archived_accuracy_stages(group_dir: pathlib.Path) -> list[str]:
    saved = read_object(group_dir / "benchmark-results.json")
    return [
        stage for stage, entry in saved.items()
        if stage_kind(stage) == "accuracy" and isinstance(entry, dict)
        and (
            (gpqa_result(entry) and entry.get("accuracy_percent") is not None)
            or (isinstance(entry.get("scores"), dict) and any(_accuracy_score_value(m) is not None for m in entry["scores"].values()))
        )
    ]


def _register_run(routes, jobs, listener, output):
    summary = output / "aisbench-performance-summary.csv"
    current_group = active_group(output)

    config = load_snapshot(output / "deployment.yaml")
    archived_accuracy = {
        group: stages_found
        for group in config["groups"]
        if (stages_found := _archived_accuracy_stages(output / group))
    }
    benchmark = config["benchmark"]
    has_perf = any(task["kind"] == "perf" for task in tasks(benchmark))
    archived_perf_groups = {
        group for group in config["groups"]
        if has_perf and (output / group / "aisbench-results.tar.gz").is_file()
    }
    if current_group is None and not summary.is_file() and not archived_accuracy and not archived_perf_groups:
        return
    summary_groups = set()
    if summary.is_file():
        with summary.open(encoding="utf-8-sig", newline="") as file:
            summary_groups.update(row["group"] for row in csv.DictReader(file))

    run_id = (output / "run-id").read_text().strip()
    fallback_accuracy = "accuracy" if benchmark.get("tasks") is None else None
    plan = {stage.id: stage for stage in stages(benchmark)} if "tasks" in benchmark else {}
    hosts = {f"{role}_host": config[role]["host"] for role in backend_roles(config)}
    model_path = next((config[role].get("model") for role in backend_roles(config) if config.get(role, {}).get("model")), None)
    model = pathlib.Path(model_path).name if isinstance(model_path, str) and model_path else config.get("served_model")
    model_label = {"model": str(model)} if model else {}
    site = config[client_role(config)]["host"].partition("-")[0]
    if site == "hidevlab":
        site = "Hidevlab"
    if current_group is not None and (meta_path := output / "memcache-meta-launch.json").is_file():
        meta = read_object(meta_path)
        metrics_port = (meta.get("ports") or {}).get("metrics")
        if meta.get("status") == "ready" and metrics_port and meta.get("host"):
            meta_key = hashlib.sha256(f"{output}/memcache".encode()).hexdigest()
            meta_endpoint = f"/memcache/{meta_key}"
            meta_address = IPv4Address(meta.get("address", "127.0.0.1"))
            routes[meta_endpoint] = _Scrape(
                meta_endpoint,
                partial(_remote_metrics, meta["host"], meta_address, int(metrics_port),
                        container=meta.get("container")),
                25,
                lambda output=output: active_group(output) is not None,
            )
            jobs["memcache"].append({"targets": [listener], "labels": {
                "site": site, "experiment": run_id, "group": current_group, **model_label, **hosts,
                "endpoint": meta_endpoint, "instance": meta["host"], "role": meta.get("role", "prefill"),
            }})
    for group in config["groups"]:
        group_dir = output / group
        live = group == current_group and (group_dir / "launch.json").is_file()
        group_archived_accuracy = archived_accuracy.get(group, ())
        has_group_perf_archive = group in archived_perf_groups
        if not live and group not in summary_groups and not group_archived_accuracy and not has_group_perf_archive:
            continue
        key = hashlib.sha256(f"{output}/{group}".encode()).hexdigest()
        labels = {"site": site, "experiment": run_id, "group": group, **model_label, **hosts}

        def active(group=group):
            return active_group(output) == group

        def target(job, endpoint, instance, *, labels=labels, **extra):
            jobs[job].append({"targets": [listener], "labels": {
                **labels, "endpoint": endpoint, "instance": instance, **extra,
            }})

        live_accuracy_stage = None
        if live:
            for role, node in launch_services(group_dir).items():
                if role == "proxy":
                    continue
                endpoint = f"/vllm/{key}/{role}"
                routes[endpoint] = _Scrape(endpoint, partial(_metrics, node), 55, active)
                target("vllm", endpoint, node["host"], role=role)
            accuracy_stage = _active_stage(group_dir, fallback_accuracy)
            if accuracy_stage and stage_kind(accuracy_stage) == "accuracy":
                spec = plan.get(accuracy_stage)
                total = None
                input_path = accuracy_input(group_dir, accuracy_stage)
                if input_path.is_file():
                    total = read_object(input_path).get("expected")
                else:
                    result = read_object(group_dir / "benchmark-results.json").get(accuracy_stage, {})
                    if (spec and spec.gpqa_dataset) or gpqa_result(result):
                        total = result.get("expected") or result.get("expected_questions")
                    elif spec is not None and spec.num_prompts is not None:
                        total = spec.num_prompts
                is_known_stage = (
                    total is not None
                    or spec is not None
                    or (group_dir / ".stage-metadata" / f"{accuracy_stage}.json").is_file()
                )
                if is_known_stage:
                    live_accuracy_stage = accuracy_stage
                    expected_total = int(total) if total is not None else None

                    def active_accuracy(stage=accuracy_stage, group_dir=group_dir, active=active):
                        return active() and _active_stage(group_dir, fallback_accuracy) == stage

                    endpoint = f"/aisbench/{key}" if accuracy_stage == "accuracy" else f"/aisbench/{key}/{accuracy_stage}"
                    routes[endpoint] = _Scrape(endpoint, partial(_progress, group_dir, expected_total, accuracy_stage),
                                                115, active_accuracy)
                    target("aisbench", endpoint, run_id, stage=accuracy_stage)
        for stage in group_archived_accuracy:
            if stage == live_accuracy_stage:
                continue
            endpoint = f"/aisbench-archived/{key}/{stage}"
            routes[endpoint] = _Scrape(endpoint, partial(_archived_accuracy, group_dir / "benchmark-results.json", stage), 120)
            target("aisbench", endpoint, run_id, stage=stage)
        current = _active_stage(group_dir, None) if live and has_perf else None
        live_perf = live and has_perf and (current is None or stage_kind(current) == "perf")
        if live_perf or group in summary_groups or has_group_perf_archive:
            endpoint = f"/aisbench-perf/{key}" + ("/live" if live_perf else "")
            routes[endpoint] = _Scrape(endpoint, partial(_performance_metrics, summary, group_dir,
                                                          active if live_perf else None),
                                       30 if live_perf else 120)
            target("aisbench_perf", endpoint, run_id)


def _register_npu(exporters: list[list[str]], listener: str, routes: dict[str, _Scrape]) -> list[dict]:
    targets = []
    for index, (host, address, port) in enumerate(exporters):
        endpoint = f"/npu/{index}"
        routes[endpoint] = _Scrape(host, partial(_remote_metrics, host, IPv4Address(address), int(port), timeout=30), 115)
        targets.append({"targets": [listener], "labels": {
            "endpoint": endpoint, "site": host.partition("-")[0], "instance": host,
        }})
    return targets


def _write_targets(directory: pathlib.Path, name: str, targets: list[dict]) -> None:
    destination = directory / f"{name}.json"
    staging = destination.with_suffix(".tmp")
    staging.write_text(json.dumps(targets, indent=2) + "\n", encoding="utf-8")
    staging.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="同一个 Prometheus 状态目录使用一个常驻 collector。")
    parser.add_argument("--bind", required=True, type=IPv4Address, help="WSL Docker bridge IPv4")
    parser.add_argument("--port", type=int, default=19120)
    parser.add_argument("--state-dir", type=pathlib.Path, default=state_dir(),
                        help="运行登记和 Prometheus file_sd 目录，默认读取 OBSERVABILITY_STATE_DIR")
    parser.add_argument("--npu", nargs=3, metavar=("HOST", "IPV4", "PORT"), default=[], action="append",
                        help="采集已存在的 NPU exporter，地址和端口在对应 SSH 宿主机上访问")
    args = parser.parse_args()
    listener = f"{args.bind}:{args.port}"
    try:
        if any(not 1 <= int(port) <= 65535 for _, _, port in args.npu):
            raise ValueError("--npu 端口必须介于 1 和 65535")
        history = historical_runs()
        npu_routes = {}
        npu_targets = _register_npu(args.npu, listener, npu_routes)
    except ValueError as error:
        parser.error(str(error))
    routes = dict(npu_routes)

    def refresh_once() -> None:
        updated_routes, updated_jobs = _register(history | registered_runs(args.state_dir), listener)
        for endpoint, scrape in updated_routes.items():
            routes.setdefault(endpoint, scrape)
        for job, targets in updated_jobs.items():
            if targets != current.get(job):
                _write_targets(args.state_dir, job, targets)
                current[job] = targets
        for endpoint in routes.keys() - updated_routes.keys() - npu_routes.keys():
            routes.pop(endpoint, None)

    current: dict[str, list[dict]] = {}
    with http.server.ThreadingHTTPServer((str(args.bind), args.port), _handler(routes)) as server:
        args.state_dir.mkdir(parents=True, exist_ok=True)
        _write_targets(args.state_dir, "npu", npu_targets)
        refresh_once()
        print(f"Serving read-only metrics on {listener}", flush=True)

        def refresh() -> None:
            while True:
                time.sleep(15)
                try:
                    refresh_once()
                except (OSError, ValueError) as error:
                    print(f"refresh: {error}", file=sys.stderr, flush=True)

        threading.Thread(target=refresh, daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
