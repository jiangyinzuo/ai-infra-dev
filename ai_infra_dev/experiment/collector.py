"""Auto-discover live P/D runs and expose real-time metrics to Prometheus.

Historical/completed experiment results are NOT re-scraped into Prometheus;
use ``experiment results`` (local DuckDB ledger) for cross-run history analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import math
import pathlib
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from ipaddress import IPv4Address
from typing import Any

from ai_infra_dev.aisbench.plan import perf_stage_parts, stage_kind, stages, tasks
from ai_infra_dev.aisbench.summary import stage_row as _live_perf_stage_row
from ai_infra_dev.common.remote import REPO_ROOT
from ai_infra_dev.common.yaml_compat import YAMLError
from ai_infra_dev.experiment.deployment import load_snapshot
from ai_infra_dev.experiment.orchestration.run_registry import (
    active_group,
    registered_runs,
    state_dir,
)
from ai_infra_dev.experiment.orchestration.run_source import accuracy_input, gpqa_result
from ai_infra_dev.experiment.records import launch_services, read_object
from ai_infra_dev.experiment.remote_process import on_host
from ai_infra_dev.experiment.topology import backend_roles, client_role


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
    return json.loads(_read(sys.executable, "-B", str(REPO_ROOT), "experiment", "status",
                            str(group_dir), "--mode", mode, *options, timeout=35))


def _prom_label(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _accuracy_score_value(metrics: Any) -> float | None:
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
    report = _status(group_dir, "accuracy", "--stage", stage)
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

    rows = []
    for ds_name, info in sorted(seen_datasets.items()):
        counts = {}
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


def _performance_summary(group: str, rows: Sequence[Mapping[str, Any]]) -> bytes:
    samples: dict[str, list[tuple[str, float]]] = {}
    loads: dict[str, bool] = {}

    for row in rows:
        if row.get("group") != group:
            continue
        raw_concurrency = row.get("concurrency")
        concurrency = "" if raw_concurrency is None else str(raw_concurrency)
        if concurrency and not concurrency.isdecimal():
            continue
        labels = f'concurrency="{concurrency}"'
        if task := row.get("task"):
            labels += f",task={json.dumps(str(task), ensure_ascii=False)}"
        if (stage := row.get("stage")) and (load := perf_stage_parts(str(stage))) and load[1] is None:
            labels += f",stage={json.dumps(str(stage), ensure_ascii=False)}"
        if labels in loads:
            continue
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


def _performance_metrics(group_dir: pathlib.Path) -> bytes:
    live_rows = _live_performance_rows(group_dir)
    completed = _performance_summary(group_dir.name, live_rows)
    try:
        return completed + _performance_progress(group_dir)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        if not live_rows:
            raise
        print(f"{group_dir}: {error}", file=sys.stderr, flush=True)
        return completed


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
    routes: dict[str, _Scrape] = {}
    jobs: dict[str, list[dict]] = {"vllm": [], "aisbench": [], "aisbench_perf": [], "memcache": []}
    for output in sorted(runs):
        try:
            _register_run(routes, jobs, listener, output)
        except (OSError, ValueError, TypeError, KeyError, YAMLError) as error:
            print(f"{output}: {error}", file=sys.stderr, flush=True)
    return routes, jobs


def _register_run(
    routes: dict[str, _Scrape],
    jobs: dict[str, list[dict]],
    listener: str,
    output: pathlib.Path,
) -> None:
    current_group = active_group(output)
    if current_group is None:
        return

    config = load_snapshot(output / "deployment.yaml")
    group_dir = output / current_group
    if current_group not in config["groups"]:
        return

    run_id = (output / "run-id").read_text().strip()
    benchmark = config["benchmark"]
    has_perf = any(task["kind"] == "perf" for task in tasks(benchmark))
    fallback_accuracy = "accuracy" if benchmark.get("tasks") is None else None
    plan = {stage.id: stage for stage in stages(benchmark)} if "tasks" in benchmark else {}
    hosts = {f"{role}_host": config[role]["host"] for role in backend_roles(config)}
    model_path = next((config[role].get("model") for role in backend_roles(config) if config.get(role, {}).get("model")), None)
    model = pathlib.Path(model_path).name if isinstance(model_path, str) and model_path else config.get("served_model")
    model_label = {"model": str(model)} if model else {}
    site = config[client_role(config)]["host"].partition("-")[0]
    if site == "hidevlab":
        site = "Hidevlab"

    if (meta_path := output / "memcache-meta-launch.json").is_file():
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

    if not (group_dir / "launch.json").is_file():
        return

    key = hashlib.sha256(f"{output}/{current_group}".encode()).hexdigest()
    labels = {"site": site, "experiment": run_id, "group": current_group, **model_label, **hosts}

    def active(group: str = current_group) -> bool:
        return active_group(output) == group

    def target(job: str, endpoint: str, instance: str, **extra: str) -> None:
        jobs[job].append({"targets": [listener], "labels": {
            **labels, "endpoint": endpoint, "instance": instance, **extra,
        }})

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
            expected_total = int(total) if total is not None else None

            def active_accuracy(stage: str = accuracy_stage) -> bool:
                return active() and _active_stage(group_dir, fallback_accuracy) == stage

            endpoint = f"/aisbench/{key}" if accuracy_stage == "accuracy" else f"/aisbench/{key}/{accuracy_stage}"
            routes[endpoint] = _Scrape(
                endpoint,
                partial(_progress, group_dir, expected_total, accuracy_stage),
                115,
                active_accuracy,
            )
            target("aisbench", endpoint, run_id, stage=accuracy_stage)

    current_stage = _active_stage(group_dir, None) if has_perf else None
    if has_perf and (current_stage is None or stage_kind(current_stage) == "perf"):
        endpoint = f"/aisbench-perf/{key}/live"
        routes[endpoint] = _Scrape(endpoint, partial(_performance_metrics, group_dir), 30, active)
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


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bind", required=True, type=IPv4Address, help="监听的 IPv4 地址（如 WSL Docker bridge IP）")
    parser.add_argument("--port", type=int, default=19120, help="监听端口，默认 19120")
    parser.add_argument("--state-dir", type=pathlib.Path, default=state_dir(),
                        help="运行登记和 Prometheus file_sd 目录，默认读取 OBSERVABILITY_STATE_DIR")
    parser.add_argument("--npu", nargs=3, metavar=("HOST", "IPV4", "PORT"), default=[], action="append",
                        help="采集已存在的 NPU exporter，地址和端口在对应 SSH 宿主机上访问")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    listener = f"{args.bind}:{args.port}"
    try:
        if any(not 1 <= int(port) <= 65535 for _, _, port in args.npu):
            raise ValueError("--npu 端口必须介于 1 和 65535")
        npu_routes: dict[str, _Scrape] = {}
        npu_targets = _register_npu(args.npu, listener, npu_routes)
    except ValueError as error:
        parser.error(str(error))
    routes = dict(npu_routes)

    def refresh_once() -> None:
        updated_routes, updated_jobs = _register(registered_runs(args.state_dir), listener)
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
        print(f"Serving live metrics on {listener}", flush=True)

        def refresh() -> None:
            while True:
                time.sleep(15)
                try:
                    refresh_once()
                except (OSError, ValueError) as error:
                    print(f"refresh: {error}", file=sys.stderr, flush=True)

        threading.Thread(target=refresh, daemon=True).start()
        server.serve_forever()
    return 0
