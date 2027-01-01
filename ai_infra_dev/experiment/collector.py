"""Auto-discover live P/D runs and expose real-time metrics to Prometheus.

Historical/completed experiment results are NOT re-scraped into Prometheus;
use ``experiment results`` (local DuckDB ledger) for cross-run history analysis.
Imports ``prometheus_client`` lazily so remote pure-stdlib controllers never
require third-party packages.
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

from ai_infra_dev.aisbench.plan import perf_stage_parts, stage_kind, tasks
from ai_infra_dev.aisbench.summary import stage_row as _live_perf_stage_row
from ai_infra_dev.common.remote import REPO_ROOT
from ai_infra_dev.common.yaml_compat import YAMLError
from ai_infra_dev.experiment.deployment import load_snapshot
from ai_infra_dev.experiment.orchestration.run_registry import (
    active_group,
    registered_runs,
    state_dir,
)
from ai_infra_dev.experiment.records import launch_services, read_object
from ai_infra_dev.experiment.remote_process import on_host
from ai_infra_dev.experiment.topology import backend_roles, client_role


class _Gauges:
    """Collect gauge samples and serialize via official prometheus_client."""

    def __init__(self) -> None:
        self._samples: dict[str, list[tuple[dict[str, str], float]]] = {}

    def add(self, name: str, value: float | int, labels: Mapping[str, str] | None = None, **extra: str) -> None:
        merged = {**(labels or {}), **extra}
        self._samples.setdefault(name, []).append((merged, float(value)))

    def encode(self) -> bytes:
        if not self._samples:
            return b""
        try:
            from prometheus_client import CollectorRegistry, generate_latest
            from prometheus_client.metrics_core import Metric
        except ImportError as error:
            raise RuntimeError(
                "未安装 prometheus_client。请在 WSL 控制端执行：sudo apt install python3-prometheus-client"
            ) from error

        families = []
        for name, entries in self._samples.items():
            family = Metric(name, "", "gauge")
            for labels, value in entries:
                family.add_sample(name, labels, value)
            families.append(family)

        class _StaticCollector:
            def collect(self):
                return iter(families)

        registry = CollectorRegistry(auto_describe=False)
        registry.register(_StaticCollector())
        return generate_latest(registry)


def _read(*command: str, timeout: int = 5) -> bytes:
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=timeout, check=True).stdout


def _metrics(node: Mapping[str, Any]) -> bytes:
    return _remote_metrics(
        node["host"], IPv4Address(node["address"]), int(node["port"]), container=node.get("container")
    )


def _remote_metrics(host: str, address: IPv4Address, port: int, *, timeout: int = 8, container: str | None = None) -> bytes:
    url = f"http://{address}:{port}/metrics"
    # 固定为 GET /metrics；慢速 exporter 可加大有界超时，不转发请求体。
    command = ["curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout - 3), url]
    if container is not None:
        command = ["docker", "exec", "--", container, *command]
    return _read(*on_host(host, *command), timeout=timeout)


def _status(group_dir: pathlib.Path, mode: str, *options: str) -> dict[str, Any]:
    return json.loads(_read(sys.executable, "-B", str(REPO_ROOT), "experiment", "status",
                            str(group_dir), "--mode", mode, *options, timeout=35))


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


def _add_accuracy_samples(
    gauges: _Gauges,
    dataset: str,
    *,
    counts: Mapping[str, int] | None = None,
    accuracy: float | None = None,
    anomalies: Mapping[str, int] | None = None,
    output_tokens: Mapping[str, float | int] | None = None,
    observed_at: str | None = None,
) -> None:
    for state, value in (counts or {}).items():
        gauges.add("aisbench_accuracy_questions", int(value), dataset=dataset, state=state)
    if accuracy is not None:
        gauges.add("aisbench_accuracy_percent", accuracy, dataset=dataset)
    for kind, value in (anomalies or {}).items():
        gauges.add("aisbench_accuracy_anomalies", int(value), dataset=dataset, kind=kind)
    for stat, value in (output_tokens or {}).items():
        if type(value) in (int, float) and math.isfinite(value):
            gauges.add("aisbench_accuracy_output_tokens", value, dataset=dataset, stat=stat)
    if observed_at:
        gauges.add("aisbench_accuracy_observed_timestamp_seconds",
                   datetime.fromisoformat(observed_at).timestamp(), dataset=dataset)


def _progress(group_dir: pathlib.Path, stage: str) -> bytes:
    report = _status(group_dir, "accuracy", "--stage", stage)
    gauges = _Gauges()
    observed_at = report.get("observed_at")
    if "correct" in report:
        counts = {
            state: int(report[state])
            for state in ("total", "completed", "successful", "correct", "failed")
            if report.get(state) is not None
        }
        accuracy = report.get("accuracy_percent")
        integrity_info = report.get("integrity") or {}
        _add_accuracy_samples(
            gauges, "GPQA_diamond", counts=counts,
            accuracy=float(accuracy) if accuracy is not None else None,
            anomalies=integrity_info.get("counts"),
            output_tokens=integrity_info.get("output_tokens"),
            observed_at=observed_at,
        )
        return gauges.encode()

    datasets = {name: dict(info) for name, info in (report.get("datasets") or {}).items()}
    for key, metrics in (report.get("scores") or {}).items():
        datasets.setdefault(key.rsplit("/", 1)[-1], {})["scores"] = metrics
    if not datasets:
        datasets[stage.removeprefix("accuracy-") if stage.startswith("accuracy-") else stage] = {}

    expected = report.get("total")
    for ds_name, info in sorted(datasets.items()):
        counts: dict[str, int] = {"total": int(expected)} if expected is not None else {}
        for state in ("completed", "successful", "failed"):
            if info.get(state) is not None:
                counts[state] = int(info[state])
        accuracy = _accuracy_score_value(info.get("scores"))
        if accuracy is not None and 0 <= accuracy <= 100 and (denom := counts.get("completed") or counts.get("total")):
            counts["correct"] = round(accuracy * denom / 100)
        integrity_info = info.get("integrity") or {}
        _add_accuracy_samples(
            gauges, ds_name, counts=counts or None, accuracy=accuracy,
            anomalies=integrity_info.get("counts"),
            output_tokens=integrity_info.get("output_tokens"),
            observed_at=observed_at,
        )
    return gauges.encode()


def _live_performance_rows(group_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Read already-completed performance stages for a live group from local AISBench work dirs."""
    metadata_dir = group_dir / ".stage-metadata"
    if not metadata_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(metadata_dir.glob("perf*.json")):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            work_dir = metadata.get("work_dir")
            if isinstance(work_dir, str) and work_dir:
                if row := _live_perf_stage_row(group_dir.name, pathlib.Path(work_dir)):
                    rows.append(row)
        except (OSError, ValueError):
            continue
    return rows


def _add_performance_summary(gauges: _Gauges, group: str, rows: Sequence[Mapping[str, Any]]) -> None:
    loads: dict[tuple[tuple[str, str], ...], bool] = {}
    metric_entries: dict[str, list[tuple[dict[str, str], float]]] = {}

    for row in rows:
        if row.get("group") != group:
            continue
        raw_concurrency = row.get("concurrency")
        concurrency = "" if raw_concurrency is None else str(raw_concurrency)
        if concurrency and not concurrency.isdecimal():
            continue
        labels: dict[str, str] = {"concurrency": concurrency}
        if task := row.get("task"):
            labels["task"] = str(task)
        if (stage := row.get("stage")) and (load := perf_stage_parts(str(stage))) and load[1] is None:
            labels["stage"] = str(stage)
        label_key = tuple(sorted(labels.items()))
        if label_key in loads:
            continue
        loads[label_key] = False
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
                metric_entries.setdefault(f"aisbench_perf_{column}", []).append((labels, number))
                loads[label_key] = True

    gauges.add("aisbench_perf_summary_available", int(bool(loads)))
    for label_key, available in loads.items():
        gauges.add("aisbench_perf_summary_load_available", int(available), dict(label_key))
    for metric, entries in sorted(metric_entries.items()):
        for labels, number in entries:
            gauges.add(metric, number, labels)


def _performance_summary(group: str, rows: Sequence[Mapping[str, Any]]) -> bytes:
    gauges = _Gauges()
    _add_performance_summary(gauges, group, rows)
    return gauges.encode()


def _add_performance_progress(gauges: _Gauges, group_dir: pathlib.Path) -> None:
    report = _status(group_dir, "perf")
    base = {"stage": str(report.get("stage") or ""), "concurrency": str(report.get("concurrency") or "")}
    gauges.add("aisbench_perf_stage_info", 1, base, status=str(report["status"]))
    for state in ("total", "completed", "successful", "failed", "posted", "received"):
        if (value := report.get(state)) is not None:
            gauges.add("aisbench_perf_requests", int(value), base, state=state)
    if timestamp := report.get("observed_at"):
        gauges.add("aisbench_perf_observed_timestamp_seconds",
                   datetime.fromisoformat(timestamp).timestamp(), base)


def _active_stage(group_dir: pathlib.Path) -> str | None:
    try:
        return (group_dir / ".active-stage").read_text(encoding="utf-8").strip() or None
    except FileNotFoundError:
        return None


def _performance_metrics(group_dir: pathlib.Path) -> bytes:
    live_rows = _live_performance_rows(group_dir)
    gauges = _Gauges()
    _add_performance_summary(gauges, group_dir.name, live_rows)
    try:
        _add_performance_progress(gauges, group_dir)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        if not live_rows:
            raise
        print(f"{group_dir}: {error}", file=sys.stderr, flush=True)
    return gauges.encode()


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

    run_id = (output / "run-id").read_text(encoding="utf-8").strip()
    has_perf = any(task["kind"] == "perf" for task in tasks(config["benchmark"]))
    hosts = {f"{role}_host": config[role]["host"] for role in backend_roles(config)}
    model_path = next((config[role].get("model") for role in backend_roles(config) if config.get(role, {}).get("model")), None)
    model = pathlib.Path(model_path).name if isinstance(model_path, str) and model_path else config.get("served_model")
    model_label = {"model": str(model)} if model else {}
    site = config[client_role(config)]["host"].partition("-")[0]
    # Keep "Hidevlab" casing aligned with static observability/targets/{vllm,node}.json.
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

    current_stage = _active_stage(group_dir)
    if current_stage and stage_kind(current_stage) == "accuracy":
        def active_accuracy(stage: str = current_stage) -> bool:
            return active() and _active_stage(group_dir) == stage

        endpoint = f"/aisbench/{key}" if current_stage == "accuracy" else f"/aisbench/{key}/{current_stage}"
        routes[endpoint] = _Scrape(endpoint, partial(_progress, group_dir, current_stage), 115, active_accuracy)
        target("aisbench", endpoint, run_id, stage=current_stage)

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
