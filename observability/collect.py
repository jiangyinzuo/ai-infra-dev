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
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from ipaddress import IPv4Address

from yaml import YAMLError

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "code/dev"))

from aisbench.plan import perf_stage_parts, stage_kind, stages, tasks
from experiment.orchestration.deadline import controller_state
from experiment.orchestration.run_registry import (
    historical_runs,
    registered_runs,
    state_dir,
)
from experiment.orchestration.run_source import accuracy_input, gpqa_result, read_object


def _read(*command: str, timeout: int = 5) -> bytes:
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=timeout, check=True).stdout


def _metrics(node: dict) -> bytes:
    argv = node["command"]
    address = IPv4Address(argv[argv.index("--host") + 1])
    port = int(argv[argv.index("--port") + 1])
    return _remote_metrics(node["host"], address, port, container=node.get("container"))


def _remote_metrics(host: str, address: IPv4Address, port: int, *, timeout: int = 8, container: str | None = None) -> bytes:
    url = f"http://{address}:{port}/metrics"
    # 固定为 GET /metrics；慢速 exporter 可加大有界超时，不转发请求体。
    command = ["curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout - 3), url]
    if container is not None:
        command = ["docker", "exec", "--", container, *command]
    return _read(str(_ROOT / "ssh/ssh2"), "-T", "-oBatchMode=yes", "-oConnectTimeout=5",
                 f"jiangyinzuo@{host}",
                 shlex.join(command),
                 timeout=timeout)


def _status(group_dir: pathlib.Path, mode: str, *options: str) -> dict:
    return json.loads(_read(sys.executable, "-B", str(_ROOT / "code/dev"), "experiment", "status",
                            str(group_dir), "--mode", mode, *options, timeout=35))


def _progress(group_dir: pathlib.Path, total: int, stage: str) -> bytes:
    report = _status(group_dir, "accuracy", "--total", str(total), "--stage", stage)
    states = ("total", "completed", "successful", "correct", "failed")
    rows = ["# TYPE aisbench_gpqa_questions gauge"]
    rows.extend(f'aisbench_gpqa_questions{{state="{state}"}} {int(report[state])}' for state in states)
    if (accuracy := report["accuracy_percent"]) is not None:
        rows += ["# TYPE aisbench_gpqa_accuracy_percent gauge", f"aisbench_gpqa_accuracy_percent {float(accuracy)}"]
    if timestamp := report["observed_at"]:
        rows += ["# TYPE aisbench_gpqa_prediction_timestamp_seconds gauge",
                 f"aisbench_gpqa_prediction_timestamp_seconds {datetime.fromisoformat(timestamp).timestamp()}"]
    return ("\n".join(rows) + "\n").encode()


def _performance_summary(path: pathlib.Path, group: str) -> bytes:
    samples: dict[str, list[tuple[str, float]]] = {}
    loads: dict[str, bool] = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("group") != group:
                    continue
                concurrency = row.get("concurrency") or ""
                if concurrency and not concurrency.isdecimal():
                    continue
                labels = f'concurrency="{concurrency}"'
                if task := row.get("task"):
                    labels += f",task={json.dumps(task, ensure_ascii=False)}"
                if (stage := row.get("stage")) and (load := perf_stage_parts(stage)) and load[1] is None:
                    labels += f",stage={json.dumps(stage, ensure_ascii=False)}"
                loads[labels] = False
                for column, value in row.items():
                    if column in {"group", "task", "concurrency", "stage"} or not value:
                        continue
                    if not re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", column):
                        raise ValueError(f"invalid AISBench summary column: {column!r}")
                    try:
                        number = float(value)
                    except ValueError:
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


def _active_group(output: pathlib.Path) -> str | None:
    if controller_state(output) == "running":
        try:
            return (output / ".active-group").readlink().name
        except FileNotFoundError:
            pass
    return None


def _active_stage(group_dir: pathlib.Path, fallback: str | None) -> str | None:
    try:
        return (group_dir / ".active-stage").read_text().strip()
    except FileNotFoundError:
        return fallback


def _performance_metrics(summary: pathlib.Path, group_dir: pathlib.Path, active: Callable[[], bool] | None) -> bytes:
    archived = _performance_summary(summary, group_dir.name)
    if active is not None and active():
        try:
            return archived + _performance_progress(group_dir)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if not summary.is_file():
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
    jobs = {"vllm": [], "aisbench": [], "aisbench_perf": []}
    for output in sorted(runs):
        try:
            _register_run(routes, jobs, listener, output)
        except (OSError, ValueError, TypeError, KeyError, YAMLError) as error:
            print(f"{output}: {error}", file=sys.stderr, flush=True)
    return routes, jobs


def _register_run(routes, jobs, listener, output):
    summary = output / "aisbench-performance-summary.csv"
    active_group = _active_group(output)
    if active_group is None and not summary.is_file():
        return
    summary_groups = set()
    if summary.is_file():
        with summary.open(encoding="utf-8-sig", newline="") as file:
            summary_groups.update(row["group"] for row in csv.DictReader(file))
    from experiment.deployment import load_snapshot
    from experiment.launch_record import launch_services
    from experiment.topology import backend_roles, client_role

    run_id = (output / "run-id").read_text().strip()
    config = load_snapshot(output / "deployment.yaml")
    benchmark = config["benchmark"]
    has_perf = any(task["kind"] == "perf" for task in tasks(benchmark))
    fallback_accuracy = "accuracy" if benchmark.get("tasks") is None else None
    plan = {stage.id: stage for stage in stages(benchmark)} if "tasks" in benchmark else {}
    hosts = {f"{role}_host": config[role]["host"] for role in backend_roles(config)}
    site = config[client_role(config)]["host"].partition("-")[0]
    for group in config["groups"]:
        group_dir = output / group
        live = group == active_group and (group_dir / "launch.json").is_file()
        if not live and group not in summary_groups:
            continue
        key = hashlib.sha256(f"{output}/{group}".encode()).hexdigest()
        labels = {"site": site, "experiment": run_id, "group": group, **hosts}

        def active(group=group):
            return _active_group(output) == group

        def target(job, endpoint, instance, *, labels=labels, **extra):
            jobs[job].append({"targets": [listener], "labels": {
                **labels, "endpoint": endpoint, "instance": instance, **extra,
            }})

        if live:
            for role, node in launch_services(group_dir).items():
                if role == "proxy":
                    continue
                endpoint = f"/vllm/{key}/{role}"
                routes[endpoint] = _Scrape(endpoint, partial(_metrics, node), 55, active)
                target("vllm", endpoint, node["host"], role=role)
            accuracy_stage = _active_stage(group_dir, fallback_accuracy)
            total = None
            if accuracy_stage and stage_kind(accuracy_stage) == "accuracy":
                spec = plan.get(accuracy_stage)
                input_path = accuracy_input(group_dir, accuracy_stage)
                if input_path.is_file():
                    total = read_object(input_path).get("expected")
                else:
                    result = read_object(group_dir / "benchmark-results.json").get(accuracy_stage, {})
                    if (spec and spec.gpqa_dataset) or gpqa_result(result):
                        total = result.get("expected") or result.get("expected_questions")
            if total is not None:
                total = int(total)

                def active_accuracy(stage=accuracy_stage, group_dir=group_dir, active=active):
                    return active() and _active_stage(group_dir, fallback_accuracy) == stage

                endpoint = f"/aisbench/{key}" if accuracy_stage == "accuracy" else f"/aisbench/{key}/{accuracy_stage}"
                routes[endpoint] = _Scrape(endpoint, partial(_progress, group_dir, total, accuracy_stage),
                                            115, active_accuracy)
                target("aisbench", endpoint, run_id, stage=accuracy_stage)
        current = _active_stage(group_dir, None) if live and has_perf else None
        live_perf = live and has_perf and (current is None or stage_kind(current) == "perf")
        if live_perf or group in summary_groups:
            endpoint = f"/aisbench-perf/{key}" + ("/live" if live_perf else "")
            routes[endpoint] = _Scrape(endpoint, partial(_performance_metrics, summary, group_dir,
                                                          active if live_perf else None), 30)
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
