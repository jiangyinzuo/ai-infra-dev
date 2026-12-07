#!/usr/bin/env python3
"""Expose existing P/D, GPQA, and NPU metrics to a WSL Prometheus."""

import argparse
import csv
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

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_STATE = pathlib.Path.home() / "ai-infra-dev-runtime-data" / "observability"


def _read(*command: str, timeout: int = 5) -> bytes:
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=timeout, check=True).stdout


def _active_invocation(unit: str) -> str:
    properties = _read("systemctl", "--user", "show", "-p", "SubState", "-p", "InvocationID",
                       "--", unit).decode().splitlines()
    values = dict(line.split("=", 1) for line in properties if "=" in line)
    return values.get("InvocationID", "") if values.get("SubState") == "running" else ""


def _metrics(node: dict) -> bytes:
    argv = node["command"]
    address = IPv4Address(argv[argv.index("--host") + 1])
    port = int(argv[argv.index("--port") + 1])
    return _remote_metrics(node["host"], address, port)


def _remote_metrics(host: str, address: IPv4Address, port: int, *, timeout: int = 8) -> bytes:
    url = f"http://{address}:{port}/metrics"
    # 固定为 GET /metrics；慢速 exporter 可加大有界超时，不转发请求体。
    return _read(str(_ROOT / "ssh/ssh2"), "-T", "-oBatchMode=yes", "-oConnectTimeout=5",
                 f"jiangyinzuo@{host}",
                 shlex.join(["curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout - 3), url]),
                 timeout=timeout)


def _progress(unit: str, total: int) -> bytes:
    report = json.loads(_read(sys.executable, "-B", str(_ROOT / "code/dev"), "multi-machine-pd-experiment", "status",
                              "--unit", unit, "--mode", "accuracy", "--total", str(total), timeout=35))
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
    found = False
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("group") != group:
                    continue
                concurrency = row.get("concurrency", "")
                if not concurrency.isdecimal():
                    continue
                found = True
                for column, value in row.items():
                    if column in {"group", "concurrency"} or not value:
                        continue
                    if not re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", column):
                        raise ValueError(f"invalid AISBench summary column: {column!r}")
                    try:
                        number = float(value)
                    except ValueError:
                        continue
                    if math.isfinite(number):
                        samples.setdefault(f"aisbench_perf_{column}", []).append((concurrency, number))

    lines = ["# TYPE aisbench_perf_summary_available gauge", f"aisbench_perf_summary_available {int(found)}"]
    for metric, values in sorted(samples.items()):
        lines.append(f"# TYPE {metric} gauge")
        lines.extend(f'{metric}{{concurrency="{concurrency}"}} {value:.15g}'
                     for concurrency, value in values)
    return ("\n".join(lines) + "\n").encode()


def _performance_progress(unit: str, group: str) -> bytes:
    reports = json.loads(_read(sys.executable, "-B", str(_ROOT / "code/dev"), "multi-machine-pd-experiment", "status",
                               "--unit", unit, "--mode", "perf", timeout=35))
    if isinstance(reports, dict):
        reports = [reports]
    lines = ["# TYPE aisbench_perf_stage_info gauge", "# TYPE aisbench_perf_requests gauge",
             "# TYPE aisbench_perf_observed_timestamp_seconds gauge"]
    for report in reports:
        if report.get("group") != group:
            continue
        labels = {"stage": report.get("stage") or "", "concurrency": str(report.get("concurrency") or "")}
        context = ",".join(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in labels.items())
        status = json.dumps(report["status"], ensure_ascii=False)
        lines.append(f"aisbench_perf_stage_info{{{context},status={status}}} 1")
        for state in ("total", "completed", "successful", "failed", "posted", "received"):
            if (value := report.get(state)) is not None:
                lines.append(f'aisbench_perf_requests{{{context},state="{state}"}} {int(value)}')
        if timestamp := report.get("observed_at"):
            value = datetime.fromisoformat(timestamp).timestamp()
            lines.append(f"aisbench_perf_observed_timestamp_seconds{{{context}}} {value}")
    return ("\n".join(lines) + "\n").encode()


def _performance_metrics(unit: str, summary: pathlib.Path, group: str) -> bytes:
    return _performance_summary(summary, group) + _performance_progress(unit, group)


@dataclass
class _Scrape:
    name: str
    fetch: Callable[[], bytes]
    cooldown: int
    invocation: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    next_at: float = 0
    result: tuple[int, bytes] = (503, b"not collected\n")

    def read(self) -> tuple[int, bytes]:
        with self.lock:
            if self.invocation is not None and (not self.invocation or _active_invocation(self.name) != self.invocation):
                return 503, b"experiment invocation ended\n"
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
                except (OSError, subprocess.SubprocessError):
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


def _register(runs: list[list[str]], listener: str) -> tuple[dict[str, _Scrape], dict[str, list[dict]]]:
    routes = {}
    jobs = {"vllm": [], "aisbench": [], "aisbench_perf": []}
    for platform, unit, launch in runs:
        invocation = _active_invocation(unit)
        source = pathlib.Path(launch)
        paths = [source] if source.suffix == ".json" else sorted(source.glob("*/launch.json"))
        latest = max(paths, key=lambda path: path.stat().st_mtime_ns, default=None)
        for path in paths:
            index = len(jobs["aisbench_perf"]) + len(jobs["vllm"])
            _register_run(routes, jobs, listener, platform, unit, path, invocation if path == latest else "", index)
    return routes, jobs


def _register_run(routes, jobs, listener, platform, unit, path, invocation, index):
    nodes = json.loads(path.read_bytes())
    group = path.parent.name
    site = nodes[1]["host"].partition("-")[0]
    labels = {
        "platform": platform, "site": site, "experiment": unit.removesuffix(".service"), "group": group,
        "prefill_host": nodes[0]["host"], "decode_host": nodes[1]["host"],
    }
    run_root = path.parent.parent
    summary = run_root / "aisbench-performance-summary.csv"
    for role, node in zip(("prefill", "decode"), nodes[:2], strict=True):
        endpoint = f"/vllm/{index}/{role}"
        routes[endpoint] = _Scrape(unit, partial(_metrics, node), 55, invocation)
        jobs["vllm"].append({"targets": [listener], "labels": {
            **labels, "endpoint": endpoint, "role": role, "instance": node["host"],
        }})

    deployment = run_root / "deployment.yaml"
    performance_enabled = summary.is_file()
    if deployment.is_file():
        import yaml

        benchmark = (yaml.safe_load(deployment.read_bytes()) or {}).get("benchmark", {})
        performance_enabled |= bool(benchmark.get("perf_config") and benchmark.get("perf_concurrency"))
    if performance_enabled:
        endpoint = f"/aisbench-perf/{index}"
        routes[endpoint] = _Scrape(
            f"performance {unit}", partial(_performance_metrics, unit, summary, group), 30,
        )
        jobs["aisbench_perf"].append({"targets": [listener], "labels": {
            **labels, "endpoint": endpoint, "instance": labels["experiment"],
        }})

    if not invocation:
        return
    gpqa = path.with_name("gpqa-input.json")
    if not gpqa.exists():
        return  # 仅部署 vLLM 或做性能测量，不注册 GPQA 目标。
    total = int(json.loads(gpqa.read_bytes())["expected"])
    endpoint = f"/aisbench/{index}"
    routes[endpoint] = _Scrape(unit, partial(_progress, unit, total), 115, invocation)
    jobs["aisbench"].append({"targets": [listener], "labels": {
        **labels, "endpoint": endpoint, "instance": labels["experiment"],
    }})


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True, type=IPv4Address, help="WSL Docker bridge IPv4")
    parser.add_argument("--port", type=int, default=19120)
    parser.add_argument("--state-dir", type=pathlib.Path, default=_STATE)
    parser.add_argument("--target-suffix", default="", help="为独立采集实例另写发现文件，不覆盖已有实验")
    parser.add_argument("--run", nargs=3, metavar=("PLATFORM", "UNIT", "RUN_PATH"), default=[], action="append",
                        help="运行的 launch.json 或输出根目录；目录下的新实验组会自动接入")
    parser.add_argument("--npu", nargs=3, metavar=("HOST", "IPV4", "PORT"), default=[], action="append",
                        help="采集已存在的 NPU exporter，地址和端口在对应 SSH 宿主机上访问")
    args = parser.parse_args()
    if not (args.run or args.npu):
        parser.error("至少指定一个 --run 或 --npu 目标")
    if args.target_suffix and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.target_suffix):
        parser.error("--target-suffix 只允许字母、数字、下划线和连字符")
    suffix = f"-{args.target_suffix}" if args.target_suffix else ""
    listener = f"{args.bind}:{args.port}"
    try:
        if any(not 1 <= int(port) <= 65535 for _, _, port in args.npu):
            raise ValueError("--npu 端口必须介于 1 和 65535")
        routes, jobs = _register(args.run, listener) if args.run else ({}, {})
        run_endpoints = set(routes)
        if args.npu:
            jobs["npu"] = _register_npu(args.npu, listener, routes)
    except ValueError as error:
        parser.error(str(error))
    with http.server.ThreadingHTTPServer((str(args.bind), args.port), _handler(routes)) as server:
        args.state_dir.mkdir(parents=True, exist_ok=True)
        for job, targets in jobs.items():
            _write_targets(args.state_dir, f"{job}{suffix}", targets)
        print(f"Serving {len(routes)} read-only metrics routes on {args.bind}:{args.port}", flush=True)
        if args.run:
            def refresh() -> None:
                current = jobs
                invocations = {path: routes[path].invocation for path in run_endpoints}
                while True:
                    time.sleep(15)
                    try:
                        updated_routes, updated_jobs = _register(args.run, listener)
                        updated_invocations = {path: scrape.invocation for path, scrape in updated_routes.items()}
                        if updated_jobs == {key: current[key] for key in updated_jobs} and updated_invocations == invocations:
                            continue
                        routes.update(updated_routes)
                        for path in set(invocations) - set(updated_routes):
                            routes.pop(path, None)
                        for job, targets in updated_jobs.items():
                            _write_targets(args.state_dir, f"{job}{suffix}", targets)
                        current, invocations = updated_jobs, updated_invocations
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        print(f"refresh: {error}", file=sys.stderr, flush=True)
            threading.Thread(target=refresh, daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
