#!/usr/bin/env python3
"""Expose existing P/D metrics and AISBench GPQA progress to a WSL Prometheus."""

import argparse
import http.server
import json
import pathlib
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
    url = f"http://{address}:{port}/metrics"
    # 固定为 GET /metrics；监听端不转发用户提供的 URL 或请求体。
    return _read(str(_ROOT / "ssh/ssh2"), "-T", "-oBatchMode=yes", "-oConnectTimeout=5",
                 f"jiangyinzuo@{node['host']}",
                 shlex.join(["curl", "--noproxy", "*", "-fsS", "--max-time", "3", url]), timeout=8)


def _progress(unit: str, total: int) -> bytes:
    report = json.loads(_read(sys.executable, "-B", str(_ROOT / "code/dev"), "aisbench", "progress",
                              "--unit", unit, "--total", str(total), timeout=35))
    states = ("total", "completed", "successful", "correct", "failed")
    rows = ["# TYPE aisbench_gpqa_questions gauge"]
    rows.extend(f'aisbench_gpqa_questions{{state="{state}"}} {int(report[state])}' for state in states)
    if (accuracy := report["accuracy_percent"]) is not None:
        rows += ["# TYPE aisbench_gpqa_accuracy_percent gauge", f"aisbench_gpqa_accuracy_percent {float(accuracy)}"]
    if timestamp := report["observed_at"]:
        rows += ["# TYPE aisbench_gpqa_prediction_timestamp_seconds gauge",
                 f"aisbench_gpqa_prediction_timestamp_seconds {datetime.fromisoformat(timestamp).timestamp()}"]
    return ("\n".join(rows) + "\n").encode()


@dataclass
class _Scrape:
    unit: str
    invocation: str
    fetch: Callable[[], bytes]
    cooldown: int
    lock: threading.Lock = field(default_factory=threading.Lock)
    next_at: float = 0
    result: tuple[int, bytes] = (503, b"not collected\n")

    def read(self) -> tuple[int, bytes]:
        with self.lock:
            if _active_invocation(self.unit) != self.invocation:
                return 503, b"experiment invocation ended\n"
            now = time.monotonic()
            if now >= self.next_at:
                self.next_at = now + self.cooldown
                try:
                    self.result = 200, self.fetch()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    print(f"{self.unit}: {error}", file=sys.stderr, flush=True)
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
    jobs = {"vllm": [], "aisbench": []}
    for index, (platform, unit, launch) in enumerate(runs):
        if not (invocation := _active_invocation(unit)):
            raise ValueError(f"experiment is not running: {unit}")
        path = pathlib.Path(launch)
        nodes = json.loads(path.read_bytes())
        total = int(json.loads(path.with_name("gpqa-input.json").read_bytes())["expected"])
        group = path.parent.name
        labels = {"platform": platform, "experiment": unit.removesuffix(".service"), "group": group}
        for role, node in zip(("prefill", "decode"), nodes[:2], strict=True):
            endpoint = f"/vllm/{index}/{role}"
            routes[endpoint] = _Scrape(unit, invocation, partial(_metrics, node), 55)
            jobs["vllm"].append({"targets": [listener], "labels": {
                **labels, "endpoint": endpoint, "role": role, "instance": node["host"],
            }})
        endpoint = f"/aisbench/{index}"
        routes[endpoint] = _Scrape(unit, invocation, partial(_progress, unit, total), 115)
        jobs["aisbench"].append({"targets": [listener], "labels": {
            **labels, "endpoint": endpoint, "instance": labels["experiment"],
        }})
    return routes, jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True, type=IPv4Address, help="WSL Docker bridge IPv4")
    parser.add_argument("--port", type=int, default=19120)
    parser.add_argument("--state-dir", type=pathlib.Path, default=_STATE)
    parser.add_argument("--run", nargs=3, metavar=("PLATFORM", "UNIT", "LAUNCH_JSON"), required=True, action="append")
    args = parser.parse_args()
    routes, jobs = _register(args.run, f"{args.bind}:{args.port}")
    with http.server.ThreadingHTTPServer((str(args.bind), args.port), _handler(routes)) as server:
        args.state_dir.mkdir(parents=True, exist_ok=True)
        for job, targets in jobs.items():
            destination = args.state_dir / f"{job}.json"
            staging = destination.with_suffix(".tmp")
            staging.write_text(json.dumps(targets, indent=2) + "\n", encoding="utf-8")
            staging.replace(destination)
        print(f"Serving {len(routes)} read-only metrics routes on {args.bind}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
