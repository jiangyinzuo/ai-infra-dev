"""Record observed service startup and native vLLM loading times."""

import json
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_LOAD_TIMINGS = (
    ("checkpoint_weights", re.compile(rb"Loading weights took (\d+(?:\.\d+)?) seconds\b")),
    ("model_load", re.compile(rb"Model loading took \d+(?:\.\d+)? GiB memory and (\d+(?:\.\d+)?) seconds\b")),
)
_WORKER = re.compile(rb"\bWorker((?:_[A-Z]+\d+)+)\b")
_RANK = re.compile(rb"_([A-Z]+)(\d+)")


def _load_timings(log: Path, start: int) -> list[dict] | None:
    try:
        source = log.open("rb")
    except FileNotFoundError:
        return None
    with source:
        remaining = source.seek(0, 2) - start
        source.seek(start)
        samples = []
        while remaining > 0 and (line := source.readline(remaining)):
            remaining -= len(line)
            for kind, pattern in _LOAD_TIMINGS:
                if match := pattern.search(line):
                    worker = _WORKER.search(line)
                    ranks = ({name.decode().lower(): int(rank) for name, rank in _RANK.findall(worker[1])}
                             if worker else {})
                    samples.append({
                        "kind": kind, "seconds": float(match[1]), "ranks": ranks,
                        "line": line.rstrip(b"\r\n").decode("utf-8", errors="replace"),
                    })
        return samples


@dataclass
class _ServiceTiming:
    log: Path
    reused: bool | None = None
    launch_offset_seconds: float | None = None
    ready_offset_seconds: float | None = None
    log_start_byte: int | None = None

    def result(self) -> dict:
        launched, ready = self.launch_offset_seconds, self.ready_offset_seconds
        start = self.log_start_byte
        samples = _load_timings(self.log, start) if start is not None else None
        return {
            "reused": self.reused,
            "launch_offset_seconds": launched,
            "ready_offset_seconds": ready,
            "launch_to_ready_seconds": ready - launched if ready is not None and launched is not None else None,
            "log": {"path": self.log.name, "start_byte": start} if samples is not None else None,
            "load_samples": samples or [],
        }


class StartupTiming:
    """Record elapsed local time through the first successful group health checks."""

    def __init__(self, logs: Path, service_logs: dict[str, Path], *, parallel_start: bool):
        self.logs = logs
        self.services = {role: _ServiceTiming(path) for role, path in service_logs.items()}
        self.parallel_start = parallel_start

    def __enter__(self):
        self.started = time.monotonic()
        self.started_at = datetime.now(UTC).isoformat()
        return self

    def launch(self, role: str) -> None:
        service = self.services[role]
        try:
            start = service.log.stat().st_size
        except FileNotFoundError:
            start = 0
        service.log_start_byte = start
        service.launch_offset_seconds = time.monotonic() - self.started

    def ready(self, role: str, observed: float) -> None:
        self.services[role].ready_offset_seconds = observed - self.started

    def __exit__(self, exc_type, exc, traceback) -> None:
        elapsed = time.monotonic() - self.started
        finished_at = datetime.now(UTC).isoformat()
        status = "interrupted" if exc_type is KeyboardInterrupt else "failed" if exc_type else "ready"
        result = {
            "status": status,
            "clock": "local_monotonic",
            "scope": "service_inspection_to_group_health",
            "started_at": self.started_at,
            "finished_at": finished_at,
            "elapsed_seconds": elapsed,
            "parallel_start": self.parallel_start,
            "services": {role: timing.result() for role, timing in self.services.items()},
        }
        with tempfile.NamedTemporaryFile(dir=self.logs, mode="w", encoding="utf-8", delete=False) as output:
            temporary = Path(output.name)
            try:
                json.dump(result, output, indent=2)
                output.write("\n")
                output.close()
                temporary.replace(self.logs / "startup.json")
            finally:
                temporary.unlink(missing_ok=True)
