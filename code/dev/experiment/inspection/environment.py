"""Collect reproducibility evidence on a remote host and inside its selected container."""

from __future__ import annotations

import base64
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from .. import remote_process
from ai_infra_dev.common import machine_probe


class ProbeTarget(Protocol):
    @property
    def host(self) -> str: ...
    @property
    def container(self) -> str: ...
    @property
    def python(self) -> Path | None: ...
    @property
    def worktree(self) -> Path | None: ...
    @property
    def core(self) -> Path | None: ...
    @property
    def environment(self) -> dict[str, str]: ...


def _run_probe(transport: list[str], source: bytes, section: str) -> dict[str, Any]:
    try:
        result = subprocess.run(transport, input=source, capture_output=True, timeout=45, check=False)
    except subprocess.TimeoutExpired:
        return {"error": f"{section} probe timed out"}
    except OSError:
        return {"error": f"{section} transport failed"}
    if result.returncode != 0:
        return {"error": f"{section} probe failed"}
    try:
        return json.loads(result.stdout)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {"error": f"{section} probe returned invalid data"}


def capture_environment(service: ProbeTarget, model: str | None = None, config_paths: tuple[str, ...] = ()) -> dict[str, Any]:
    """Record evidence for the configured interpreter and retain the reason for a fallback probe."""
    source = Path(__file__).with_name("probe.py").read_bytes()
    machine_source = base64.b64encode(Path(machine_probe.__file__).read_bytes()).decode("ascii")
    timestamp = datetime.now(UTC).isoformat()
    host_result = _run_probe(remote_process.on_host(
        service.host, "env", "INSPECT_MODE=host", f"INSPECT_CONTAINER={service.container}",
        f"INSPECT_MACHINE_PROBE={machine_source}", "python3", "-",
    ), source, "host")
    host = {"identifier": service.host, **(host_result.get("host") or {})}
    docker = host_result.get("docker") or {}
    if "error" in host_result:
        host["error"] = host_result["error"]
        docker["errors"] = ["host probe unavailable"]

    environment = {
        "INSPECT_MODE": "container", "INSPECT_MODEL": model or "", "INSPECT_WORKTREE": str(service.worktree or ""),
        "INSPECT_CORE": str(service.core or ""), "INSPECT_CONFIG_PATHS": json.dumps(config_paths),
        **{k: service.environment[k] for k in ("CANN_VERSION", "ASCEND_VERSION") if k in service.environment},
    }
    env_args = [f"{key}={value}" for key, value in environment.items()]

    def probe(interpreter: str, name: str) -> dict[str, Any]:
        transport = remote_process.in_container(service.host, service.container, "env", *env_args,
                                                interpreter, "-", attach_stdin=True)
        return _run_probe(transport, source, name)

    python = str(service.python) if service.python else None
    result = probe(python, "selected Python") if python else {"error": "service.python is not set"}
    container = {
        "identifier": service.container, "docker": docker, "facts": {}, "fallback_python": None,
        "selected_python": {"path": python, "available": "error" not in result if python else None,
                            "error": result.get("error")},
    }
    if "error" in result and python != "python3":
        result = probe("python3", "fallback Python")
        container["fallback_python"] = {"path": (result.get("facts") or {}).get("python", "python3"),
                                        "available": "error" not in result, "error": result.get("error")}
    report = {"timestamp": timestamp, "host": host, "container": container, "errors": []}
    if "error" in result:
        container["probe_error"] = result["error"]
    else:
        container["facts"] = result["facts"]
        report.update({key: result[key] for key in ("software", "git", "cann", "model", "configs")})
    if "error" in host_result or "error" in result:
        report["errors"].append("one or more environment probes failed; see section errors")
    return report
