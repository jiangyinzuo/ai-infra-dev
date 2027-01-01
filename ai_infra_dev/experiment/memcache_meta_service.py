"""Own the optional MemCache MetaService for one P/D experiment run."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ai_infra_dev.dev.serve_config.native import scenario_file

from .topology import backend_roles

if TYPE_CHECKING:
    from .remote_process import ActiveProcess

META_CONFIG_NAME = "mmc-meta.conf"
LOCAL_CONFIG_NAME = "mmc-local.conf"
META_CONFIG_REL = Path("generated-memcache") / META_CONFIG_NAME
LOCAL_CONFIG_REL = Path("generated-memcache") / LOCAL_CONFIG_NAME
_ADDRESS_PLACEHOLDER = "{address}"


@dataclass(frozen=True)
class MemcacheConfigFile:
    """One rendered MemCache .conf file targeted at a specific role container."""

    role: str
    kind: Literal["meta", "local"]
    relative_path: Path
    remote_path: Path
    content: str


@dataclass(frozen=True)
class MemcachePlan:
    """Pure, immutable resolution of managed MemCache configs before any disk or SSH I/O."""

    owner_role: str
    client_roles: tuple[str, ...]
    address: str
    ports: tuple[int, ...]
    meta_config_path: str
    client_config_paths: dict[str, str]
    files: tuple[MemcacheConfigFile, ...]
    startup_timeout_seconds: int


class _MetaServiceExited(RuntimeError):
    def __init__(self, code: int) -> None:
        self.code = code
        super().__init__(f"MetaService exited early with code {code}")


def _iter_connectors(value: object) -> Iterator[Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        return
    transfer = value.get("kv-transfer-config")
    if isinstance(transfer, Mapping):
        yield from _iter_connectors(transfer)
        return
    connector = value.get("kv_connector")
    if not isinstance(connector, str):
        return
    if connector == "MultiConnector":
        extra = value.get("kv_connector_extra_config")
        connectors = extra.get("connectors") if isinstance(extra, Mapping) else None
        if isinstance(connectors, list):
            for child in connectors:
                yield from _iter_connectors(child)
        return
    yield value


def _has_memcache_store(value: object) -> bool:
    for connector in _iter_connectors(value):
        if connector.get("kv_connector") != "AscendStoreConnector":
            continue
        extra = connector.get("kv_connector_extra_config") or {}
        if isinstance(extra, Mapping) and str(extra.get("backend", "mooncake")).lower() == "memcache":
            return True
    return False


def memcache_roles(config: Mapping[str, Any], groups: Sequence[str], directory: Path) -> tuple[str, ...]:
    """Return deployment roles in the selected groups that configure AscendStoreConnector(backend='memcache')."""
    def uses_memcache(role: str, name: str) -> bool:
        group = config["groups"][name]
        if role not in group:
            return False
        settings = group[role]
        scenario = settings.get("config", settings) if isinstance(settings, Mapping) else settings
        if isinstance(scenario, str):
            scenario, _ = scenario_file(scenario, directory)
        return _has_memcache_store(scenario)

    roles = (
        backend_roles(config)
        if any(config.get(role) is not None for role in ("server", "prefill", "decode"))
        else ("server", "prefill", "decode")
    )
    return tuple(role for role in roles if any(uses_memcache(role, name) for name in groups))


def managed_memcache_meta_service(config: Mapping[str, Any], groups: Sequence[str], directory: Path) -> dict | None:
    """Return an explicitly managed service only when a selected group needs it."""
    service = config.get("memcache_meta_service")
    return service if service is not None and memcache_roles(config, groups, directory) else None


def memcache_ports_tuple(ports: Mapping[str, int]) -> tuple[int, ...]:
    """Return configured listening ports in declaration order."""
    return tuple(ports.values())


def _is_generated_mode(service: Mapping[str, Any]) -> bool:
    return service.get(LOCAL_CONFIG_NAME) is not None


def validate_memcache_meta_service(config: Mapping[str, Any], directory: Path) -> None:
    """Validate orchestration-level invariants across groups and client env."""
    service = config.get("memcache_meta_service")
    if service is None:
        return
    allowed_roles = backend_roles(config)
    if service.get("role") not in allowed_roles:
        raise ValueError(f"memcache_meta_service.role 必须是当前部署角色之一：{', '.join(allowed_roles)}")
    generated = _is_generated_mode(service)
    clients = memcache_roles(config, list(config["groups"]), directory)
    if not clients:
        raise ValueError("memcache_meta_service 只适用于包含 MemCache AscendStoreConnector 的部署组")
    for client in clients:
        client_env = {**config.get("env", {}), **config[client].get("env", {})}
        if generated and "MMC_LOCAL_CONFIG_PATH" in client_env:
            raise ValueError(f"MemCache {client} 端的 MMC_LOCAL_CONFIG_PATH 由 experiment run 生成")
        if not generated and not client_env.get("MMC_LOCAL_CONFIG_PATH"):
            raise ValueError(f"MemCache {client} 端缺少 MMC_LOCAL_CONFIG_PATH")


def render_mmc_conf(entries: Mapping[str, Any], *, address: str | None = None) -> str:
    """Render flat key = value lines from a declarative mapping, substituting `{address}`."""
    lines: list[str] = []
    for key, value in entries.items():
        formatted = str(value).lower() if isinstance(value, bool) else str(value)
        if address is not None:
            formatted = formatted.replace(_ADDRESS_PLACEHOLDER, address)
        lines.append(f"{key} = {formatted}")
    return "\n".join(lines) + "\n"


def memcache_config_files(service: Mapping[str, Any], address: str) -> dict[Path, str]:
    """Render mmc-meta.conf and mmc-local.conf directly from the manifest's declarative mappings."""
    return {
        META_CONFIG_REL: render_mmc_conf(service[META_CONFIG_NAME], address=address),
        LOCAL_CONFIG_REL: render_mmc_conf(service[LOCAL_CONFIG_NAME], address=address),
    }


def build_memcache_plan(
    config: dict[str, Any],
    groups: Sequence[str],
    directory: Path,
    roots: Mapping[str, Path],
    *,
    preview: bool,
) -> MemcachePlan | None:
    """Resolve managed MemCache endpoints and rendered files without mutating config."""
    service = config.get("memcache_meta_service")
    if service is None or not _is_generated_mode(service):
        return None
    clients = memcache_roles(config, groups, directory)
    if not clients:
        return None
    owner = service["role"]
    if clients == (owner,):
        address = "127.0.0.1"
    else:
        from .network import service_network

        address = service_network(config, owner, preview=preview).address
    ports = memcache_ports_tuple(service["ports"])
    rendered = memcache_config_files(service, address)
    meta_remote = roots[owner] / META_CONFIG_REL
    files: list[MemcacheConfigFile] = [
        MemcacheConfigFile(owner, "meta", META_CONFIG_REL, meta_remote, rendered[META_CONFIG_REL]),
    ]
    client_paths: dict[str, str] = {}
    for role in clients:
        remote = roots[role] / LOCAL_CONFIG_REL
        client_paths[role] = str(remote)
        files.append(MemcacheConfigFile(role, "local", LOCAL_CONFIG_REL, remote, rendered[LOCAL_CONFIG_REL]))
    return MemcachePlan(
        owner_role=owner,
        client_roles=clients,
        address=address,
        ports=ports,
        meta_config_path=str(meta_remote),
        client_config_paths=client_paths,
        files=tuple(files),
        startup_timeout_seconds=service["startup_timeout_seconds"],
    )


def apply_memcache_plan(config: dict, plan: MemcachePlan) -> None:
    """Write resolved generated paths and address back into the runtime manifest snapshot."""
    service = config["memcache_meta_service"]
    service["config"] = plan.meta_config_path
    service["address"] = plan.address
    for role, path in plan.client_config_paths.items():
        config[role].setdefault("env", {})["MMC_LOCAL_CONFIG_PATH"] = path


def publish_memcache_configs(
    config: dict,
    groups: Sequence[str],
    directory: Path,
    runtime: Path,
    remote_dirs: Mapping[str, Path],
) -> MemcachePlan | None:
    """Resolve, apply, and write the native MemCache .conf files to controller and target containers."""
    plan = build_memcache_plan(config, groups, directory, remote_dirs, preview=False)
    if plan is None:
        return None
    apply_memcache_plan(config, plan)
    from .remote_process import in_container

    written_local: set[Path] = set()
    for item in plan.files:
        if item.relative_path not in written_local:
            local = runtime / item.relative_path
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(item.content, encoding="utf-8")
            written_local.add(item.relative_path)
        node = config[item.role]
        print(f"{node['host']}/{node['container']} 写入 MemCache 配置：{item.remote_path}", flush=True)
        command = in_container(
            node["host"], node["container"], "bash", "-ec", 'mkdir -p -- "${1%/*}" && cat > "$1"',
            "memcache-config", str(item.remote_path), attach_stdin=True,
        )
        subprocess.run(command, input=item.content.encode("utf-8"), timeout=30, check=True)
    return plan


def _quote_for_shell_script(arg: str) -> str:
    """Quote an argv word inside bash -ec, preferring clean double quotes when shell-safe."""
    if not arg:
        return "''"
    if all(ch.isalnum() or ch in "/._:@+-=," for ch in arg):
        return arg
    if not any(ch in arg for ch in ('"', "$", "`", "\\", "\n", "\r")):
        return f'"{arg}"'
    return shlex.quote(arg)


def meta_service_command(service: Mapping[str, Any]) -> tuple[list[str], dict[str, str]]:
    """Build the container argv and environment purely from the manifest's command/setup/env."""
    argv = [str(arg) for arg in service["command"]]
    setup = (service.get("setup") or "").strip()
    if setup:
        joined = " ".join(_quote_for_shell_script(arg) for arg in argv)
        script = f"{setup}\nexec {joined}" if "\n" in setup else f"{setup} && exec {joined}"
        command = ["bash", "-ec", script]
    else:
        command = argv
    environment = {**dict(service.get("env") or {}), "MMC_META_CONFIG_PATH": service["config"]}
    return command, environment


def _write_launch_record(record: Path, payload: Mapping[str, Any]) -> None:
    pending = record.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pending.replace(record)


def _port_helper_command(node: Mapping[str, Any], checkout: Path, *args: str) -> list[str]:
    from .remote_process import in_container, synced_path

    helper = synced_path(Path(__file__).with_name("memcache_ports.py").resolve(), checkout)
    return in_container(node["host"], node["container"], "python3", "-I", "-B", str(helper), *args)


def _wait_ports_ready(
    node: Mapping[str, Any],
    checkout: Path,
    address: str,
    ports: Sequence[int],
    timeout: int,
    process: subprocess.Popen[bytes],
    log: Path,
    check: Callable[[], None] | None,
) -> float:
    command = _port_helper_command(node, checkout, address, str(timeout), *map(str, ports))
    started = time.monotonic()
    deadline = started + timeout + 10
    probe = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        while time.monotonic() < deadline:
            if check is not None:
                check()
            if (status := process.poll()) is not None:
                raise _MetaServiceExited(status)
            if (probe_code := probe.poll()) is not None:
                _, stderr = probe.communicate()
                if probe_code == 0:
                    return time.monotonic() - started
                detail = stderr.strip() or f"探测退出码 {probe_code}"
                raise TimeoutError(f"MemCache MetaService {timeout} 秒内未就绪（{detail}），日志 {log}")
            time.sleep(0.2)
        probe.kill()
        _, stderr = probe.communicate()
        detail = stderr.strip() or "就绪探测超时"
        raise TimeoutError(f"MemCache MetaService {timeout} 秒内未就绪（{detail}），日志 {log}")
    finally:
        if probe.poll() is None:
            probe.terminate()
            try:
                probe.wait(timeout=3)
            except subprocess.TimeoutExpired:
                probe.kill()
                probe.wait()
        for stream in (probe.stdout, probe.stderr):
            if stream is not None:
                with suppress(OSError):
                    stream.close()


def _collect_meta_metrics(
    node: Mapping[str, Any],
    address: str,
    metrics_port: int | None,
    output: Path,
) -> None:
    """Snapshot MemCache MetaService Prometheus metrics before teardown."""
    if not metrics_port:
        return
    from .remote_process import in_container

    command = in_container(
        node["host"], node["container"], "curl", "--noproxy", "*", "-fsS",
        "--max-time", "5", f"http://{address}:{metrics_port}/metrics",
    )
    with suppress(OSError, subprocess.SubprocessError):
        with output.open("wb") as stream:
            subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stream, timeout=12, check=False)


@contextmanager
def hold_memcache_meta_service(
    config: Mapping[str, Any],
    groups: Sequence[str],
    remote_checkouts: Mapping[str, Path] | None,
    logs: Path,
    *,
    directory: Path,
    check: Callable[[], None] | None = None,
) -> Generator[ActiveProcess | None, None, None]:
    """Start and own MetaService around all selected groups; external services stay untouched."""
    service = managed_memcache_meta_service(config, groups, directory)
    if service is None:
        yield None
        return
    if remote_checkouts is None or service["role"] not in remote_checkouts:
        raise ValueError("启动 MemCache MetaService 需要对应容器中的 ai-infra-dev checkout")

    from .progress import show_failure
    from .remote_process import ActiveProcess, close_process, launch

    node = config[service["role"]]
    checkout = Path(remote_checkouts[service["role"]])
    ports = memcache_ports_tuple(service["ports"])
    address = service.get("address", "127.0.0.1")
    timeout = service["startup_timeout_seconds"]
    log = logs / "memcache-meta.log"
    command, environment = meta_service_command(service)

    logs.mkdir(parents=True, exist_ok=True)
    record = log.with_name("memcache-meta-launch.json")
    launch_payload: dict[str, Any] = {
        "role": service["role"],
        "host": node["host"],
        "container": node["container"],
        "command": command,
        "env": environment,
        "config": service["config"],
        "ports": dict(service["ports"]),
        "address": address,
        "status": "starting",
    }
    _write_launch_record(record, launch_payload)

    process = launch(
        node["host"], node["container"], command, log,
        checkout=checkout,
        environment=environment,
        bind=(address, ports[0]),
        label="run · 启动 MemCache MetaService",
    )
    print(f"等待 MemCache MetaService 就绪：{address}，端口 {','.join(map(str, ports))}", flush=True)
    ready = False
    try:
        try:
            elapsed = _wait_ports_ready(node, checkout, address, ports, timeout, process, log, check)
        except _MetaServiceExited as error:
            _write_launch_record(record, {**launch_payload, "status": "failed", "exit_code": error.code})
            show_failure(log)
            raise RuntimeError(f"MemCache MetaService 提前退出（{error.code}），日志 {log}") from None
        except TimeoutError:
            _write_launch_record(record, {**launch_payload, "status": "timeout"})
            show_failure(log)
            raise
        if check is not None:
            check()
        _write_launch_record(record, {**launch_payload, "status": "ready", "ready_seconds": round(elapsed, 3)})
        print(f"MemCache MetaService 就绪（{elapsed:.1f}s）", flush=True)
        ready = True
        yield ActiveProcess(process, "MemCache MetaService", log)
    finally:
        if ready and process.poll() is None:
            _collect_meta_metrics(node, address, service["ports"].get("metrics"), logs / "memcache-meta-metrics.txt")
        close_process(process, "MemCache MetaService", log)
