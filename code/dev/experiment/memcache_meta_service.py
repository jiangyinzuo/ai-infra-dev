"""Own the optional MemCache MetaService for one P/D experiment run."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from serve_config_v2.native import scenario_file


def _has_memcache_store(value: object) -> bool:
    if isinstance(value, dict):
        if value.get("kv_connector") == "AscendStoreConnector":
            extra = value.get("kv_connector_extra_config") or {}
            return isinstance(extra, dict) and str(extra.get("backend", "mooncake")).lower() == "memcache"
        return any(_has_memcache_store(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_memcache_store(child) for child in value)
    return False


def _memcache_roles(config: dict, groups: Sequence[str], directory: Path) -> tuple[str, ...]:
    def uses_memcache(role: str, name: str) -> bool:
        settings = config["groups"][name][role]
        scenario = settings.get("config", settings) if isinstance(settings, dict) else settings
        if isinstance(scenario, str):
            scenario, _ = scenario_file(scenario, directory)
        return _has_memcache_store(scenario)

    return tuple(role for role in ("prefill", "decode") if any(uses_memcache(role, name) for name in groups))


def managed_memcache_meta_service(config: dict, groups: Sequence[str], directory: Path) -> dict | None:
    """Return an explicitly managed service only when a selected group needs it."""
    service = config.get("memcache_meta_service")
    return service if service is not None and _memcache_roles(config, groups, directory) else None


def validate_memcache_meta_service(config: dict, directory: Path) -> None:
    """Validate the optional owned service before any remote prepare or run."""
    service = config.get("memcache_meta_service")
    if service is None:
        return
    if not isinstance(service, dict):
        raise TypeError("memcache_meta_service 必须是配置对象")
    role = service.get("role")
    if role not in {"prefill", "decode"}:
        raise ValueError("memcache_meta_service.role 必须是 prefill 或 decode")
    config_path = service.get("config")
    generated = service.get("local_service") is not None
    if generated == (config_path is not None):
        raise ValueError("memcache_meta_service 需要指定 config 或 local_service，且两者只能选一个")
    if config_path is not None and (not isinstance(config_path, str) or not config_path.startswith("/")):
        raise ValueError("memcache_meta_service.config 必须是容器内绝对路径")
    ports = service.get("ports")
    if (not isinstance(ports, list) or not ports
            or any(type(port) is not int or not 1 <= port <= 65535 for port in ports)
            or len(ports) != len(set(ports))):
        raise ValueError("memcache_meta_service.ports 必须是非空且互不重复的合法端口列表")
    timeout = service.get("startup_timeout_seconds", 30)
    if type(timeout) is not int or timeout <= 0:
        raise ValueError("memcache_meta_service.startup_timeout_seconds 必须是正整数")
    clients = _memcache_roles(config, list(config["groups"]), directory)
    if not clients:
        raise ValueError("memcache_meta_service 只适用于包含 MemCache AscendStoreConnector 的部署组")
    if generated and len(ports) != 3:
        raise ValueError("自动生成 MemCache 配置需要三个端口，依次对应 MetaService、ConfigStore 和指标")
    for client in clients:
        env = {**config.get("env", {}), **config[client].get("env", {})}
        if generated and "MMC_LOCAL_CONFIG_PATH" in env:
            raise ValueError(f"MemCache {client} 端的 MMC_LOCAL_CONFIG_PATH 由 experiment run 生成")
        if not generated and not env.get("MMC_LOCAL_CONFIG_PATH"):
            raise ValueError(f"MemCache {client} 端缺少 MMC_LOCAL_CONFIG_PATH")


_META_CONFIG = Path("generated-memcache/mmc-meta.conf")
_LOCAL_CONFIG = _META_CONFIG.with_name("mmc-local.conf")


def memcache_config_files(service: dict, address: str) -> dict[Path, str]:
    local = service["local_service"]
    meta_port, store_port, metrics_port = service["ports"]
    endpoints = f"ock.mmc.meta_service_url = tcp://{address}:{meta_port}\n"
    logging = "ock.mmc.log_level = info\n"
    dram = local["dram_size_gib"]
    return {
        _META_CONFIG: endpoints + f"ock.mmc.meta_service.config_store_url = tcp://{address}:{store_port}\n"
        f"ock.mmc.meta_service.metrics_url = http://{address}:{metrics_port}\n" + logging,
        _LOCAL_CONFIG: endpoints + f"ock.mmc.local_service.config_store_url = tcp://{address}:{store_port}\n"
        f"ock.mmc.local_service.world_size = {local['world_size']}\n"
        f"ock.mmc.local_service.protocol = {local['protocol']}\n"
        f"ock.mmc.local_service.dram.size = {dram}GB\n"
        f"ock.mmc.local_service.max.dram.size = {dram}GB\n"
        "ock.mmc.local_service.hbm.size = 0GB\n"
        "ock.mmc.local_service.max.hbm.size = 0GB\n"
        "ock.mmc.local_service.storage.enabled = false\n" + logging,
    }


def resolve_memcache_configs(config: dict, groups: Sequence[str], directory: Path, roots: dict[str, Path]) -> dict[Path, str]:
    """Resolve managed service and client settings and render their native configuration files."""
    service = config.get("memcache_meta_service")
    if service is None or service.get("local_service") is None:
        return {}
    clients = _memcache_roles(config, groups, directory)
    if not clients:
        return {}
    owner = service["role"]
    if clients == (owner,):
        address = "127.0.0.1"
    else:
        from .network import service_network

        address = service_network(config, owner, preview=True).address
    files = memcache_config_files(service, address)
    service.update(config=str(roots[owner] / _META_CONFIG), address=address)
    for role in clients:
        config[role]["env"]["MMC_LOCAL_CONFIG_PATH"] = str(roots[role] / _LOCAL_CONFIG)
    return files


def publish_memcache_configs(config: dict, groups: Sequence[str], directory: Path, runtime: Path,
                             remote_dirs: dict[str, Path]) -> None:
    """Write the native files to the controller and the containers that consume them."""
    files = resolve_memcache_configs(config, groups, directory, remote_dirs)
    if not files:
        return
    from .remote_process import in_container

    for name, content in files.items():
        local = runtime / name
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(content, encoding="utf-8")
        for role, root in remote_dirs.items():
            target = root / name
            node = config[role]
            env = node.get("env", {})
            if str(target) not in (env.get("MMC_LOCAL_CONFIG_PATH"), config["memcache_meta_service"]["config"]):
                continue
            print(f"{node['host']}/{node['container']} 写入 MemCache 配置：{target}", flush=True)
            command = in_container(
                node["host"], node["container"], "bash", "-ec", 'mkdir -p -- "${1%/*}"; cat > "$1"',
                "memcache-config", str(target), attach_stdin=True,
            )
            subprocess.run(command, input=content.encode(), timeout=30, check=True)


def meta_service_command(service: dict) -> tuple[list[str], dict[str, str]]:
    command = [
        "bash", "-lc",
        'source /usr/local/Ascend/ascend-toolkit/set_env.sh\nexec "$@"',
        "memcache-meta", "python3", "-c", "from memcache_hybrid import MetaService; MetaService.main()",
    ]
    environment = {"ASCEND_RT_VISIBLE_DEVICES": "", "MMC_META_CONFIG_PATH": service["config"]}
    return command, environment


@contextmanager
def hold_memcache_meta_service(
    config: dict,
    groups: Sequence[str],
    remote_checkouts: dict[str, Path] | None,
    logs: Path,
    *,
    directory: Path,
    check: Callable[[], None] | None = None,
) -> Iterator[subprocess.Popen[bytes] | None]:
    """Start and own MetaService around all selected groups; external services stay untouched."""
    service = managed_memcache_meta_service(config, groups, directory)
    if service is None:
        yield None
        return
    if remote_checkouts is None or service["role"] not in remote_checkouts:
        raise ValueError("启动 MemCache MetaService 需要对应容器中的 ai-infra-dev checkout")

    from .remote_process import close_process, in_container, launch

    node = config[service["role"]]
    ports = service["ports"]
    address = service.get("address", "127.0.0.1")
    log = logs / "memcache-meta.log"
    command, environment = meta_service_command(service)
    logs.mkdir(parents=True, exist_ok=True)
    record = log.with_name("memcache-meta-launch.json")
    pending = record.with_suffix(".tmp")
    pending.write_text(json.dumps({
        "role": service["role"], "host": node["host"], "container": node["container"],
        "command": command, "env": environment, "config": service["config"], "ports": ports,
        "address": address,
    }, indent=2) + "\n", encoding="utf-8")
    pending.replace(record)
    print(f"MemCache MetaService 就绪检查：{address}，端口 {','.join(map(str, ports))}", flush=True)
    process = launch(
        node["host"], node["container"], command, log,
        checkout=Path(remote_checkouts[service["role"]]),
        environment=environment,
        bind=(address, ports[0]),
        label="run · 启动 MemCache MetaService",
    )
    probe_source = (
        "import socket,sys\n"
        "for port in sys.argv[2:]:\n"
        "    with socket.create_connection((sys.argv[1], int(port)), timeout=1):\n"
        "        pass\n"
    )
    probe = in_container(node["host"], node["container"], "python3", "-c", probe_source, address, *map(str, ports))
    deadline = time.monotonic() + service.get("startup_timeout_seconds", 30)
    ready = False
    try:
        while time.monotonic() < deadline:
            if check is not None:
                check()
            status = process.poll()
            if status is not None:
                raise RuntimeError(f"MemCache MetaService 提前退出（{status}），日志 {log}")
            try:
                result = subprocess.run(
                    probe, stdin=subprocess.DEVNULL, capture_output=True, timeout=8, check=False,
                )
            except (OSError, subprocess.SubprocessError):
                result = None
            if result is not None and result.returncode == 0:
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            raise TimeoutError(f"MemCache MetaService {service['startup_timeout_seconds']} 秒内未就绪，日志 {log}")
        if check is not None:
            check()
        print("MemCache MetaService 就绪", flush=True)
        yield process
    finally:
        close_process(process, "MemCache MetaService", log)
