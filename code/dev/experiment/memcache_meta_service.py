"""Own the optional MemCache MetaService for one P/D experiment run."""

from __future__ import annotations

import shlex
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
            raise ValueError(f"MemCache {client} 端的 MMC_LOCAL_CONFIG_PATH 由 prepare 生成")
        if not generated and not env.get("MMC_LOCAL_CONFIG_PATH"):
            raise ValueError(f"MemCache {client} 端缺少 MMC_LOCAL_CONFIG_PATH")


def freeze_memcache_configs(config: dict, groups: Sequence[str], root: Path, roots: dict[str, Path]) -> set[Path]:
    """Render pool configs and bind snapshot paths after network discovery."""
    service = config.get("memcache_meta_service")
    if service is None or (local := service.get("local_service")) is None:
        return set()
    clients = _memcache_roles(config, groups, root.parent)
    if not clients:
        return set()
    owner = service["role"]
    address = "127.0.0.1" if clients == (owner,) else config[owner]["address"]
    meta_port, store_port, metrics_port = service["ports"]
    endpoints = f"ock.mmc.meta_service_url = tcp://{address}:{meta_port}\n"
    logging = "ock.mmc.log_level = info\n"
    dram = local["dram_size_gib"]
    meta = Path("generated-memcache/mmc-meta.conf")
    client = meta.with_name("mmc-local.conf")
    (root / meta.parent).mkdir()
    (root / meta).write_text(
        endpoints + f"ock.mmc.meta_service.config_store_url = tcp://{address}:{store_port}\n"
        f"ock.mmc.meta_service.metrics_url = http://{address}:{metrics_port}\n" + logging,
        encoding="utf-8",
    )
    (root / client).write_text(
        endpoints + f"ock.mmc.local_service.config_store_url = tcp://{address}:{store_port}\n"
        f"ock.mmc.local_service.world_size = {local['world_size']}\n"
        f"ock.mmc.local_service.protocol = {local['protocol']}\n"
        f"ock.mmc.local_service.dram.size = {dram}GB\n"
        f"ock.mmc.local_service.max.dram.size = {dram}GB\n"
        "ock.mmc.local_service.hbm.size = 0GB\n"
        "ock.mmc.local_service.max.hbm.size = 0GB\n"
        "ock.mmc.local_service.storage.enabled = false\n" + logging,
        encoding="utf-8",
    )
    service.update(config=str(roots[owner] / meta), address=address)
    for role in clients:
        config[role]["env"]["MMC_LOCAL_CONFIG_PATH"] = str(roots[role] / client)
    return {meta, client}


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
        raise ValueError("启动 MemCache MetaService 需要 prepare 固化的远端脚本目录")

    from .remote_process import close_process, in_container, launch

    node = config[service["role"]]
    ports = service["ports"]
    address = service.get("address", "127.0.0.1")
    log = logs / "memcache-meta.log"
    environment = {
        "ASCEND_RT_VISIBLE_DEVICES": "",
        "MMC_META_CONFIG_PATH": service["config"],
    }
    command = [
        "bash", "-lc",
        'source /usr/local/Ascend/ascend-toolkit/set_env.sh\nexec "$@"',
        "memcache-meta", "python3", "-c", "from memcache_hybrid import MetaService; MetaService.main()",
    ]
    from ssh_common.terminal import title

    print(title("【run · 启动 MemCache MetaService】"), flush=True)
    print(f"  目标：{node['host']}/{node['container']}", flush=True)
    print(f"  容器配置：{service['config']}；就绪端口：{','.join(map(str, ports))}", flush=True)
    service_command = ["env", *(f"{key}={value}" for key, value in environment.items()), *command]
    print(f"  启动命令（容器内）：{shlex.join(service_command)}", flush=True)
    print(f"  日志：{log}", flush=True)
    process = launch(
        node["host"], node["container"], command, log,
        checkout=Path(remote_checkouts[service["role"]]),
        environment=environment,
        bind=(address, ports[0]),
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
