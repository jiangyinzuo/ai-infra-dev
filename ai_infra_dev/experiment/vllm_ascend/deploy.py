"""从 WSL 启动已有容器中的 vLLM-Ascend 服务，Ctrl-C 停止本次部署。"""

import argparse
import hashlib
import json
import shlex
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from threading import Event

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from ai_infra_dev.common.yaml_compat import YAMLError
from ai_infra_dev.experiment.cli import add_deployment_arguments, deployment_overrides
from ai_infra_dev.experiment.deployment import (
    ascend_worktree,
    core_worktree,
    load_deployment,
    load_snapshot,
)
from ai_infra_dev.experiment.directories import experiment_directory, new_id, runtime_root
from ai_infra_dev.experiment.network import deployment_networks
from ai_infra_dev.experiment.parallel import Command, parallel_map, run_commands
from ai_infra_dev.experiment.progress import LogWindows
from ai_infra_dev.experiment.remote_process import (
    CLEANUP_FAILED,
    CleanupError,
    checkout_path,
    close_process,
    container_home,
    expand_home,
    hold_until_closed,
    in_container,
    interrupt_on_signal,
    launch,
    on_host,
    synced_path,
)
from ai_infra_dev.experiment.command_display import show_command
from ai_infra_dev.experiment.startup_timing import StartupTiming
from ai_infra_dev.experiment.topology import backend_roles, client_role, endpoint_port
from ai_infra_dev.experiment.vllm_serve_config_validate import (
    validate_vllm_serve_group,
)
from ai_infra_dev.common import npu_smi_summary
from ai_infra_dev.common.vllm_config import scenario_file
from ai_infra_dev.dev.serve_resources import choose_npu_devices, device_visibility_variable, parse_npu_ids
from ai_infra_dev.dev.tiny_random import read_tiny_preset, tiny_model_args

_CACHE_DIRS = ("TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR")
_VISIBLE_DEVICES = device_visibility_variable("vllm-ascend")
_WORKSPACE = Path("code/vllm-ascend-workspace")
# P/D 调度统一使用 mindie-motor-coord；example-proxy 有性能和功能问题，禁止使用。
MINDIE_MOTOR_COORD = "mindie-motor-coord"
_MOTOR_PREFLIGHT = (
    "bash",
    "-ec",
    "python3 -m coord --help >/dev/null || { echo '请使用带有 mindie-motor-coord 独立启动入口的镜像' >&2; exit 1; }",
)


def _mindie_motor_ready(body: bytes) -> bool:
    # /v1/models can answer after a model is discovered on just one side.
    try:
        return any(
            model["p_instances_num"] > 0 and model["d_instances_num"] > 0
            for model in json.loads(body)["data"]
        )
    except (KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class Service:
    role: str
    host: str
    container: str
    address: str
    port: int
    command: list[str]
    environment: dict[str, str]
    checkout: Path
    config_file: Path | bytes | None = None
    temp_dirs: tuple[str, ...] = _CACHE_DIRS
    preflight: tuple[str, ...] = ()
    commit: str | None = None
    worktree: Path | None = None
    python: Path | None = None
    core: Path | None = None
    core_commit: str | None = None
    auto_device_count: int | None = None
    skip_npu_util_check: bool = False
    chat_smoke_model: str | None = None

    @property
    def name(self) -> str:
        # 记录和编排保留 proxy 角色，日志和诊断使用 mindie-motor-coord。
        return MINDIE_MOTOR_COORD if self.role == "proxy" else self.role

    @property
    def url(self):
        return f"http://{self.address}:{self.port}"


def _tiny_arguments(preset: dict) -> list[str]:
    preset = {**preset, "hf_overrides": {**preset["hf_overrides"], "quantization_config": None}}
    return [
        *tiny_model_args(preset),
        "--quantization", "None", "--quantization-config", "None", "--model-loader-extra-config", "{}",
        "--max-model-len", "8192", "--max-num-batched-tokens", "512",
        "--max-num-seqs", "1", "--kv-cache-memory-bytes", str(256 * 1024**2),
    ]


def _bind_kv_transfer(transfer, port: int, *, tiny: bool) -> None:
    transfer["kv_port"] = port
    extra = transfer.get("kv_connector_extra_config", {})
    if tiny and transfer["kv_connector"] == "HiSparseConnector":
        extra["host_pool_gib"] = min(extra["host_pool_gib"], 4)
    for child in extra.get("connectors", []):
        _bind_kv_transfer(child, port, tiny=tiny)


def _uses_layerwise_mooncake(transfer: dict) -> bool:
    extra = transfer.get("kv_connector_extra_config") or {}
    if transfer["kv_connector"] == "MultiConnector":
        return any(_uses_layerwise_mooncake(child) for child in extra["connectors"])
    return transfer["kv_connector"] == "MooncakeConnectorV2" and extra.get("use_layerwise", False)


def _sync_mooncake_topology(scenarios: dict[str, dict]) -> None:
    prefill, decode = (scenarios[role] for role in ("prefill", "decode"))
    topology = {
        "prefill": {
            "tp_size": prefill.get("tensor-parallel-size", 1),
            "dp_size": prefill.get("data-parallel-size", 1),
            "pcp_size": prefill.get("prefill-context-parallel-size", 1),
            "pp_size": prefill.get("pipeline-parallel-size", 1),
        },
        "decode": {
            "tp_size": decode.get("tensor-parallel-size", 1),
            "dp_size": decode.get("data-parallel-size", 1),
            "dcp_size": decode.get("decode-context-parallel-size", 1),
            "pp_size": decode.get("pipeline-parallel-size", 1),
        },
    }
    for scenario in scenarios.values():
        transfer = scenario["kv-transfer-config"]
        extra = transfer.get("kv_connector_extra_config", {})
        connectors = extra.get("connectors", []) if transfer["kv_connector"] == "MultiConnector" else [transfer]
        for connector in connectors:
            if connector["kv_connector"] != "MooncakeConnectorV2":
                continue
            settings = connector.get("kv_connector_extra_config") or {}
            if not isinstance(settings, dict):
                continue
            for side, values in topology.items():
                metadata = settings.get(side)
                if isinstance(metadata, dict):
                    metadata.update(values)


def _parse_devices(value: str, roles: tuple[str, ...]) -> dict[str, list[int]]:
    first, separator, second = value.partition(":")
    if len(roles) == 1:
        if separator:
            raise ValueError("server 的 --devices 只接受一组 NPU ID")
        return {roles[0]: parse_npu_ids(first, "--devices")}
    p = parse_npu_ids(first, "--devices P")
    d = parse_npu_ids(second, "--devices D") if separator else p
    return {"prefill": p, "decode": d}


def _remote_revision(node, worktree: Path) -> str:
    command = in_container(
        node["host"], node["container"], "git", "-c", f"safe.directory={worktree}",
        "-C", str(worktree), "rev-parse", "HEAD",
    )
    try:
        return subprocess.check_output(command, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=12).strip()
    except subprocess.SubprocessError as error:
        detail = error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) else str(error)
        raise RuntimeError(f"{node['host']}/{node['container']} 无法读取 {worktree} 的 HEAD：{detail}") from error


def services(config, group, directory, *, tiny_random=None, devices=None, dry_run=False, prepare=False,
             source_dirs=None, expected_commit=None, expected_core_commit=None, source_root: Path | None = None):
    """Return the server, or the prefill, decode and proxy in startup order."""
    roles = backend_roles(config)
    split = len(roles) > 1
    if source_dirs is not None and len(source_dirs) != len(roles):
        raise ValueError(f"--source-dirs 需要为 {'、'.join(roles)} 各指定一个路径")
    selected = config["groups"][group]
    scenarios, scenario_files = {}, {}
    for role in roles:
        scenarios[role], scenario_files[role] = scenario_file(selected[role]["config"], directory)
    validate_vllm_serve_group(scenarios, directory, group)
    if devices is not None:
        for role in roles:
            rank_size = prod(scenarios[role].get(key, 1) for key in (
                "tensor-parallel-size", "pipeline-parallel-size", "prefill-context-parallel-size",
            ))
            dp, remainder = divmod(len(devices[role]), rank_size)
            if remainder:
                raise ValueError(f"{role} 的 --devices 数量必须是 TP×PP×PCP（{rank_size}）的整数倍")
            scenarios[role]["data-parallel-size"] = dp
        if split:
            _sync_mooncake_topology(scenarios)
    selections = devices if devices is not None else {role: config[role]["devices"] for role in roles}
    validate_vllm_serve_group(scenarios, directory, group, selections)
    networks = deployment_networks(config, preview=dry_run or prepare)
    direct_hosts = ("127.0.0.1", "localhost")
    if not prepare:
        direct_hosts += tuple(network.address for network in networks)
    direct = ",".join(dict.fromkeys(direct_hosts))
    no_proxy = {"NO_PROXY": direct, "no_proxy": direct}
    worktree = ascend_worktree(config, group)
    core_name = core_worktree(config, group)
    symbols = config.get("required_op_symbols", [])
    setup = config.get("setup") or ""
    model_only = not dry_run and not split and not (prepare and worktree)
    installer = ""
    if not dry_run and (prepare or model_only):
        installer = Path(__file__).with_name("runtime_prepare.py").read_text(encoding="utf-8")
    check = Path(__file__).with_name("runtime_check.py").read_text(encoding="utf-8") if worktree and not dry_run else ""
    preset = config.get("tiny_random") if tiny_random is None else read_tiny_preset(tiny_random)
    model_args = ["--served-model-name", config["served_model"]] if preset is None else _tiny_arguments(preset)
    chat_smoke_model = None
    if config.get("chat_smoke_test"):
        chat_smoke_model = config["served_model"] if preset is None else preset["served_model_name"]
    model_mode = ["--tiny-model"] if preset is not None else []
    if prepare and not dry_run:
        print("读取容器 HOME 并解析部署源码路径", flush=True)
    paths = parallel_map(lambda role: container_home(config[role], dry_run=dry_run), roles)
    homes = dict(zip(roles, paths, strict=True))
    checkouts = {role: checkout_path(home) for role, home in homes.items()}
    sources = dict(zip(roles, source_dirs, strict=True)) if source_dirs is not None else checkouts

    def worktree_revision(name, expected, *, core=False):
        if not name:
            return None
        if dry_run:
            return expected
        revisions = parallel_map(lambda role: _remote_revision(config[role], sources[role] / _WORKSPACE / name), roles)
        revision = revisions[0]
        if split and revision != revisions[1]:
            label = "vLLM Core " if core else ""
            raise ValueError(f"{label}{name} 的 P/D 提交不一致：P={revision}，D={revisions[1]}")
        if expected is not None and revision != expected:
            label = "固化 Core 工作树" if core else "固化工作树"
            raise ValueError(f"{label} {name} 的 HEAD={revision}，预期={expected}；请启动新实验")
        return revision

    # 部署工作树的 HEAD 必须与本次实验记录的提交一致。
    commit = worktree_revision(worktree, expected_commit)
    if split and prepare and not dry_run and worktree:
        print(f"P/D 工作树提交一致（{commit}）", flush=True)
    core_commit = worktree_revision(core_name, expected_core_commit, core=True)
    runtime_suffix = commit[:12] if commit else "<HEAD前12位>"
    if core_name:
        runtime_suffix += "-core-" + (core_commit[:12] if core_commit else "<Core HEAD前12位>")

    def vllm(role, network):
        address = network.address
        node, home, source_dir = config[role], homes[role], sources[role]
        port = node["port"]
        environment = {
            **no_proxy,
            **config.get("env", {}),
            **node.get("env", {}),
            **network.env,
        }
        # 单机的 HTTP 绑定独立于集合通信，保留镜像或清单指定的数据网卡。
        if split and not prepare:
            environment.update(VLLM_HOST_IP=address, HCCL_IF_IP=address)
        config_file = scenario_files[role]
        entrypoint = ["vllm"]
        model = expand_home(node["model"], home)
        probe = ["command", "-v", "vllm"]
        checkout = python = None
        core = source_dir / _WORKSPACE / core_name if core_name else None
        if worktree:
            checkout = source_dir / _WORKSPACE / worktree
            runtimes = source_dir.parent / "runtimes" / worktree if source_dirs is not None else runtime_root(config, home)
            if core_name:
                runtimes = runtimes / "core" / core_name
            python = runtimes / f"runtime-{runtime_suffix}/bin/python"
            entrypoint = [str(python), "-m", "vllm.entrypoints.cli.main"]
            if commit is not None:
                check_args = [str(checkout), commit, str(core) if core else "", core_commit or "", *symbols]
                probe = [str(python), "-c", check, *check_args]
                if prepare:
                    frozen = ["--frozen"] if source_dirs is not None else []
                    probe = ["python3", "-c", installer, *frozen, *model_mode, model, probe[0], *probe[2:]]
        model_check = ""
        if model_only:
            model_check = shlex.join(["python3", "-c", installer, "--model-only", *model_mode, model]) + "\n"
        preflight = ("bash", "-ec", setup + "\n" + model_check + shlex.join(probe))
        shell_exec = 'exec "$@"'
        prefix = [*entrypoint, "serve", model]
        temp_dirs = _CACHE_DIRS
        if preset is not None:
            # vLLM 读取模型元数据，Ascend 也从这里自动探测 ModelSlim；只复制启动所需的文件。
            prefix = [model]
            temp_dirs += ("VLLM_TINY_MODEL_DIR",)
            shell_exec = f'''\
cp -- "$1/config.json" "${{VLLM_TINY_MODEL_DIR:?}}/config.json" || exit
if [[ -f "$1/generation_config.json" ]]; then
    cp -- "$1/generation_config.json" "$VLLM_TINY_MODEL_DIR/generation_config.json" || exit
fi
exec {shlex.join(entrypoint)} serve "$VLLM_TINY_MODEL_DIR" --tokenizer "$1" "${{@:2}}"
'''
        command = [*prefix, *model_args, "--host", address, "--port", str(port)]
        if split:
            command.extend(["--data-parallel-address", address, "--data-parallel-rpc-port", str(node["rpc_port"])])
        selection = selections[role]
        if devices is not None:
            environment[_VISIBLE_DEVICES] = ",".join(map(str, selection))
            dp = str(scenarios[role]["data-parallel-size"])
            command.extend(["--data-parallel-size", dp, "--data-parallel-size-local", dp])
        elif isinstance(selection, list):
            environment.setdefault(_VISIBLE_DEVICES, ",".join(map(str, selection)))
        if split:
            transfer = scenarios[role]["kv-transfer-config"]
            # CLI 覆盖完整连接器配置，使 MultiConnector 的子端口随部署变化。
            _bind_kv_transfer(transfer, node["kv_port"], tiny=preset is not None)
            command.extend(["--kv-transfer-config", json.dumps(transfer)])
        command.extend([
            "--config",
            str(synced_path(config_file, checkouts[role], source_root=source_root)) if isinstance(config_file, Path)
            else f"<generated>/{group}-{role}.yaml",
        ])
        if setup or preset is not None:
            command = ["bash", "-c", setup + "\n" + shell_exec, "vllm", *command]
        return Service(
            role, node["host"], node["container"], address, port, command, environment, checkouts[role],
            config_file=config_file, temp_dirs=temp_dirs, preflight=preflight, commit=commit,
            worktree=checkout, python=python, core=core, core_commit=core_commit,
            auto_device_count=selection if isinstance(selection, int) else None,
            skip_npu_util_check=config.get("skip-npu-util-check", False),
            chat_smoke_model=chat_smoke_model if not split else None,
        )

    backends = {role: vllm(role, network) for role, network in zip(roles, networks, strict=True)}
    if not split:
        return tuple(backends.values())
    prefill = backends["prefill"]
    decoder_role = client_role(config)
    decode = backends[decoder_role]
    proxy_port = endpoint_port(config)
    # Layerwise Mooncake 需要启用 concurrent dispatch（cdp）并注入 POD_IP 供回调。
    layerwise = _uses_layerwise_mooncake(scenarios["decode"]["kv-transfer-config"])
    motor_command = [
        "python3", "-m", "coord",
        "--host", decode.address, "--port", str(proxy_port),
        "--prefill", f"{prefill.address}:{prefill.port}",
        "--decode", f"{decode.address}:{decode.port}",
        "--dispatch-mode", "cdp" if layerwise else "cpcd",
    ]
    motor_env = {**no_proxy, **({"POD_IP": decode.address} if layerwise else {}), _VISIBLE_DEVICES: ""}
    return prefill, decode, Service(
        "proxy", decode.host, decode.container, decode.address, proxy_port,
        motor_command, motor_env, decode.checkout,
        commit=commit, preflight=_MOTOR_PREFLIGHT, chat_smoke_model=chat_smoke_model,
    )


class ServiceExited(RuntimeError):
    def __init__(self, name, code, logs):
        self.name = name
        super().__init__(f"{name} 已退出（{code}），日志 {logs / (name + '.log')}")


def check_running(processes, logs):
    for name, process in processes:
        if (code := process.poll()) is not None:
            raise ServiceExited(name, code, logs)


def wait_ready(service, probe_source, processes, logs, *, stop_at=None, cancel=None):
    is_motor = service.role == "proxy"
    url = service.url + ("/v1/models" if is_motor else "/health")
    stdout = subprocess.PIPE if is_motor else subprocess.DEVNULL
    probe = in_container(
        probe_source.host, probe_source.container, "curl", "--noproxy", "*", "-fsS",
        "--max-time", "2", url,
    )
    while cancel is None or not cancel.is_set():
        # 权重加载没有总时限；单次探测仍须有界，避免连接卡死。
        probe_timeout = 8 if stop_at is None else min(8, stop_at - time.time())
        if probe_timeout <= 0:
            raise TimeoutError(f"{service.name} 等待就绪时已到停机时间，日志 {logs / (service.name + '.log')}")
        check_running(processes, logs)
        try:
            result = subprocess.run(probe, stdin=subprocess.DEVNULL, stdout=stdout,
                                    stderr=subprocess.DEVNULL, timeout=probe_timeout, check=False)
            if result.returncode == 0 and (not is_motor or _mindie_motor_ready(result.stdout)):
                observed = time.monotonic()
                check_running(processes, logs)
                return observed
        except subprocess.TimeoutExpired:
            pass
        if cancel is None:
            time.sleep(1)
        elif cancel.wait(1):
            break


def _backends(plan):
    return (service for service in plan if service.role != "proxy")


def _probe_source(plan):
    # P/D 从 Proxy 所在容器检查互访；单机服务从本容器检查（可绑定回环地址）。
    return next(service for service in plan if service.role in {"decode", "server"})


def _preflight(plan, logs: Path, *, stop_at: float | None = None, prepare: bool = False) -> None:
    logs.mkdir(parents=True, exist_ok=True)
    phase = "prepare" if prepare else "preflight"
    label = "runtime 准备" if prepare else "runtime 预检"
    backends, coordinators = [], []
    for service in plan:
        if not service.preflight:
            continue
        log = logs / f"{service.name}-{phase}.log"
        environment = {**service.environment, "ASCEND_RT_VISIBLE_DEVICES": ""}
        command = ["env", *(f"{key}={value}" for key, value in environment.items()), *service.preflight]
        transport = in_container(service.host, service.container, "bash", "-lc", shlex.join(command))
        batch = coordinators if service.role == "proxy" else backends
        batch.append(Command(service.name, service.host, log, transport))
    # Coordinator shares D's container and must see its completed runtime.
    for batch in (backends, coordinators):
        run_commands(label, batch, timeout=None if prepare else 30, stop_at=stop_at)


def _service_id(service: Service) -> str:
    digest = hashlib.sha256(json.dumps(
        [service.name, service.address, service.port, service.commit, service.command, service.environment,
         str(service.checkout), str(service.worktree), str(service.core), service.core_commit],
        sort_keys=True,
    ).encode())
    if service.config_file is not None:
        digest.update(service.config_file.read_bytes() if isinstance(service.config_file, Path) else service.config_file)
    return digest.hexdigest()


def _service_control(service: Service, action: str, identity: str) -> str:
    helper = synced_path(Path(__file__).resolve().parents[1] / "service_state.py", service.checkout)
    command = ["python3", str(helper), action, service.address, str(service.port), identity]
    transport = in_container(service.host, service.container, "bash", "-lc", shlex.join(command))
    try:
        return subprocess.check_output(transport, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=22).strip()
    except subprocess.SubprocessError as error:
        error_type = CleanupError if action == "stop" else RuntimeError
        detail = error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) else str(error)
        label = "确认回收" if action == "stop" else "确认运行状态"
        raise error_type(f"{service.name} {service.url} 无法{label}：{detail}") from error


def _check_devices(service: Service, *, log: Path, allow_low_activity_processes: bool = False) -> Service:
    with log.open("w", encoding="utf-8", buffering=1) as output:
        def query(*args: str) -> str:
            command = ("npu-smi", "info", *args)
            print(f"查询 {service.host} {shlex.join(command)}", file=output)
            result = subprocess.check_output(
                on_host(service.host, *command),
                stdin=subprocess.DEVNULL, stderr=output, text=True, timeout=20,
            )
            print(result, file=output)
            return result

        try:
            if service.auto_device_count is not None:
                print(f"{service.role} {service.host} 自动选择 {service.auto_device_count} 张 NPU", file=output)
                ids = choose_npu_devices("auto", service.auto_device_count, query=query,
                                         mask=service.environment.get(_VISIBLE_DEVICES), output=output,
                                         skip_npu_util_check=service.skip_npu_util_check)
                return replace(service, environment={**service.environment, _VISIBLE_DEVICES: ids}, auto_device_count=None)
            ids = service.environment[_VISIBLE_DEVICES]
            if service.skip_npu_util_check:
                choose_npu_devices(ids, None, query=query, mask=ids, output=output, skip_npu_util_check=True)
                return service
            devices = parse_npu_ids(ids, _VISIBLE_DEVICES)
            print(f"{service.role} {service.host} 检查目标 NPU [{ids}] 的进程占用（宿主机 npu-smi）", file=output)
            for line in npu_smi_summary.require_unoccupied_devices(
                query, devices, allow_low_activity_processes=allow_low_activity_processes,
            ):
                print(line, file=output)
            return service
        except subprocess.TimeoutExpired as error:
            message = f"{service.role} {service.host} 查询 NPU 信息超时（{error.timeout} 秒），未启动本组服务，日志 {log}"
            print(message, file=output)
            raise RuntimeError(message) from error
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            print(error, file=output)
            raise RuntimeError(f"{service.role} {service.host} 目标 NPU 不可用，未启动本组服务，日志 {log}：{error}") from error


def _check_backend_devices(plan, reused, logs, allow_low_activity_processes):
    services = [service for service in _backends(plan) if service.role not in reused]
    if not services:
        return plan
    nodes = [(s.name, s.host, logs / f"{s.name}-devices.log") for s in services]
    with LogWindows("NPU 检查", nodes) as progress:
        with ThreadPoolExecutor(max_workers=len(services)) as pool:
            futures = {}
            for service in services:
                progress.start(service.name)
                future = pool.submit(_check_devices, service, log=progress.rows[service.name].log,
                                     allow_low_activity_processes=allow_low_activity_processes)
                futures[future] = service
            _wait_for_batch(progress, futures)
    selected = {s.role: future.result() for future, s in futures.items() if s.auto_device_count is not None}
    for service in selected.values():
        print(f"{service.role} {service.host} 自动选择 NPU Runtime ID {service.environment[_VISIBLE_DEVICES]}", flush=True)
    return tuple(selected.get(s.role, s) for s in plan)


def _wait_for_batch(progress, futures, startup=None):
    for future in as_completed(futures):
        service = futures[future]
        try:
            observed = future.result()
        except Exception as error:
            # Any probe may observe that another service has exited.
            name = error.name if isinstance(error, ServiceExited) else service.name
            progress.finish(name, "失败")
            raise
        if startup is not None and observed is not None:
            startup.ready(service.role, observed)
        progress.finish(service.name, "就绪" if startup is not None else "通过")


@contextmanager
def running_services(plan, logs, *, stop_at=None, parallel_start=False, allow_low_activity_processes=False, require_fresh=False):
    logs.mkdir(parents=True, exist_ok=True)
    print(f"本次部署日志在 {logs}", flush=True)
    processes = []
    reused = {}
    probe_source = _probe_source(plan)
    with ExitStack() as cleanup:
        service_logs = {s.role: logs / f"{s.name}.log" for s in plan}
        with StartupTiming(logs, service_logs, parallel_start=parallel_start) as startup:
            for service in plan:
                status = _service_control(service, "inspect", "")
                # 自动选卡尚未确定设备 ID，不能接管端口上已有的服务。
                if status != "free" and (service.auto_device_count is not None or status != _service_id(service)):
                    raise RuntimeError(f"{service.name} {service.url} 已占用，无法确认是当前组的服务")
                reuse = status != "free"
                startup.services[service.role].reused = reuse
                if require_fresh and reuse:
                    raise RuntimeError(f"{service.name} {service.url} 已运行；测量启动耗时需要新启动的服务")
                if reuse:
                    reused[service.role] = status
            # 先确认身份，再检查所有需要新启动的后端。不能把复用服务自己的 worker 当成冲突。
            plan = _check_backend_devices(plan, reused, logs, allow_low_activity_processes)
            _record_launch(plan, logs)
            states = [(s, reused.get(s.role) or _service_id(s), s.role in reused) for s in plan]

            # 后端可并行初始化，调度器等所有后端就绪后才接收流量。
            if parallel_start:
                backends = [state for state in states if state[0].role != "proxy"]
                batches = (backends, *((state,) for state in states if state[0].role == "proxy"))
            else:
                batches = ((state,) for state in states)
            nodes = [(s.name, s.host, service_logs[s.role]) for s in plan]
            with LogWindows("服务启动", nodes) as progress, ThreadPoolExecutor(max_workers=len(plan)) as probes:
                for batch in batches:
                    for service, identity, reuse in batch:
                        log = service_logs[service.role]
                        if reuse:
                            # 换组前回收本次接管的服务，腾出下一组所需端口。
                            cleanup.callback(_service_control, service, "stop", identity)
                            progress.start(service.name, "复用服务，等待健康检查",
                                           start_byte=log.stat().st_size if log.exists() else 0)
                        else:
                            startup.launch(service.role)
                            progress.start(service.name, start_byte=startup.services[service.role].log_start_byte)
                            process = launch(
                                service.host, service.container, service.command, log,
                                checkout=service.checkout, environment=service.environment, config_file=service.config_file,
                                bind=(service.address, service.port), stop_at=stop_at,
                                temp_dirs=service.temp_dirs, service_id=identity,
                                cwd=service.worktree, display_command=False,
                            )
                            cleanup.callback(close_process, process, service.name, log)
                            processes.append((service.name, process))
                    cancel = Event()
                    try:
                        futures = {
                            probes.submit(wait_ready, service, probe_source, processes, logs,
                                          stop_at=stop_at, cancel=cancel): service
                            for service, _, _ in batch
                        }
                        _wait_for_batch(progress, futures, startup)
                    finally:
                        cancel.set()
        yield processes, [(service, identity) for service, identity, reuse in states if reuse]


def _chat_smoke_test(endpoint: Service, logs: Path, stop_at: float | None) -> None:
    url = endpoint.url + "/v1/chat/completions"
    log = logs / "chat-smoke.log"
    # Give the tiny GLM tokenizer enough input to fill a 128-token KV block.
    prompt = "Which word is repeated?" + " hello" * 160
    payload = json.dumps({
        "model": endpoint.chat_smoke_model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8, "temperature": 0, "stream": False,
    })
    timeout = 60 if stop_at is None else min(60, stop_at - time.time())
    if timeout <= 0:
        raise TimeoutError("Chat Completions 测试前已到停机时间")
    command = in_container(
        endpoint.host, endpoint.container, "curl", "--noproxy", "*", "-sS", "--fail-with-body",
        "--max-time", str(timeout), "-H", "Content-Type: application/json", "--data-binary", payload, url,
    )
    print(f"测试 Chat Completions {url}，日志 {log}", flush=True)
    with log.open("wb") as output:
        output.write(f"POST {url}\n{payload}\n".encode())
        try:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout + 10)
        except subprocess.TimeoutExpired as error:
            output.write(b"Chat Completions timed out\n")
            raise TimeoutError(f"Chat Completions 测试超时，日志 {log}") from error
        output.write(result.stdout + b"\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(f"Chat Completions 请求失败（{result.returncode}），日志 {log}")
    # Dummy weights can generate special tokens or reasoning alone. Don't match the reply text.
    try:
        response = json.loads(result.stdout)
        choice = response["choices"][0]
        tokens = response["usage"]["completion_tokens"]
        if choice["message"]["role"] != "assistant" or choice["finish_reason"] not in ("stop", "length") or tokens < 1:
            raise ValueError("未正常生成回复")
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"Chat Completions 响应异常（{error}），日志 {log}") from error
    print(f"Chat Completions 测试通过，生成 {tokens} 个 token", flush=True)


def collect_metrics(plan, logs):
    probe_source = _probe_source(plan)
    for service in _backends(plan):
        command = in_container(
            probe_source.host, probe_source.container, "curl", "--noproxy", "*", "-fsS",
            "--max-time", "3", service.url + "/metrics",
        )
        with (logs / f"{service.role}-metrics.txt").open("wb") as output:
            subprocess.run(command, stdout=output, timeout=12, check=False)


def _record_launch(plan, logs):
    launch_record = logs / "launch.json"
    pending = launch_record.with_suffix(".tmp")
    pending.write_text(json.dumps([
        {"role": s.role, "host": s.host, "container": s.container, "address": s.address, "port": s.port,
         **({"coordinator": MINDIE_MOTOR_COORD} if s.role == "proxy" else {}),
         "command": s.command, "env": s.environment, "commit": s.commit,
         "cwd": str(s.worktree) if s.worktree is not None else None, "checkout": str(s.checkout),
         "config_file": s.command[-1] if s.config_file is not None else None, "temp_dirs": list(s.temp_dirs),
         "worktree": str(s.worktree) if s.worktree is not None else None,
         "python": str(s.python) if s.python is not None else None,
         "core": str(s.core) if s.core is not None else None, "core_commit": s.core_commit}
        for s in plan
    ], indent=2) + "\n", encoding="utf-8")
    pending.replace(launch_record)


def deploy(plan, logs, *, ready_file=None, stop_at=None, parallel_start=False, allow_low_activity_processes=False, require_fresh=False):
    logs.mkdir(parents=True, exist_ok=True)
    _record_launch(plan, logs)
    _preflight(plan, logs, stop_at=stop_at)
    with running_services(plan, logs, stop_at=stop_at, parallel_start=parallel_start,
                          allow_low_activity_processes=allow_low_activity_processes, require_fresh=require_fresh) as (processes, reused):
        endpoint = next(service for service in plan if service.role in {"proxy", "server"})
        # --startup-only ends at group health and requests a fresh launch.
        if endpoint.chat_smoke_model and not require_fresh:
            _chat_smoke_test(endpoint, logs, stop_at)
        print(f"请求入口 {endpoint.url}/v1", flush=True)

        def check_active():
            check_running(processes, logs)
            for service, identity in reused:
                if _service_control(service, "inspect", identity) != identity:
                    raise RuntimeError(f"{service.name} {service.url} 已退出或身份变化")

        if ready_file is not None:
            hold_until_closed(ready_file, check_active)
            collect_metrics(plan, logs)
        else:
            while True:
                check_active()
                time.sleep(2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Pkl 部署清单")
    parser.add_argument("--group", required=True, help="部署清单中的部署组")
    add_deployment_arguments(parser)
    parser.add_argument("--tiny-random", type=Path, help="用 JSON 配方和各容器内的模型配置及 tokenizer 初始化随机权重")
    parser.add_argument(
        "--devices", metavar="IDS[:D_IDS]",
        help="逗号分隔的 NPU 全局 ID，P/D 部署可用冒号分别指定。保持 TP 等规模并按选卡数调整 DP",
    )
    parser.add_argument(
        "--allow-low-activity-processes", action="store_true",
        help="允许目标卡可见进程合计≤4096 MiB且NPU利用率≤3%%；缺省拒绝任何占卡进程",
    )
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument("--dry-run", action="store_true", help="打印命令或准备计划")
    mode.add_argument("--preflight", action="store_true", help="只检查后端 runtime，不启动模型服务")
    mode.add_argument("--prepare", action="store_true", help="在已准备的容器中校验模型并安装缺失的 runtime")
    parser.add_argument("--run-id", help="实验运行 ID，独立部署时自动生成")
    parser.add_argument("--ready-file", type=Path, help="部署就绪时创建此文件，收到 stdin EOF 时回收服务")
    parser.add_argument("--require-fresh-start", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config-dir", type=Path, help="部署清单中相对配置路径的基准目录")
    parser.add_argument("--source-dirs", nargs="+", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--expected-commit", help=argparse.SUPPRESS)
    parser.add_argument("--expected-core-commit", help=argparse.SUPPRESS)
    parser.add_argument("--stop-at", type=float, help="停止服务的 Unix 时间戳")
    args = parser.parse_args()
    try:
        resolved = args.config.suffix == ".yaml"
        overrides = deployment_overrides(args)
        if resolved and overrides:
            parser.error("运行时清单已固定工作树，请用 Pkl 清单更改")
        config = load_snapshot(args.config) if resolved else load_deployment(args.config, **overrides)
        roles = backend_roles(config)
        split = len(roles) > 1
        try:
            devices = _parse_devices(args.devices, roles) if args.devices is not None else None
        except ValueError as error:
            parser.error(str(error))
        directory = args.config_dir or args.config.resolve().parent
        worktree = ascend_worktree(config, args.group)
        parallel_start = split and config.get("parallel_start", False)
        plan = services(
            config, args.group, directory, tiny_random=args.tiny_random, devices=devices,
            dry_run=args.dry_run, prepare=args.prepare,
            source_dirs=args.source_dirs, expected_commit=args.expected_commit, expected_core_commit=args.expected_core_commit,
        )
        if args.dry_run:
            if args.prepare:
                runtime = f"工作树 {worktree} 的 runtime" if worktree else "容器镜像中的 vLLM runtime"
                print(f"{args.group}：校验模型并准备{runtime}")
                for service in _backends(plan):
                    image = config[service.role]["image"]
                    print(f"{service.role}  {service.host}/{service.container}  镜像 {image}，runtime {service.python or 'vllm'}")
                print("检查宿主机，按需同步工具、拉取镜像、用 bindfs 创建或恢复并启动容器，核对 /mnt 直挂和 NFS")
                tiny = config.get("tiny_random") is not None or args.tiny_random is not None
                model_check = "模型配置（随机权重）" if tiny else "模型配置与分片"
                if not worktree:
                    print(f"检查{model_check}，确认容器内 vllm 命令可用")
                    return 0
                print("按需同步部署脚本和选定工作树，不同步模型权重")
                if core := core_worktree(config, args.group):
                    print(f"同步、固化并安装显式指定的 vLLM Core 工作树：{core}")
                else:
                    print("复用容器内已有的 vLLM Core，不同步、固化或安装 Core")
                print("冻结目录缺少原生产物时按需构建 Ascend 扩展，不全量编译 ACLNN 算子")
                print(f"检查工作树提交、{model_check}、Python 导入路径及清单要求的原生算子")
                return 0
            if parallel_start:
                print(f"P/D 并行启动，两端就绪后启动 {plan[-1].name}")
            for service in plan:
                print(f"{service.name}  {service.host}/{service.container}  {service.url}")
                if service.auto_device_count is not None:
                    selection = "NPU" if service.skip_npu_util_check else "空闲 NPU"
                    print(f"  启动时自动选择 {service.auto_device_count} 张{selection}")
                if service.skip_npu_util_check:
                    print("  已启用 skip-npu-util-check，跳过 NPU 利用率和进程占用检查")
                if service.chat_smoke_model and not args.require_fresh_start:
                    print(f"  健康检查后测试 {service.url}/v1/chat/completions，模型 {service.chat_smoke_model}")
                if args.source_dirs and service.python:
                    print(f"  vLLM-Ascend：{service.worktree}\n  Python：{service.python}")
                show_command(f"dry-run · {service.name}", service.command, host=service.host, container=service.container,
                             environment=service.environment, cwd=service.worktree, config_file=service.config_file,
                             temp_dirs=service.temp_dirs)
            return 0
        runtime_root_dir = (args.config.resolve().parent if resolved else
                            experiment_directory(config, Path.home(), args.run_id or new_id()))
        signal.signal(signal.SIGTERM, interrupt_on_signal)
        logs = runtime_root_dir / ("setup-logs" if args.prepare else "") / args.group
        if args.preflight or args.prepare:
            _preflight(plan, logs, stop_at=args.stop_at, prepare=args.prepare)
            if args.prepare:
                from ai_infra_dev.experiment.vllm_ascend import environment

                environment.save_prepared_environment(config, plan, logs)
                print(f"{args.group} runtime 检查通过，日志 {logs}", flush=True)
            return 0
        if args.ready_file is None:
            print("Ctrl-C 停止本次部署", flush=True)
        deploy(plan, logs, ready_file=args.ready_file, stop_at=args.stop_at, parallel_start=parallel_start,
               allow_low_activity_processes=args.allow_low_activity_processes, require_fresh=args.require_fresh_start)
    except KeyboardInterrupt:
        return 130
    except CleanupError as error:
        print(f"error: {error}", file=sys.stderr)
        return CLEANUP_FAILED
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError, YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
