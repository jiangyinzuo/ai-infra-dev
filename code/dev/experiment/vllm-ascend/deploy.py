#!/usr/bin/env python3
"""从 WSL 启动两台已有容器中的 vLLM-Ascend PD 服务，Ctrl-C 停止本次部署。"""

import argparse
import hashlib
import json
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from threading import Event

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aisbench.plan import Stage, stages
from experiment.deployment import (
    ascend_worktree,
    core_worktree,
    load_deployment,
    load_snapshot,
)
from experiment.network import deployment_addresses
from experiment.remote_process import (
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
    stream_prepare,
    synced_path,
)
from experiment.scenario_config import scenario_file
from experiment.startup_timing import StartupTiming
from experiment.vllm_serve_config_validate import (
    validate_vllm_serve_group,
)
from serve_resources import load_npu_summary, parse_npu_ids
from ssh_common.terminal import title

_CACHE_DIRS = ("TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR")
_WORKSPACE = Path("code/vllm-ascend-workspace")
_PROXY_SCRIPT = "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
_LAYERWISE_PROXY_SCRIPT = "examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py"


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

    @property
    def url(self):
        return f"http://{self.address}:{self.port}"


def _tiny_arguments(path: Path) -> list[str]:
    path = path.expanduser()
    preset = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(preset, dict) or preset.get("load_format") != "dummy":
        raise ValueError(f"{path} 必须指定 load_format 为 dummy")
    overrides = preset.get("hf_overrides")
    if not isinstance(overrides, dict) or not overrides:
        raise ValueError(f"{path} 必须通过 hf_overrides 定义小模型")
    return [
        "--served-model-name", preset["served_model_name"],
        "--load-format", "dummy", "--dtype", preset["dtype"],
        "--hf-overrides", json.dumps({**overrides, "quantization_config": None}),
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


def _parse_devices(value: str) -> dict[str, list[int]]:
    prefill, separator, decode = value.partition(":")
    try:
        p = parse_npu_ids(prefill, "--devices P")
        d = parse_npu_ids(decode, "--devices D") if separator else p
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return {"prefill": p, "decode": d}


def _remote_revision(node, worktree: Path) -> str:
    command = in_container(
        node["host"], node["container"], "git", "-c", f"safe.directory={worktree}",
        "-C", str(worktree), "rev-parse", "HEAD",
    )
    try:
        return subprocess.check_output(command, stdin=subprocess.DEVNULL, text=True, timeout=12).strip()
    except subprocess.SubprocessError as error:
        raise RuntimeError(f"{node['host']}/{node['container']} 无法读取 {worktree} 的 HEAD：{error}") from error


def _node_revision(node: dict, home: Path, worktree: str, *, report: bool = False, script_dir: Path | None = None) -> str:
    path = (script_dir or checkout_path(home)) / _WORKSPACE / worktree
    if report:
        print(f"{node['host']}/{node['container']} 检查工作树 {path} 的 HEAD", flush=True)
    revision = _remote_revision(node, path)
    if report:
        print(f"{node['host']} 工作树 HEAD={revision}", flush=True)
    return revision


def services(config, group, directory, *, tiny_random=None, devices=None, dry_run=False, prepare=False,
             script_dirs=None, expected_commit=None, expected_core_commit=None):
    p, d = config["prefill"], config["decode"]
    selected = config["groups"][group]
    scenarios, scenario_files = {}, {}
    for role in ("prefill", "decode"):
        scenarios[role], scenario_files[role] = scenario_file(selected[role]["config"], directory)
    validate_vllm_serve_group(scenarios, directory, group)
    if devices is None:
        device_counts = {role: len(config[role]["devices"]) for role in ("prefill", "decode")}
    else:
        for role in ("prefill", "decode"):
            rank_size = prod(scenarios[role].get(key, 1) for key in (
                "tensor-parallel-size", "pipeline-parallel-size", "prefill-context-parallel-size",
            ))
            dp, remainder = divmod(len(devices[role]), rank_size)
            if remainder:
                raise ValueError(f"{role} 的 --devices 数量必须是 TP×PP×PCP（{rank_size}）的整数倍")
            scenarios[role]["data-parallel-size"] = dp
        _sync_mooncake_topology(scenarios)
        device_counts = {role: len(devices[role]) for role in ("prefill", "decode")}
    validate_vllm_serve_group(scenarios, directory, group, device_counts)
    p_ip, d_ip = deployment_addresses(config, preview=dry_run or prepare)
    direct = "127.0.0.1,localhost" if prepare else f"127.0.0.1,localhost,{p_ip},{d_ip}"
    no_proxy = {"NO_PROXY": direct, "no_proxy": direct}
    worktree = ascend_worktree(config, group)
    core_name = core_worktree(config, group)
    runtime_dir = config.get("runtime_dir")
    symbols = config.get("required_op_symbols", [])
    setup = config.get("setup") or ""
    installer = Path(__file__).with_name("runtime_prepare.py").read_text(encoding="utf-8") if prepare and not dry_run else ""
    check = Path(__file__).with_name("runtime_check.py").read_text(encoding="utf-8") if worktree and not dry_run else ""
    model_args = (
        ["--served-model-name", config["served_model"]]
        if tiny_random is None else _tiny_arguments(tiny_random)
    )
    if prepare and not dry_run:
        print("读取 P/D 容器 HOME 并解析部署源码路径", flush=True)
    p_home, d_home = (container_home(node, dry_run=dry_run) for node in (p, d))
    p_scripts, d_scripts = script_dirs or (checkout_path(p_home), checkout_path(d_home))
    commit, core_commit = expected_commit, expected_core_commit if core_name else None
    # 按 worktree 选择源码；只有同一次 prepare 完成的快照须固定 HEAD，修复后可重新 prepare。
    if worktree and not dry_run:
        p_commit, d_commit = (
            _node_revision(node, home, worktree, report=prepare, script_dir=script_dir)
            for node, home, script_dir in ((p, p_home, p_scripts), (d, d_home, d_scripts))
        )
        if p_commit != d_commit:
            raise ValueError(f"{worktree} 的 P/D 提交不一致：P={p_commit}，D={d_commit}")
        if expected_commit is not None and p_commit != expected_commit:
            raise ValueError(f"固化工作树 {worktree} 的 HEAD={p_commit}，预期={expected_commit}；请重新 prepare")
        commit = p_commit
        if prepare:
            print(f"P/D 工作树提交一致（{commit}）", flush=True)
    if core_name and not dry_run:
        p_core, d_core = (
            _node_revision(node, home, core_name, report=prepare, script_dir=script_dir)
            for node, home, script_dir in ((p, p_home, p_scripts), (d, d_home, d_scripts))
        )
        if p_core != d_core:
            raise ValueError(f"vLLM Core {core_name} 的 P/D 提交不一致：P={p_core}，D={d_core}")
        if expected_core_commit is not None and p_core != expected_core_commit:
            raise ValueError(f"固化 Core 工作树 {core_name} 的 HEAD={p_core}，预期={expected_core_commit}；请重新 prepare")
        core_commit = p_core
    runtime_suffix = commit[:12] if commit else "<HEAD前12位>"
    if core_name:
        runtime_suffix += "-core-" + (core_commit[:12] if core_commit else "<Core HEAD前12位>")

    def vllm(role, node, ip, home, script_dir):
        address, port = ip, node["port"]
        environment = {
            **no_proxy,
            **config.get("env", {}),
            **node.get("env", {}),
            **({} if prepare else {"VLLM_HOST_IP": address, "HCCL_IF_IP": address}),
        }
        scenario = scenarios[role]
        config_file = scenario_files[role]
        transfer = scenario["kv-transfer-config"]
        # CLI 覆盖完整连接器配置，使 MultiConnector 的子端口随部署变化。
        _bind_kv_transfer(transfer, node["kv_port"], tiny=tiny_random is not None)
        entrypoint = ["vllm"]
        model = expand_home(node["model"], home)
        probe = ["command", "-v", "vllm"]
        checkout = python = None
        core = script_dir / _WORKSPACE / core_name if core_name else None
        if worktree:
            checkout = script_dir / _WORKSPACE / worktree
            runtime_root = script_dir.parent / "runtimes" / worktree if script_dirs else Path(expand_home(runtime_dir, home))
            if core_name:
                runtime_root = runtime_root / "core" / core_name
            python = runtime_root / f"runtime-{runtime_suffix}/bin/python"
            entrypoint = [str(python), "-m", "vllm.entrypoints.cli.main"]
            if commit is not None:
                check_args = [str(checkout), commit, str(core) if core else "", core_commit or "", *symbols]
                probe = [str(python), "-c", check, *check_args]
                if prepare:
                    frozen = ["--frozen"] if script_dirs is not None else []
                    probe = ["python3", "-c", installer, *frozen, model, probe[0], *probe[2:]]
        preflight = ("bash", "-ec", setup + "\n" + shlex.join(probe))
        shell_exec = 'exec "$@"'
        prefix = [*entrypoint, "serve", model]
        temp_dirs = _CACHE_DIRS
        if tiny_random is not None:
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
        command = [
            *prefix, *model_args, "--host", address, "--port", str(port),
            "--data-parallel-address", address, "--data-parallel-rpc-port", str(node["rpc_port"]),
        ]
        if devices is None:
            environment.setdefault("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, node["devices"])))
        else:
            selected_ids = devices[role]
            rank_size = prod(scenario.get(key, 1) for key in (
                "tensor-parallel-size", "pipeline-parallel-size", "prefill-context-parallel-size",
            ))
            dp, remainder = divmod(len(selected_ids), rank_size)
            if remainder:
                raise ValueError(f"{role} 的 --devices 数量必须是 TP×PP×PCP（{rank_size}）的整数倍")
            environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, selected_ids))
            command.extend(["--data-parallel-size", str(dp), "--data-parallel-size-local", str(dp)])
        command.extend([
            "--kv-transfer-config", json.dumps(transfer), "--config",
            str(synced_path(config_file, script_dir)) if isinstance(config_file, Path) else f"<generated>/{group}-{role}.yaml",
        ])
        if setup or tiny_random is not None:
            command = ["bash", "-c", setup + "\n" + shell_exec, "vllm", *command]
        return Service(
            role, node["host"], node["container"], address, port, command, environment, script_dir,
            config_file=config_file, temp_dirs=temp_dirs, preflight=preflight, commit=commit,
            worktree=checkout, python=python, core=core, core_commit=core_commit,
        )

    prefill = vllm("prefill", p, p_ip, p_home, p_scripts)
    decode = vllm("decode", d, d_ip, d_home, d_scripts)
    proxy = config["proxy"]
    if proxy_spec := selected.get("proxy"):
        proxy_command = [expand_home(arg, d_home) for arg in proxy_spec["command"]]
    else:
        layerwise = _uses_layerwise_mooncake(scenarios["decode"]["kv-transfer-config"])
        script = _LAYERWISE_PROXY_SCRIPT if layerwise else _PROXY_SCRIPT
        proxy_command = ["python3", str(decode.worktree / script)]
    command = [
        *proxy_command,
        "--host", decode.address, "--port", str(proxy["port"]),
        "--prefiller-hosts", prefill.address, "--prefiller-ports", str(prefill.port),
        "--decoder-hosts", decode.address, "--decoder-ports", str(decode.port),
    ]
    return prefill, decode, Service(
        "proxy", decode.host, decode.container, decode.address, proxy["port"], command,
        {**no_proxy, "ASCEND_RT_VISIBLE_DEVICES": ""},
        decode.checkout,
        commit=commit,
        worktree=decode.worktree if script_dirs and proxy_spec is None else None,
    )


def check_running(processes, logs):
    for role, process in processes:
        if (code := process.poll()) is not None:
            raise RuntimeError(f"{role} 已退出（{code}），日志 {logs / (role + '.log')}")


def wait_ready(service, decode, processes, logs, *, stop_at=None, cancel=None):
    path = "/healthcheck" if service.role == "proxy" else "/health"
    url = service.url + path
    probe = in_container(
        decode.host, decode.container, "curl", "--noproxy", "*", "-fsS",
        "--max-time", "2", "-o", "/dev/null", url,
    )
    while cancel is None or not cancel.is_set():
        # 权重加载没有总时限；单次探测仍须有界，避免连接卡死。
        probe_timeout = 8 if stop_at is None else min(8, stop_at - time.time())
        if probe_timeout <= 0:
            raise TimeoutError(f"{service.role} 等待就绪时已到停机时间，日志 {logs / (service.role + '.log')}")
        check_running(processes, logs)
        try:
            result = subprocess.run(probe, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, timeout=probe_timeout, check=False)
            if result.returncode == 0:
                observed = time.monotonic()
                check_running(processes, logs)
                print(f"{service.role} 就绪 {url}", flush=True)
                return observed
        except subprocess.TimeoutExpired:
            pass
        if cancel is None:
            time.sleep(1)
        elif cancel.wait(1):
            break


def _check_resume(config: dict, group: str, directory: Path, previous: Path, candidates: list[Stage]) -> None:
    from experiment.orchestration.benchmark import discover_gpqa_inputs, read_gpqa
    from experiment.orchestration.results import (
        check_resume_config,
        gpqa_questions,
        resume_predictions,
    )

    print(f"检查 GPQA 续跑归档 {previous / 'aisbench-results.tar.gz'}", flush=True)
    if not (previous / "aisbench-results.tar.gz").is_file():
        raise ValueError(f"未找到 GPQA 续跑归档：{previous / 'aisbench-results.tar.gz'}")
    resolved = {}
    if len(candidates) == 1:
        stage = candidates[0]
    else:
        decode_home = container_home(config["decode"])
        resolved = discover_gpqa_inputs(config, directory, candidates, decode_home)
        if len(resolved) != 1:
            raise ValueError("prepare --reuse 需要唯一的完整 GPQA Diamond 阶段，可通过 --stage 指定")
        stage = next(stage for stage in candidates if stage.id in resolved)
    settings = config["benchmark"]
    roles = ("prefill", "decode")
    scenarios, scenario_configs = {}, {}
    for role in roles:
        scenario_configs[role], scenarios[role] = scenario_file(config["groups"][group][role]["config"], directory)
    validate_vllm_serve_group(
        scenario_configs, directory, group,
        {role: len(config[role]["devices"]) for role in roles},
    )
    task_config = directory / stage.config
    tokenizer = settings.get("tokenizer_path") or config["decode"]["model"]
    model = {"served": config["served_model"], "tokenizer": tokenizer, **{role: config[role]["model"] for role in roles}}
    # 绝对路径和普通参数可先与归档比较，容器 HOME 只在确实需要时读取。
    print("核对 AISBench 精度配置、P/D 场景与模型路径", flush=True)
    check_resume_config(previous, stage, task_config, scenarios, {
        key: value for key, value in model.items() if key == "served" or not (value == "~" or value.startswith("~/"))
    })
    print("读取 P/D 容器 HOME 并解析模型和源码路径", flush=True)
    if not resolved:
        decode_home = container_home(config["decode"])
        resolved = discover_gpqa_inputs(config, directory, [stage], decode_home)
        if stage.id not in resolved:
            raise ValueError(f"--reuse 需要完整 GPQA Diamond 精度任务：{stage.id}")
    dataset = Path(resolved[stage.id])
    stage = replace(stage, gpqa_dataset=str(dataset))
    homes = {"prefill": container_home(config["prefill"]), "decode": decode_home}
    for key, role in (("prefill", "prefill"), ("decode", "decode"), ("tokenizer", "decode")):
        model[key] = expand_home(model[key], homes[role])
    worktree = ascend_worktree(config, group)
    commits = [_node_revision(config[role], homes[role], worktree, report=True) for role in roles]
    core = core_worktree(config, group)
    core_commits = [_node_revision(config[role], homes[role], core, report=True) if core else None for role in roles]
    print(f"读取并核对 D 容器 GPQA 数据集 {dataset}", flush=True)
    content = read_gpqa(config, dataset)
    questions = gpqa_questions(content)
    digest = hashlib.sha256(content).hexdigest()
    print(f"GPQA 数据集 {len(questions)} 题，SHA256={digest}，核对归档预测和标准答案", flush=True)
    run = resume_predictions(previous, stage, task_config, scenarios, model, commits, digest, questions, core_commits=core_commits)
    print(f"GPQA 归档兼容性校验通过，可复用 {len(run.predictions)}/{len(questions)} 条成功预测", flush=True)


def _preflight(plan, logs: Path, *, stop_at: float | None = None, prepare: bool = False) -> None:
    logs.mkdir(parents=True, exist_ok=True)
    phase = "prepare" if prepare else "preflight"
    label = "准备" if prepare else "预检"
    for service in plan[:2]:
        if service.worktree is not None:
            action = "prepare · 安装" if prepare else "run · 启动目录"
            print(title(f"【{action} · {service.role}】{service.host}/{service.container}"), flush=True)
            print(f"  vLLM-Ascend：{service.worktree}\n  Python：{service.python}", flush=True)
            print(f"  vLLM Core：{service.core or '复用容器内安装'}", flush=True)
        log = logs / f"{service.role}-{phase}.log"
        environment = {**service.environment, "ASCEND_RT_VISIBLE_DEVICES": ""}
        command = ["env", *(f"{key}={value}" for key, value in environment.items()), *service.preflight]
        transport = in_container(service.host, service.container, "bash", "-lc", shlex.join(command))
        if prepare:
            print(f"{service.role} {service.host}/{service.container} 开始准备 runtime，日志 {log}", flush=True)
            status = stream_prepare(transport, log)
        else:
            remaining = 30 if stop_at is None else min(30, stop_at - time.time())
            if remaining <= 0:
                raise TimeoutError(f"{service.role} 预检已到截止时间")
            with log.open("wb") as output:
                try:
                    status = subprocess.run(transport, stdin=subprocess.DEVNULL, stdout=output,
                                            stderr=subprocess.STDOUT, timeout=remaining, check=False).returncode
                except subprocess.TimeoutExpired as error:
                    raise TimeoutError(f"{service.role} runtime {label}超时，日志 {log}") from error
        if status:
            raise RuntimeError(f"{service.role} runtime {label}失败（{status}），日志 {log}")
        print(f"{service.role} runtime {label}通过，日志 {log}", flush=True)


def _service_id(service: Service) -> str:
    digest = hashlib.sha256(json.dumps(
        [service.role, service.address, service.port, service.commit, service.command, service.environment,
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
        return subprocess.check_output(transport, stdin=subprocess.DEVNULL, text=True, timeout=22).strip()
    except subprocess.SubprocessError as error:
        error_type = CleanupError if action == "stop" else RuntimeError
        raise error_type(f"{service.role} {service.url} 无法{('确认回收' if action == 'stop' else '确认运行状态')}") from error


def _check_devices(service: Service, *, allow_low_activity_processes: bool = False) -> None:
    ids = service.environment["ASCEND_RT_VISIBLE_DEVICES"]
    devices = parse_npu_ids(ids, "ASCEND_RT_VISIBLE_DEVICES")
    print(f"{service.role} {service.host} 检查目标 NPU [{ids}] 的进程占用（宿主机 npu-smi）", flush=True)

    def query(*args: str) -> str:
        return subprocess.check_output(
            on_host(service.host, "npu-smi", "info", *args),
            stdin=subprocess.DEVNULL, text=True, timeout=20,
        )

    try:
        for line in load_npu_summary().require_unoccupied_devices(
            query, devices, allow_low_activity_processes=allow_low_activity_processes,
        ):
            print(f"  {line}", flush=True)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"{service.role} {service.host} 目标 NPU 不可用，未启动本组服务：\n{error}") from error

@contextmanager
def running_services(plan, logs, *, stop_at=None, parallel_start=False, allow_low_activity_processes=False):
    logs.mkdir(parents=True, exist_ok=True)
    print(f"本次部署日志在 {logs}", flush=True)
    processes = []
    states = []
    with ExitStack() as cleanup:
        with StartupTiming(logs, (service.role for service in plan), parallel_start=parallel_start) as startup:
            for service in plan:
                identity = _service_id(service)
                status = _service_control(service, "inspect", identity)
                if status not in {"free", identity}:
                    raise RuntimeError(f"{service.role} {service.url} 已占用，无法确认是当前组的服务")
                reuse = status == identity
                startup.services[service.role].reused = reuse
                states.append((service, identity, reuse))
            # 先确认身份，再检查所有需要新启动的后端。不能把复用服务自己的 worker 当成冲突。
            for service, _, reuse in states:
                if service.role != "proxy" and not reuse:
                    _check_devices(service, allow_low_activity_processes=allow_low_activity_processes)

            def wait(service, cancel=None):
                observed = wait_ready(service, plan[1], processes, logs, stop_at=stop_at, cancel=cancel)
                if observed is not None:
                    startup.ready(service.role, observed)

            # P 和 D 的本地初始化互不依赖。Proxy 必须等两端就绪后才接收流量。
            batches = (states[:2], states[2:]) if parallel_start else ((state,) for state in states)
            for batch in batches:
                for service, identity, reuse in batch:
                    if service.worktree is not None and service.python is not None:
                        print(f"{service.role} {service.host}/{service.container}\n"
                              f"  vLLM-Ascend：{service.worktree}\n  Python：{service.python}", flush=True)
                    if reuse:
                        # 换组前回收本次接管的服务，腾出下一组所需端口。
                        cleanup.callback(_service_control, service, "stop", identity)
                        print(f"{service.role} 复用身份匹配的服务 {service.url}", flush=True)
                    else:
                        print(f"{service.role} 启动 {service.url}", flush=True)
                        log = logs / (service.role + ".log")
                        startup.launch(service.role)
                        process = launch(
                            service.host, service.container, service.command, log,
                            checkout=service.checkout, environment=service.environment, config_file=service.config_file,
                            bind=(service.address, service.port), stop_at=stop_at,
                            temp_dirs=service.temp_dirs, service_id=identity,
                            cwd=service.worktree,
                        )
                        cleanup.callback(close_process, process, service.role, log)
                        processes.append((service.role, process))
                if len(batch) == 1:
                    wait(batch[0][0])
                else:
                    cancel = Event()
                    with ThreadPoolExecutor(max_workers=len(batch)) as probes:
                        try:
                            futures = [probes.submit(wait, service, cancel) for service, _, _ in batch]
                            for future in as_completed(futures):
                                future.result()
                        finally:
                            cancel.set()
        yield processes, [(service, identity) for service, identity, reuse in states if reuse]


def collect_metrics(plan, logs):
    decode = plan[1]
    for service in plan[:2]:
        command = in_container(
            decode.host, decode.container, "curl", "--noproxy", "*", "-fsS",
            "--max-time", "3", service.url + "/metrics",
        )
        with (logs / f"{service.role}-metrics.txt").open("wb") as output:
            subprocess.run(command, stdout=output, timeout=12, check=False)


def deploy(plan, logs, *, ready_file=None, stop_at=None, parallel_start=False, allow_low_activity_processes=False):
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "launch.json").write_text(json.dumps([
        {"role": s.role, "host": s.host, "container": s.container, "command": s.command, "env": s.environment, "commit": s.commit,
         "worktree": str(s.worktree) if s.worktree is not None else None,
         "python": str(s.python) if s.python is not None else None,
         "core": str(s.core) if s.core is not None else None, "core_commit": s.core_commit}
        for s in plan
    ], indent=2) + "\n", encoding="utf-8")
    _preflight(plan, logs, stop_at=stop_at)
    with running_services(plan, logs, stop_at=stop_at, parallel_start=parallel_start,
                          allow_low_activity_processes=allow_low_activity_processes) as (processes, reused):
        print(f"请求入口 {plan[2].url}/v1", flush=True)

        def check_active():
            check_running(processes, logs)
            for service, identity in reused:
                if _service_control(service, "inspect", identity) != identity:
                    raise RuntimeError(f"{service.role} {service.url} 已退出或身份变化")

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
    parser.add_argument("--tiny-random", type=Path, help="用 JSON 配方和各容器内的模型配置及 tokenizer 初始化随机权重")
    parser.add_argument(
        "--devices", type=_parse_devices, metavar="P_IDS[:D_IDS]",
        help="逗号分隔的 NPU 全局 ID，可用冒号分别指定 P/D。保持 TP 等规模并按选卡数调整 DP",
    )
    parser.add_argument(
        "--allow-low-activity-processes", action="store_true",
        help="允许目标卡可见进程合计≤4096 MiB且NPU利用率≤3%%；缺省拒绝任何占卡进程",
    )
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument("--dry-run", action="store_true", help="打印命令或准备计划")
    mode.add_argument("--preflight", action="store_true", help="只检查两端 runtime，不启动模型服务")
    mode.add_argument("--prepare", action="store_true", help="在已准备的容器中校验模型并安装缺失的 runtime")
    parser.add_argument("--reuse", type=Path, help="配合 --prepare，只读核对 GPQA 续跑归档与目标配置")
    parser.add_argument("--stage", help="配合 --prepare --reuse，选择完整 GPQA Diamond 阶段")
    parser.add_argument("--output", type=Path, help="本地服务日志目录")
    parser.add_argument("--ready-file", type=Path, help="部署就绪时创建此文件，收到 stdin EOF 时回收服务")
    parser.add_argument("--config-dir", type=Path, help="部署清单中相对配置路径的基准目录")
    parser.add_argument("--script-dirs", nargs=2, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--expected-commit", help=argparse.SUPPRESS)
    parser.add_argument("--expected-core-commit", help=argparse.SUPPRESS)
    parser.add_argument("--stop-at", type=float, help="停止服务的 Unix 时间戳")
    args = parser.parse_args()
    try:
        config = load_snapshot(args.config) if args.script_dirs else load_deployment(args.config)
        directory = args.config_dir or args.config.resolve().parent
        worktree = ascend_worktree(config, args.group)
        if args.prepare and not worktree:
            raise ValueError(f"prepare 需要在 {args.group} 配置 vllm_ascend_worktree")
        if args.stage is not None and args.reuse is None:
            raise ValueError("--stage 需要 --prepare --reuse")
        if args.reuse is not None:
            from experiment.orchestration.benchmark import full_gpqa_stage

            candidates = [stage for stage in stages(config["benchmark"])
                          if (args.stage is None or stage.id == args.stage) and full_gpqa_stage(stage)]
            if not args.prepare or not candidates:
                raise ValueError("--reuse 需要 --prepare 和完整 GPQA Diamond 精度任务，且不能使用原生 --reuse")
            if args.dry_run:
                label = " / ".join(stage.id for stage in candidates)
                print(f"{args.group}/{label}：只读核对 GPQA 续跑归档 {args.reuse} 与目标配置、源码提交及数据集")
            else:
                _check_resume(config, args.group, directory, args.reuse, candidates)
            return 0
        parallel_start = config.get("parallel_start", False)
        logs = None if args.dry_run else args.output or Path(tempfile.mkdtemp(prefix="vllm-pd-"))
        plan = services(
            config, args.group, directory, tiny_random=args.tiny_random, devices=args.devices,
            dry_run=args.dry_run, prepare=args.prepare,
            script_dirs=args.script_dirs, expected_commit=args.expected_commit, expected_core_commit=args.expected_core_commit,
        )
        if args.dry_run:
            if args.prepare:
                print(f"{args.group}：校验模型并准备工作树 {worktree} 的 runtime")
                for service in plan[:2]:
                    image = config[service.role]["image"]
                    print(f"{service.role}  {service.host}/{service.container}  镜像 {image}，runtime {service.python}")
                print("prepare 检查两端宿主机，按需同步工具、拉取镜像、用 bindfs 创建或恢复并启动容器")
                print("按需同步部署脚本和选定工作树，不同步模型权重")
                if core := core_worktree(config, args.group):
                    print(f"同步、固化并安装显式指定的 vLLM Core 工作树：{core}")
                else:
                    print("复用容器内已有的 vLLM Core，不同步、固化或安装 Core")
                print("冻结目录缺少原生产物时按需构建 Ascend 扩展，不全量编译 ACLNN 算子")
                print("检查 P/D 工作树提交、模型配置与分片、Python 导入路径及清单要求的原生算子")
                return 0
            if parallel_start:
                print("P/D 并行启动，两端就绪后启动 Proxy")
            for service in plan:
                print(f"{service.role}  {service.host}/{service.container}  {service.url}")
                if args.script_dirs and service.python:
                    print(f"  vLLM-Ascend：{service.worktree}\n  Python：{service.python}")
                command = service.command
                if args.devices is not None and service.role in args.devices:
                    command = ["env", f"ASCEND_RT_VISIBLE_DEVICES={service.environment['ASCEND_RT_VISIBLE_DEVICES']}", *command]
                print("  " + shlex.join(command))
            return 0
        assert logs is not None
        if args.preflight or args.prepare:
            _preflight(plan, logs, stop_at=args.stop_at, prepare=args.prepare)
            if args.prepare:
                print(f"{args.group} 准备通过，日志 {logs}", flush=True)
            return 0
        if args.ready_file is None:
            print("Ctrl-C 停止本次部署", flush=True)
        signal.signal(signal.SIGTERM, interrupt_on_signal)
        deploy(plan, logs, ready_file=args.ready_file, stop_at=args.stop_at, parallel_start=parallel_start,
               allow_low_activity_processes=args.allow_low_activity_processes)
    except KeyboardInterrupt:
        return 130
    except CleanupError as error:
        print(f"error: {error}", file=sys.stderr)
        return CLEANUP_FAILED
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
