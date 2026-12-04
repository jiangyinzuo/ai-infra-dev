#!/usr/bin/env python3
"""从 WSL 启动两台已有容器中的 vLLM-Ascend PD 服务，Ctrl-C 停止本次部署。"""

import argparse
import hashlib
import json
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from math import prod
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multi_machine_pd_experiment.deployment import ascend_worktree, load_deployment
from multi_machine_pd_experiment.network import deployment_addresses
from multi_machine_pd_experiment.remote_process import (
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
    synced_path,
)
from serve_resources import parse_npu_ids
from ssh_common.remote import host_alias

_CACHE_DIRS = ("TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR")
_WORKSPACE = Path("code/vllm-ascend-workspace")
_PROXY_SCRIPT = "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"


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
    config_file: Path | None = None
    temp_dirs: tuple[str, ...] = _CACHE_DIRS
    preflight: tuple[str, ...] = ()
    commit: str | None = None

    def __post_init__(self):
        host_alias(self.host)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.container):
            raise ValueError(f"{self.role}.container 必须为容器名称或 ID")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError(f"{self.role}.port 必须在 1 到 65535 之间")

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


def _serve_override_args(overrides: dict[str, object]) -> Iterator[str]:
    for key, value in overrides.items():
        if key == "kv-transfer-config":
            continue
        if not isinstance(key, str) or key == "config" or not re.fullmatch(r"[a-z][a-z0-9-]*", key):
            raise ValueError(f"无效的 serve_overrides 参数名：{key!r}")
        if isinstance(value, bool):
            yield f"--{key}" if value else f"--no-{key}"
        elif isinstance(value, dict):
            yield f"--{key}"
            yield json.dumps(value)
        elif isinstance(value, (str, int, float)):
            yield f"--{key}"
            yield str(value)
        else:
            raise ValueError(f"serve_overrides.{key} 必须是标量或映射")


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


def services(config, group, directory, *, tiny_random=None, devices=None, dry_run=False, prepare=False):
    p, d = config["prefill"], config["decode"]
    p_ip, d_ip = deployment_addresses(config, preview=dry_run or prepare)
    direct = "127.0.0.1,localhost" if prepare else f"127.0.0.1,localhost,{p_ip},{d_ip}"
    no_proxy = {"NO_PROXY": direct, "no_proxy": direct}
    selected = config["groups"][group]
    worktree = ascend_worktree(config, group)
    runtime_dir = config.get("runtime_dir")
    symbols = config.get("required_op_symbols", [])
    if "commit" in selected:
        raise ValueError(f"{group} 请删除 commit，部署时读取工作树 HEAD")
    if "executable" in selected or any("executable" in selected[role] for role in ("prefill", "decode")):
        raise ValueError(f"{group} 请改用 runtime_dir 和 vllm_ascend_worktree 配置 vLLM 环境")
    setup = config.get("setup") or ""
    installer = Path(__file__).with_name("runtime_prepare.py").read_text(encoding="utf-8") if prepare and not dry_run else ""
    check = Path(__file__).with_name("runtime_check.py").read_text(encoding="utf-8") if worktree and not dry_run else ""
    model_args = (
        ["--served-model-name", config["served_model"]]
        if tiny_random is None else _tiny_arguments(tiny_random)
    )
    p_home, d_home = (container_home(node, dry_run=dry_run) for node in (p, d))
    commit = None
    # 我们根据worktree确定需要测试的代码，而非commit，是因为代码可能会临时测出bug，此时我们允许agent定位问题，提交修复后继续在该worktree下测试
    if worktree and not dry_run:
        p_commit, d_commit = (
            _remote_revision(node, checkout_path(node, home) / _WORKSPACE / worktree)
            for node, home in ((p, p_home), (d, d_home))
        )
        if p_commit != d_commit:
            raise ValueError(f"{worktree} 的 P/D 提交不一致：P={p_commit}，D={d_commit}")
        commit = p_commit
    runtime_suffix = commit[:12] if commit else "<HEAD前12位>"

    def vllm(role, node, ip, home):
        address, port = ip, node["port"]
        environment = {
            **no_proxy,
            **config.get("env", {}),
            **node.get("env", {}),
            **({} if prepare else {"VLLM_HOST_IP": address, "HCCL_IF_IP": address}),
        }
        settings = selected[role]
        config_file = (directory / settings["config"]).resolve()
        checkout = checkout_path(node, home)
        with config_file.open(encoding="utf-8") as file:
            scenario = yaml.safe_load(file)
        overrides = settings.get("serve_overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{group}.{role}.serve_overrides 必须是映射")
        # 仍由 vLLM 读取原场景，让平台差异沿用原生 CLI > YAML 的优先级。
        scenario.update(overrides)
        transfer = scenario["kv-transfer-config"]
        if "kv-transfer-config" in overrides:
            transfer = deepcopy(transfer)
        # CLI 覆盖完整连接器配置，使 MultiConnector 的子端口随部署变化。
        _bind_kv_transfer(transfer, node["kv_port"], tiny=tiny_random is not None)
        entrypoint = ["vllm"]
        model = expand_home(node["model"], home)
        probe = ["command", "-v", "vllm"]
        if worktree:
            python = Path(expand_home(runtime_dir, home)) / f"runtime-{runtime_suffix}/bin/python"
            entrypoint = [str(python), "-m", "vllm.entrypoints.cli.main"]
            if commit is not None:
                probe = [str(python), "-c", check, str(checkout / _WORKSPACE / worktree), commit, *symbols]
                if prepare:
                    probe = ["python3", "-c", installer, model, probe[0], *probe[2:]]
        preflight = ("bash", "-ec", setup + "\n" + shlex.join(probe))
        shell_exec = 'exec "$@"'
        prefix = [*entrypoint, "serve", model]
        temp_dirs = _CACHE_DIRS
        if tiny_random is not None:
            # vLLM 从模型目录读配置，Ascend 也从这里自动探测 ModelSlim。只复制启动所需的元数据。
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
            *prefix, *_serve_override_args(overrides), *model_args, "--host", address, "--port", str(port),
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
            "--kv-transfer-config", json.dumps(transfer), "--config", str(synced_path(config_file, checkout)),
        ])
        if setup or tiny_random is not None:
            command = ["bash", "-c", setup + "\n" + shell_exec, "vllm", *command]
        return Service(
            role, node["host"], node["container"], address, port, command, environment, checkout,
            config_file=config_file, temp_dirs=temp_dirs, preflight=preflight, commit=commit,
        )

    prefill = vllm("prefill", p, p_ip, p_home)
    decode = vllm("decode", d, d_ip, d_home)
    proxy = config["proxy"]
    if proxy["port"] == decode.port:
        raise ValueError("Proxy 与 D 共用容器，需要不同的 HTTP 端口")
    if "proxy" in selected:
        proxy_command = [expand_home(arg, d_home) for arg in selected["proxy"]["command"]]
    elif worktree:
        proxy_command = ["python3", str(decode.checkout / _WORKSPACE / worktree / _PROXY_SCRIPT)]
    else:
        raise ValueError(f"{group} 请指定 proxy.command 或 vllm_ascend_worktree")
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
    )


def check_running(processes, logs):
    for role, process in processes:
        if (code := process.poll()) is not None:
            raise RuntimeError(f"{role} 已退出（{code}），日志 {logs / (role + '.log')}")


def wait_ready(service, decode, processes, logs, timeout):
    path = "/healthcheck" if service.role == "proxy" else "/health"
    url = service.url + path
    probe = in_container(
        decode.host, decode.container, "curl", "--noproxy", "*", "-fsS",
        "--max-time", "2", "-o", "/dev/null", url,
    )
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        check_running(processes, logs)
        try:
            result = subprocess.run(probe, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, timeout=min(remaining, 8), check=False)
            if result.returncode == 0:
                check_running(processes, logs)
                print(f"{service.role} 就绪 {url}", flush=True)
                return
        except subprocess.TimeoutExpired:
            pass
        time.sleep(1)
    raise RuntimeError(f"从 D 容器访问 {url} 超时，日志 {logs / (service.role + '.log')}")


def _preflight(plan, logs: Path, *, stop_at: float | None = None, prepare: bool = False) -> None:
    logs.mkdir(parents=True, exist_ok=True)
    phase = "prepare" if prepare else "preflight"
    label = "准备" if prepare else "预检"
    for service in plan[:2]:
        log = logs / f"{service.role}-{phase}.log"
        environment = {**service.environment, "ASCEND_RT_VISIBLE_DEVICES": ""}
        command = ["env", *(f"{key}={value}" for key, value in environment.items()), *service.preflight]
        transport = in_container(service.host, service.container, "bash", "-lc", shlex.join(command))
        remaining = None if prepare else (30 if stop_at is None else min(30, stop_at - time.time()))
        if remaining is not None and remaining <= 0:
            raise TimeoutError(f"{service.role} 预检已到截止时间")
        with log.open("wb") as output:
            if prepare:
                print(f"{service.role} {service.host}/{service.container} 开始准备 runtime，日志 {log}", flush=True)
                with subprocess.Popen(transport, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT) as process:
                    assert process.stdout is not None
                    while chunk := process.stdout.read1(65536):
                        output.write(chunk)
                        output.flush()
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.flush()
                    status = process.wait()
            else:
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
        [service.role, service.address, service.port, service.commit, service.command, service.environment],
        sort_keys=True,
    ).encode())
    if service.config_file is not None:
        digest.update(service.config_file.read_bytes())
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


@contextmanager
def running_services(plan, timeout, logs, *, stop_at=None, parallel_start=False):
    logs.mkdir(parents=True, exist_ok=True)
    print(f"本次部署日志在 {logs}", flush=True)
    processes = []
    states = []
    for service in plan:
        identity = _service_id(service)
        status = _service_control(service, "inspect", identity)
        if status not in {"free", identity}:
            raise RuntimeError(f"{service.role} {service.url} 已占用，无法确认是当前组的服务")
        states.append((service, identity, status == identity))
    # P 和 D 的本地初始化互不依赖。Proxy 必须等两端就绪后才接收流量。
    batches = (states[:2], states[2:]) if parallel_start else ((state,) for state in states)
    with ExitStack() as cleanup:
        for batch in batches:
            deadline = time.time() + timeout
            if stop_at is not None:
                deadline = min(deadline, stop_at)
            for service, identity, reuse in batch:
                if reuse:
                    # 换组前回收本次接管的服务，腾出下一组所需端口。
                    cleanup.callback(_service_control, service, "stop", identity)
                    print(f"{service.role} 复用身份匹配的服务 {service.url}", flush=True)
                else:
                    log = logs / (service.role + ".log")
                    process = launch(
                        service.host, service.container, service.command, log,
                        checkout=service.checkout, environment=service.environment, config_file=service.config_file,
                        bind=(service.address, service.port), stop_at=stop_at,
                        temp_dirs=service.temp_dirs, service_id=identity,
                    )
                    cleanup.callback(close_process, process, service.role, log)
                    processes.append((service.role, process))
            for service, _, _ in batch:
                wait_ready(service, plan[1], processes, logs, deadline - time.time())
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


def deploy(plan, timeout, logs, *, ready_file=None, stop_at=None, parallel_start=False):
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "launch.json").write_text(json.dumps([
        {"host": s.host, "container": s.container, "command": s.command, "env": s.environment, "commit": s.commit}
        for s in plan
    ], indent=2) + "\n", encoding="utf-8")
    _preflight(plan, logs, stop_at=stop_at)
    with running_services(plan, timeout, logs, stop_at=stop_at, parallel_start=parallel_start) as (processes, reused):
        print(f"请求入口 {plan[2].url}/v1", flush=True)
        if ready_file is not None:
            hold_until_closed(ready_file, lambda: check_running(processes, logs))
            collect_metrics(plan, logs)
        else:
            while True:
                check_running(processes, logs)
                for service, identity in reused:
                    if _service_control(service, "inspect", identity) != identity:
                        raise RuntimeError(f"{service.role} {service.url} 已退出或身份变化")
                time.sleep(2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="部署 deployment.yaml 文件")
    parser.add_argument("--group", required=True, help="deployment.yaml 中的部署组")
    parser.add_argument("--tiny-random", type=Path, help="用 JSON 配方和各容器内的模型配置及 tokenizer 初始化随机权重")
    parser.add_argument(
        "--devices", type=_parse_devices, metavar="P_IDS[:D_IDS]",
        help="逗号分隔的 NPU 全局 ID，可用冒号分别指定 P/D。保持 TP 等规模并按选卡数调整 DP",
    )
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument("--dry-run", action="store_true", help="打印命令或准备计划")
    mode.add_argument("--preflight", action="store_true", help="只检查两端 runtime，不启动模型服务")
    mode.add_argument("--prepare", action="store_true", help="校验模型和准备缺失的隔离 runtime")
    parser.add_argument("--output", type=Path, help="本地服务日志目录")
    parser.add_argument("--ready-file", type=Path, help="部署就绪时创建此文件，收到 stdin EOF 时回收服务")
    parser.add_argument("--config-dir", type=Path, help="部署清单中相对配置路径的基准目录")
    parser.add_argument("--stop-at", type=float, help="停止服务的 Unix 时间戳")
    args = parser.parse_args()
    try:
        config = load_deployment(args.config)
        directory = args.config_dir or args.config.resolve().parent
        worktree = ascend_worktree(config, args.group)
        if args.prepare and not worktree:
            raise ValueError(f"prepare 需要在 {args.group} 配置 vllm_ascend_worktree")
        timeout = config.get("startup_timeout", 600)
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("startup_timeout 必须为正整数")
        parallel_start = config.get("parallel_start", False)
        if type(parallel_start) is not bool:
            raise ValueError("parallel_start 必须为布尔值")
        if args.prepare and not args.dry_run:
            print(f"{args.group} 检查 P/D 容器和工作树 {worktree} 的 HEAD", flush=True)
        plan = services(
            config, args.group, directory, tiny_random=args.tiny_random, devices=args.devices,
            dry_run=args.dry_run, prepare=args.prepare,
        )
        if args.dry_run:
            if args.prepare:
                print(f"{args.group}：校验模型并准备工作树 {worktree} 的 runtime")
                for service in plan[:2]:
                    print(f"{service.role}  {service.host}/{service.container}  {config['runtime_dir']}/runtime-<HEAD前12位>")
                print("检查 P/D 工作树提交、模型配置与分片、Python 导入路径及清单要求的原生算子")
                return 0
            if parallel_start:
                print("P/D 并行启动，两端就绪后启动 Proxy")
            for service in plan:
                print(f"{service.role}  {service.host}/{service.container}  {service.url}")
                command = service.command
                if args.devices is not None and service.role in args.devices:
                    command = ["env", f"ASCEND_RT_VISIBLE_DEVICES={service.environment['ASCEND_RT_VISIBLE_DEVICES']}", *command]
                print("  " + shlex.join(command))
            return 0
        logs = args.output or Path(tempfile.mkdtemp(prefix="vllm-pd-"))
        if args.preflight or args.prepare:
            _preflight(plan, logs, stop_at=args.stop_at, prepare=args.prepare)
            return 0
        if args.ready_file is None:
            print("Ctrl-C 停止本次部署", flush=True)
        signal.signal(signal.SIGTERM, interrupt_on_signal)
        deploy(plan, timeout, logs, ready_file=args.ready_file, stop_at=args.stop_at, parallel_start=parallel_start)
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
