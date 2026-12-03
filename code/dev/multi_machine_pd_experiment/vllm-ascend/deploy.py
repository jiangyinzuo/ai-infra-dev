#!/usr/bin/env python3
"""从 WSL 启动两台已有容器中的 vLLM-Ascend PD 服务，Ctrl-C 停止本次部署。"""

import argparse
import json
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from ipaddress import IPv4Address
from math import prod
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from remote_process import (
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

    def __post_init__(self):
        host_alias(self.host)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.container):
            raise ValueError(f"{self.role}.container 必须为容器名称或 ID")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError(f"{self.role}.port 必须在 1 到 65535 之间")

    @property
    def url(self):
        return f"http://{self.address}:{self.port}"


def load_deployment(path):
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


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


def _parse_devices(value: str) -> dict[str, list[int]]:
    prefill, separator, decode = value.partition(":")
    try:
        p = parse_npu_ids(prefill, "--devices P")
        d = parse_npu_ids(decode, "--devices D") if separator else p
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return {"prefill": p, "decode": d}


def services(config, group, directory, *, tiny_random=None, devices=None, dry_run=False):
    p, d = config["prefill"], config["decode"]
    p_ip, d_ip = (IPv4Address(node["address"]) for node in (p, d))
    if p["host"] == d["host"] or p_ip == d_ip or any(ip.is_loopback or ip.is_unspecified for ip in (p_ip, d_ip)):
        raise ValueError("P 和 D 需要不同的 SSH 别名及两台机器可互访的 IPv4 地址")
    direct = f"127.0.0.1,localhost,{p_ip},{d_ip}"
    no_proxy = {"NO_PROXY": direct, "no_proxy": direct}
    selected = config["groups"][group]
    model_args = (
        ["--served-model-name", config["served_model"]]
        if tiny_random is None else _tiny_arguments(tiny_random)
    )
    p_home, d_home = (container_home(node, dry_run=dry_run) for node in (p, d))

    def vllm(role, node, ip, home):
        address, port = str(ip), node["port"]
        environment = {
            **no_proxy,
            **config.get("env", {}),
            **node.get("env", {}),
            "VLLM_HOST_IP": address,
            "HCCL_IF_IP": address,
        }
        settings = selected[role]
        config_file = (directory / settings["config"]).resolve()
        checkout = checkout_path(node, home)
        with config_file.open(encoding="utf-8") as file:
            scenario = yaml.safe_load(file)
        transfer = scenario["kv-transfer-config"]
        # CLI 覆盖完整连接器配置，使 MultiConnector 的子端口随部署变化。
        _bind_kv_transfer(transfer, node["kv_port"], tiny=tiny_random is not None)
        executable = expand_home(settings["executable"], home)
        model = expand_home(node["model"], home)
        setup = config.get("setup") or ""
        shell_exec = 'exec "$@"'
        prefix = [executable, "serve", model]
        temp_dirs = _CACHE_DIRS
        if tiny_random is not None:
            # vLLM 从模型目录读配置，Ascend 也从这里自动探测 ModelSlim。只复制启动所需的元数据。
            prefix = [executable, model]
            temp_dirs += ("VLLM_TINY_MODEL_DIR",)
            shell_exec = '''
cp -- "$2/config.json" "${VLLM_TINY_MODEL_DIR:?}/config.json" || exit
if [[ -f "$2/generation_config.json" ]]; then
    cp -- "$2/generation_config.json" "$VLLM_TINY_MODEL_DIR/generation_config.json" || exit
fi
exec "$1" serve "$VLLM_TINY_MODEL_DIR" --tokenizer "$2" "${@:3}"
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
            "--kv-transfer-config", json.dumps(transfer), "--config", str(synced_path(config_file, checkout)),
        ])
        if setup or tiny_random is not None:
            command = ["bash", "-c", setup + "\n" + shell_exec, "vllm", *command]
        return Service(
            role, node["host"], node["container"], address, port, command, environment, checkout,
            config_file=config_file, temp_dirs=temp_dirs,
        )

    prefill = vllm("prefill", p, p_ip, p_home)
    decode = vllm("decode", d, d_ip, d_home)
    proxy = config["proxy"]
    if proxy["port"] == decode.port:
        raise ValueError("Proxy 与 D 共用容器，需要不同的 HTTP 端口")
    command = [
        *(expand_home(arg, d_home) for arg in selected["proxy"]["command"]),
        "--host", decode.address, "--port", str(proxy["port"]),
        "--prefiller-hosts", prefill.address, "--prefiller-ports", str(prefill.port),
        "--decoder-hosts", decode.address, "--decoder-ports", str(decode.port),
    ]
    return prefill, decode, Service(
        "proxy", decode.host, decode.container, decode.address, proxy["port"], command,
        {**no_proxy, "ASCEND_RT_VISIBLE_DEVICES": ""},
        decode.checkout,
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


@contextmanager
def running_services(plan, timeout, logs, *, stop_at=None):
    logs.mkdir(parents=True, exist_ok=True)
    print(f"本次部署日志在 {logs}", flush=True)
    processes = []
    # ExitStack closes the proxy and decode connections before the producer.
    with ExitStack() as cleanup:
        for service in plan:
            log = logs / (service.role + ".log")
            process = launch(
                service.host, service.container, service.command, log,
                checkout=service.checkout, environment=service.environment, config_file=service.config_file,
                bind=(service.address, service.port), stop_at=stop_at,
                temp_dirs=service.temp_dirs,
            )
            cleanup.callback(close_process, process, service.role, log)
            processes.append((service.role, process))
            remaining = timeout if stop_at is None else min(timeout, stop_at - time.time())
            wait_ready(service, plan[1], processes, logs, remaining)
        yield processes


def collect_metrics(plan, logs):
    decode = plan[1]
    for service in plan[:2]:
        command = in_container(
            decode.host, decode.container, "curl", "--noproxy", "*", "-fsS",
            "--max-time", "3", service.url + "/metrics",
        )
        with (logs / f"{service.role}-metrics.txt").open("wb") as output:
            subprocess.run(command, stdout=output, timeout=12, check=False)


def deploy(plan, timeout, logs, *, ready_file=None, stop_at=None):
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "launch.json").write_text(json.dumps([
        {"host": s.host, "container": s.container, "command": s.command, "env": s.environment} for s in plan
    ], indent=2) + "\n", encoding="utf-8")
    with running_services(plan, timeout, logs, stop_at=stop_at) as processes:
        print(f"请求入口 {plan[2].url}/v1", flush=True)
        if ready_file is not None:
            hold_until_closed(ready_file, lambda: check_running(processes, logs))
            collect_metrics(plan, logs)
        else:
            while all(process.poll() is None for _, process in processes):
                time.sleep(1)
            check_running(processes, logs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="部署 deployment.yaml 文件")
    parser.add_argument("--group", required=True, help="deployment.yaml 中的部署组")
    parser.add_argument("--tiny-random", type=Path, help="用 JSON 配方和各容器内的模型配置及 tokenizer 初始化随机权重")
    parser.add_argument(
        "--devices", type=_parse_devices, metavar="P_IDS[:D_IDS]",
        help="逗号分隔的 NPU 全局 ID，可用冒号分别指定 P/D。保持 TP 等规模并按选卡数调整 DP",
    )
    parser.add_argument("--dry-run", action="store_true", help="打印启动顺序和命令")
    parser.add_argument("--output", type=Path, help="本地服务日志目录")
    parser.add_argument("--ready-file", type=Path, help="部署就绪时创建此文件，收到 stdin EOF 时回收服务")
    parser.add_argument("--config-dir", type=Path, help="部署清单中相对配置路径的基准目录")
    parser.add_argument("--stop-at", type=float, help="停止服务的 Unix 时间戳")
    args = parser.parse_args()
    try:
        config = load_deployment(args.config)
        directory = args.config_dir or args.config.resolve().parent
        timeout = config.get("startup_timeout", 600)
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("startup_timeout 必须为正整数")
        plan = services(
            config, args.group, directory, tiny_random=args.tiny_random, devices=args.devices, dry_run=args.dry_run,
        )
        if args.dry_run:
            for service in plan:
                print(f"{service.role}  {service.host}/{service.container}  {service.url}")
                command = service.command
                if args.devices is not None and service.role in args.devices:
                    command = ["env", f"ASCEND_RT_VISIBLE_DEVICES={service.environment['ASCEND_RT_VISIBLE_DEVICES']}", *command]
                print("  " + shlex.join(command))
            return 0
        logs = args.output or Path(tempfile.mkdtemp(prefix="vllm-pd-"))
        if args.ready_file is None:
            print("Ctrl-C 停止本次部署", flush=True)
        signal.signal(signal.SIGTERM, interrupt_on_signal)
        deploy(plan, timeout, logs, ready_file=args.ready_file, stop_at=args.stop_at)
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
