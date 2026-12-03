#!/usr/bin/env python3
"""从 WSL 启动两台已有容器中的 vLLM-Ascend PD 服务，Ctrl-C 停止本次部署。"""

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
import time
import tomllib
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ssh.ssh_common.config import USER_IN_CONTAINER
from ssh.ssh_common.remote import host_alias, ssh_arguments

# docker exec -i forwards EOF when the controller closes its SSH input pipe.
# Give each launch its own process group and container-local cache directories.
_REMOTE_SERVICE = """
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time

address, port, stop_at, *command = sys.argv[1:]
stop_at = float(stop_at) if stop_at else None
if stop_at is not None and time.time() >= stop_at:
    sys.exit('Service deadline has elapsed')
if port:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((address, int(port)))

with tempfile.TemporaryDirectory(prefix="vllm-pd-") as directory:
    environment = dict(os.environ)
    for key, name in (("TRITON_CACHE_DIR", "triton"), ("PROMETHEUS_MULTIPROC_DIR", "prometheus")):
        path = Path(directory, name)
        path.mkdir()
        environment[key] = str(path)
    process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL, start_new_session=True)

    def signal_group(sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return False
        return True

    try:
        while process.poll() is None and (stop_at is None or time.time() < stop_at):
            if select.select([0], [], [], 0.2)[0] and not os.read(0, 1):
                break
        raise SystemExit(process.returncode or 0)
    finally:
        if signal_group(signal.SIGTERM):
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                process.poll()
                if not signal_group(0):
                    break
                time.sleep(0.1)
            else:
                signal_group(signal.SIGKILL)
        process.wait(timeout=2)
"""


@dataclass(frozen=True)
class Service:
    role: str
    host: str
    container: str
    address: str
    port: int
    command: list[str]
    environment: dict[str, str]

    def __post_init__(self):
        host_alias(self.host)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.container):
            raise ValueError(f"{self.role}.container 必须为容器名称或 ID")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError(f"{self.role}.port 必须在 1 到 65535 之间")

    @property
    def url(self):
        return f"http://{self.address}:{self.port}"


def services(config):
    p, d = config["prefill"], config["decode"]
    p_ip, d_ip = (IPv4Address(node["address"]) for node in (p, d))
    if p["host"] == d["host"] or p_ip == d_ip or any(ip.is_loopback or ip.is_unspecified for ip in (p_ip, d_ip)):
        raise ValueError("P 和 D 需要不同的 SSH 别名及两台机器可互访的 IPv4 地址")
    direct = f"127.0.0.1,localhost,{p_ip},{d_ip}"
    no_proxy = {"NO_PROXY": direct, "no_proxy": direct}
    common = config.get("args", [])

    def vllm(role, node, ip):
        address, port = str(ip), node["port"]
        environment = {
            "VLLM_HOST_IP": address,
            "HCCL_IF_IP": address,
            **no_proxy,
            **config.get("env", {}),
            **node.get("env", {}),
        }
        launcher = node.get("command", config.get("command", ["vllm", "serve"]))
        command = [
            *launcher, node["model"],
            *common, *node.get("args", []), "--host", address, "--port", str(port),
        ]
        return Service(role, node["host"], node["container"], address, port, command, environment)

    prefill, decode = vllm("prefill", p, p_ip), vllm("decode", d, d_ip)
    proxy = config["proxy"]
    if proxy["port"] == decode.port:
        raise ValueError("Proxy 与 D 共用容器，需要不同的 HTTP 端口")
    command = [
        *proxy["command"], "--host", decode.address, "--port", str(proxy["port"]),
        "--prefiller-hosts", prefill.address, "--prefiller-ports", str(prefill.port),
        "--decoder-hosts", decode.address, "--decoder-ports", str(decode.port),
    ]
    return prefill, decode, Service(
        "proxy", decode.host, decode.container, decode.address, proxy["port"], command,
        {**no_proxy, "ASCEND_RT_VISIBLE_DEVICES": ""},
    )


def in_container(service, *command, attach_stdin=False):
    docker = [
        "docker", "exec", *(["-i"] if attach_stdin else []),
        "--user", USER_IN_CONTAINER, service.container, *command,
    ]
    transport = ssh_arguments(service.host, shlex.join(docker), tty=False)
    transport[1:1] = ["-oBatchMode=yes", "-oConnectTimeout=8", "-oServerAliveInterval=15", "-oServerAliveCountMax=3"]
    return transport


def launch(service, log, *, bind_port=True, stop_at=None):
    command = [
        "python3", "-c", _REMOTE_SERVICE, service.address, str(service.port) if bind_port else "",
        "" if stop_at is None else str(stop_at),
        "env", *(f"{name}={value}" for name, value in service.environment.items()), *service.command,
    ]
    transport = in_container(service, "bash", "-lc", "exec " + shlex.join(command), attach_stdin=True)
    with log.open("ab") as output:
        return subprocess.Popen(
            transport, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def check_running(processes, logs):
    for role, process in processes:
        if (code := process.poll()) is not None:
            raise RuntimeError(f"{role} 已退出（{code}），日志 {logs / (role + '.log')}")


def wait_ready(service, decode, processes, logs, timeout):
    path = "/healthcheck" if service.role == "proxy" else "/health"
    url = service.url + path
    probe = in_container(decode, "curl", "--noproxy", "*", "-fsS", "--max-time", "2", "-o", "/dev/null", url)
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
            process = launch(service, log, stop_at=stop_at)
            cleanup.callback(close_process, process, service.role, log)
            processes.append((service.role, process))
            remaining = timeout if stop_at is None else min(timeout, stop_at - time.time())
            wait_ready(service, plan[1], processes, logs, remaining)
        yield processes


class CleanupError(RuntimeError):
    """The SSH exit did not confirm that the remote supervisor stopped."""


def close_process(process, role, log):
    assert process.stdin is not None
    process.stdin.close()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise CleanupError(f"{role} 的远端退出未确认，日志 {log}") from None
    if process.returncode == 255:
        raise CleanupError(f"{role} 的 SSH 连接中断，日志 {log}")


def deploy(plan, timeout):
    logs = Path(tempfile.mkdtemp(prefix="vllm-pd-"))
    with running_services(plan, timeout, logs) as processes:
        print(f"请求入口 {plan[2].url}/v1，Ctrl-C 停止本次部署", flush=True)
        while all(process.poll() is None for _, process in processes):
            time.sleep(1)
        check_running(processes, logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="部署 TOML 文件")
    parser.add_argument("--dry-run", action="store_true", help="打印启动顺序和命令")
    args = parser.parse_args()
    try:
        with args.config.open("rb") as file:
            config = tomllib.load(file)
        plan = services(config)
        timeout = config.get("startup_timeout", 600)
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("startup_timeout 必须为正整数")
        if args.dry_run:
            for service in plan:
                print(f"{service.role}  {service.host}/{service.container}  {service.url}")
                print("  " + shlex.join(service.command))
            return 0
        deploy(plan, timeout)
    except KeyboardInterrupt:
        return 130
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
