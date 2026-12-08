"""双卡 SM120：tiny random DeepSeek-V3.2，P/D 分离，D 侧开启 HiSparse。

按 --devices 的顺序分配 P、D；API 端口为 8100、8200，代理入口为 8192。
复用单卡配置的模型与参数。仅用于学习执行路径，不用于质量或性能评估。
"""

import importlib.util
import json
import os
import runpy
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serve_config import ServeConfig

ROOT = Path(__file__).resolve().parent
BASE = runpy.run_path(str(ROOT / "deepseek-v3.2-hisparse.py"))
PROXY = (
    ROOT.parents[1]
    / "vllm-workspace/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py"
)
PROXY_WRAPPER = ROOT.parents[2] / "note/hisparse/trace/proxy_wrapper.py"

config = ServeConfig(
    model=BASE["config"].model,
    device_count=2,
    serve_command=[sys.executable, str(Path(__file__).resolve()), "{model}"],
)


def service_commands(model, *, tiny_args=None):
    # P、D 都继承单卡学习配置的 --disable-flashinfer-autotune。
    common = [sys.executable, "-m", "vllm.entrypoints.cli.main", *BASE["serve_args"](model, tiny_args)]
    if tiny_args is None:
        common.extend(["--served-model-name", "tiny-dsa"])
    common.extend([
        "--seed", "42",
        "--host", "127.0.0.1",
        "--disable-extensible-kv-cache",
    ])
    producer = {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_producer",
        "kv_load_failure_policy": "fail",
    }
    consumer = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_consumer",
                    "kv_load_failure_policy": "fail",
                },
                json.loads(common[common.index("--kv-transfer-config") + 1]),
            ],
        },
    }
    commands = {}
    for role, port, transfer in (
        ("prefill", "8100", producer),
        ("decode", "8200", consumer),
    ):
        command = common.copy()
        command[command.index("--kv-transfer-config") + 1] = json.dumps(transfer)
        command[command.index("--max-model-len") + 1] = "16384"
        if role == "prefill":
            index = command.index("--attention-config") + 1
            attention = json.loads(command[index])
            attention.pop("hisparse_config")
            command[index] = json.dumps(attention)
        else:
            index = command.index("--attention-config") + 1
            attention = json.loads(command[index])
            attention["hisparse_config"] = {
                "device_buffer_size": 2048,
                "eager_host_mirror": False,
            }
            command[index] = json.dumps(attention)
            transfer_index = command.index("--kv-transfer-config") + 1
            transfer_config = json.loads(command[transfer_index])
            transfer_config["kv_connector_extra_config"]["connectors"][1][
                "kv_connector_extra_config"
            ]["host_pool_gib"] = 2
            command[transfer_index] = json.dumps(transfer_config)
            # 512 blocks 扣除 HiSparse 固定组后仍能启动，并为 16384 上下文保留 Host tier。
            command.extend(["--num-gpu-blocks-override", "512"])
        commands[role] = [*command, "--port", port]
    commands["proxy"] = [
        sys.executable, str(PROXY),
        "--host", "127.0.0.1", "--port", "8192",
        "--prefiller-hosts", "127.0.0.1", "--prefiller-ports", "8100",
        "--decoder-hosts", "127.0.0.1", "--decoder-ports", "8200",
    ]
    return commands


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def stop_services(processes):
    for process in processes:
        signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + 20
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # 组长退出不代表 vLLM worker 已退出；同时回收仍持有 GPU 的后代进程。
    for process in processes:
        signal_group(process, signal.SIGKILL)
    for process in processes:
        process.wait()


def run_services(
    commands,
    devices,
    directory,
    *,
    devices_per_role=1,
    visibility_variable="CUDA_VISIBLE_DEVICES",
    proxy_command=None,
):
    if devices_per_role < 1:
        raise ValueError("devices_per_role 必须为正整数")
    stopping = threading.Event()
    previous = {}
    processes = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous[sig] = signal.signal(sig, lambda *_: stopping.set())
    try:
        for index, (role, command) in enumerate(commands.items()):
            if stopping.is_set():
                return 0
            environment = dict(os.environ)
            if role == "proxy":
                environment[visibility_variable] = ""
            else:
                start = index * devices_per_role
                selected = devices[start : start + devices_per_role]
                environment[visibility_variable] = ",".join(selected)
            if role != "proxy" and proxy_command is None:
                environment["VLLM_NIXL_SIDE_CHANNEL_HOST"] = "127.0.0.1"
                environment["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(5600 + index)
                environment["UCX_NET_DEVICES"] = "all"
            if role == "proxy":
                if proxy_command is None:
                    command = [sys.executable, str(PROXY_WRAPPER), *command[1:]]
                    environment["TRACE_PROXY_OUTPUT_PREFIX"] = str(directory / "proxy-trace")
                else:
                    command = proxy_command
            log = directory / f"{role}.log"
            print(f"{role}: {shlex.join(command)}\n日志：{log}", flush=True)
            with log.open("ab") as output:
                process = subprocess.Popen(
                    command,
                    env=environment,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            processes.append(process)
        print(
            "P/D 与代理进程已启动（不代表 API 就绪），"
            "请求入口：http://127.0.0.1:8192",
            flush=True,
        )
        while not stopping.wait(0.2):
            for role, process in zip(commands, processes):
                code = process.poll()
                if code is not None:
                    print(
                        f"{role} 已退出，code={code}；停止其余进程。"
                        f"日志：{directory / (role + '.log')}",
                        flush=True,
                    )
                    return code if code > 0 else 1
        return 0
    finally:
        stop_services(processes)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(
    command_builder=service_commands,
    *,
    devices_per_role=1,
    visibility_variable="CUDA_VISIBLE_DEVICES",
    require_nixl=True,
    proxy_command=None,
):
    if len(sys.argv) != 2:
        raise SystemExit(f"请通过 dev vllm serve --script {Path(sys.argv[0]).name} 启动")
    devices = os.environ.get(visibility_variable, "").split(",")
    expected = 2 * devices_per_role
    if (
        len(devices) != expected
        or any(not device.strip() for device in devices)
        or len(set(devices)) != len(devices)
    ):
        raise SystemExit(
            f"P/D 需要 {visibility_variable} 中 {expected} 个不同的设备，"
            f"前 {devices_per_role} 个为 P，后 {devices_per_role} 个为 D"
        )
    if require_nixl and importlib.util.find_spec("nixl") is None:
        raise SystemExit("缺少 NIXL；先在 vLLM 环境安装 nixl==1.5.2 和 nixl-cu13==1.5.2")
    if proxy_command is None and not PROXY.is_file():
        raise SystemExit(f"找不到 NIXL 代理：{PROXY}")
    directory = (
        ROOT / "runtime"
        / f"hisparse-pd-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    )
    directory.mkdir(parents=True)
    return run_services(
        command_builder(sys.argv[1]),
        devices,
        directory,
        devices_per_role=devices_per_role,
        visibility_variable=visibility_variable,
        proxy_command=proxy_command,
    )


if __name__ == "__main__":
    sys.exit(main())
