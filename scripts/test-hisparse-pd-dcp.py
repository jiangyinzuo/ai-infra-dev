#!/usr/bin/env python3
"""手工验收 P DCP + D HiSparse，需在支持 MemFabric device_urma 的 Ascend 环境运行。"""

import argparse
import json
import os
import re
import runpy
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

CODE = Path(__file__).resolve().parents[1] / "code"
DEV = CODE / "dev"
ASCEND = CODE / "vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2"
RECIPE = DEV / "serve_config/glm-5.3-ascend-mooncake-pd-pull-tp2.py"
PROMPT_LENGTHS = (257, 2049)
OUTPUT_TOKENS = 8


def replace_arg(command, name, value):
    command[command.index(name) + 1] = str(value)


def service_commands(recipe, model, runtime, dcp, ports):
    commands = recipe["service_commands"](model, runtime)
    for role, port in ports.items():
        command = commands[role]
        replace_arg(command, "--port", port)
        command[command.index("--enable-prefix-caching")] = "--no-enable-prefix-caching"
        transfer_index = command.index("--kv-transfer-config") + 1
        transfer = json.loads(command[transfer_index])
        transfer["kv_load_failure_policy"] = "fail"
        command[transfer_index] = json.dumps(transfer)
        if role == "prefill":
            replace_arg(command, "--decode-context-parallel-size", dcp)
            command.extend(["--num-gpu-blocks-override", "512"])
        command.extend(["--shutdown-timeout", "10"])
    return {role: commands[role] for role in ports}


def local_ports():
    with ExitStack() as stack:
        ports = {}
        for role in ("prefill", "decode"):
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            ports[role] = sock.getsockname()[1]
        return ports


def wait_until_ready(opener, processes, urls, timeout):
    pending = set(processes)
    deadline = time.monotonic() + timeout
    while pending:
        for role, process in processes.items():
            if process.poll() is not None:
                raise RuntimeError(f"{role} 意外退出，退出码 {process.returncode}")
        for role in tuple(pending):
            try:
                with opener.open(urls[role] + "/health", timeout=2) as response:
                    if response.status == 200:
                        pending.remove(role)
            except (OSError, URLError):
                continue
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"服务启动超时 {', '.join(sorted(pending))}")
            time.sleep(1)


def complete(opener, url, payload, response_file, timeout):
    request = Request(
        url + "/v1/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read()
    except HTTPError as error:
        with error:
            response_file.write_bytes(error.read())
        raise RuntimeError(f"{payload['request_id']} 返回 HTTP {error.code}，见 {response_file}") from error
    response_file.write_bytes(body)
    return json.loads(body)


def run_requests(opener, urls, directory, served_model, timeout):
    outputs = {}
    for length in PROMPT_LENGTHS:
        request_id = f"hisparse-{directory.name}-{length}"
        common = {
            "model": served_model,
            "prompt": list(range(1000, 1000 + length)),
            "temperature": 0,
            "seed": 42,
            "ignore_eos": True,
            "return_token_ids": True,
        }
        prefill = complete(
            opener,
            urls["prefill"],
            {
                **common,
                "request_id": f"{request_id}-p",
                "max_tokens": 1,
                "kv_transfer_params": {"do_remote_decode": True},
            },
            directory / f"{length}-prefill.json",
            timeout,
        )
        params = prefill.get("kv_transfer_params") or {}
        if (
            params.get("do_remote_prefill") is not True
            or not params.get("remote_block_ids")
            or params.get("remote_num_prompt_tokens") != length
        ):
            raise RuntimeError(f"{request_id} 缺少完整的远端 KV 元数据")
        decode_id = f"{request_id}-d"
        decode = complete(
            opener,
            urls["decode"],
            {
                **common,
                "request_id": decode_id,
                "max_tokens": OUTPUT_TOKENS,
                "kv_transfer_params": params,
            },
            directory / f"{length}-decode.json",
            timeout,
        )
        (choice,) = decode["choices"]
        tokens = choice.get("token_ids") or []
        if choice["finish_reason"] != "length" or len(tokens) != OUTPUT_TOKENS:
            raise RuntimeError(f"{decode_id} 未生成 {OUTPUT_TOKENS} 个 token")
        transfer = re.compile(
            rf"KV cache transfer for requests \[[^\n]*'cmpl-{re.escape(decode_id)}(?:-[^']+)?'[^\n]*\]"
            r" took .*?\([1-9]\d* ranges, [1-9]\d* bytes\)"
        )
        with (directory / "decode.log").open(encoding="utf-8", errors="replace") as log:
            if not any(transfer.search(line) for line in log):
                raise RuntimeError(f"{decode_id} 在 decode.log 中没有成功的 KV READ 记录")
        outputs[length] = tokens
        print(f"{directory.name} prompt={length} KV READ 成功，生成 {len(tokens)} 个 token", flush=True)
    return outputs


def run_case(args, opener, recipe, directory, dcp):
    directory.mkdir()
    ports = local_ports()
    urls = {role: f"http://127.0.0.1:{port}" for role, port in ports.items()}
    with tempfile.TemporaryDirectory(prefix="hisparse-pd-dcp-", dir="/tmp") as runtime, ExitStack() as stack:
        commands = service_commands(recipe, args.model or recipe["config"].model, Path(runtime), dcp, ports)
        served_model = commands["decode"][commands["decode"].index("--served-model-name") + 1]
        env = os.environ | {"VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(args.core), str(ASCEND), env.get("PYTHONPATH"))))
        devices = {"prefill": args.devices[:2], "decode": args.devices[2:]}
        (directory / "launch.json").write_text(
            json.dumps(
                {
                    "core": str(args.core),
                    "ascend": str(ASCEND),
                    "devices": devices,
                    "commands": commands,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        processes = {}
        try:
            for role, command in commands.items():
                log = stack.enter_context((directory / f"{role}.log").open("wb"))
                processes[role] = subprocess.Popen(
                    command,
                    cwd=args.core,
                    start_new_session=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env | {"ASCEND_RT_VISIBLE_DEVICES": ",".join(devices[role])},
                )
            print(f"等待 {directory.name} 的 P/D 服务就绪，日志目录 {directory}", flush=True)
            wait_until_ready(opener, processes, urls, args.startup_timeout)
            return run_requests(opener, urls, directory, served_model, args.request_timeout)
        finally:
            recipe["_GLM"]["_PD"]["stop_services"](list(processes.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=4, required=True, metavar="NPU", help="前两张卡给 P，后两张卡给 D")
    parser.add_argument("--output-dir", type=Path, required=True, help="新建目录，保存两轮参数、日志和 HTTP 响应")
    parser.add_argument("--core", type=Path, default=Path("/vllm-workspace/vllm"), help="与环境配套的 Core 源码根目录")
    parser.add_argument("--model", help="GLM-5.3 的本地模型目录或 Hub ID，使用配方的 tiny dummy 权重")
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--request-timeout", type=int, default=180)
    args = parser.parse_args()
    if len(set(args.devices)) != 4 or any(not device.isdecimal() for device in args.devices):
        parser.error("--devices 需要四个不同的 NPU ID")
    if min(args.startup_timeout, args.request_timeout) <= 0:
        parser.error("超时必须为正数")
    args.core = args.core.resolve()
    if not (args.core / "vllm/__init__.py").is_file() or not (ASCEND / "vllm_ascend/__init__.py").is_file():
        parser.error(f"找不到 Core 或 Ascend 源码目录（{args.core}, {ASCEND}）")

    sys.path.insert(0, str(DEV))
    recipe = runpy.run_path(str(RECIPE))
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True)
    opener = build_opener(ProxyHandler({}))
    baseline = run_case(args, opener, recipe, args.output_dir / "dcp1", 1)
    actual = run_case(args, opener, recipe, args.output_dir / "dcp2", 2)
    result = {"dcp1": baseline, "dcp2": actual, "match": baseline == actual}
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["match"]:
        raise RuntimeError(f"两轮生成的 token IDs 不一致，见 {args.output_dir / 'result.json'}")
    print(f"通过，P DCP=1 和 DCP=2 的输出一致。结果目录 {args.output_dir}")
    return 0


def stop_on_sigterm(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
