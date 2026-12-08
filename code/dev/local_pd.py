"""Supervise the two vLLM roles and the Ascend proxy on one NPU host."""

from contextlib import ExitStack, suppress
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from serve_config_v2.native import render_scenario
from serve_config_v2.parallelism import device_count, parallelism
from serve_resources import device_visibility_variable, parse_npu_ids
from tiny_random import tiny_model_args


ROLES = ("prefill", "decode")
VISIBILITY = device_visibility_variable("vllm-ascend")


def proxy_path(script: str) -> Path:
    path = (Path(__file__).resolve().parents[2] / Path(script).expanduser()).resolve()
    if not path.is_file():
        raise ValueError(f"找不到 Ascend P/D 代理脚本：{path}")
    return path


def role_devices(config: dict) -> dict[str, str]:
    devices = parse_npu_ids(os.environ.get(VISIBILITY, ""), VISIBILITY)
    prefill, decode = (device_count(parallelism(config[role], role)) for role in ROLES)
    if len(devices) != prefill + decode:
        raise ValueError(f"{VISIBILITY} 需要 {prefill + decode} 个设备（P={prefill}，D={decode}）")
    return {
        "prefill": ",".join(map(str, devices[:prefill])),
        "decode": ",".join(map(str, devices[prefill:])),
    }


def stop_groups(processes: dict[str, subprocess.Popen]) -> None:
    for process in processes.values():
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 15
    for process in processes.values():
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=max(0, deadline - time.monotonic()))
    # Workers can outlive their group's leading process, including a failed role.
    for process in processes.values():
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def launch(command: list[str], environment: dict[str, str], log: Path) -> subprocess.Popen:
    print(f"{log.name}: {shlex.join(command)}", flush=True)
    with log.open("wb") as output:
        return subprocess.Popen(
            command, env=environment, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True,
        )


def run(resolved: Path, model: Path) -> int:
    resolved = resolved.resolve()
    model = model.expanduser().resolve()
    config = json.loads(resolved.read_bytes())
    devices = role_devices(config)
    proxy = config["proxy"]
    script = proxy_path(proxy["script"])
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    with ExitStack() as cleanup:
        for sig in (signal.SIGTERM, signal.SIGINT):
            cleanup.callback(signal.signal, sig, signal.signal(sig, stop))
        work = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=resolved.parent)))
        processes = {}
        cleanup.callback(stop_groups, processes)

        # Ascend probes the model directory for quantization sidecars even with dummy weights.
        dummy = work / "model"
        dummy.mkdir()
        shutil.copyfile(model / "config.json", dummy / "config.json")
        generation = model / "generation_config.json"
        if generation.is_file():
            shutil.copyfile(generation, dummy / generation.name)
        preset = config["tiny_random"]
        preset["hf_overrides"]["quantization_config"] = None
        model_args = [
            "--tokenizer", str(model), *tiny_model_args(preset), "--quantization", "None",
            "--quantization-config", "None", "--model-loader-extra-config", "{}",
        ]
        shared_env = {**os.environ, **config["env"]}
        proxy_command = [sys.executable, str(script), "--host", proxy["host"], "--port", str(proxy["port"])]
        for role, backend in zip(ROLES, ("prefiller", "decoder")):
            if stopping:
                return 0
            options = config[role]
            host, port = options["host"], str(options["port"])
            yaml = resolved.with_name(f"{resolved.stem}-{role}.yaml")
            yaml.write_bytes(render_scenario(options))
            env = {**shared_env, VISIBILITY: devices[role], "AI_INFRA_PD_ROLE": role.capitalize()}
            for variable in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR"):
                path = work / role / variable
                path.mkdir(parents=True)
                env[variable] = str(path)
            command = [
                "vllm", "serve", str(dummy),
                "--config", str(yaml), "--host", host, "--port", port, *model_args,
            ]
            processes[role] = launch(command, env, yaml.with_suffix(".log"))
            address = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
            proxy_command.extend([f"--{backend}-hosts", address, f"--{backend}-ports", port])
        if stopping:
            return 0
        processes["proxy"] = launch(proxy_command, {**shared_env, VISIBILITY: ""},
                                    resolved.with_name(f"{resolved.stem}-proxy.log"))

        while not stopping:
            for role, process in processes.items():
                code = process.poll()
                if code is not None:
                    print(f"{role} 已退出，code={code}；日志：{resolved.stem}-{role}.log", flush=True)
                    return code if code > 0 else 1
            time.sleep(0.2)
        return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: local_pd.py RESOLVED.json MODEL_DIRECTORY")
    sys.exit(run(Path(sys.argv[1]), Path(sys.argv[2])))
