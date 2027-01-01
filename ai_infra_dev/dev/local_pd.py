"""Supervise single-host vLLM prefill, decode and proxy processes."""

from contextlib import ExitStack, suppress
import importlib.util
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

if __name__ == "__main__":
    _root = str(Path(__file__).resolve().parents[2])
    if _root not in sys.path:
        sys.path.insert(0, _root)

from ai_infra_dev.dev.serve_config.native import render_scenario
from ai_infra_dev.dev.serve_config.parallelism import device_count, parallelism
from ai_infra_dev.dev.serve_resources import device_visibility_variable, parse_npu_ids
from ai_infra_dev.dev.tiny_random import tiny_model_args


ROLES = ("prefill", "decode")
ROOT = Path(__file__).resolve().parents[2]


def proxy_path(script: str) -> Path:
    path = (ROOT / Path(script).expanduser()).resolve()
    if not path.is_file():
        raise ValueError(f"找不到 P/D 代理脚本：{path}")
    return path


def role_devices(config: dict, visibility: str) -> dict[str, str]:
    mask = os.environ.get(visibility, "")
    if visibility == "CUDA_VISIBLE_DEVICES":
        devices = [part.strip() for part in mask.split(",")]
        if not all(devices) or len(set(devices)) != len(devices):
            raise ValueError(f"{visibility} 需要互不重复的设备 ID")
    else:
        devices = parse_npu_ids(mask, visibility)
    prefill, decode = (device_count(parallelism(config[role], role)) for role in ROLES)
    if len(devices) != prefill + decode:
        raise ValueError(f"{visibility} 需要 {prefill + decode} 个设备（P={prefill}，D={decode}）")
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


def role_command(prefix: list[str], config: dict, role: str, model: str, yaml_path: Path,
                 model_args: list[str]) -> list[str]:
    options = config[role]
    yaml_path.write_bytes(render_scenario(options))
    # Keep the native endpoint on argv so status can probe each running child.
    return [*prefix, "serve", model, "--config", str(yaml_path), "--host", options["host"],
            "--port", str(options["port"]), *model_args]


def gpu_role_command(config: dict, role: str, model: str, yaml_path: Path) -> list[str]:
    """Write the native role YAML and build the same command used by the CUDA supervisor."""
    return role_command([sys.executable, "-m", "vllm.entrypoints.cli.main"], config, role,
                        model, yaml_path, tiny_model_args(config["tiny_random"]))


def ascend_dummy_model(model: Path, work: Path, preset: dict) -> tuple[str, list[str]]:
    # Ascend probes the model directory for quantization sidecars even with dummy weights.
    model = model.expanduser().resolve()
    dummy = work / "model"
    dummy.mkdir()
    shutil.copyfile(model / "config.json", dummy / "config.json")
    generation = model / "generation_config.json"
    if generation.is_file():
        shutil.copyfile(generation, dummy / generation.name)
    preset = {**preset, "hf_overrides": {**preset["hf_overrides"], "quantization_config": None}}
    return str(dummy), [
        "--tokenizer", str(model), *tiny_model_args(preset), "--quantization", "None",
        "--quantization-config", "None", "--model-loader-extra-config", "{}",
    ]


def proxy_command(config: dict) -> list[str]:
    proxy = config["proxy"]
    command = [sys.executable]
    if proxy.get("trace"):
        command.append(str(proxy_path("note/hisparse/trace/proxy_wrapper.py")))
    command.append(str(proxy_path(proxy["script"])))
    if "args" in proxy:
        return [*command, *proxy["args"]]
    command.extend(["--host", proxy["host"], "--port", str(proxy["port"])])
    for role, backend in zip(ROLES, ("prefiller", "decoder")):
        host = config[role]["host"]
        address = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        command.extend([f"--{backend}-hosts", address, f"--{backend}-ports", str(config[role]["port"])])
    return command


def uses_nixl(transfer: dict) -> bool:
    return transfer.get("kv_connector") == "NixlConnector" or any(
        uses_nixl(connector) for connector in transfer.get("kv_connector_extra_config", {}).get("connectors", [])
    )


def run(resolved: Path, model: str) -> int:
    resolved = resolved.resolve()
    config = json.loads(resolved.read_bytes())
    cuda = config.get("platform", "ascend") == "cuda"
    visibility = device_visibility_variable("vllm" if cuda else "vllm-ascend")
    devices = role_devices(config, visibility)
    if cuda and any(uses_nixl(config[role].get("kv-transfer-config", {})) for role in ROLES):
        if importlib.util.find_spec("nixl") is None:
            raise ValueError("缺少 NIXL；先在 vLLM 环境安装 nixl==1.5.2 和 nixl-cu13==1.5.2")
    proxy = proxy_command(config)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    with ExitStack() as cleanup:
        for sig in (signal.SIGTERM, signal.SIGINT):
            cleanup.callback(signal.signal, sig, signal.signal(sig, stop))
        if not cuda:
            work = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=resolved.parent)))
            dummy, model_args = ascend_dummy_model(Path(model), work, config["tiny_random"])
        processes = {}
        cleanup.callback(stop_groups, processes)
        shared_env = {**os.environ, **config["env"]}
        for role in ROLES:
            if stopping:
                return 0
            yaml = resolved.with_name(f"{resolved.stem}-{role}.yaml")
            env = {**shared_env, **config.get("role_env", {}).get(role, {}),
                   visibility: devices[role], "AI_INFRA_PD_ROLE": role.capitalize()}
            if cuda:
                command = gpu_role_command(config, role, model, yaml)
            else:
                for variable in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR"):
                    path = work / role / variable
                    path.mkdir(parents=True)
                    env[variable] = str(path)
                command = role_command(["vllm"], config, role, dummy, yaml, model_args)
            processes[role] = launch(command, env, yaml.with_suffix(".log"))
        if stopping:
            return 0
        proxy_env = {**shared_env, visibility: ""}
        if config["proxy"].get("trace"):
            proxy_env["TRACE_PROXY_OUTPUT_PREFIX"] = str(resolved.with_name(f"{resolved.stem}-proxy-trace"))
        processes["proxy"] = launch(proxy, proxy_env, resolved.with_name(f"{resolved.stem}-proxy.log"))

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
        sys.exit("usage: local_pd.py RESOLVED.json MODEL")
    sys.exit(run(Path(sys.argv[1]), sys.argv[2]))
