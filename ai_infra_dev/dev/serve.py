"""Manage the local vLLM process group started by this tool."""

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import shlex
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
from ai_infra_dev.common.pkl_config import evaluate
from ai_infra_dev.common.vllm_config import device_count, parallelism, render_scenario
from ai_infra_dev.dev.process_identity import process_identity
from ai_infra_dev.dev.tiny_random import read_tiny_preset


def read_recipe(path: Path) -> dict:
    if path.suffix != ".pkl":
        raise ValueError(f"--config 需要角色配方 .pkl：{path}")
    pkg_root = Path(__file__).resolve().parents[1]
    data = evaluate(
        path,
        pkg_root / "configs/serve-schema.pkl",
        preset_directory=pkg_root / "tinyrandom_model",
    )
    if "tiny_random" in data:
        preset = read_tiny_preset(path.expanduser().resolve().parent / data["tiny_random"])
        if data.get("platform") == "cuda":
            model = preset.get("model")
            if not isinstance(model, str) or not model.strip():
                raise ValueError("GPU P/D 的 tiny_random 需要默认模型 model")
        data["tiny_random"] = preset
    return data


def recipe_model(recipe: dict) -> str | None:
    if "prefill" in recipe:
        if recipe.get("model_path") is not None:
            return recipe["model_path"]
        return recipe["tiny_random"]["model"] if recipe.get("platform") == "cuda" else None
    model = recipe["serve"].get("model")
    if model and model.startswith("./"):
        # Bundled model metadata is located in the target checkout, including over SSH.
        return str(Path(__file__).resolve().parents[2] / model)
    return model


def recipe_device_count(recipe: dict) -> int:
    if "prefill" in recipe:
        return sum(device_count(parallelism(recipe[role], role)) for role in ("prefill", "decode"))
    return device_count(parallelism(recipe["serve"], "serve"))


def state_directory(resource, runtime_dir="/tmp"):
    parent = Path(runtime_dir).expanduser()
    path = parent / f"{resource}-dev-{os.getuid()}-{socket.gethostname()}"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise ValueError("服务状态目录不属于当前用户")
    path.chmod(0o700)
    return path


def running(state):
    return process_identity(state["pid"]) == state["identity"]


def stop(state, timeout=30):
    if not running(state):
        return
    # start_new_session makes the recorded PID the process-group leader.
    if os.getpgid(state["pid"]) != state["pid"]:
        raise ValueError("进程组身份不匹配，拒绝停止")
    os.killpg(state["pid"], signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while running(state) and time.monotonic() < deadline:
        time.sleep(0.1)
    if running(state):
        raise RuntimeError("服务在 30 秒内未停止；未强制 SIGKILL，请检查日志")


def launch_config(resource, directory, recipe):
    platform = recipe.get("platform")
    if platform is not None:
        expected = "vllm" if platform == "cuda" else "vllm-ascend"
        if resource != expected:
            raise ValueError(f"本机 {platform} 配方请使用 {expected} serve")
    if "prefill" in recipe:
        import ai_infra_dev.dev.local_pd as local_pd

        local_pd.proxy_path(recipe["proxy"]["script"])
        path = directory / f"serve-{time.time_ns()}.json"
        command = [sys.executable, local_pd.__file__, str(path), "{model}"]
        return path, command, json.dumps(recipe).encode()
    path = directory / f"serve-{time.time_ns()}.yaml"
    executable = [sys.executable, "-m", "vllm.entrypoints.cli.main"] if platform == "cuda" else ["vllm"]
    command = [*executable, "serve", "{model}", "--config", str(path)]
    serve_options = {key: value for key, value in recipe["serve"].items() if key != "model"}
    return path, command, render_scenario(serve_options)


def prepare_existing_service(state_file, stopping):
    """Return whether a new service may start; caller must hold the lifecycle lock."""
    state = json.loads(state_file.read_text()) if state_file.exists() else None
    if state and running(state):
        if not stopping:
            answer = input(
                f"服务已启动 PID={state['pid']}，是否 stop 并重新启动？[y/N]："
            )
            if answer.strip().lower() != "y":
                return False
        stop(state)
        state_file.unlink(missing_ok=True)
        print("服务已停止")
        return not stopping
    if state:
        state_file.unlink()
    if stopping:
        print("当前没有本工具运行中的服务")
        return False
    return True


def select_resources(args, config):
    from ai_infra_dev.dev.serve_resources import (
        choose_model,
        choose_devices,
        device_visibility_variable,
    )

    default_model = recipe_model(config)
    model = default_model if args.model is None and default_model is not None else choose_model(args.model)
    visibility = device_visibility_variable(args.resource)
    count = recipe_device_count(config)
    requested = args.devices
    recipe_devices = config.get("devices")
    if requested is None and recipe_devices is not None:
        requested = ",".join(map(str, recipe_devices)) if isinstance(recipe_devices, list) else "auto"
    devices = choose_devices(requested, args.resource, count)
    if len(devices.split(",")) != count:
        raise ValueError(
            f"配置要求 {count} 个 device，所选数量不匹配"
        )
    return model, visibility, devices


def spawn_service(command, directory, environment, log, visibility, devices):
    with log.open("ab") as output:
        # 将启动参数保存在日志中，进入 less 后也能查看；不改变服务进程的输出行为。
        header = (
            visibility
            + "="
            + shlex.quote(devices)
            + " "
            + shlex.join(command)
        )
        output.write(("执行：" + header + "\n").encode("utf-8"))
        output.flush()
        process = subprocess.Popen(
            command,
            cwd=directory,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return process


def record_service(process, state_file, log, model, devices, config_file):
    try:
        identity = process_identity(process.pid)
        if identity is None:
            raise RuntimeError("服务进程已退出，请检查日志：" + str(log))
        state = {
            "pid": process.pid,
            "identity": identity,
            "log": str(log),
            "model": model,
            "devices": devices,
            "config": str(config_file),
        }
        temporary = state_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(state_file)
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        raise


def add_memfabric_library_path(environment: dict[str, str]) -> None:
    # Locate the package without loading its native dependencies in this process.
    spec = importlib.util.find_spec("memfabric_hybrid")
    if spec is None:
        return
    for location in spec.submodule_search_locations or ():
        library = Path(location, "lib").absolute()
        if not library.is_dir():
            continue
        path = str(library)
        current = environment.get("LD_LIBRARY_PATH")
        paths = current.split(os.pathsep) if current else []
        paths = [entry for entry in paths if entry != path]
        environment["LD_LIBRARY_PATH"] = os.pathsep.join([path, *paths])
        return


def start_service(args, directory, recipe, launch):
    from ai_infra_dev.common.container import is_container
    from ai_infra_dev.dev.log_view import less_command

    state_file = directory / "service.json"
    model, visibility, devices = select_resources(args, recipe)
    path, command, content = launch
    path.write_bytes(content)
    command = [model if arg == "{model}" else arg for arg in command]
    # 不要为日志跟随添加 PYTHONUNBUFFERED=1：它会改变 vLLM 进程的输出缓冲，
    # 可能增加写系统调用和 I/O 开销、影响性能；宁可接受日志延迟，也要保留 vLLM 进程原有环境。
    environment = {**os.environ, **recipe.get("env", {}), "MODEL_PATH": model}
    environment[visibility] = devices
    if args.resource == "vllm-ascend":
        add_memfabric_library_path(environment)
    print(
        "MODEL_PATH="
        + shlex.quote(model)
        + " "
        + visibility
        + "="
        + shlex.quote(devices),
        flush=True,
    )
    kind = "容器环境" if is_container() else "宿主机环境"
    location = f"{kind}（{socket.gethostname()}）"
    print(f"在{location}执行：{shlex.join(command)}", flush=True)
    log = directory / (
        time.strftime("serve-%Y%m%d-%H%M%S-") + str(time.time_ns()) + ".log"
    )
    process = spawn_service(command, directory, environment, log, visibility, devices)
    record_service(process, state_file, log, model, devices, path)
    time.sleep(0.5)
    if process.poll() is not None:
        state_file.unlink(missing_ok=True)
        raise RuntimeError(
            f"服务启动失败，退出码 {process.returncode}；{location}中的日志：{log}"
        )
    print(f"后台进程已启动 PID={process.pid}，设备={devices}（不代表 API 已就绪）")
    print(f"在{location}执行以下命令查看日志：\n{less_command(args.resource, log)}")
    return 0


def command_option(command, option):
    try:
        return command[command.index(option) + 1]
    except (ValueError, IndexError):
        return None


def child_service_status(pid, resource, *, check_health=True):
    from ai_infra_dev.dev.serve_resources import device_visibility_variable

    visibility = device_visibility_variable(resource)
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except FileNotFoundError:
        return []
    services = []
    for child in children:
        child_pid = int(child)
        identity = process_identity(child_pid)
        if identity is None:
            continue
        root = Path(f"/proc/{child}")
        try:
            command = root.joinpath("cmdline").read_bytes().decode().split("\0")
            port = command_option(command, "--port")
            if port is None:
                continue
            environment = dict(
                entry.split("=", 1)
                for entry in root.joinpath("environ").read_bytes().decode().split("\0")
                if "=" in entry
            )
            log = str(root.joinpath("fd/1").readlink())
        except (FileNotFoundError, ProcessLookupError):
            continue
        host = command_option(command, "--host") or "127.0.0.1"
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        if ":" in host:
            host = f"[{host}]"
        address = f"http://{host}:{port}"
        transfer = json.loads(command_option(command, "--kv-transfer-config") or "{}")
        connectors = transfer.get("kv_connector_extra_config", {}).get(
            "connectors", [transfer]
        )
        roles = {connector.get("kv_role") for connector in connectors}
        name = environment.get("AI_INFRA_PD_ROLE", "API")
        if "kv_producer" in roles:
            name = "Prefill"
        elif "kv_consumer" in roles:
            name = "Decode"
        pull_proxy = "--prefiller-ports" in command and "--decoder-ports" in command
        push_proxy = "--prefill-engine-id" in command and "--decode" in command
        proxy = pull_proxy or push_proxy
        if proxy:
            name = "Proxy"
        health_path = "/status" if push_proxy else (
            "/healthcheck" if pull_proxy else "/health"
        )
        ready = False
        if check_health:
            try:
                with urlopen(address + health_path, timeout=0.5) as response:
                    ready = response.status == 200
            except (OSError, URLError):
                pass
        alive = process_identity(child_pid) == identity
        devices = environment.get(visibility)
        services.append({
            "name": name,
            "pid": child_pid,
            "alive": alive,
            "ready": alive and ready,
            "address": address,
            "devices": "CPU" if proxy else (devices or "未设置可见设备"),
            "log": log,
        })
    return services


def service_status(directory, resource):
    state_file = directory / "service.json"
    if not state_file.exists():
        print("当前没有本工具运行中的服务")
        return 0
    state = json.loads(state_file.read_text())
    alive = running(state)
    services = child_service_status(state["pid"], resource) if alive else []
    status = "运行中（不代表 API 已就绪）" if alive else "已退出（状态记录已过期）"
    if services:
        status = "监管进程运行中（各 API 状态见下）"
    print(f"状态：{status}")
    if "config" not in state:  # State files written before the Pkl migration.
        state["config"] = state.get("script")
    for label, key in (("PID", "pid"), ("模型", "model"), ("设备", "devices"), ("配置", "config"), ("日志", "log")):
        print(f"{label}：{state[key]}")
    if services:
        print("子服务：")
        for child in services:
            lifecycle = "运行中" if child["alive"] else "已退出"
            readiness = "就绪" if child["ready"] else "未就绪"
            print(
                f"  {child['name']}：PID={child['pid']}，"
                f"进程={lifecycle}，API={readiness}"
            )
            print(f"    设备：{child['devices']}")
            print(f"    地址：{child['address']}")
            print(f"    日志：{child['log']}")
    return 0


def show_service_logs(directory, resource):
    from ai_infra_dev.dev.log_view import show_logs

    state_file = directory / "service.json"
    if not state_file.exists():
        print("当前没有本工具记录的服务日志")
        return 0
    state = json.loads(state_file.read_text())
    children = (
        child_service_status(state["pid"], resource, check_health=False) if running(state) else []
    )
    candidates = [(child["name"], child["log"]) for child in children]
    candidates.append(("Supervisor", state["log"]))
    logs = []
    seen = set()
    for name, path in candidates:
        if path not in seen and Path(path).is_file():
            seen.add(path)
            logs.append((name, path))
    if not logs:
        raise RuntimeError("服务日志文件已不存在")
    return show_logs(logs, resource)


def execute(args):
    action = "log" if getattr(args, "print_log", False) else args.serve_action

    recipe = None
    if getattr(args, "rendered_config", None) is not None:
        recipe = args.rendered_config
    elif getattr(args, "config", None) is not None:
        recipe = read_recipe(args.config)
    directory = state_directory(
        args.resource, (recipe.get("runtime_dir") or "/tmp") if recipe is not None else "/tmp"
    )
    launch = None
    match action:
        case None:
            # 先验证配置，再考虑停止旧服务，避免无效配置打断现有服务。
            launch = launch_config(args.resource, directory, recipe)
        case "stop" | "status" | "log" | "show-log":
            pass
        case _:
            raise ValueError("不支持的服务动作：" + str(action))
    if action == "show-log":
        # 查看器可能持续运行；不能持有生命周期锁，阻塞停止服务。
        return show_service_logs(directory, args.resource)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        match action:
            case "log":
                state = json.loads((directory / "service.json").read_text())
                print(state["log"])
                return 0
            case "status":
                return service_status(directory, args.resource)
            case "stop":
                prepare_existing_service(directory / "service.json", stopping=True)
                return 0
            case None:
                if not prepare_existing_service(directory / "service.json", stopping=False):
                    return 0
                return start_service(args, directory, recipe, launch)
