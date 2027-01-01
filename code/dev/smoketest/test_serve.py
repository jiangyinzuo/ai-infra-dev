import importlib.util
import json
import os
import runpy
from pathlib import Path
import signal
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


@pytest.fixture
def service_environment(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "serve.py"
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.syspath_prepend(str(path.parents[2] / "ssh"))
    spec = importlib.util.spec_from_file_location("serve_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import serve_resources
    monkeypatch.setattr(serve_resources, "choose_model", lambda value: "/model")
    monkeypatch.setattr(serve_resources, "choose_devices", lambda value, resource, count: "0")
    binary = tmp_path / "vllm"
    binary.write_text(
        "#!"
        + sys.executable
        + '\nimport os,sys,time\nassert len(sys.argv) == 5 and sys.argv[1:4] == ["serve", "/model", "--config"]\n'
        + 'print("service-log " + os.environ.get("ASCEND_RT_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "")),flush=True)\ntime.sleep(120)\n'
    )
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    monkeypatch.chdir(tmp_path)
    yield module
    for state in tmp_path.rglob("service.json"):
        row = json.loads(state.read_text())
        if module.running(row):
            os.killpg(row["pid"], signal.SIGTERM)


@pytest.fixture
def service(service_environment, monkeypatch, tmp_path):
    monkeypatch.setattr(service_environment, "state_directory", lambda resource, runtime_dir: tmp_path)
    return service_environment


@pytest.fixture
def cli(monkeypatch):
    dev = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return runpy.run_path(str(dev / "__main__.py"))


def write_role(path, runtime_dir=None):
    source = 'serve: Dynamic = new { `max-model-len` = 1024 }\nenv: Mapping<String, String> = new {}\n'
    if runtime_dir is not None:
        source += f"runtime_dir = {json.dumps(runtime_dir)}\n"
    path.write_text(source)
    return path


def options(action=None, resource="vllm-ascend"):
    return SimpleNamespace(
        resource=resource, serve_action=action, model=None, devices=None, config=None,
        rendered_config={"serve": {"max-model-len": 1024}, "env": {}} if action is None else None,
    )


def test_start_log_decline_restart_and_stop(service, monkeypatch, tmp_path):
    assert service.execute(options()) == 0
    state = json.loads((tmp_path / "service.json").read_text())
    assert service.running(state)
    assert "service-log 0" in Path(state["log"]).read_text()
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert service.execute(options()) == 0
    assert json.loads((tmp_path / "service.json").read_text())["pid"] == state["pid"]
    assert service.execute(options("stop")) == 0
    assert not service.running(state)
    assert not (tmp_path / "service.json").exists()
    os.waitpid(state["pid"], 0)


def test_ascend_runtime_directories_manage_independent_services(service_environment, cli, monkeypatch, tmp_path, capsys):
    import log_view

    service = service_environment
    base = tmp_path / "target home"
    monkeypatch.setenv("HOME", str(base))
    roots = ("~/existing team's runtime", "~/new/nested runtime")
    parents = [Path(root).expanduser() for root in roots]
    parents[0].mkdir(parents=True)
    parents[0].chmod(0o750)
    child = f"vllm-ascend-dev-{os.getuid()}-{service.socket.gethostname()}"

    recipes = [write_role(tmp_path / f"role {i}.pkl", root) for i, root in enumerate(roots)]

    def execute(index, *arguments):
        args, _ = cli["parse_args"](["vllm-ascend", "serve", *arguments, "--config", str(recipes[index])])
        if index == 0:  # Local target: evaluates its own Pkl file.
            return service.execute(args)
        with monkeypatch.context() as sender:
            sender.setenv("HOME", str(tmp_path / "controller home"))
            words = shlex.split(cli["remote_command"](args))
        forwarded, _ = cli["parse_args"](words[3:])
        with monkeypatch.context() as target:
            target.setattr("serve_config.read_recipe", lambda path: pytest.fail("Pkl invoked on target"))
            return service.execute(forwarded)

    states = []
    for i, parent in enumerate(parents):
        assert execute(i) == 0
        directory = parent / child
        state = json.loads((directory / "service.json").read_text())
        states.append(state)
        assert service.running(state)
        assert Path(state["log"]).parent == directory
        assert directory.stat().st_mode & 0o777 == 0o700
    assert parents[0].stat().st_mode & 0o777 == 0o750

    shown = []
    monkeypatch.setattr(log_view, "show_logs", lambda logs, resource: shown.append(logs) or 0)
    capsys.readouterr()
    for i, state in enumerate(states):
        assert execute(i, "status") == 0
        assert state["log"] in capsys.readouterr().out
        assert execute(i, "--print-log") == 0
        assert capsys.readouterr().out.strip() == state["log"]
        assert execute(i, "show-log") == 0
    assert shown == [[("Supervisor", state["log"])] for state in states]
    assert execute(0, "stop") == 0
    assert not service.running(states[0])
    os.waitpid(states[0]["pid"], 0)
    assert not (parents[0] / child / "service.json").exists()
    assert service.running(states[1])
    assert execute(1, "stop") == 0
    os.waitpid(states[1]["pid"], 0)


def test_explicit_tmp_finds_default_service_state(service_environment, cli, monkeypatch, tmp_path, capsys):
    from tempfile import TemporaryDirectory

    prefix = f"vllm-ascend-dev-{os.getuid()}-"
    with TemporaryDirectory(dir="/tmp", prefix=prefix) as temporary:
        directory = Path(temporary)
        hostname = directory.name.removeprefix(prefix)
        monkeypatch.setattr(service_environment.socket, "gethostname", lambda: hostname)
        state = {"pid": os.getpid(), "identity": "stale", "log": "existing.log"}
        state_file = directory / "service.json"
        state_file.write_text(json.dumps(state))
        query, _ = cli["parse_args"](["vllm-ascend", "serve", "--print-log"])
        assert service_environment.execute(query) == 0
        assert capsys.readouterr().out.strip() == state["log"]
        default = write_role(tmp_path / "old.pkl")
        explicit = write_role(tmp_path / "explicit.pkl", "/tmp")
        query, _ = cli["parse_args"](["vllm-ascend", "serve", "--print-log", "--config", str(default)])
        assert service_environment.execute(query) == 0
        assert capsys.readouterr().out.strip() == state["log"]
        stop, _ = cli["parse_args"](["vllm-ascend", "serve", "stop", "--config", str(explicit)])
        assert service_environment.execute(stop) == 0
        assert not state_file.exists()


@pytest.mark.parametrize("flag", ["--runtime-dir=/tmp", "--script=launch.py"])
def test_ascend_serve_rejects_removed_flags(cli, capsys, flag):
    with pytest.raises(SystemExit) as error:
        cli["parse_args"](["vllm-ascend", "serve", "status", flag])
    assert error.value.code == 2
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize(("resource", "forwarded", "in_container"), [
    ("vllm", False, False), ("vllm", False, True), ("vllm-ascend", True, True),
])
def test_role_config_reaches_vllm_and_survives_stop(service, cli, monkeypatch, tmp_path, capsys, resource, forwarded, in_container):
    import yaml

    monkeypatch.setattr("ai_infra_dev.common.container.is_container", lambda: in_container)

    recipe = tmp_path / "single role's config.pkl"
    recipe.write_text('''runtime_dir = "~/runtime root"
serve: Dynamic = new {
  `tensor-parallel-size` = 1
  `attention-config` { indexer_kv_dtype = "fp8" }
}
env: Mapping<String, String> = new { ["TEST_ROLE_ENV"] = "some 'quoted' value" }
''')
    args, _ = cli["parse_args"]([resource, "serve", "--config", str(recipe), "--model", "/model"])
    if forwarded:
        words = shlex.split(cli["remote_command"](args))
        args, _ = cli["parse_args"](words[3:])
        recipe.unlink()
        monkeypatch.setattr("serve_config.read_recipe", lambda path: pytest.fail("Pkl invoked on target"))

    (tmp_path / "vllm").write_text(
        "#!" + sys.executable + "\nimport os,sys,time\n"
        'assert len(sys.argv) == 5 and sys.argv[1:4] == ["serve", "/model", "--config"]\n'
        'print(os.environ["TEST_ROLE_ENV"], sys.argv[4], flush=True)\n'
        'time.sleep(120)\n'
    )
    assert service.execute(args) == 0
    state = json.loads((tmp_path / "service.json").read_text())
    kind = "容器环境" if in_container else "宿主机环境"
    header = f"在{kind}（{service.socket.gethostname()}）执行以下命令查看日志："
    viewer = capsys.readouterr().out.split(header + "\n")[1].splitlines()[0]
    expected = ["less", "-R", "+F", "--", state["log"]]
    if resource == "vllm":
        expected.insert(0, "LESSCHARSET=utf-8")
    assert shlex.split(viewer) == expected
    saved = Path(state["config"])
    assert f"some 'quoted' value {saved}" in Path(state["log"]).read_text()
    args.serve_action = "stop"
    assert service.execute(args) == 0
    os.waitpid(state["pid"], 0)
    assert yaml.safe_load(saved.read_bytes()) == {
        "tensor-parallel-size": 1, "attention-config": {"indexer_kv_dtype": "fp8"},
    }


def test_stale_pid_identity_does_not_kill_unrelated_process(service, tmp_path):
    state = {"pid": os.getpid(), "identity": "wrong-start-time"}
    (tmp_path / "service.json").write_text(json.dumps(state))
    assert service.execute(options("stop")) == 0
    assert service.process_identity(os.getpid()) is not None


def test_confirmed_restart_replaces_process(service, monkeypatch, tmp_path):
    assert service.execute(options()) == 0
    first = json.loads((tmp_path / "service.json").read_text())
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert service.execute(options()) == 0
    second = json.loads((tmp_path / "service.json").read_text())
    assert second["pid"] != first["pid"]
    assert not service.running(first)
    assert service.running(second)
    service.execute(options("stop"))
    try:
        os.waitpid(first["pid"], 0)
    except ChildProcessError:
        pass  # Popen may already reap the old child when launching its replacement.
    os.waitpid(second["pid"], 0)


def test_early_launch_failure_reports_log_and_clears_state(service, tmp_path):
    (tmp_path / "vllm").write_text("#!/bin/sh\necho startup-failure >&2\nexit 7\n")
    with pytest.raises(RuntimeError, match="日志"):
        service.execute(options())
    assert not (tmp_path / "service.json").exists()
    assert any("startup-failure" in path.read_text() for path in tmp_path.glob("*.log"))


def test_device_count_mismatch_never_launches(service, monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "serve_resources",
        SimpleNamespace(
            choose_model=lambda value: "/model", choose_devices=lambda value, resource, count: "0,1",
            device_visibility_variable=lambda resource: "ASCEND_RT_VISIBLE_DEVICES",
        ),
    )
    with pytest.raises(ValueError, match="device"):
        service.execute(options())
    assert not (tmp_path / "service.json").exists()
    assert not list(tmp_path.glob("*.log"))


@pytest.mark.parametrize("filename", ["legacy.sh", "launch.py"])
def test_non_pkl_configuration_rejected(service, cli, tmp_path, filename):
    path = tmp_path / filename
    path.touch()
    args, _ = cli["parse_args"](["vllm-ascend", "serve", "--config", str(path)])
    with pytest.raises(ValueError, match=r"\.pkl"):
        service.execute(args)


def test_gpu_launch_uses_config_model_and_cuda_visibility(service, cli, monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "serve_resources",
        SimpleNamespace(
            choose_model=lambda value: pytest.fail("default model prompted"),
            choose_devices=lambda value, resource, count: "GPU-selected",
            device_visibility_variable=lambda resource: "CUDA_VISIBLE_DEVICES",
        ),
    )
    recipe = tmp_path / "gpu.pkl"
    recipe.write_text(
        'serve: Dynamic = new { model = "deepseek-ai/DeepSeek-V3.2" }\n'
        'env: Mapping<String, String> = new {}\n'
    )
    (tmp_path / "vllm").write_text(
        "#!" + sys.executable + "\n"
        "import os,sys,time\n"
        'assert len(sys.argv) == 5 and sys.argv[1:4] == ["serve", "deepseek-ai/DeepSeek-V3.2", "--config"]\n'
        'assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-selected"\n'
        'assert "ASCEND_RT_VISIBLE_DEVICES" not in os.environ\n'
        'print("gpu-ready", flush=True)\n'
        'time.sleep(120)\n'
    )
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    args, _ = cli["parse_args"](["vllm", "serve", "--config", str(recipe)])
    assert service.execute(args) == 0
    state = json.loads((tmp_path / "service.json").read_text())
    assert "gpu-ready" in Path(state["log"]).read_text()
    service.execute(options("stop", resource="vllm"))
    os.waitpid(state["pid"], 0)


@pytest.mark.parametrize(
    ("resource", "existing_library"),
    [("vllm-ascend", False), ("vllm-ascend", True), ("vllm", False)],
    ids=["ascend", "ascend-existing-path", "gpu"],
)
def test_service_library_path(
    service, monkeypatch, tmp_path, resource, existing_library
):
    package = tmp_path / "memfabric_hybrid"
    library = package / "lib"
    library.mkdir(parents=True)
    (package / "__init__.py").write_text('raise AssertionError("unexpected import")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    inherited = ["/existing/lib"]
    if existing_library:
        inherited.append(str(library))
    monkeypatch.setenv("LD_LIBRARY_PATH", os.pathsep.join(inherited))

    assert service.execute(options(resource=resource)) == 0
    state = json.loads((tmp_path / "service.json").read_text())
    pid = state["pid"]
    try:
        expected = (
            [str(library), "/existing/lib"] if resource == "vllm-ascend" else inherited
        )
        entry = os.fsencode("LD_LIBRARY_PATH=" + os.pathsep.join(expected))
        assert entry in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    finally:
        service.execute(options("stop", resource=resource))
        os.waitpid(pid, 0)


def test_platform_stop_leaves_other_service_running(service, monkeypatch, tmp_path):
    def directory(resource, runtime_dir):
        path = tmp_path / "states" / resource
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(service, "state_directory", directory)
    states = {}
    try:
        for resource in ("vllm", "vllm-ascend"):
            service.execute(options(resource=resource))
            states[resource] = json.loads((tmp_path / "states" / resource / "service.json").read_text())
        service.execute(options("stop", resource="vllm"))
        assert not service.running(states["vllm"])
        assert service.running(states["vllm-ascend"])
        assert states["vllm"]["log"] != states["vllm-ascend"]["log"]
    finally:
        for resource, state in states.items():
            service.execute(options("stop", resource=resource))
            os.waitpid(state["pid"], 0)


def test_status_reports_lifecycle_without_mutating_state(service, tmp_path, capsys):
    query = options("status")
    assert service.execute(query) == 0
    assert "当前没有" in capsys.readouterr().out
    assert not (tmp_path / "service.json").exists()

    service.execute(options())
    state_file = tmp_path / "service.json"
    original = state_file.read_text()
    state = json.loads(original)
    capsys.readouterr()
    assert service.execute(query) == 0
    output = capsys.readouterr().out
    assert "运行中" in output
    assert str(state["pid"]) in output
    assert state["log"] in output
    assert state_file.read_text() == original
    assert service.running(state)

    service.stop(state)
    os.waitpid(state["pid"], 0)
    assert service.execute(query) == 0
    assert "已退出" in capsys.readouterr().out
    assert state_file.read_text() == original


def test_status_rejects_reused_pid_identity(service, tmp_path, capsys):
    state = {"pid": os.getpid(), "identity": "wrong-start-time", "model": "/model", "devices": "0", "script": "serve.yaml", "log": "/tmp/log"}
    state_file = tmp_path / "service.json"
    state_file.write_text(json.dumps(state))
    original = state_file.read_text()
    assert service.execute(options("status")) == 0
    assert "已退出" in capsys.readouterr().out
    assert state_file.read_text() == original


@pytest.mark.parametrize(
    ("role", "device", "health_path", "child_args"),
    [
        ("Prefill", "GPU-test-prefill", "/health", [
            "--kv-transfer-config", json.dumps({"kv_role": "kv_producer"}),
        ]),
        ("Proxy", "CPU", "/healthcheck", [
            "--prefiller-ports", "8100", "--decoder-ports", "8200",
        ]),
        ("Proxy", "CPU", "/status", [
            "--prefill-engine-id", "glm-5.3-prefill", "--decode", "127.0.0.1:8200",
        ]),
    ],
    ids=["prefill", "pull-proxy", "push-proxy"],
)
def test_status_checks_child_api_without_restarting_or_mutating_state(
    service, tmp_path, capsys, role, device, health_path, child_args
):
    """子服务进程存活但健康检查失败时，不能报告 API 就绪。"""
    child = tmp_path / "health_server.py"
    child.write_text(f'''
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import socket
import sys

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(
            (200 if Path("healthy").exists() else 503)
            if self.path == {health_path!r} else 404
        )
        self.end_headers()
    def log_message(self, *args):
        pass

server = HTTPServer(("127.0.0.1", 0), Handler, bind_and_activate=False)
server.socket.close()
server.socket = socket.socket(fileno=int(sys.argv[1]))
Path("child.ready").touch()
server.serve_forever()
''')
    driver = tmp_path / "supervisor.py"
    driver.write_text(f'''
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

listener = socket.socket()
listener.bind(("127.0.0.1", 0))
listener.listen()
port = listener.getsockname()[1]
with Path("prefill.log").open("w") as log:
    child = subprocess.Popen(
        [sys.executable, {str(child)!r}, str(listener.fileno()),
         "--host", "127.0.0.1", "--port", str(port), *{child_args!r}],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-test-prefill"),
        pass_fds=(listener.fileno(),), stdout=log, stderr=subprocess.STDOUT,
    )
listener.close()
Path("child.json").write_text(json.dumps({{"pid": child.pid, "port": port}}))
time.sleep(120)
''')
    process = subprocess.Popen(
        [sys.executable, str(driver)], cwd=tmp_path, start_new_session=True
    )
    state_file = tmp_path / "service.json"
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "child.ready").exists() or not (
            tmp_path / "child.json"
        ).exists():
            assert process.poll() is None
            assert time.monotonic() < deadline, "健康检查服务未启动"
            time.sleep(0.01)
        child_info = json.loads((tmp_path / "child.json").read_text())
        state_file.write_text(json.dumps({
            "pid": process.pid,
            "identity": service.process_identity(process.pid),
            "model": "/model",
            "devices": "GPU-test-prefill,GPU-test-decode",
            "script": "pd.json",
            "log": str(tmp_path / "supervisor.log"),
        }))
        original = state_file.read_bytes()
        assert service.execute(options("status", "vllm")) == 0
        output = capsys.readouterr().out
        assert role in output and "API=未就绪" in output
        assert str(child_info["pid"]) in output
        assert f"http://127.0.0.1:{child_info['port']}" in output
        assert device in output
        assert str(tmp_path / "prefill.log") in output
        (tmp_path / "healthy").touch()
        assert service.execute(options("status", "vllm")) == 0
        assert "API=就绪" in capsys.readouterr().out
        assert state_file.read_bytes() == original
        assert process.poll() is None
        assert service.process_identity(child_info["pid"]) is not None
    finally:
        state_file.unlink(missing_ok=True)
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)


def test_show_log_leaves_lifecycle_lock_and_service_untouched(
    service, monkeypatch, tmp_path
):
    """长时间查看日志不能阻塞 stop，也不能改状态或发健康检查请求。"""
    import fcntl

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "ssh"))
    import log_view

    assert service.execute(options()) == 0
    state_file = tmp_path / "service.json"
    original = state_file.read_bytes()
    state = json.loads(original)
    monkeypatch.setattr(
        service, "urlopen", lambda *args, **kwargs: pytest.fail("日志查看不应探测 API")
    )

    def view(logs, resource):
        with (tmp_path / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert service.running(state)
        assert state_file.read_bytes() == original
        assert Path(state["log"]) in [Path(path) for _, path in logs]
        return 0

    monkeypatch.setattr(log_view, "show_logs", view)
    assert service.execute(options("show-log")) == 0
    assert service.running(state)
    assert state_file.read_bytes() == original
