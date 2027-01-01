import json
import socket
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import load_manifest_offline

DEV = Path(__file__).resolve().parents[2]
EXPERIMENT = DEV / "experiment"
SCHEMA = DEV / "configs/experiment/schema.pkl"
PERF_MANIFEST = DEV / "configs/experiment/manifests/a5-lianqiuhu/perf-128-129.pkl"

_DEFAULT_SETUP = "source /usr/local/Ascend/ascend-toolkit/set_env.sh"
_DEFAULT_COMMAND = ["python3", "-c", "from memcache_hybrid import MetaService; MetaService.main()"]
_DEFAULT_ENV = {"ASCEND_RT_VISIBLE_DEVICES": ""}


class _FakeProbe:
    """Minimal Popen-compatible probe stub for offline readiness tests."""

    def __init__(self, returncode: int | None, stderr: str = "") -> None:
        self._returncode = returncode
        self._stderr = stderr
        self.stdout = None
        self.stderr = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self._returncode

    def communicate(self) -> tuple[str, str]:
        return "", self._stderr

    def terminate(self) -> None:
        self.terminated = True
        if self._returncode is None:
            self._returncode = -15

    def kill(self) -> None:
        self.killed = True
        if self._returncode is None:
            self._returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self._returncode is None else self._returncode


class _FakeProcess:
    """Minimal Popen-compatible process stub."""

    def __init__(self, returncode: int | None = None) -> None:
        self._returncode = returncode
        self.args = ["ssh", "-oBatchMode=yes", "prefill-host", "docker", "exec"]

    def poll(self) -> int | None:
        return self._returncode


def _config() -> dict:
    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_connector_extra_config": {"backend": "memcache"},
    }
    return {
        "prefill": {"host": "prefill-host", "container": "prefill-container"},
        "decode": {"host": "decode-host", "container": "decode-container"},
        "env": {"MMC_LOCAL_CONFIG_PATH": "/task/mmc-local.conf"},
        "memcache_meta_service": {
            "role": "prefill",
            "config": "/task/mmc-meta.conf",
            "ports": {"meta": 18650, "config_store": 18651, "metrics": 18652},
            "setup": _DEFAULT_SETUP,
            "command": list(_DEFAULT_COMMAND),
            "env": dict(_DEFAULT_ENV),
            "startup_timeout_seconds": 30,
        },
        "groups": {
            "pool": {
                "prefill": {"config": {"kv-transfer-config": {"kv_connector": "MultiConnector",
                    "kv_connector_extra_config": {"connectors": [store]}}}},
                "decode": {"config": {}},
            },
            "no-pool": {
                "prefill": {"config": {"kv-transfer-config": {"kv_connector": "MooncakeConnectorV2"}}},
                "decode": {"config": {}},
            },
        },
    }


def _generated_config(tmp_path: Path, *, clients: tuple[str, ...]) -> dict:
    config = _config()
    config.update(benchmark={"tasks": []}, runtime_dir="~/runtime", env={})
    config["memcache_meta_service"] = {
        "role": "prefill",
        "config": None,
        "ports": {"meta": 19500, "config_store": 19501, "metrics": 19502},
        "setup": _DEFAULT_SETUP,
        "command": list(_DEFAULT_COMMAND),
        "env": dict(_DEFAULT_ENV),
        "mmc.conf": {
            "ock.mmc.meta_service_url": "tcp://{address}:19500",
            "ock.mmc.meta_service.config_store_url": "tcp://{address}:19501",
            "ock.mmc.meta_service.metrics_url": "http://{address}:19502",
            "ock.mmc.local_service.config_store_url": "tcp://{address}:19501",
            "ock.mmc.local_service.world_size": 32,
            "ock.mmc.local_service.protocol": "device_uboe",
            "ock.mmc.local_service.dram.size": "4GB",
            "ock.mmc.local_service.max.dram.size": "4GB",
            "ock.mmc.local_service.hbm.size": "0GB",
            "ock.mmc.local_service.max.hbm.size": "0GB",
            "ock.mmc.local_service.storage.enabled": False,
            "ock.mmc.log_level": "debug",
        },
        "startup_timeout_seconds": 30,
    }
    pool = config["groups"]["pool"]
    for role, ip in (("prefill", "192.0.2.20"), ("decode", "192.0.2.21")):
        config[role].update(home=str(tmp_path / role), address=ip, env={})
    if "decode" in clients:
        pool["decode"] = pool["prefill"]
    if "prefill" not in clients and clients:
        pool["prefill"] = config["groups"]["no-pool"]["prefill"]
    return config


def test_perf_manifest_declares_all_memcache_configs_in_pkl(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.memcache_meta_service import managed_memcache_meta_service

    config = load_manifest_offline(PERF_MANIFEST, monkeypatch)
    service = config["memcache_meta_service"]
    assert service == {
        "role": "prefill",
        "config": None,
        "ports": {"meta": 18650, "config_store": 18651, "metrics": 18652},
        "setup": _DEFAULT_SETUP,
        "command": _DEFAULT_COMMAND,
        "env": _DEFAULT_ENV,
        "mmc.conf": {
            "ock.mmc.meta_service_url": "tcp://{address}:18650",
            "ock.mmc.meta_service.config_store_url": "tcp://{address}:18651",
            "ock.mmc.meta_service.metrics_url": "http://{address}:18652",
            "ock.mmc.local_service.config_store_url": "tcp://{address}:18651",
            "ock.mmc.local_service.world_size": 256,
            "ock.mmc.local_service.hbm.size": "0GB",
            "ock.mmc.local_service.max.hbm.size": "0GB",
            "ock.mmc.local_service.storage.enabled": False,
            "ock.mmc.log_level": "info",
            "ock.mmc.local_service.protocol": "device_urma",
            "ock.mmc.local_service.dram.size": "20GB",
            "ock.mmc.local_service.max.dram.size": "20GB",
        },
        "startup_timeout_seconds": 30,
    }
    assert managed_memcache_meta_service(config, ["kvoffload"], PERF_MANIFEST.parent) == service
    assert managed_memcache_meta_service(config, ["dcp-4", "pcp2-dcp4-kvoffload"], PERF_MANIFEST.parent) == service


@pytest.mark.parametrize(("name", "snippet"), [
    ("missing-required-local-key", '`mmc.conf` = new { ["ock.mmc.log_level"] = "info" }'),
    ("mixed-config-and-mmc-conf", 'config = "/etc/mmc.conf"'),
    ("duplicate-ports", "ports { meta = 18650; config_store = 18650; metrics = 18652 }"),
    ("port-below-1025", "ports { meta = 80; config_store = 18651; metrics = 18652 }"),
    ("duplicate-meta-env", 'env { ["MMC_META_CONFIG_PATH"] = "/dup" }'),
    ("newline-in-conf-value", '`mmc.conf` { ["ock.mmc.log_level"] = "info\\nbad = 1" }'),
])
def test_pkl_schema_enforces_memcache_constraints(monkeypatch, tmp_path, name, snippet):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.common.pkl_config import evaluate

    manifest = tmp_path / f"{name}.pkl"
    manifest.write_text(
        f'amends "{PERF_MANIFEST.resolve()}"\n'
        f"memcache_meta_service {{\n  {snippet}\n}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Pkl 求值失败"):
        evaluate(manifest, SCHEMA)


@pytest.mark.parametrize(("selection", "clients", "address"), [
    ("pool", ("prefill",), "127.0.0.1"),
    ("pool", ("prefill", "decode"), "192.0.2.20"),
    ("pool", ("decode",), "192.0.2.20"),
    ("no-pool", (), None),
])
def test_build_plan_is_pure_and_publish_writes_selected_clients(monkeypatch, tmp_path, selection, clients, address):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import memcache_meta_service as meta_service
    from ai_infra_dev.experiment import remote_process

    config = _generated_config(tmp_path, clients=clients)
    roots = {role: tmp_path / role / "runtime" for role in ("prefill", "decode")}
    runtime = tmp_path / "controller-runtime"

    plan = meta_service.build_memcache_plan(config, [selection], tmp_path, roots, preview=False)
    assert config["memcache_meta_service"]["config"] is None
    assert "MMC_LOCAL_CONFIG_PATH" not in config["prefill"]["env"]
    assert "MMC_LOCAL_CONFIG_PATH" not in config["decode"]["env"]

    if address is None:
        assert plan is None
    else:
        assert plan is not None
        assert plan.address == address
        assert plan.ports == (19500, 19501, 19502)
        assert plan.client_roles == clients
        # Owner + client in the same container shares one unified mmc.conf write.
        assert [item.role for item in plan.files] == list(dict.fromkeys(("prefill", *clients)))

    writes: list[Path] = []
    monkeypatch.setattr(remote_process, "in_container", lambda _host, _container, *args, **_kwargs:
                        ["fake-container-write", args[-1]])

    def write_remote(command, *, input, **_kwargs):
        target = Path(command[-1])
        writes.append(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(input)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(meta_service.subprocess, "run", write_remote)
    meta_service.publish_memcache_configs(config, [selection], tmp_path, runtime, roots)

    service = config["memcache_meta_service"]
    if address is None:
        assert service["config"] is None
        assert writes == []
        return
    assert len(writes) == len(dict.fromkeys(("prefill", *clients)))
    meta = Path(service["config"])
    assert meta == roots["prefill"] / "generated-memcache" / "mmc.conf"
    expected_lines = [
        f"ock.mmc.meta_service_url = tcp://{address}:19500",
        f"ock.mmc.meta_service.config_store_url = tcp://{address}:19501",
        f"ock.mmc.meta_service.metrics_url = http://{address}:19502",
        f"ock.mmc.local_service.config_store_url = tcp://{address}:19501",
        "ock.mmc.local_service.world_size = 32",
        "ock.mmc.local_service.protocol = device_uboe",
        "ock.mmc.local_service.dram.size = 4GB",
        "ock.mmc.local_service.max.dram.size = 4GB",
        "ock.mmc.local_service.hbm.size = 0GB",
        "ock.mmc.local_service.max.hbm.size = 0GB",
        "ock.mmc.local_service.storage.enabled = false",
        "ock.mmc.log_level = debug",
    ]
    assert meta.read_text().splitlines() == expected_lines
    assert (runtime / "generated-memcache" / "mmc.conf").read_text().splitlines() == expected_lines
    assert service["address"] == address
    for role, root in roots.items():
        path = config[role]["env"].get("MMC_LOCAL_CONFIG_PATH")
        if role in clients:
            assert Path(path) == root / "generated-memcache" / "mmc.conf"
            assert Path(path).read_text().splitlines() == expected_lines
            if role == "prefill":
                assert path == service["config"]
        else:
            assert path is None


def test_meta_service_command_respects_custom_setup_command_and_env(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.memcache_meta_service import meta_service_command

    direct_cmd, direct_env = meta_service_command({
        "config": "/etc/mmc-meta.conf",
        "setup": None,
        "command": ["/opt/bin/mmc-meta", "--verbose"],
        "env": {"CUSTOM_FLAG": "1"},
    })
    assert direct_cmd == ["/opt/bin/mmc-meta", "--verbose"]
    assert direct_env == {"CUSTOM_FLAG": "1", "MMC_META_CONFIG_PATH": "/etc/mmc-meta.conf"}

    wrapped_cmd, wrapped_env = meta_service_command({
        "config": "/etc/mmc-meta.conf",
        "setup": _DEFAULT_SETUP,
        "command": _DEFAULT_COMMAND,
        "env": _DEFAULT_ENV,
    })
    assert wrapped_cmd == [
        "bash", "-ec",
        (
            "source /usr/local/Ascend/ascend-toolkit/set_env.sh "
            '&& exec python3 -c "from memcache_hybrid import MetaService; MetaService.main()"'
        ),
    ]
    assert wrapped_env == {"ASCEND_RT_VISIBLE_DEVICES": "", "MMC_META_CONFIG_PATH": "/etc/mmc-meta.conf"}


@pytest.mark.parametrize("address", [None, "192.0.2.20"])
def test_meta_service_starts_waits_and_records_ready_status(monkeypatch, tmp_path, capsys, address):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import memcache_meta_service, remote_process

    events = []
    process = _FakeProcess(returncode=None)
    probe = _FakeProbe(returncode=0)
    checkout = tmp_path / "frozen-prefill"
    launch_process = remote_process.launch

    def launch(host, container, command, log, **kwargs):
        events.append(("launch", host, container, command, log, kwargs))
        return launch_process(host, container, command, log, **kwargs)

    def in_container(host, container, *command, attach_stdin=False):
        if attach_stdin:
            return ["remote-launch"]
        events.append(("helper", host, container, command))
        return ["remote-helper", *command]

    def fake_popen(command, *args, **kwargs):
        return process if command == ["remote-launch"] else probe

    def fake_run(command, *args, stdout=None, **kwargs):
        events.append(("metrics", command))
        if stdout is not None:
            stdout.write(b"memcache_alloc_requests_total 4\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(remote_process, "launch", launch)
    monkeypatch.setattr(remote_process, "in_container", in_container)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(remote_process, "close_process", lambda proc, name, log: events.append(("close", proc, name, log)))

    config = _config()
    if address is not None:
        config["memcache_meta_service"]["address"] = address
    expected_ip = address or "127.0.0.1"

    with memcache_meta_service.hold_memcache_meta_service(
        config, ["pool", "no-pool"], {"prefill": checkout}, tmp_path / "logs",
        directory=tmp_path,
        check=lambda: events.append(("check",)),
    ) as active:
        assert isinstance(active, remote_process.ActiveProcess)
        assert active.process is process
        assert active.name == "MemCache MetaService"
        assert active.log == tmp_path / "logs" / "memcache-meta.log"
        events.append(("benchmark",))

    assert [event[0] for event in events] == ["launch", "helper", "check", "check", "benchmark", "helper", "metrics", "close"]
    assert events[1][3][-5:] == (expected_ip, "30", "18650", "18651", "18652")
    assert events[5][3][-1] == f"http://{expected_ip}:18652/metrics"
    assert (tmp_path / "logs" / "memcache-meta-metrics.txt").read_text() == "memcache_alloc_requests_total 4\n"

    _, host, container, command, log, kwargs = events[0]
    assert (host, container) == ("prefill-host", "prefill-container")
    assert command[:2] == ["bash", "-ec"]
    assert "MetaService.main()" in command[2]
    assert "memcache-meta" not in command
    assert log == tmp_path / "logs" / "memcache-meta.log"
    assert kwargs["checkout"] == checkout
    assert kwargs["environment"] == {
        "ASCEND_RT_VISIBLE_DEVICES": "", "MMC_META_CONFIG_PATH": "/task/mmc-meta.conf",
    }
    assert kwargs["bind"] == (expected_ip, 18650)

    displayed = capsys.readouterr().out
    assert "启动命令（容器内 Bash）" in displayed
    assert displayed.index("启动 MemCache MetaService") < displayed.index("等待 MemCache MetaService 就绪")
    assert "18650,18651,18652" in displayed

    record = json.loads((log.parent / "memcache-meta-launch.json").read_bytes())
    assert record["command"] == command and record["env"] == kwargs["environment"]
    assert record["config"] == "/task/mmc-meta.conf"
    assert record["ports"] == {"meta": 18650, "config_store": 18651, "metrics": 18652}
    assert record["status"] == "ready"
    assert isinstance(record["ready_seconds"], float)


def test_meta_service_not_started_for_selected_groups_without_memcache(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import memcache_meta_service, remote_process

    monkeypatch.setattr(remote_process, "launch", lambda *args, **kwargs: pytest.fail("unexpected MetaService"))
    with memcache_meta_service.hold_memcache_meta_service(
        _config(), ["no-pool"], {"prefill": tmp_path}, tmp_path / "logs",
        directory=tmp_path,
    ) as active:
        assert active is None


def test_meta_service_startup_failure_records_status_and_closes_remote_process(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import memcache_meta_service, remote_process

    process = _FakeProcess(returncode=1)
    probe = _FakeProbe(returncode=None)
    closed = []
    monkeypatch.setattr(remote_process, "launch", lambda *args, **kwargs: process)
    monkeypatch.setattr(remote_process, "in_container", lambda *args, **_kwargs: ["remote-helper"])
    monkeypatch.setattr(remote_process, "close_process", lambda *args: closed.append(args))
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: probe)

    logs = tmp_path / "logs"
    with (
        pytest.raises(RuntimeError, match="MetaService 提前退出"),
        memcache_meta_service.hold_memcache_meta_service(
            _config(), ["pool"], {"prefill": tmp_path}, logs, directory=tmp_path,
        ),
    ):
        pytest.fail("benchmark must not start before MetaService is ready")
    assert len(closed) == 1 and closed[0][0] is process
    assert probe.terminated
    record = json.loads((logs / "memcache-meta-launch.json").read_bytes())
    assert record["status"] == "failed" and record["exit_code"] == 1


def test_meta_service_timeout_records_status_and_reports_unready_ports(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import memcache_meta_service, remote_process

    process = _FakeProcess(returncode=None)
    probe = _FakeProbe(returncode=1, stderr="未就绪端口：127.0.0.1:18652 (Connection refused)\n")
    closed = []
    monkeypatch.setattr(remote_process, "launch", lambda *args, **kwargs: process)
    monkeypatch.setattr(remote_process, "in_container", lambda *args, **_kwargs: ["remote-helper"])
    monkeypatch.setattr(remote_process, "close_process", lambda *args: closed.append(args))
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: probe)

    logs = tmp_path / "logs"
    with (
        pytest.raises(TimeoutError, match="127.0.0.1:18652"),
        memcache_meta_service.hold_memcache_meta_service(
            _config(), ["pool"], {"prefill": tmp_path}, logs, directory=tmp_path,
        ),
    ):
        pytest.fail("benchmark must not start on timeout")
    assert len(closed) == 1 and closed[0][0] is process
    record = json.loads((logs / "memcache-meta-launch.json").read_bytes())
    assert record["status"] == "timeout"


def test_validate_memcache_meta_service_orchestration_rules(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.memcache_meta_service import validate_memcache_meta_service

    config = _config()
    config["groups"] = {"no-pool": config["groups"]["no-pool"]}
    with pytest.raises(ValueError, match="只适用于包含 MemCache"):
        validate_memcache_meta_service(config, tmp_path)

    config = _config()
    config["env"] = {}
    with pytest.raises(ValueError, match="MMC_LOCAL_CONFIG_PATH"):
        validate_memcache_meta_service(config, tmp_path)

    generated = _generated_config(tmp_path, clients=("prefill",))
    validate_memcache_meta_service(generated, tmp_path)

    generated["prefill"]["env"]["MMC_LOCAL_CONFIG_PATH"] = "/manual/mmc-local.conf"
    with pytest.raises(ValueError, match="由 experiment run 生成"):
        validate_memcache_meta_service(generated, tmp_path)

    # Standalone server deployment with role="server" is supported and binds 127.0.0.1.
    from ai_infra_dev.experiment.memcache_meta_service import build_memcache_plan
    standalone = {
        "server": {"host": "h1", "container": "c1", "env": {}},
        "memcache_meta_service": {**generated["memcache_meta_service"], "role": "server"},
        "groups": {
            "pool": {
                "server": {
                    "config": {
                        "kv-transfer-config": {
                            "kv_connector": "AscendStoreConnector",
                            "kv_role": "kv_both",
                            "kv_connector_extra_config": {"backend": "memcache", "use_layerwise": True},
                        }
                    }
                }
            }
        },
    }
    validate_memcache_meta_service(standalone, tmp_path)
    plan = build_memcache_plan(standalone, ["pool"], tmp_path, {"server": Path("/runtime/server")}, preview=True)
    assert plan is not None and plan.owner_role == "server" and plan.client_roles == ("server",)
    assert plan.address == "127.0.0.1"

    bad_role = {**standalone, "memcache_meta_service": {**standalone["memcache_meta_service"], "role": "prefill"}}
    with pytest.raises(ValueError, match="部署角色"):
        validate_memcache_meta_service(bad_role, tmp_path)


def test_memcache_ports_helper_on_real_loopback_sockets(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import memcache_ports

    with ExitStack() as stack:
        bound = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        bound.bind(("127.0.0.1", 0))
        bound.listen(8)
        listening_port = bound.getsockname()[1]

        probe_sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        probe_sock.bind(("127.0.0.1", 0))
        free_port = probe_sock.getsockname()[1]
        probe_sock.close()

        assert memcache_ports.wait_ports_ready("127.0.0.1", [listening_port], timeout_seconds=1.0) == {}
        unready = memcache_ports.wait_ports_ready(
            "127.0.0.1", [listening_port, free_port], timeout_seconds=0.15, poll_interval=0.05,
        )
        assert list(unready) == [free_port]
        assert memcache_ports.main(["127.0.0.1", "0.1", str(listening_port)]) == 0
        assert memcache_ports.main(["127.0.0.1", "0.1", str(free_port)]) == 1


def test_active_process_exit_message_uses_label_and_log(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.remote_process import ActiveProcess, _check_scripts

    log = tmp_path / "memcache-meta.log"
    active = ActiveProcess(_FakeProcess(returncode=9), "MemCache MetaService", log)
    with pytest.raises(RuntimeError, match=f"MemCache MetaService 已退出（9），日志 {log}"):
        _check_scripts((active,))


def test_execute_groups_monitors_memcache_during_deploy_startup(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(DEV.parents[1]))
    from ai_infra_dev.experiment.orchestration import run
    from ai_infra_dev.experiment.remote_process import ActiveProcess

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    manifest = runtime / "deployment.yaml"
    manifest.write_text("groups: {}\n")
    config = {"server": {"host": "host", "container": "container", "home": str(tmp_path)},
              "groups": {"pool": {}}}
    commit = "a" * 40
    plan = run._Plan([(1, "pool")], set(), 1, None, None, True)
    args = SimpleNamespace(group=None, step=None, stage=None, reuse=None, serve_only=True,
                           startup_only=True, allow_low_activity_processes=False, return_at=None)
    source = {"runtime_id": "run-id", "ai_infra_dev_commit": commit, "groups": ["pool"]}
    memcache_active = ActiveProcess(_FakeProcess(returncode=None), "MemCache MetaService", runtime / "memcache-meta.log")
    seen_active = []

    monkeypatch.setattr(run, "require_controller_revision", lambda expected: expected)
    monkeypatch.setattr(run.source_prepare, "check_remote_controller", lambda *_args: None)
    monkeypatch.setattr(run, "_deploy_command", lambda *_args: ["deploy", "--group", "pool"])
    monkeypatch.setattr(run, "register", lambda *_args: None)
    monkeypatch.setattr(run, "launching_service", lambda: None)
    monkeypatch.setattr(run.signal, "signal", lambda *_args: None)

    @contextmanager
    def fake_hold_meta(*_args, **_kwargs):
        yield memcache_active

    @contextmanager
    def fake_hold_script(_command, *, active=(), check):
        check()
        seen_active.append(active)
        yield _FakeProcess(returncode=None)

    monkeypatch.setattr(run, "hold_memcache_meta_service", fake_hold_meta)
    monkeypatch.setattr(run, "hold_script", fake_hold_script)

    assert run._execute_groups(args, config, manifest, plan, source) == 0
    assert seen_active == [(memcache_active,)]


def test_status_log_paths_includes_memcache_meta_log(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration.run_source import RunSource
    from ai_infra_dev.experiment.orchestration.status import _log_paths

    group = tmp_path / "pool"
    group.mkdir()
    meta_log = tmp_path / "memcache-meta.log"
    meta_log.write_text("Meta Service launched successfully\n")
    paths = _log_paths(RunSource(unit=None, directory=None, group="pool", group_dir=group))
    assert paths["memcache_meta"] == str(meta_log.absolute())
