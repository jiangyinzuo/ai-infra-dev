import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DEV = Path(__file__).resolve().parents[1]
EXPERIMENT = DEV / "experiment"
PERF_MANIFEST = EXPERIMENT / "deployment-a5-perf-128-129.pkl"


def _config():
    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_connector_extra_config": {"backend": "memcache"},
    }
    return {
        "prefill": {"host": "prefill-host", "container": "prefill-container"},
        "decode": {"host": "decode-host", "container": "decode-container"},
        "env": {"MMC_LOCAL_CONFIG_PATH": "/task/mmc-local.conf"},
        "memcache_meta_service": {
            "role": "prefill", "config": "/task/mmc-meta.conf", "ports": [18650, 18651, 18652],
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


def test_perf_manifest_manages_meta_service_for_kvoffload(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment
    from experiment.memcache_meta_service import (
        managed_memcache_meta_service,
    )

    config = load_deployment(PERF_MANIFEST)
    service = config["memcache_meta_service"]
    assert service == {
        "role": "prefill", "config": None, "ports": [18650, 18651, 18652],
        "local_service": {"protocol": "device_urma", "dram_size_gib": 20, "world_size": 256},
        "startup_timeout_seconds": 30,
    }
    assert managed_memcache_meta_service(config, ["kvoffload"], PERF_MANIFEST.parent) == service


@pytest.mark.parametrize(("selection", "clients", "address"), [
    ("pool", ("prefill",), "127.0.0.1"),
    ("pool", ("prefill", "decode"), "192.0.2.20"),
    ("pool", ("decode",), "192.0.2.20"),
    ("no-pool", (), None),
])
def test_publish_memcache_config_for_selected_clients(monkeypatch, tmp_path, selection, clients, address):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.orchestration import snapshot

    config = _config()
    config.update(benchmark={"tasks": []}, runtime_dir="~/runtime", env={})
    service = config["memcache_meta_service"]
    service.update(config=None, ports=[19500, 19501, 19502],
                   local_service={"protocol": "device_uboe", "dram_size_gib": 4, "world_size": 32})
    pool = config["groups"]["pool"]
    for role, ip in (("prefill", "192.0.2.20"), ("decode", "192.0.2.21")):
        config[role].update(home=str(tmp_path / role), address=ip, env={})
    if "decode" in clients:
        pool["decode"] = pool["prefill"]
    if "prefill" not in clients and clients:
        pool["prefill"] = config["groups"]["no-pool"]["prefill"]

    local = tmp_path / "prepared/ai-infra-dev"
    local.parent.mkdir()
    files = snapshot.freeze(local, config, tmp_path)
    monkeypatch.setattr(snapshot, "in_container", lambda _host, _container, _python, *args, **kwargs: (sys.executable, *args))
    roots, _ = snapshot.publish(local, config, "test", files, {}, {}, groups=[selection])

    if address is None:
        assert not (local / "generated-memcache").exists()
        assert service["config"] is None
        return
    meta = Path(service["config"])
    assert meta.is_relative_to(roots["prefill"])
    assert meta.read_text().splitlines() == [
        f"ock.mmc.meta_service_url = tcp://{address}:19500",
        f"ock.mmc.meta_service.config_store_url = tcp://{address}:19501",
        f"ock.mmc.meta_service.metrics_url = http://{address}:19502",
        "ock.mmc.log_level = info",
    ]
    assert service["address"] == address
    for role, root in roots.items():
        path = config[role]["env"].get("MMC_LOCAL_CONFIG_PATH")
        if role in clients:
            assert Path(path).is_relative_to(root)
            lines = Path(path).read_text().splitlines()
            assert f"ock.mmc.meta_service_url = tcp://{address}:19500" in lines
            assert f"ock.mmc.local_service.config_store_url = tcp://{address}:19501" in lines
            assert "ock.mmc.local_service.protocol = device_uboe" in lines
            assert "ock.mmc.local_service.dram.size = 4GB" in lines
            assert "ock.mmc.local_service.world_size = 32" in lines
        else:
            assert path is None


@pytest.mark.parametrize("address", [None, "192.0.2.20"])
def test_meta_service_starts_waits_for_all_ports_and_is_cleaned(monkeypatch, tmp_path, capsys, address):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment import memcache_meta_service, remote_process

    events = []
    process = SimpleNamespace(poll=lambda: None)
    checkout = tmp_path / "frozen-prefill"

    def launch(host, container, command, log, **kwargs):
        events.append(("launch", host, container, command, log, kwargs))
        return process

    def in_container(host, container, *command):
        events.append(("probe", host, container, command))
        return ["remote-probe"]

    monkeypatch.setattr(remote_process, "launch", launch)
    monkeypatch.setattr(remote_process, "in_container", in_container)
    monkeypatch.setattr(remote_process, "close_process", lambda proc, name, log: events.append(("close", proc, name, log)))
    monkeypatch.setattr(memcache_meta_service.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0))

    config = _config()
    if address is not None:
        config["memcache_meta_service"]["address"] = address
    expected_ip = address or "127.0.0.1"

    with memcache_meta_service.hold_memcache_meta_service(
        config, ["pool", "no-pool"], {"prefill": checkout}, tmp_path / "logs",
        directory=tmp_path,
        check=lambda: events.append(("check",)),
    ) as active:
        assert active is process
        events.append(("benchmark",))

    assert [event[0] for event in events] == ["launch", "probe", "check", "check", "benchmark", "close"]
    _, host, container, command, log, kwargs = events[0]
    assert (host, container) == ("prefill-host", "prefill-container")
    assert command[-3:] == ["python3", "-c", "from memcache_hybrid import MetaService; MetaService.main()"]
    assert log == tmp_path / "logs" / "memcache-meta.log"
    assert kwargs["checkout"] == checkout
    assert kwargs["environment"] == {
        "ASCEND_RT_VISIBLE_DEVICES": "", "MMC_META_CONFIG_PATH": "/task/mmc-meta.conf",
    }
    assert kwargs["bind"] == (expected_ip, 18650)
    assert events[1][3][-4:] == (expected_ip, "18650", "18651", "18652")
    displayed = capsys.readouterr().out
    assert "18650,18651,18652" in displayed
    assert "启动命令（容器内 Bash）" in displayed
    assert "MetaService.main()" in displayed
    record = json.loads((log.parent / "memcache-meta-launch.json").read_bytes())
    assert record["command"] == command and record["env"] == kwargs["environment"]
    assert record["config"] == "/task/mmc-meta.conf" and record["ports"] == [18650, 18651, 18652]


def test_meta_service_not_started_for_selected_groups_without_memcache(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment import memcache_meta_service, remote_process

    monkeypatch.setattr(remote_process, "launch", lambda *args, **kwargs: pytest.fail("unexpected MetaService"))
    with memcache_meta_service.hold_memcache_meta_service(
        _config(), ["no-pool"], {"prefill": tmp_path}, tmp_path / "logs",
        directory=tmp_path,
    ) as active:
        assert active is None


def test_meta_service_startup_failure_still_closes_remote_process(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment import memcache_meta_service, remote_process

    process = SimpleNamespace(poll=lambda: 1)
    closed = []
    monkeypatch.setattr(remote_process, "launch", lambda *args, **kwargs: process)
    monkeypatch.setattr(remote_process, "in_container", lambda *args: ["remote-probe"])
    monkeypatch.setattr(remote_process, "close_process", lambda *args: closed.append(args))

    with (
        pytest.raises(RuntimeError, match="MetaService 提前退出"),
        memcache_meta_service.hold_memcache_meta_service(
            _config(), ["pool"], {"prefill": tmp_path}, tmp_path / "logs",
            directory=tmp_path,
        ),
    ):
        pytest.fail("benchmark must not start before MetaService is ready")
    assert len(closed) == 1 and closed[0][0] is process


def test_managed_meta_service_requires_pool_config_and_local_client_config(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.memcache_meta_service import (
        validate_memcache_meta_service,
    )

    config = _config()
    config["groups"] = {"no-pool": config["groups"]["no-pool"]}
    with pytest.raises(ValueError, match="只适用于包含 MemCache"):
        validate_memcache_meta_service(config, tmp_path)

    config = _config()
    config["env"] = {}
    with pytest.raises(ValueError, match="MMC_LOCAL_CONFIG_PATH"):
        validate_memcache_meta_service(config, tmp_path)


def test_prepared_run_dry_run_reports_managed_pool_service(monkeypatch, tmp_path):
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment
    from experiment.orchestration.snapshot import freeze

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    config = load_deployment(PERF_MANIFEST)
    for role, address in (("prefill", "192.0.2.20"), ("decode", "192.0.2.21")):
        config[role].update(home=f"/home/{role}", address=address)
    freeze(prepared / "ai-infra-dev", config, PERF_MANIFEST.parent)
    (prepared / "deployment.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (prepared / "prepared.json").write_text(json.dumps({
        "prepared_groups": ["kvoffload"],
        "revisions": {config["vllm_ascend_worktree"]: "a" * 40},
        "script_snapshot": {"remote": {role: f"/frozen/{role}/ai-infra-dev" for role in ("prefill", "decode")}},
    }))

    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "run", "--prepared", str(prepared),
         "--group", "kvoffload", "--stage", "perf-c01", "--dry-run"],
        capture_output=True, text=True, timeout=8, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "MemCache MetaService：lianqiuhu-a5-128/jiangyinzuo-glm53-a5" in result.stdout
    assert "Step 19 [perf-c01]" in result.stdout
