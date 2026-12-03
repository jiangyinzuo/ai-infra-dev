import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
ASCEND_GLM_SCRIPT = "glm-5.3-ascend-mooncake-pd-pull-tp2.py"
sys.path.insert(0, str(ROOT))


def load_script(name):
    path = ROOT / "serve_config" / name
    spec = importlib.util.spec_from_file_location("serve_config_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_glm_pd_tp2_uses_mooncake_and_hisparse(tmp_path):
    module = load_script(ASCEND_GLM_SCRIPT)
    assert module.config.device_count == 4
    commands = module.service_commands("/model", tmp_path)
    transfers = {}
    for role in ("prefill", "decode"):
        command = commands[role]
        assert command[command.index("--tensor-parallel-size") + 1] == "2"
        transfers[role] = json.loads(command[command.index("--kv-transfer-config") + 1])

    prefill = transfers["prefill"]
    assert (prefill["kv_connector"], prefill["kv_role"]) == ("MooncakeConnectorV2", "kv_producer")
    decode = transfers["decode"]
    assert (decode["kv_connector"], decode["kv_role"]) == ("MultiConnector", "kv_consumer")
    children = decode["kv_connector_extra_config"]["connectors"]
    assert [(child["kv_connector"], child["kv_role"]) for child in children] == [
        ("HiSparseConnector", "kv_consumer"),
        ("MooncakeConnectorV2", "kv_consumer"),
    ]


def test_ascend_pd_isolates_instance_caches_and_metrics(monkeypatch, tmp_path):
    module = load_script(ASCEND_GLM_SCRIPT)
    launcher = module._GLM["_PD"]["main"].__globals__
    environments = []
    runtime_paths = []
    monkeypatch.setattr(sys, "argv", [ASCEND_GLM_SCRIPT, "/model"])
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/shared/triton")
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", "/shared/prometheus")

    def start(command, *, env, **kwargs):
        environments.append(env)
        if "--kv-transfer-config" in command:
            assert command[0] == "env"
            assignments = dict(arg.split("=", 1) for arg in command[1:3])
            for key in ("TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR"):
                path = Path(assignments[key])
                assert path.is_relative_to("/tmp")
                assert path.is_dir()
                runtime_paths.append(path)
        return SimpleNamespace(poll=lambda: 7)

    def stop(processes):
        assert len(processes) == 3
        assert all(path.is_dir() for path in runtime_paths[-4:])

    monkeypatch.setattr("subprocess.Popen", start)
    monkeypatch.setitem(launcher, "stop_services", stop)
    for index in range(2):
        monkeypatch.setitem(launcher, "ROOT", tmp_path / str(index))
        assert module.main() == 7
    assert len(set(runtime_paths)) == len(runtime_paths) == 8
    assert all(not path.exists() for path in runtime_paths)
    assert [env["ASCEND_RT_VISIBLE_DEVICES"] for env in environments] == [
        "0,1", "2,3", "", "0,1", "2,3", "",
    ]
