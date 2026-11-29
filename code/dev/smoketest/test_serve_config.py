import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_script(name):
    path = ROOT / "serve_config" / name
    spec = importlib.util.spec_from_file_location("serve_config_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_glm_pd_tp2_uses_four_devices_and_mooncake():
    module = load_script("glm-5.3-mooncake-pd-pull-tp2.py")
    assert module.config.device_count == 4
    commands = module.service_commands("/model")
    for role in ("prefill", "decode"):
        command = commands[role]
        assert command[command.index("--tensor-parallel-size") + 1] == "2"
        transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
        assert transfer["kv_connector"] == "MooncakeConnectorV2"
        assert transfer["kv_role"] == (
            "kv_producer" if role == "prefill" else "kv_consumer"
        )
