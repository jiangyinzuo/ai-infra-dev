import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_script(name):
    path = ROOT / "serve_config" / name
    spec = importlib.util.spec_from_file_location("serve_config_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ascend_glm_mxfp4_tp8_preserves_native_launch_config():
    from serve_config_v2 import read_recipe

    recipe = read_recipe(ROOT / "serve_config_v2/vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl")
    assert recipe.device_count == 8
    assert recipe.env == {
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "TASK_QUEUE_ENABLE": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    }
    assert recipe.serve == {
        "safetensors-load-strategy": "lazy",
        "model-loader-extra-config": {"enable_multithread_load": True, "num_threads": 8},
        "host": "127.0.0.1",
        "port": 8000,
        "api-server-count": 1,
        "data-parallel-size": 1,
        "tensor-parallel-size": 8,
        "enable-expert-parallel": True,
        "max-model-len": 135000,
        "max-num-batched-tokens": 16384,
        "max-num-seqs": 20,
        "served-model-name": "glm",
        "gpu-memory-utilization": 0.9,
        "enable-prefix-caching": True,
        "trust-remote-code": True,
        "quantization": "ascend",
        "enable-auto-tool-choice": True,
        "tool-call-parser": "glm47",
        "reasoning-parser": "glm47",
        "kv-cache-dtype": "fp8",
        "attention-config": {"indexer_kv_dtype": "fp8"},
        "additional-config": {
            "enable_flashcomm1": True,
            "enable_cpu_binding": True,
            "multistream_overlap_shared_expert": True,
        },
    }


def test_tiny_glm53_single_host_pd_teaching_recipe(tmp_path):
    from types import SimpleNamespace
    from serve import launch_config

    recipe = ROOT / "serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl"
    args = SimpleNamespace(resource="vllm-ascend", script=None, config=recipe, rendered_config=None)
    _, config, rendered = launch_config(args, tmp_path)
    assert config.device_count == 4
    pd = json.loads(rendered)
    assert pd["tiny_random"]["load_format"] == "dummy"
    assert pd["tiny_random"]["hf_overrides"]["num_hidden_layers"] == 6
    assert pd["tiny_random"]["served_model_name"] == "tiny-glm-5.3"
    assert pd["env"]["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    p, d = pd["prefill"], pd["decode"]
    assert [s["tensor-parallel-size"] for s in (p, d)] == [2, 2]
    assert [s["decode-context-parallel-size"] for s in (p, d)] == [2, 1]
    assert "hisparse_config" not in p["attention-config"]
    assert d["attention-config"]["hisparse_config"]["eager_host_mirror"]
    producer = p["kv-transfer-config"]
    assert (producer["kv_connector"], producer["kv_role"]) == ("MooncakeConnectorV2", "kv_producer")
    consumer = d["kv-transfer-config"]
    assert consumer["kv_connector"] == "MultiConnector"
    host, pull = consumer["kv_connector_extra_config"]["connectors"]
    assert (host["kv_connector"], host["kv_role"]) == ("HiSparseConnector", "kv_consumer")
    assert (pull["kv_connector"], pull["kv_role"]) == ("MooncakeConnectorV2", "kv_consumer")
    assert pull["kv_connector_extra_config"] == producer["kv_connector_extra_config"]
    assert [p["port"], d["port"], pd["proxy"]["port"]] == [8100, 8200, 8192]


def test_forwarded_local_pd_needs_only_resolved_recipe(tmp_path, monkeypatch):
    import runpy
    import shlex
    from serve import launch_config

    monkeypatch.setattr(sys, "path", sys.path.copy())
    cli = runpy.run_path(str(ROOT / "__main__.py"))
    recipe = ROOT / "serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl"
    args, _ = cli["parse_args"](["vllm-ascend", "serve", "--config", str(recipe)])
    forwarded, _ = cli["parse_args"](shlex.split(cli["remote_command"](args))[3:])
    monkeypatch.setattr("serve_config_v2.read_recipe", lambda _: pytest.fail("target attempted Pkl evaluation"))
    _, launch, resolved = launch_config(forwarded, tmp_path)
    assert launch.device_count == 4
    assert json.loads(resolved)["tiny_random"]["load_format"] == "dummy"
    forwarded.resource = "vllm"
    with pytest.raises(ValueError, match="vllm-ascend serve"):
        launch_config(forwarded, tmp_path)



def test_glm_roles_preserve_tiny_preset_quantization(monkeypatch):
    module = load_script("glm-5.3-hisparse-pd.py")
    quantization = {"quant_method": "custom"}
    monkeypatch.setitem(module._TINY_MODEL["hf_overrides"], "quantization_config", quantization)
    commands = module.service_commands("/model", transfer_mode="push")
    for role in ("prefill", "decode"):
        command = commands[role]
        for flag, key in (("--served-model-name", "served_model_name"), ("--load-format", "load_format"),
                          ("--dtype", "dtype")):
            assert command.count(flag) == 1
            assert command[command.index(flag) + 1] == module._TINY_MODEL[key]
        assert command.count("--hf-overrides") == 1
        assert json.loads(command[command.index("--hf-overrides") + 1])["quantization_config"] == quantization
        assert "--quantization-config" not in command
    proxy = commands["proxy"]
    assert proxy[proxy.index("--model") + 1] == module._TINY_MODEL["served_model_name"]


@pytest.mark.parametrize(("field", "invalid"), [
    ("load_format", "auto"), ("served_model_name", None), ("dtype", " "), ("hf_overrides", {}),
])
def test_rejects_invalid_tiny_preset(tmp_path, field, invalid):
    from tiny_random import read_tiny_preset

    preset = json.loads((ROOT / "tinyrandom_model/glm-5.3.json").read_text())
    preset[field] = invalid
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(preset))
    with pytest.raises(ValueError, match=field):
        read_tiny_preset(path)
