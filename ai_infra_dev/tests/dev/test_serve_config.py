import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


GPU_PD = ROOT / "configs/vllm/pd"


@pytest.mark.parametrize(("backend", "stem", "count"), [
    ("vllm", "deepseek-v3.2-hisparse", 1), ("vllm", "deepseek-v3.2-dp2-ep1", 2),
    ("vllm", "qwen3-next-kv-groups", 1),
])
def test_single_recipe_targets_its_backend(tmp_path, backend, stem, count):
    import yaml
    from ai_infra_dev.dev.serve import launch_config, read_recipe, recipe_device_count, recipe_model

    recipe = read_recipe(ROOT / "configs" / backend / "single" / (stem + ".pkl"))
    target = json.loads(json.dumps(recipe))
    assert recipe_device_count(target) == count
    _, _, native_yaml = launch_config(backend, tmp_path, target)
    options = yaml.safe_load(native_yaml)
    assert options == {k: v for k, v in target["serve"].items() if k != "model"}
    assert "model" not in options and "platform" not in options
    other = "vllm" if backend == "vllm-ascend" else "vllm-ascend"
    with pytest.raises(ValueError, match=f"{backend} serve"):
        launch_config(other, tmp_path, target)
    if stem == "qwen3-next-kv-groups":
        metadata = json.loads((Path(recipe_model(target)) / "config.json").read_text())
        assert metadata["architectures"] == ["Qwen3NextForCausalLM"] and options["skip-tokenizer-init"]
    elif stem.startswith("deepseek"):
        assert recipe_model(target) == "deepseek-ai/DeepSeek-V3.2"
        assert options["hf-overrides"]["quantization_config"] is None
        assert options.get("data-parallel-size-local", 1) == count
    else:
        assert recipe_model(target) is None
        assert options["max-model-len"] == 5000


def test_ascend_glm_mxfp4_tp8_preserves_native_launch_config():
    from ai_infra_dev.dev.serve import read_recipe, recipe_device_count

    recipe = read_recipe(ROOT / "configs/vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl")
    assert recipe_device_count(recipe) == 8
    assert recipe["env"] == {
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "TASK_QUEUE_ENABLE": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    }
    assert recipe["serve"] == {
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


@pytest.mark.parametrize(("name", "kv_dtype", "protocol"), [
    ("pd.pkl", "fp8", "device_urma"),
    ("pd-single-machine-xiaoqiaoling-a3-25.pkl", "int8", "sdma"),
])
def test_tiny_glm53_single_host_pd_teaching_recipe(tmp_path, name, kv_dtype, protocol):
    from ai_infra_dev.dev.serve import launch_config, read_recipe, recipe_device_count

    path = ROOT / "configs/vllm-ascend/pd-hisparse/tiny-glm53" / name
    recipe = read_recipe(path)
    _, _, rendered = launch_config("vllm-ascend", tmp_path, recipe)
    assert recipe_device_count(recipe) == 4
    pd = json.loads(rendered)
    assert pd["tiny_random"]["load_format"] == "dummy"
    assert pd["tiny_random"]["hf_overrides"]["num_hidden_layers"] == 6
    assert pd["tiny_random"]["served_model_name"] == "tiny-glm-5.3"
    assert pd["env"]["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    p, d = pd["prefill"], pd["decode"]
    for role in (p, d):
        assert role["kv-cache-dtype"] == kv_dtype
        assert role["attention-config"]["indexer_kv_dtype"] == kv_dtype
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
    assert pull["kv_connector_extra_config"]["memfabric_transfer_protocol"] == protocol
    assert [p["port"], d["port"], pd["proxy"]["port"]] == [8100, 8200, 8192]


@pytest.mark.parametrize("devices_expr", [
    "0", "-1", "2", "true", '"4"', "List()", "List(0, 1)", "List(0, 1, 2, 2)",
    "List(0, 1, 2, -1)", "List(0, 1, true, 3)", 'List(0, 1, "2", 3)',
])
def test_invalid_recipe_devices_rejected(tmp_path, devices_expr):
    from ai_infra_dev.dev.serve import read_recipe

    path = tmp_path / "invalid.pkl"
    path.write_text(f"devices = {devices_expr}\nserve: Dynamic = new {{ `tensor-parallel-size` = 4 }}\n")
    with pytest.raises(ValueError, match="devices"):
        read_recipe(path)


@pytest.mark.parametrize(("setting", "expected"), [
    ("4", 4), ("List(3, 1, 2, 0)", [3, 1, 2, 0]), ("new Listing { 3; 1; 2; 0 }", [3, 1, 2, 0]),
])
def test_pkl_devices_survive_remote_forwarding(tmp_path, setting, expected):
    from ai_infra_dev.dev.serve import read_recipe

    path = tmp_path / "role.pkl"
    path.write_text(f"devices = {setting}\nserve: Dynamic = new {{ `tensor-parallel-size` = 4 }}\n")
    recipe = json.loads(json.dumps(read_recipe(path)))
    assert recipe["devices"] == expected
    assert "devices" not in recipe["serve"]


@pytest.mark.parametrize(("resource", "recipe", "count", "default_model"), [
    ("vllm-ascend", ROOT / "configs/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl", 4, None),
    ("vllm-ascend", ROOT / "configs/vllm-ascend/pd-hisparse/tiny-glm53/pd-single-machine-xiaoqiaoling-a5-125.pkl",
     4, "/mnt/weight/GLM-5.3-BF16"),
    ("vllm", GPU_PD / "deepseek-v3.2-hisparse-pd.pkl", 2, "deepseek-ai/DeepSeek-V3.2"),
])
def test_forwarded_local_pd_needs_only_resolved_recipe(tmp_path, monkeypatch, resource, recipe, count, default_model):
    import shlex
    from ai_infra_dev import cli as root_cli
    from ai_infra_dev.dev import cli as dev_cli
    from ai_infra_dev.dev.serve import launch_config, recipe_device_count, recipe_model

    args = root_cli.build_parser().parse_args([resource, "serve", "--config", str(recipe)])
    forwarded = root_cli.build_parser().parse_args(shlex.split(dev_cli.remote_command(args))[3:])
    monkeypatch.setattr("ai_infra_dev.dev.serve.read_recipe", lambda _: pytest.fail("target attempted Pkl evaluation"))
    parsed = forwarded.rendered_config
    _, _, resolved = launch_config(forwarded.resource, tmp_path, parsed)
    assert recipe_device_count(parsed) == count
    assert recipe_model(parsed) == default_model
    assert json.loads(resolved)["tiny_random"]["load_format"] == "dummy"
    forwarded.resource = "vllm" if resource == "vllm-ascend" else "vllm-ascend"
    with pytest.raises(ValueError, match=f"{resource} serve"):
        launch_config(forwarded.resource, tmp_path, parsed)


@pytest.mark.parametrize(("filename", "mode", "hisparse", "mooncake"), [
    ("deepseek-v3.2-hisparse-pd.pkl", None, True, False),
    ("glm-5.3-hisparse-pd.pkl", "pull", True, False),
    ("glm-5.3-hisparse-pd-push.pkl", "push", True, False),
    ("glm-5.3-nixl-pd-pull.pkl", "pull", False, False),
    ("glm-5.3-nixl-pd-push.pkl", "push", False, False),
    ("glm-5.3-hisparse-pd-mooncake.pkl", "pull", True, True),
])
def test_gpu_pd_recipe(filename, mode, hisparse, mooncake):
    from ai_infra_dev.dev.serve import read_recipe, recipe_device_count

    recipe = read_recipe(GPU_PD / filename)
    assert (recipe["platform"], recipe_device_count(recipe)) == ("cuda", 2)
    tiny = recipe["tiny_random"]
    assert tiny["load_format"] == "dummy"
    assert tiny["dtype"] == "bfloat16"
    assert tiny["hf_overrides"]["quantization_config"] is None
    if mode is None:
        assert (tiny["model"], tiny["served_model_name"]) == ("deepseek-ai/DeepSeek-V3.2", "tiny-dsa")
        assert tiny["hf_overrides"]["num_hidden_layers"] == 4
        assert tiny["hf_overrides"]["index_topk"] == 2048
    else:
        assert (tiny["model"], tiny["served_model_name"]) == ("zai-org/GLM-5.3", "tiny-glm-5.3")
        assert tiny["hf_overrides"]["num_hidden_layers"] == 6

    p, d = recipe["prefill"], recipe["decode"]
    assert [p["port"], d["port"], recipe["proxy"]["port"]] == [8100, 8200, 8192]
    for role, options, side_port in (("prefill", p, "5600"), ("decode", d, "5601")):
        assert options["host"] == "127.0.0.1"
        assert options["tensor-parallel-size"] == 1
        assert options["kv-cache-dtype"] == "fp8_ds_mla"
        assert options["seed"] == 42
        assert options["disable-flashinfer-autotune"]
        assert options["disable-extensible-kv-cache"]
        assert recipe["role_env"][role] == {
            "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
            "VLLM_NIXL_SIDE_CHANNEL_PORT": side_port,
            "UCX_NET_DEVICES": "all",
        }
        expected_id = f"glm-5.3-{role}" if mode else None
        assert options["kv-transfer-config"].get("engine_id") == expected_id

    producer, consumer = p["kv-transfer-config"], d["kv-transfer-config"]
    if mooncake:
        assert (producer["kv_connector"], producer["kv_role"]) == ("MultiConnector", "kv_both")
        producer, store = producer["kv_connector_extra_config"]["connectors"]
        assert "engine_id" not in producer
        assert store == {
            "kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both",
            "kv_connector_extra_config": {"cache_prefix": "tiny-glm-5.3-pd"},
        }
    assert "hisparse_config" not in p["attention-config"]
    assert d["num-gpu-blocks-override"] == 512
    if hisparse:
        assert d["attention-config"]["hisparse_config"] == {
            "device_buffer_size": 2048, "eager_host_mirror": False,
        }
        assert (consumer["kv_connector"], consumer["kv_role"]) == ("MultiConnector", "kv_both")
        consumer, host = consumer["kv_connector_extra_config"]["connectors"]
        assert host == {
            "kv_connector": "HiSparseConnector", "kv_role": "kv_both",
            "kv_connector_extra_config": {"host_pool_gib": 2},
        }
    else:
        assert "hisparse_config" not in d["attention-config"]
    for connector, role in ((producer, "kv_producer"), (consumer, "kv_consumer")):
        assert (connector["kv_connector"], connector["kv_role"]) == ("NixlConnector", role)
        assert connector["kv_load_failure_policy"] == "fail"
        assert connector.get("kv_connector_extra_config") == ({"transfer_mode": mode} if mode else None)

    assert recipe["proxy"]["trace"] is True
    if mode == "push":
        assert Path(recipe["proxy"]["script"]).name == "disagg_proxy_pushconnector_demo.py"
        assert recipe["proxy"]["args"] == [
            "--model", tiny["served_model_name"], "--port", "8192",
            "--prefill", "127.0.0.1:8100", "--decode", "127.0.0.1:8200",
            "--prefill-engine-id", p["kv-transfer-config"]["engine_id"],
            "--prefill-kv-host", "127.0.0.1", "--prefill-side-channel-port", "5600",
            "--prefill-tp-size", "1", "--prefill-pp-size", "1",
        ]
    else:
        assert Path(recipe["proxy"]["script"]).name == "toy_proxy_server.py"
        assert "args" not in recipe["proxy"]


def test_gpu_pd_roles_preserve_tiny_preset_quantization(tmp_path):
    from ai_infra_dev.dev.local_pd import gpu_role_command
    from ai_infra_dev.dev.serve import read_recipe

    recipe = read_recipe(GPU_PD / "glm-5.3-hisparse-pd-push.pkl")
    quantization = {"quant_method": "custom"}
    recipe["tiny_random"]["hf_overrides"]["quantization_config"] = quantization
    for role in ("prefill", "decode"):
        cmd = gpu_role_command(recipe, role, "/model", tmp_path / f"{role}.yaml")
        for flag, key in (("--served-model-name", "served_model_name"), ("--load-format", "load_format"),
                          ("--dtype", "dtype")):
            assert cmd.count(flag) == 1
            assert cmd[cmd.index(flag) + 1] == recipe["tiny_random"][key]
        assert cmd.count("--hf-overrides") == 1
        assert json.loads(cmd[cmd.index("--hf-overrides") + 1])["quantization_config"] == quantization
        assert "--quantization-config" not in cmd
        assert "--tokenizer" not in cmd


@pytest.mark.parametrize(("field", "invalid"), [
    ("load_format", "auto"), ("served_model_name", None), ("dtype", " "), ("hf_overrides", {}),
])
def test_rejects_invalid_tiny_preset(tmp_path, field, invalid):
    from ai_infra_dev.dev.tiny_random import read_tiny_preset

    preset = json.loads((ROOT / "tinyrandom_model/glm-5.3.json").read_text())
    preset[field] = invalid
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(preset))
    with pytest.raises(ValueError, match=field):
        read_tiny_preset(path)
