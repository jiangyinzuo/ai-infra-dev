import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from threading import Barrier, Event
from time import monotonic

import pytest
from conftest import load_manifest_offline

DEV = Path(__file__).resolve().parents[2]
EXPERIMENT = DEV / "experiment"
ASCEND = EXPERIMENT / "vllm-ascend"
A5_MANIFEST = DEV / "configs/experiment/manifests/a5-lianqiuhu/hisparse-128-129.pkl"
PERF_MANIFEST = DEV / "configs/experiment/manifests/a5-lianqiuhu/perf-128-129.pkl"
GPQA_SOURCE = Path("ais_bench/datasets/gpqa/gpqa_diamond.csv")
A5_MAPPING = """NPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name
0 0 0 0 Ascend950DT
1 1 0 1 Ascend950DT
"""


def _preview(tmp_path, *options):
    manifest = tmp_path / "preview.pkl"
    manifest.write_text(f'amends "{A5_MANIFEST.as_uri()}"\nimage_tag = "test-preview"\n')
    return subprocess.run(
        [sys.executable, "-B", str(ASCEND / "deploy.py"), str(manifest),
         "--group", "p-dcp-d-hisparse", "--dry-run", *options],
        capture_output=True, text=True, timeout=5,
    )


def test_tiny_deployment_uses_selected_cards_for_both_roles(tmp_path):
    preset = json.loads((DEV / "tinyrandom_model/glm-5.3.json").read_text())
    preset["served_model_name"] = "ci-tiny"
    preset["hf_overrides"]["hidden_size"] = 384
    preset["hf_overrides"]["quantization_config"] = {"quant_method": "custom"}
    del preset["model"]  # The deployment manifest supplies each role's local model.
    path = tmp_path / "tiny preset.json"
    path.write_text(json.dumps(preset))
    result = _preview(tmp_path, "--tiny-random", str(path), "--devices", "2,3:6,7")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)

    def values(flag):
        return [value for key, value in zip(argv, argv[1:]) if key == flag]

    assert [arg for arg in argv if arg.startswith("ASCEND_RT_VISIBLE_DEVICES=")] == [
        "ASCEND_RT_VISIBLE_DEVICES=2,3", "ASCEND_RT_VISIBLE_DEVICES=6,7", "ASCEND_RT_VISIBLE_DEVICES=",
    ]
    assert values("--served-model-name") == ["ci-tiny", "ci-tiny"]
    assert values("--load-format") == ["dummy", "dummy"]
    assert values("--data-parallel-size") == values("--data-parallel-size-local") == ["1", "1"]
    overrides = [json.loads(value) for value in values("--hf-overrides")]
    assert [(entry["hidden_size"], entry["quantization_config"]) for entry in overrides] == [(384, None)] * 2
    assert values("--dtype") == [preset["dtype"]] * 2
    assert values("--max-model-len") == ["8192"] * 2
    assert values("--kv-cache-memory-bytes") == [str(256 * 1024**2)] * 2
    _, decode = map(json.loads, values("--kv-transfer-config"))
    assert decode["kv_connector"] == "MultiConnector"
    assert values("--quantization") == ["None", "None"]
    assert values("--quantization-config") == ["None", "None"]
    assert values("--model-loader-extra-config") == ["{}", "{}"]


def test_tiny_hidevlab_recipe_runs_without_controller_snapshot(tmp_path, monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(ASCEND))
    from deploy import services

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/tiny-glm53.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    group = "tiny-glm53-pd"
    for role, address in (("prefill", "192.0.2.20"), ("decode", "192.0.2.21")):
        config[role].update(home=f"/home/{role}", address=address)
    plan = services(config, group, manifest.parent, dry_run=True)
    argv = [argument for service in plan for argument in service.command]

    def values(flag):
        return [value for key, value in zip(argv, argv[1:]) if key == flag]

    assert [(service.role, service.host) for service in plan] == [
        ("prefill", "hidevlab-3-51"), ("decode", "hidevlab-4-52"), ("proxy", "hidevlab-4-52"),
    ]
    assert [service.auto_device_count for service in plan] == [1, 1, None]
    assert config["skip-npu-util-check"] is True
    assert [service.skip_npu_util_check for service in plan] == [True, True, False]
    assert [service.environment.get("ASCEND_RT_VISIBLE_DEVICES") for service in plan] == [None, None, ""]
    for service in plan[:2]:
        options = yaml.safe_load(service.config_file)
        assert options["tensor-parallel-size"] == 1
        # A shared hidevlab NPU reported 7.66 GiB free out of 91.75 GiB at worker startup.
        assert 0 < options["gpu-memory-utilization"] * 91.75 <= 7.66
        assert options["kv-cache-memory-bytes"] == 256 * 1024**2
    assert values("--load-format") == ["dummy", "dummy"]
    assert values("--served-model-name") == ["tiny-glm-5.3", "tiny-glm-5.3"]
    assert [json.loads(value)["kv_role"] for value in values("--kv-transfer-config")] == ["kv_producer", "kv_consumer"]
    assert plan[-1].url == "http://192.0.2.21:18300"
    assert plan[-1].name == "mindie-motor-coord"
    assert plan[-1].command == [
        "python3", "-m", "coord", "--host", "192.0.2.21", "--port", "18300",
        "--prefill", "192.0.2.20:18301", "--decode", "192.0.2.21:18302", "--dispatch-mode", "cpcd",
    ]
    assert plan[-1].worktree is None and plan[-1].readiness.path == "/v1/models"


@pytest.mark.parametrize("case", ["success", "http-error", "invalid-json", "empty-choices", "no-tokens", "startup-only"])
def test_tiny_chat_checks_coordinator_before_ready(tmp_path, monkeypatch, case):
    from contextlib import nullcontext

    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/tiny-glm53.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    config["prefill"]["address"] = "192.0.2.20"
    config["decode"]["address"] = "192.0.2.21"
    plan = deploy.services(config, "tiny-glm53-pd", manifest.parent, dry_run=True)
    ready = tmp_path / "ready"
    requests = []

    def curl(command, **kwargs):
        host, container, executable, *args = command
        assert (host, container, executable) == (plan[1].host, plan[1].container, "curl")
        assert args[-1] == "http://192.0.2.21:18300/v1/chat/completions"
        assert not ready.exists()
        payload = json.loads(args[args.index("--data-binary") + 1])
        assert payload["model"] == "tiny-glm-5.3" and payload["messages"][0]["role"] == "user"
        requests.append(payload)
        choice = {"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}
        body = json.dumps({
            "choices": [] if case == "empty-choices" else [choice],
            "usage": {"completion_tokens": 0 if case == "no-tokens" else 8},
        }).encode()
        if case == "invalid-json":
            body = b"invalid JSON"
        return subprocess.CompletedProcess(command, 22 if case == "http-error" else 0, body, b"")

    monkeypatch.setattr(deploy, "_preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(deploy, "running_services", lambda *args, **kwargs: nullcontext(([], [])))
    monkeypatch.setattr(deploy, "in_container", lambda *args: args)
    monkeypatch.setattr(deploy.subprocess, "run", curl)
    monkeypatch.setattr(deploy, "hold_until_closed", lambda path, check: path.touch())
    monkeypatch.setattr(deploy, "collect_metrics", lambda *_: None)
    if case in ("success", "startup-only"):
        deploy.deploy(plan, tmp_path, ready_file=ready, require_fresh=case == "startup-only")
        assert ready.exists()
    else:
        with pytest.raises(RuntimeError, match="Chat Completions.*chat-smoke.log"):
            deploy.deploy(plan, tmp_path, ready_file=ready)
        assert not ready.exists()
    assert len(requests) == (0 if case == "startup-only" else 1)


@pytest.mark.parametrize("enough", [True, False])
@pytest.mark.parametrize("skip_check", [False, True])
def test_tiny_auto_selection_uses_each_host_inventory_before_launch(tmp_path, monkeypatch, enough, skip_check):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy
    from ai_infra_dev.experiment.orchestration import run

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/tiny-glm53.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    config["skip-npu-util-check"] = skip_check
    config["chat_smoke_test"] = False
    group = "tiny-glm53-pd"
    run._worktrees(config, manifest, run._Plan([(1, group)], set(), 1, None, None, True))
    plan = deploy.services(config, group, manifest.parent, dry_run=True)
    mask = "ASCEND_RT_VISIBLE_DEVICES"
    monkeypatch.setenv(mask, "99")  # 控制端的卡号不适用于远端。
    barrier = Barrier(2)
    launched = {}

    def inventory(command, **kwargs):
        host, *args = command
        barrier.wait(timeout=3)
        if skip_check:
            assert args == ["npu-smi", "info", "-m"]
            return A5_MAPPING
        assert args == ["npu-smi", "info"]
        report = """| NPU ID | Name | Health | NPU Util(%) |
| 0 | Ascend950DT | OK |
|   | NA | NA | 0 0 / 0 5000 / 98304 |
| 1 | Ascend950DT | OK |
|   | NA | NA | 0 0 / 0 4700 / 98304 |
| NPU ID | Process id | Process name |
"""
        if host == config["decode"]["host"]:
            report += "| 0 | 12345 | python3 | 301 |\n"
            if not enough:
                report += "| 1 | 67890 | worker | 1000 |\n"
        return report

    def launch(host, box, command, log, *, environment, service_id, **kwargs):
        from dataclasses import replace
        service = next(s for s in plan if s.name == log.stem)
        assert service_id == deploy._service_id(replace(service, environment=environment))
        launched[service.role] = environment[mask]
        return object()

    monkeypatch.setattr(deploy, "_preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(deploy, "_service_control", lambda *_: "free")
    monkeypatch.setattr(deploy, "on_host", lambda host, *args: [host, *args])
    monkeypatch.setattr(deploy.subprocess, "check_output", inventory)
    monkeypatch.setattr(deploy, "launch", launch)
    monkeypatch.setattr(deploy, "wait_ready", lambda *args, **kwargs: monotonic())
    monkeypatch.setattr(deploy, "close_process", lambda *_: None)
    monkeypatch.setattr(deploy, "hold_until_closed", lambda *_: None)
    monkeypatch.setattr(deploy, "collect_metrics", lambda *_: None)
    if not enough and not skip_check:
        with pytest.raises(RuntimeError, match="decode.*可选数量不足"):
            deploy.deploy(plan, tmp_path, ready_file=tmp_path / "ready", parallel_start=True)
        assert not launched
        return
    deploy.deploy(plan, tmp_path, ready_file=tmp_path / "ready", parallel_start=True)
    assert launched == {"prefill": "0", "decode": "0" if skip_check else "1", "proxy": ""}
    record = json.loads((tmp_path / "launch.json").read_text())
    assert {s["role"]: s["env"][mask] for s in record} == launched
    assert "Runtime=0" in (tmp_path / "decode-devices.log").read_text()
    if skip_check:
        assert "已跳过 NPU 利用率和进程占用检查" in (tmp_path / "decode-devices.log").read_text()


def test_npu_mapping_timeout_stops_auto_selection(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    service = deploy.Service("decode", "test-host", "c", "192.0.2.1", 1234, [], {}, tmp_path,
                             auto_device_count=1, skip_npu_util_check=True)

    def timeout(command, **kwargs):
        assert command[-1] == "npu-smi info -m"
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(deploy.subprocess, "check_output", timeout)
    log = tmp_path / "decode-devices.log"
    with pytest.raises(RuntimeError, match="decode test-host 查询 NPU 信息超时"):
        deploy._check_devices(service, log=log)
    assert "npu-smi info -m" in log.read_text()


def test_deployment_npu_util_check_defaults_enabled(monkeypatch):
    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    assert config["skip-npu-util-check"] is False
    assert config["chat_smoke_test"] is False


@pytest.mark.parametrize("selection", [2, [0, 1]])
def test_skip_npu_util_check_preserves_parallel_card_count(tmp_path, monkeypatch, selection):
    monkeypatch.syspath_prepend(str(ASCEND))
    from deploy import services

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/tiny-glm53.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    config["prefill"]["devices"] = selection
    with pytest.raises(ValueError, match="TP×PP×PCP×DP=1，但选择了 2 张 NPU"):
        services(config, "tiny-glm53-pd", manifest.parent, dry_run=True)


def test_devices_override_without_switching_to_dummy(tmp_path):
    result = _preview(tmp_path, "--devices", "0,2,3,5")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)
    assert argv.count("ASCEND_RT_VISIBLE_DEVICES=0,2,3,5") == 2
    assert [value for key, value in zip(argv, argv[1:]) if key == "--data-parallel-size"] == ["2", "2"]
    assert argv.count("serve") == 2
    assert "--load-format" not in argv


@pytest.mark.parametrize("devices", ["0", "1,1", "0,1:"])
def test_deployment_rejects_invalid_device_lists(tmp_path, devices):
    result = _preview(tmp_path, "--devices", devices)
    assert result.returncode != 0
    assert "--devices" in result.stderr


def test_deployment_preview_uses_pkl_role_override(tmp_path, monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(ASCEND))
    from deploy import load_deployment, services

    manifest = tmp_path / "custom deployment.pkl"
    manifest.write_text(f'''amends "{A5_MANIFEST.as_uri()}"
image_tag = "test-override"
groups {{
  ["p-dcp-d-hisparse"] {{
    prefill {{ `max-num-seqs` = 12 }}
  }}
}}
''')
    config = load_deployment(manifest)
    prefill, decode, _ = services(config, "p-dcp-d-hisparse", manifest.parent, dry_run=True)
    assert yaml.safe_load(prefill.config_file)["max-num-seqs"] == 12
    assert yaml.safe_load(decode.config_file)["max-num-seqs"] == 20


def test_dcp_parameters_update_tp_dp_and_mooncake_topology(monkeypatch):
    groups = load_manifest_offline(PERF_MANIFEST, monkeypatch)["groups"]
    for dcp, tp, dp in ((2, 2, 4), (4, 4, 2), (8, 8, 1)):
        group = groups[f"dcp-{dcp}"]
        prefill, decode = (group[role]["config"] for role in ("prefill", "decode"))
        assert decode.get("decode-context-parallel-size", 1) == 1
        assert prefill["tensor-parallel-size"] == decode["tensor-parallel-size"] == tp
        assert prefill["data-parallel-size"] == decode["data-parallel-size"] == dp
        assert prefill["decode-context-parallel-size"] == dcp
        assert "hisparse_config" in decode["attention-config"]
        for scenario in (prefill, decode):
            mooncake = next(
                connector for connector in scenario["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
                if connector["kv_connector"] == "MooncakeConnectorV2"
            )["kv_connector_extra_config"]
            assert mooncake["prefill"]["tp_size"] == mooncake["decode"]["tp_size"] == tp
            assert mooncake["prefill"]["dp_size"] == mooncake["decode"]["dp_size"] == dp
            assert mooncake["decode"]["dcp_size"] == 1
            assert mooncake.get("use_layerwise", False) is False
        store = next(
            connector for connector in prefill["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
            if connector["kv_connector"] == "AscendStoreConnector"
        )["kv_connector_extra_config"]
        assert store["backend"] == "memcache"
        assert store["use_layerwise"] is True
        assert "layerwise_num_shared_buffers" not in store


def test_kvoffload_and_dcp_use_matched_serve_options(monkeypatch):
    groups = load_manifest_offline(PERF_MANIFEST, monkeypatch)["groups"]
    tested, control = (groups[group] for group in ("dcp-8", "kvoffload"))
    shared = (
        "quantization", "kv-cache-dtype", "no-enable-prefix-caching", "enable-expert-parallel",
        "api-server-count", "max-model-len", "max-num-batched-tokens", "max-num-seqs",
        "gpu-memory-utilization", "reasoning-parser", "safetensors-load-strategy", "model-loader-extra-config",
        "block-size", "cp-kv-cache-interleave-size",
    )
    for role in ("prefill", "decode"):
        assert {key: control[role]["config"][key] for key in shared} == {
            key: tested[role]["config"][key] for key in shared
        }

    p_connectors = control["prefill"]["config"]["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
    assert [connector["kv_connector"] for connector in p_connectors] == [
        "MooncakeConnectorV2", "AscendStoreConnector",
    ]
    assert p_connectors[0]["kv_connector_extra_config"]["use_layerwise"] is True
    assert p_connectors[1]["kv_connector_extra_config"]["layerwise_num_shared_buffers"] == 3
    assert p_connectors[1]["kv_connector_extra_config"]["layerwise_independent_layers"] == [0]

    d_connectors = control["decode"]["config"]["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
    assert [connector["kv_connector"] for connector in d_connectors] == [
        "HiSparseConnector", "MooncakeConnectorV2",
    ]
    assert d_connectors[1]["kv_connector_extra_config"]["use_layerwise"] is True


def test_vllm_validator_rejects_stale_mooncake_topology(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.vllm_serve_config_validate import (
        validate_vllm_serve_group,
    )

    group = load_manifest_offline(PERF_MANIFEST, monkeypatch)["groups"]["dcp-4"]
    bad, decode = (group[role]["config"] for role in ("prefill", "decode"))
    child = next(
        row for row in bad["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
        if row["kv_connector"] == "MooncakeConnectorV2"
    )
    child["kv_connector_extra_config"]["prefill"]["tp_size"] = 2
    with pytest.raises(ValueError, match="Mooncake prefill.tp_size"):
        validate_vllm_serve_group({"prefill": bad, "decode": decode}, PERF_MANIFEST, "dcp-4")


def test_device_override_updates_layerwise_mooncake_topology(monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    from deploy import services

    config = load_manifest_offline(PERF_MANIFEST, monkeypatch)
    plan = services(
        config, "kvoffload", PERF_MANIFEST.parent,
        devices={"prefill": [0, 1], "decode": [0, 1]}, dry_run=True,
    )
    assert plan[2].command[-2:] == ["--dispatch-mode", "cdp"]
    assert plan[2].environment["POD_IP"] == plan[1].address
    config["coordinator"] = "example-proxy"
    example = services(config, "kvoffload", PERF_MANIFEST.parent, dry_run=True)[2]
    assert Path(example.command[1]).name == "load_balance_proxy_layerwise_server_example.py"
    for service in plan[:2]:
        transfer = json.loads(service.command[service.command.index("--kv-transfer-config") + 1])
        mooncake = next(
            row for row in transfer["kv_connector_extra_config"]["connectors"]
            if row["kv_connector"] == "MooncakeConnectorV2"
        )["kv_connector_extra_config"]
        assert mooncake["prefill"]["dp_size"] == mooncake["decode"]["dp_size"] == 1


def test_standalone_deployment_passes_yaml_and_reuses_the_dummy_tokenizer(tmp_path, monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(ASCEND))
    from deploy import services
    from ai_infra_dev.experiment import remote_process
    source = tmp_path / "full model"
    source.mkdir()
    (source / "config.json").write_text('{"model_type": "glm_moe_dsa"}')
    (source / "generation_config.json").write_text('{"temperature": 0.5}')
    (source / "quant_model_description.json").write_text("{}")
    (source / "model.safetensors").touch()
    cli = tmp_path / "vllm"
    cli.write_text(f"#!{sys.executable}\n" + '''import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('verb')
parser.add_argument('model', type=Path)
parser.add_argument('--tokenizer')
parser.add_argument('--load-format')
parser.add_argument('--config', type=Path)
args, _ = parser.parse_known_args()
print(json.dumps({
    'verb': args.verb,
    'model': str(args.model),
    'files': sorted(path.name for path in args.model.iterdir()),
    'config': json.loads((args.model / 'config.json').read_bytes()),
    'generation': json.loads((args.model / 'generation_config.json').read_bytes()),
    'tokenizer': args.tokenizer,
    'serve_config': args.config.read_text(),
    'serve_config_path': str(args.config),
    'load_format': args.load_format,
}))
''')
    cli.chmod(0o755)
    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    del config["setup"]
    config["prefill"]["model"] = str(source)
    group = "p-dcp-d-hisparse"
    selected = config["groups"][group]
    selected["vllm_ascend_worktree"] = None
    selected["proxy"] = {"command": ["proxy"]}
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    prefill, _, _ = services(
        config, group, EXPERIMENT, tiny_random=DEV / "tinyrandom_model/glm-5.3.json", dry_run=True,
    )
    root = EXPERIMENT.parents[1]
    monkeypatch.setattr(remote_process, "in_container", lambda _host, _box, _shell, _mode, command, **_: ("bash", "-c", command))
    log = tmp_path / "prefill.log"
    process = remote_process.launch(
        prefill.host, prefill.container, prefill.command, log,
        checkout=root, environment=prefill.environment, config_file=prefill.config_file, temp_dirs=prefill.temp_dirs,
    )
    try:
        assert process.wait(timeout=5) == 0, log.read_text()
    finally:
        remote_process.close_process(process, prefill.role, log)
    observed = json.loads(log.read_text())
    assert observed["serve_config"] == log.with_suffix(".yaml").read_text()
    assert yaml.safe_load(observed["serve_config"])["decode-context-parallel-size"] == 2
    assert not Path(observed["serve_config_path"]).exists()
    assert observed["verb"] == "serve" and observed["load_format"] == "dummy"
    assert observed["files"] == ["config.json", "generation_config.json"]
    assert observed["config"] == {"model_type": "glm_moe_dsa"}
    assert observed["generation"] == {"temperature": 0.5}
    assert observed["tokenizer"] == str(source)
    assert not Path(observed["model"]).exists()


def test_deployment_amends_nested_defaults_and_can_replace_lists(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.deployment import load_deployment

    intermediate = tmp_path / "site" / "a5.pkl"
    intermediate.parent.mkdir()
    intermediate.write_text(f'''amends "{A5_MANIFEST.as_uri()}"
image_tag = "test-site"
env {{ ["overridden"] = "site" }}
prefill {{ devices = new {{ 3 }} }}
''')
    leaf = tmp_path / "experiment.pkl"
    leaf.write_text('''amends "site/a5.pkl"
env { ["overridden"] = "leaf" }
prefill { port = 9000; model = "/p/weights" }
decode { model = "/d/weights" }
''')

    config = load_deployment(leaf)
    assert config["env"]["HF_HUB_OFFLINE"] == "1"
    assert config["env"]["overridden"] == "leaf"
    assert config["prefill"]["port"] == 9000
    assert config["prefill"]["devices"] == [3]
    assert config["prefill"]["model"] == "/p/weights"
    assert config["decode"]["model"] == "/d/weights"


def test_deployment_rejects_an_inheritance_cycle_through_an_alias(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.deployment import load_deployment

    leaf = tmp_path / "deployment.pkl"
    leaf.write_text('amends "base.pkl"\n')
    (tmp_path / "base.pkl").write_text('amends "alias.pkl"\n')
    (tmp_path / "alias.pkl").symlink_to(leaf)

    with pytest.raises(ValueError, match="Pkl 求值失败"):
        load_deployment(leaf)


@pytest.mark.parametrize("extension", ["yaml", "py"])
def test_run_rejects_legacy_authored_formats(tmp_path, extension):
    manifest = tmp_path / f"deployment.{extension}"
    manifest.write_text("{}")
    result = subprocess.run(
        [sys.executable, "-B", str(DEV.parent), "experiment", "run", "--config", str(manifest)],
        capture_output=True, text=True, timeout=5, check=False,
    )
    assert result.returncode == 2 and "部署清单须为 .pkl" in result.stderr


def test_run_explains_missing_pkl_before_provisioning(tmp_path):
    output = tmp_path / "ai-infra-dev-runtime-data"
    result = subprocess.run(
        [sys.executable, "-B", str(DEV.parent), "experiment", "run", "--config", str(A5_MANIFEST)],
        env={**os.environ, "HOME": str(tmp_path), "PATH": str(tmp_path)}, capture_output=True, text=True, timeout=5, check=False,
    )
    assert result.returncode == 2 and "控制端 PATH 中未找到 pkl" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("name", ["../other", "/tmp/worktree", "nested/worktree", ".git"])
def test_deployment_rejects_nonleaf_worktree_paths(tmp_path, monkeypatch, name):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.deployment import load_deployment

    manifest = tmp_path / "deployment.pkl"
    manifest.write_text(f'amends "{A5_MANIFEST.as_uri()}"\ngroups {{ ["p-dcp-d"] {{ vllm_ascend_worktree = {json.dumps(name)} }} }}\n')
    with pytest.raises(ValueError, match="vllm_ascend_worktree"):
        load_deployment(manifest)


@pytest.mark.parametrize(("overrides", "field"), [
    ('decode { port = "18200" }', 'port'),
    ('decode { port = 65536 }', 'port'),
    ('prefill { devices = new { 0; 0 } }', 'devices'),
    ('prefill { container = "custom" }', 'container'),
    ('npu_platform = null', 'npu_platform'),
    ('decode { image_tag = " " }', 'image_tag'),
    ('decode { image_url = "quay.io/ascend/vllm-ascend:bundled-tag" }', 'image_url'),
    ('decode { image_pull_min_free_bytes = 0 }', 'image_pull_min_free_bytes'),
    ('prefill { bindfs_home = "relative" }', 'bindfs_home'),
    ('prefill { native_artifacts_dir = "relative" }', 'native_artifacts_dir'),
    ('prefill { repo_dir = "~/old-deploy" }', 'repo_dir'),
    ('parallel_start = "false"', 'parallel_start'),
    ('`skip-npu-util-check` = "true"', 'skip-npu-util-check'),
    ('prefill { address = "127.0.0.1" }', '必须可供 P/D 节点互访'),
    ('proxy { port = 18200 }', 'Proxy 与 D 共用容器'),
    ('server { host = "single"; model = "/weights"; devices { 0 }; port = 10000 }',
     '部署须指定 server，或同时指定 prefill、decode 和 proxy'),
    ('proxy = null', '部署须指定 server，或同时指定 prefill、decode 和 proxy'),
    ('prefill { rpc_port = null }', 'prefill 缺少 rpc_port'),
    ('groups { ["p-dcp-d"] { decode = null } }', '服务配置必须与部署角色一致'),
    ('groups { ["p-dcp-d"] { server { `tensor-parallel-size` = 8 } } }', '服务配置必须与部署角色一致'),
    ('prefill { env { ["HCCL_SOCKET_IFNAME"] = "" } }', 'prefill 请设置单一网卡名'),
    ('vllm_worktree = "../core"', 'vllm_worktree'),
    ('vllm_ascend_worktree = "wt"\nvllm_worktree = "wt"', 'vllm_worktree 需要与 vllm_ascend_worktree 分别指定不同目录'),
    ('groups { ["p-dcp-d"] { prefill { `decode-context-parallel-size` = 3 } } }', '必须能被 DCP=3 整除'),
    ('prefill { model = read("env:HOME").text }', 'resource allowlist'),
])
def test_invalid_manifest_is_rejected_before_remote_setup(tmp_path, monkeypatch, capsys, overrides, field):
    import argparse

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.cli import add_arguments
    from ai_infra_dev.experiment.orchestration import host_prepare, run

    def forbid_remote(*args, **kwargs):
        pytest.fail("清单无效时不应准备远端宿主机")

    monkeypatch.setattr(host_prepare, "prepare_hosts", forbid_remote)
    manifest = tmp_path / "deployment.pkl"
    tag_line = '' if field in {'npu_platform', 'image_tag'} else 'image_tag = "test-invalid"\n'
    manifest.write_text(f'amends "{A5_MANIFEST.as_uri()}"\n{tag_line}{overrides}\n')
    monkeypatch.setenv("HOME", str(tmp_path))
    output = tmp_path / "ai-infra-dev-runtime-data"
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["run", "--config", str(manifest)])
    with pytest.raises(SystemExit) as error:
        run.execute(args, parser)
    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert str(manifest) in diagnostic and field in diagnostic
    assert not output.exists()


def test_worktree_head_selects_runtime_and_detects_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    p, d = config["prefill"], config["decode"]
    p["home"], d["home"] = "/home/p", "/data/d"
    p["address"], d["address"] = "192.0.2.10", "192.0.2.11"
    heads = dict.fromkeys((p["host"], d["host"]), "a" * 40)
    def revision(node, path):
        assert path == Path(node["home"]) / "ai-infra-dev/code/vllm-ascend-workspace" / config["vllm_ascend_worktree"]
        return heads[node["host"]]

    monkeypatch.setattr(deploy, "_remote_revision", revision)
    group = "p-dcp-d"

    def runtime_commands():
        return [service.command[4] for service in deploy.services(config, group, EXPERIMENT)[:2]]

    assert runtime_commands() == [f"{node['home']}/ai-infra-dev-runtime-data/glm53-hisparse-pd/runtime-{'a' * 12}/bin/python"
                                  for node in (p, d)]
    heads[p["host"]] = "b" * 40
    with pytest.raises(ValueError, match="P/D 提交不一致"):
        runtime_commands()
    heads[d["host"]] = "b" * 40
    assert all(path.endswith(f"/runtime-{'b' * 12}/bin/python") for path in runtime_commands())


def test_explicit_core_worktree_selects_runtime_and_rejects_commit_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    group = "p-dcp-d"
    config["groups"][group]["vllm_worktree"] = "core-dev"
    for role, address in (("prefill", "192.0.2.10"), ("decode", "192.0.2.11")):
        config[role].update(home=f"/home/{role}", address=address)
    heads = {node["host"]: "b" * 40 for node in (config["prefill"], config["decode"])}
    monkeypatch.setattr(deploy, "_remote_revision", lambda node, path: heads[node["host"]] if path.name == "core-dev" else "a" * 40)
    for service in deploy.services(config, group, EXPERIMENT, expected_core_commit="b" * 40)[:2]:
        assert service.python.parent.parent.name == f"runtime-{'a' * 12}-core-{'b' * 12}"
    heads[config["decode"]["host"]] = "c" * 40
    with pytest.raises(ValueError, match="Core.*P/D 提交不一致"):
        deploy.services(config, group, EXPERIMENT, expected_core_commit="b" * 40)
    heads[config["prefill"]["host"]] = "c" * 40
    with pytest.raises(ValueError, match="固化 Core 工作树"):
        deploy.services(config, group, EXPERIMENT, expected_core_commit="b" * 40)


def test_runtime_preflight_failure_preserves_diagnostic_and_blocks_launch(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    plan = deploy.services(config, "p-dcp-d", EXPERIMENT, dry_run=True)
    commit = "a" * 40
    plan = (
        replace(plan[0], commit=commit, preflight=("true",)),
        replace(plan[1], commit=commit, preflight=("bash", "-c", "echo 'missing libcust_opapi.so'; exit 1")),
        plan[2],
    )
    monkeypatch.setattr(deploy, "in_container", lambda _host, _container, *command: command)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("服务在 runtime 预检失败后仍然启动")

    monkeypatch.setattr(deploy, "launch", unexpected_launch)
    with pytest.raises(RuntimeError, match="decode runtime 预检失败"):
        deploy.deploy(plan, tmp_path)
    assert "missing libcust_opapi.so" in (tmp_path / "decode-preflight.log").read_text()
    launches = json.loads((tmp_path / "launch.json").read_text())
    assert [launch["commit"] for launch in launches[:2]] == [commit, commit]



def test_experiment_help_distinguishes_orchestration_and_native_reuse():
    result = subprocess.run(
        [sys.executable, "-B", str(DEV.parent), "experiment", "run", "--help"],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0
    orchestration, native = result.stdout.split("\nAISBench 原生参数\n", 1)
    assert "实验编排参数:" in orchestration
    assert "--stage" in orchestration and "--reuse RUN_DIR" in orchestration
    assert "--output" not in orchestration
    assert "--reuse TIMESTAMP" in native and "--work-dir" in native
    assert "experiment inspect --config" in native and "<stage>.log" in native
    assert "--dry-run" not in result.stdout and "--check" not in result.stdout
    assert "--window-start" not in result.stdout and "--window-end" not in result.stdout
    assert "--coordinator {example-proxy,mindie-motor-coord}" in orchestration
    assert "--worktree NAME" in orchestration


@pytest.mark.parametrize("options", [[], ["experiment"], ["experiment", "run"]])
def test_cli_help_links_to_pkl_without_requiring_it(tmp_path, options):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV.parent), *options, "-h"],
        env={**os.environ, "PATH": str(tmp_path)}, capture_output=True, text=True, timeout=5, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Pkl CLI" in result.stdout and "https://pkl-lang.org/" in result.stdout


@pytest.mark.parametrize(("options", "diagnostic"), [
    (["--dry-run"], "{run,return-time,attach,status,inspect}"),
    (["prepare"], "invalid choice"),
    (["run", "--config", str(A5_MANIFEST), "--dry-run"], "--dry-run"),
    (["run", "--config", str(A5_MANIFEST), "--check"], "--check"),
    (["inspect", "--config", str(A5_MANIFEST), "--probe"], "--probe"),
    (["run", "--config", str(A5_MANIFEST), "--output", "/tmp/old"], "--output"),
    (["return-time", "--output", "/tmp/old"], "--output"),
])
def test_experiment_requires_an_explicit_action_and_rejects_old_options(options, diagnostic):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV.parent), "experiment", *options],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2, result.stderr
    assert diagnostic in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(("step", "expected_groups"), [(1, [1, 2]), (6, [1, 2]), (8, [2]), (14, [2])])
def test_run_plan_starts_at_requested_measurement_and_validates_bounds(monkeypatch, step, expected_groups):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import run

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    args = SimpleNamespace(group=None, step=step, stage=None, reuse=None, serve_only=False,
                           startup_only=False, npu_not_ready=False)
    plan = run._plan(args, config, {})
    assert [index for index, _ in plan.groups] == expected_groups
    for bad in (0, 15):
        bad_args = SimpleNamespace(**{**vars(args), "step": bad})
        with pytest.raises(ValueError, match="--step 必须在 1 到 14 之间"):
            run._plan(bad_args, config, {})


def test_run_rechecks_controller_revision_before_each_group(tmp_path, monkeypatch):
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import run

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    manifest = runtime / "deployment.yaml"
    manifest.write_text("groups: {}\n")
    config = {"server": {"host": "host", "container": "container", "home": str(tmp_path)},
              "groups": {"first": {}, "second": {}}}
    commit = "a" * 40
    plan = run._Plan([(1, "first"), (2, "second")], set(), 1, None, None, True)
    args = SimpleNamespace(group=None, step=None, stage=None, reuse=None, serve_only=True,
                           startup_only=True, allow_low_activity_processes=False, return_at=None)
    source = {"runtime_id": "run-id", "ai_infra_dev_commit": commit, "groups": ["first", "second"]}
    events = []
    monkeypatch.setattr(run, "require_controller_revision",
                        lambda expected: events.append(("local", expected)) or expected)
    monkeypatch.setattr(run.source_prepare, "check_remote_controller",
                        lambda _config, expected: events.append(("remote", expected)))
    monkeypatch.setattr(run, "_deploy_command",
                        lambda _config, _manifest, group, _source, *_opts: ["deploy", "--group", group])
    monkeypatch.setattr(run, "hold_memcache_meta_service", lambda *_args, **_kwargs: nullcontext(None))
    monkeypatch.setattr(run, "register", lambda *_args: None)
    monkeypatch.setattr(run, "launching_service", lambda: None)
    monkeypatch.setattr(run.signal, "signal", lambda *_args: None)

    @contextmanager
    def hold(command, *, check):
        check()
        group = command[command.index("--group") + 1]
        events.append(("launch", group))
        yield SimpleNamespace()

    monkeypatch.setattr(run, "hold_script", hold)
    assert run._execute_groups(args, config, manifest, plan, source) == 0
    assert events == [
        ("local", commit), ("remote", commit), ("launch", "first"),
        ("local", commit), ("remote", commit), ("launch", "second"),
    ]

def test_deployment_reuses_matching_roles_and_refuses_unknown_listener(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    plan = deploy.services(config, "p-dcp-d", EXPERIMENT, dry_run=True)
    events = []
    occupied = {"prefill": deploy._service_id(plan[0]), "decode": "occupied"}
    (tmp_path / "prefill.log").write_text("Loading weights took 999.00 seconds\n")

    def control(service, action, identity):
        events.append((action, service.role))
        return occupied.get(service.role, "free")

    def launch(_host, _container, _command, log, **_kwargs):
        events.append(("launch", log.stem))
        log.touch()
        return object()

    monkeypatch.setattr(deploy, "_service_control", control)
    monkeypatch.setattr(deploy, "_check_devices", lambda service, **kwargs: events.append(("npu", service.role)))
    monkeypatch.setattr(deploy, "launch", launch)
    def ready(service, *_args, **_kwargs):
        events.append(("health", service.role))
        return monotonic()

    monkeypatch.setattr(deploy, "wait_ready", ready)
    monkeypatch.setattr(deploy, "close_process", lambda _, role, _log: events.append(("stop", role)))
    with pytest.raises(RuntimeError, match="decode.*已占用"):
        with deploy.running_services(plan, tmp_path):
            pytest.fail("已有未知身份的服务时不能开始测试")
    assert events == [("inspect", "prefill"), ("inspect", "decode")]
    del occupied["decode"]
    events.clear()
    with pytest.raises(RuntimeError, match="prefill.*已运行"):
        with deploy.running_services(plan, tmp_path, require_fresh=True):
            pytest.fail("启动计时不能复用已运行的服务")
    assert events == [("inspect", "prefill")]
    events.clear()
    with deploy.running_services(plan, tmp_path):
        assert events == [
            ("inspect", "prefill"), ("inspect", "decode"), ("inspect", "proxy"),
            ("npu", "decode"),
            ("health", "prefill"), ("launch", "decode"), ("health", "decode"),
            ("launch", "mindie-motor-coord"), ("health", "proxy"),
        ]
        startup = json.loads((tmp_path / "startup.json").read_text())
        assert startup["status"] == "ready"
        assert startup["parallel_start"] is False
        prefill = startup["services"]["prefill"]
        decode = startup["services"]["decode"]
        proxy = startup["services"]["proxy"]
        assert proxy["log"] == {"path": "mindie-motor-coord.log", "start_byte": 0}
        assert prefill["reused"] is True
        assert prefill["launch_to_ready_seconds"] is None
        assert prefill["log"] is None and not prefill["load_samples"]
        assert prefill["ready_offset_seconds"] <= decode["launch_offset_seconds"]
        assert decode["launch_to_ready_seconds"] >= 0
        assert decode["ready_offset_seconds"] <= proxy["launch_offset_seconds"]
        assert proxy["ready_offset_seconds"] <= startup["elapsed_seconds"]
    assert events[-3:] == [("stop", "mindie-motor-coord"), ("stop", "decode"), ("stop", "prefill")]


@pytest.mark.parametrize("health", ["OK", "Warning", "Critical"])
@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("skip_check", [False, True])
def test_deployment_checks_processes_without_rejecting_health_or_utilization(monkeypatch, tmp_path, health, busy, skip_check):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    service = deploy.Service("decode", "test-host", "c", "192.0.2.1", 1234, [],
                             {"ASCEND_RT_VISIBLE_DEVICES": "1"}, tmp_path, skip_npu_util_check=skip_check)
    table = "\n".join((
        "| NPU ID | Name | Health | NPU Util(%) |",
        f"| 1 | Ascend950DT | {health} | - |",
        "|   | NA | 0 | 37 0 / 0 5000 / 98304 |",
        "| NPU ID | Process id | Process name |",
        "| 1 | 46428 | Worker |" if busy else "",
    ))

    def inventory(command, **kwargs):
        assert command[-1] == ("npu-smi info -m" if skip_check else "npu-smi info")
        return A5_MAPPING if skip_check else table

    monkeypatch.setattr(deploy.subprocess, "check_output", inventory)
    log = tmp_path / "decode-devices.log"
    if busy and not skip_check:
        with pytest.raises(RuntimeError, match="decode test-host.*目标 NPU 不可用"):
            deploy._check_devices(service, log=log)
        assert "已占用" in log.read_text()
    else:
        deploy._check_devices(service, log=log)
        if skip_check:
            assert "已跳过 NPU 利用率和进程占用检查" in log.read_text()
        else:
            assert f"Runtime=1 NPU=1 Processes=0 Health={health}" in log.read_text()


@pytest.mark.parametrize("fail_role", [None, "prefill", "decode", "busy-decode"])
def test_parallel_deployment_launches_both_backends_before_probing(tmp_path, monkeypatch, capsys, fail_role):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    class Process:
        def __init__(self, role):
            self.role = role

        def poll(self):
            return 1 if self.role == fail_role else None

    config = load_manifest_offline(DEV / "configs/experiment/manifests/a5-lianqiuhu/hisparse-126-127.pkl", monkeypatch)
    config["coordinator"] = "example-proxy"
    plan = deploy.services(config, "p-dcp-d-hisparse", EXPERIMENT, dry_run=True)
    events = []
    decode_probed = Event()
    stale = "Loading weights took 999.00 seconds\n"
    (tmp_path / "decode.log").write_text(stale)
    weights = "(Worker_DP1_TP3 pid=12638) INFO 11-27 09:48:23 [default_loader.py:501] Loading weights took 5.33 seconds"
    model = "(Worker_TP2 pid=12639) INFO 11-27 09:48:28 [model_runner.py:424] Model loading took 10.07 GiB memory and 22.481204 seconds"

    def launch(_host, _container, _command, log, **_kwargs):
        events.append(("launch", log.stem))
        if log.stem == "decode":
            with log.open("a") as output:
                output.write(weights + "\n" + model + "\n")
        return Process(log.stem)

    def probe(command, **_kwargs):
        url = command[-1]
        events.append(("health", url))
        if url == f"{plan[0].url}/health":
            assert decode_probed.wait(2), "D 的就绪探测不能等待 P 完成"
        elif url == f"{plan[1].url}/health":
            decode_probed.set()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(deploy, "_service_control", lambda *_: "free")

    check_barrier = Barrier(2)

    def check_devices(service, **kwargs):
        events.append(("npu", service.role))
        check_barrier.wait(timeout=3)
        if fail_role == "busy-decode" and service.role == "decode":
            raise RuntimeError("decode 目标 NPU 不可用")
    monkeypatch.setattr(deploy, "_check_devices", check_devices)
    monkeypatch.setattr(deploy, "launch", launch)
    monkeypatch.setattr(deploy, "in_container", lambda _host, _container, *command: command)
    monkeypatch.setattr(deploy.subprocess, "run", probe)
    monkeypatch.setattr(deploy, "close_process", lambda _, role, _log: events.append(("stop", role)))
    if fail_role == "busy-decode":
        with pytest.raises(RuntimeError, match="decode 目标 NPU 不可用"):
            with deploy.running_services(plan, tmp_path, parallel_start=True):
                pytest.fail("D 卡被占用时不能启动 P 或 D")
        assert sorted(events) == [("npu", "decode"), ("npu", "prefill")]
        startup = json.loads((tmp_path / "startup.json").read_text())
        assert startup["status"] == "failed"
        assert startup["services"]["decode"]["launch_offset_seconds"] is None
    elif fail_role is not None:
        with pytest.raises(RuntimeError, match=rf"{fail_role} 已退出"):
            with deploy.running_services(plan, tmp_path, parallel_start=True):
                pytest.fail("服务退出后不能开始测评")
        assert set(events[:2]) == {("npu", "prefill"), ("npu", "decode")}
        assert events[2:] == [("launch", "prefill"), ("launch", "decode"), ("stop", "decode"), ("stop", "prefill")]
        output = capsys.readouterr().out
        assert f"失败日志 {tmp_path / (fail_role + '.log')}" in output
        assert stale not in output
        assert (model in output) == (fail_role == "decode")
        startup = json.loads((tmp_path / "startup.json").read_text())
        assert startup["status"] == "failed"
        decode = startup["services"]["decode"]
        assert decode["launch_to_ready_seconds"] is None
        assert decode["log"] == {"path": "decode.log", "start_byte": len(stale)}
        assert decode["load_samples"] == [
            {"kind": "checkpoint_weights", "ranks": {"dp": 1, "tp": 3}, "seconds": 5.33, "line": weights},
            {"kind": "model_load", "ranks": {"tp": 2}, "seconds": 22.481204, "line": model},
        ]
    else:
        with deploy.running_services(plan, tmp_path, parallel_start=True):
            assert set(events[:2]) == {("npu", "prefill"), ("npu", "decode")}
            assert events[2:4] == [("launch", "prefill"), ("launch", "decode")]
            assert set(events[4:6]) == {("health", f"{service.url}/health") for service in plan[:2]}
            assert events[6:] == [
                ("launch", "example-proxy"), ("health", f"{plan[2].url}/healthcheck"),
            ]


@pytest.mark.parametrize("stop_at", [None, 3600])
def test_wait_ready_retries_without_startup_deadline_but_honors_stop_time(tmp_path, monkeypatch, stop_at):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    now = 0
    attempts = []

    def sleep(_seconds):
        nonlocal now
        now += 1800

    def probe(command, *, timeout, **_kwargs):
        attempts.append((now, timeout))
        if now == 0:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, 0 if now > 3600 else 1)

    service = deploy.Service("prefill", "host", "box", "192.0.2.10", 18100, [], {}, tmp_path)
    decode = SimpleNamespace(host="decode", container="test")
    monkeypatch.setattr(deploy, "in_container", lambda _host, _container, *command: command)
    monkeypatch.setattr(deploy.subprocess, "run", probe)
    monkeypatch.setattr(deploy, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now, sleep=sleep))

    if stop_at is None:
        deploy.wait_ready(service, decode, (), tmp_path)
        assert attempts == [(0, 8), (1800, 8), (3600, 8), (5400, 8)]
    else:
        with pytest.raises(TimeoutError, match="prefill.*已到停机时间"):
            deploy.wait_ready(service, decode, (), tmp_path, stop_at=stop_at)
        assert attempts == [(0, 8), (1800, 8)]


@pytest.mark.parametrize(("stage", "group"), [
    ("accuracy", "p-dcp-d-hisparse"), ("perf-c64", "p-dcp-d"),
])
def test_run_plan_selects_one_named_measurement(monkeypatch, stage, group):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import run

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    args = SimpleNamespace(group=group, step=None, stage=stage, reuse=None, serve_only=False,
                           startup_only=False, npu_not_ready=False)
    plan = run._plan(args, config, {})
    assert plan.stage_ids == {stage}
    assert [name for _, name in plan.groups] == [group]


def test_run_plan_rejects_invalid_stage_selection(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import run

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    with pytest.raises(ValueError, match="找不到测评 unknown"):
        run._plan(SimpleNamespace(group=None, step=None, stage="unknown", reuse=None, serve_only=False,
                                  startup_only=False, npu_not_ready=False), config, {})
    with pytest.raises(ValueError, match="--reuse 需要指定 --group"):
        run._plan(SimpleNamespace(group=None, step=None, stage="accuracy", reuse=tmp_path, serve_only=False,
                                  startup_only=False, npu_not_ready=False), config, {})


def test_gpqa_resume_rejects_native_reuse_collision(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import benchmark

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    task = next(task for task in config["benchmark"]["tasks"] if task["name"] == "accuracy")
    task["aisbench_args"].append("-rsaved")
    monkeypatch.setattr(benchmark, "load_deployment", lambda _: config)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", str(A5_MANIFEST), "run", "--group", "p-dcp-d",
                                      "--stage", "accuracy", "--reuse", "previous", "--dry-run"])
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2
    assert "不能与 AISBench 原生 --reuse 同时使用" in capsys.readouterr().err


@pytest.mark.parametrize(("mode", "selection", "missing"), [
    ("accuracy", "full", None), ("accuracy", "full", "ais_bench"), ("accuracy", "full", "dataset"),
    ("accuracy", "full", "gpqa"), ("accuracy", "mixed", None), ("accuracy", "subset", None),
    ("accuracy", "reader-range", None), ("accuracy", "other-type", None), ("accuracy", "native-reuse", None),
    ("accuracy", "relocated", None),
    ("perf", "full", None), ("perf", "full", "dataset"),
    ("perf", "auto", "dataset"), ("perf", "auto", "empty"), ("perf", "auto", None),
    ("perf", "broken-generator", "dataset"), ("accuracy", "prepare-no-source", "dataset"),
])
def test_benchmark_preflight_checks_only_selected_inputs(tmp_path, monkeypatch, capfd, mode, selection, missing):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import benchmark

    # Input preflight opens the config and preparer from the synced client checkout.
    config = {
        "decode": {"host": "test-d", "container": "box", "home": str(tmp_path), "model": "/model"},
        "runtime_dir": "~/runtime",
        "benchmark": {"tasks": [
            {"name": "perf", "config": "unused-perf.py", "aisbench_args": ["--mode", "perf", "--batch-size", "1"]},
            {"name": "accuracy", "config": "unused-accuracy.py", "aisbench_args": ["--mode", "all"]},
        ]},
    }
    prepare_inputs = selection in {"auto", "broken-generator", "prepare-no-source"}
    generated = selection == "auto" and missing in {"dataset", "empty"}
    synthetic_text = '{"question":"Generated from the tokenizer directory"}\n'
    if prepare_inputs:
        config["benchmark"]["dataset_cache"] = "~/relocated cache"
    if mode == "perf":
        tokenizer = tmp_path / "custom tokenizer"
        tokenizer.mkdir()
        (tokenizer / "question.jsonl").write_text(synthetic_text)
        if missing == "empty":
            config["decode"]["model"] = "~/custom tokenizer"
        else:
            config["benchmark"]["tokenizer_path"] = "~/custom tokenizer"
    cache = benchmark.dataset_cache(config, tmp_path)
    task = next(t for t in config["benchmark"]["tasks"] if t["name"] == mode)
    filename = "relocated perf.py" if mode == "perf" else f"{mode}.py"
    task.update(name="selected", config=f"repo:{filename}")
    if selection == "subset":
        task["aisbench_args"].append("--num-prompts=1")
    if selection == "native-reuse":
        task["aisbench_args"].append("-rsaved")
    relative_path = GPQA_SOURCE if selection != "relocated" else Path("external data/alternative.csv")
    dataset = cache / ("nested inputs/requests.jsonl" if mode == "perf" else relative_path)
    full = selection in {"full", "relocated"}
    dataset.parent.mkdir(parents=True)
    if missing == "empty":
        dataset.touch()
    elif missing != "dataset":
        content = '{"question":"Synthetic prompt"}\n' if mode == "perf" else ",,,,,,,Question?,Right,Wrong1,Wrong2,Wrong3\n"
        dataset.write_text("bad csv\n" if mode == "accuracy" and (missing == "gpqa" or not full) else content)
    runtime_dir = tmp_path / "run"
    checkout = tmp_path / "ai-infra-dev"
    checkout.mkdir(parents=True)
    if mode == "perf":
        datasets = [{"path": str(dataset.parent.relative_to(cache)), "file_name": dataset.name}]
    else:
        native = {"abbr": "GPQA_diamond", "path": f"{relative_path.parent}/", "name": relative_path.name,
                  "type": "ais_bench.benchmark.datasets.gpqa.GPQADataset"}
        datasets = [native]
        if selection == "reader-range":
            native["reader_cfg"] = {"test_range": "[:1]"}
        if selection == "other-type":
            native["type"] = "ais_bench.benchmark.datasets.gpqa.GPQASimpleEvalDataset"
        if selection == "mixed":
            other = cache / "other.jsonl"
            other.write_text('{}\n')
            datasets.append({"abbr": "other", "path": str(other)})
    (checkout / filename).write_text(f"datasets = {datasets!r}\nmodels = [{{'abbr': 'model'}}]\n")
    if prepare_inputs:
        dev = checkout / "ai_infra_dev"
        dev.mkdir(parents=True)
        (dev / "__init__.py").touch()
        (dev / "aisbench").symlink_to(DEV / "aisbench", target_is_directory=True)
        if mode == "accuracy":
            task["preparer"] = "repo:ai_infra_dev/aisbench/gpqa/preparer.py"
        else:
            task["preparer"] = "repo:preparer.py"
            source = (
                "from ai_infra_dev.aisbench.preparation import DatasetPreparer\n"
                "class FixturePreparer(DatasetPreparer):\n"
                "    input_kind = 'tokenizer'\n"
                "    def prepare(self, source, output):\n"
                "        output.write_text((source / 'question.jsonl').read_text())\n"
            )
            if selection == "broken-generator":
                source += "        raise ValueError('generator failed after writing')\n"
            (checkout / "preparer.py").write_text(source + "preparer = FixturePreparer()\n")
    fake_mmengine = tmp_path / "mmengine"
    fake_mmengine.mkdir()
    (fake_mmengine / "config.py").write_text(
        "from runpy import run_path\n"
        "class Config:\n"
        "    @staticmethod\n"
        "    def fromfile(path, **kwargs):\n"
        "        return run_path(path)\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if missing != "ais_bench":
        executable = bin_dir / "ais_bench"
        executable.write_text("#!/bin/sh\necho 'unexpected benchmark invocation' >&2\nexit 99\n")
        executable.chmod(0o755)

    def in_container(_host, _container, *command, attach_stdin=False):
        if command[0] == "cat":
            return command
        args = shlex.split(command[-1])
        offset = args.index("python3")
        return [*args[:offset], f"PATH={bin_dir}", f"PYTHONPATH={tmp_path}", sys.executable, *args[offset + 1:]]

    monkeypatch.setattr(benchmark, "in_container", in_container)
    keys = {"perf-selected-c01" if mode == "perf" else "accuracy-selected"}
    if missing and not generated:
        with pytest.raises(RuntimeError, match="AISBench 输入预检失败"):
            benchmark.check_inputs(config, runtime_dir, keys, prepare=prepare_inputs)
    else:
        expected = {"accuracy-selected": str(dataset)} if mode == "accuracy" and full else {}
        assert benchmark.check_inputs(config, runtime_dir, keys, prepare=prepare_inputs) == expected
        if generated:
            assert dataset.read_text() == synthetic_text
            assert benchmark.check_inputs(config, runtime_dir, keys, prepare=True) == expected
        elif mode == "perf":
            assert dataset.read_text() == content
    captured = capfd.readouterr()
    assert "unexpected benchmark invocation" not in captured.err
    if missing == "ais_bench":
        assert "未找到 ais_bench" in captured.err
    elif selection == "broken-generator":
        assert "generator failed after writing" in captured.err
        assert not dataset.exists()
    elif missing == "dataset" and not generated:
        if selection == "prepare-no-source":
            assert "使用文件型准备器，但 AISBench 任务未声明 source" in captured.err
        else:
            assert "数据路径不存在" in captured.err and str(dataset) in captured.err
        assert not dataset.exists()
    elif missing is None or generated:
        assert captured.out.count("已生成 AISBench 数据") == int(generated)
        assert f"数据路径可读：{dataset}" in captured.out
        assert ("（1 题）" in captured.out) == bool(expected)


@pytest.mark.parametrize(("mode", "native_mode", "successes", "score", "complete"), [
    ("all", ["--mode", "all"], 0, False, False), ("all", ["--mode=all"], 1, True, False),
    ("all", ["-m", "all"], 2, False, False), ("all", [], 2, True, True),
    ("eval", ["--mode=all"], 2, True, True), ("eval", ["-m", "all"], 2, True, True),
    ("eval", [], 2, True, True),
])
def test_gpqa_reuses_successes_and_checks_native_artifacts(tmp_path, monkeypatch, mode, native_mode, successes, score, complete):
    import csv
    import tarfile
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import stages
    from ai_infra_dev.experiment.orchestration import benchmark

    config = load_manifest_offline(A5_MANIFEST, monkeypatch)
    config["runtime_dir"] = str(tmp_path / "runtime")
    config["decode"]["address"] = "192.0.2.11"
    task = next(t for t in config["benchmark"]["tasks"] if t["name"] == "accuracy")
    task["aisbench_args"] = [*native_mode, "--num-warmups=0"]
    if native_mode:
        task["aisbench_args"].append("--dump-eval-details")
    label = "accuracy"
    if mode == "eval":
        task = {**task, "name": "second"}
        config["benchmark"]["tasks"].append(task)
        label = "accuracy-second"
    controller = tmp_path / "controller/next"
    controller.mkdir(parents=True)
    manifest = controller / "deployment.yaml"
    group = "p-dcp-d-hisparse"
    dataset = benchmark.dataset_cache(config, tmp_path) / GPQA_SOURCE
    config["benchmark"]["gpqa_inputs"] = {label: str(dataset)}
    config_file = benchmark.task_config_path(EXPERIMENT, task["config"])
    benchmark.configure_inputs(config, EXPERIMENT, {label})
    manifest.write_text(yaml.safe_dump(config, sort_keys=False))
    dataset.parent.mkdir(parents=True)
    with dataset.open("w", newline="") as file:
        csv.writer(file).writerows([[""] * 7 + [f"Question {i}", "right", "wrong1", "wrong2", "wrong3"] for i in range(2)])
    questions = benchmark.gpqa_questions(dataset.read_bytes())
    rows = [{"id": index, "data_abbr": "GPQA_diamond", "uuid": str(index), "success": True,
             "origin_prompt": [{"prompt": question}], "prediction": f"Answer: {gold}", "gold": gold}
            for index, (question, gold) in enumerate(questions)]
    previous, logs = tmp_path / "old group", controller / group
    for output in (previous, logs):
        output.mkdir(parents=True)
        launch = [{"command": ["vllm", "serve", config[role]["model"]], "commit": "a" * 40}
                  for role in ("prefill", "decode")]
        (output / "launch.json").write_text(json.dumps(launch))
        for name in ("prefill.yaml", "decode.yaml"):
            (output / name).write_text("same config")

    stage = next(stage for stage in stages(config["benchmark"]) if stage.id == label)
    model = {"served": config["served_model"], "tokenizer": config["decode"]["model"],
             **{role: config[role]["model"] for role in ("prefill", "decode")}}
    (previous / stage.input_file).write_text(json.dumps({
        "model": model, "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "native_config_sha256": benchmark.native_config_digest(config_file),
        "aisbench_args": task["aisbench_args"],
    }))
    old_data = tmp_path / "old.jsonl"
    if successes:
        old_rows = rows if mode == "eval" else [rows[0], {**rows[1], "success": False}]
        old_data.write_text("".join(json.dumps(row) + "\n" for row in old_rows))
        with tarfile.open(previous / "aisbench-results.tar.gz", "w:gz") as archive:
            archive.add(old_data, arcname=f"earlier/{group}/{label}/time/predictions/test-model/tmp/tmp_old.jsonl")
            if label != "accuracy":
                archive.add(old_data, arcname=f"earlier/{group}/accuracy/time/predictions/other-model/GPQA_diamond.jsonl")
    monkeypatch.setattr(benchmark, "in_container", lambda _host, _container, *command, **kw: command)
    monkeypatch.setattr(benchmark, "container_home", lambda *_args, **_kwargs: tmp_path)
    work = tmp_path / "runtime/next/results" / group / label

    def run(_host, _container, command, log, **kwargs):
        assert (logs / ".active-stage").read_text().strip() == label
        log.touch()
        if successes:
            assert command[command.index("--reuse") + 1] == "reused"
            native = work / "reused"
        else:
            assert "--reuse" not in command
            native = work / "timestamp"
        assert (benchmark.option_value(command, "--mode", "-m") or "all") == mode
        assert "--num-warmups=0" in command
        if native_mode and "=" in native_mode[0]:
            assert f"--mode={mode}" in command
        elif native_mode:
            assert command[command.index(native_mode[0]) + 1] == mode
        predictions = native / "predictions/test-model/GPQA_diamond.jsonl"
        if successes:
            assert [json.loads(line)["id"] for line in predictions.read_text().splitlines()] == (
                [0, 1] if mode == "eval" else [0]
            )
        predictions.parent.mkdir(parents=True, exist_ok=True)
        predictions.write_text("".join(json.dumps({**row, "success": row["id"] < successes}) + "\n" for row in rows))
        if successes < len(rows):
            predictions.with_name("GPQA_diamond_failed.jsonl").write_text("".join(
                json.dumps({"data_abbr": "GPQA_diamond", "id": row["id"], "error_info": "connection closed"}) + "\n"
                for row in rows[successes:]
            ))
        if score:
            result = native / "results/test-model/GPQA_diamond.json"
            result.parent.mkdir(parents=True)
            scores = {"accuracy": 100.0}
            if native_mode:
                scores["details"] = [{"correct": True}] * 2
            result.write_text(json.dumps(scores))
        return 0

    monkeypatch.setattr(benchmark, "_run", run)
    invocation = ["benchmark.py", str(manifest), "run", "--group", group, "--stage", label,
                  "--run-id", "next"]
    if successes:
        invocation += ["--reuse", str(previous)]
    monkeypatch.setattr(sys, "argv", invocation)
    assert benchmark.main() == 0
    assert json.loads((logs / stage.input_file).read_bytes())["aisbench_args"] == task["aisbench_args"]
    assert not (logs / ".active-stage").exists()
    assert benchmark._archive_and_check(config, Path(group), logs, "next") == int(not complete)
    report = json.loads((logs / "benchmark-results.json").read_bytes())[label]
    assert (report["expected"], report["successful"], report["failed"], report["complete"]) == (
        2, successes, 2 - successes, complete,
    )
    assert report["scored"] is score
    assert report["accuracy_percent"] == (100.0 if complete else None)
    if successes:
        # A changed question must be rejected before it is copied into another run.
        dataset.write_bytes(dataset.read_bytes().replace(b"Question 0", b"Different question"))
        with pytest.raises(ValueError, match="续跑要求 GPQA 数据集一致"):
            benchmark.main()


def test_resume_drops_premature_truncated_think_only_from_incomplete_archives(tmp_path, monkeypatch):
    import tarfile

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import Stage
    from ai_infra_dev.experiment.orchestration.results import gpqa_questions, native_config_digest, resume_predictions

    csv_content = (
        "a,b,c,d,e,f,g,Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\n"
        + "".join(f"0,0,0,0,0,0,0,Question {i},Right {i},W1,W2,W3\n" for i in range(4))
    ).encode()
    questions = gpqa_questions(csv_content)
    config_file = tmp_path / "gpqa.py"
    config_file.write_text("models = [dict(max_out_len=8192)]\n")
    stage = Stage("accuracy", "accuracy", str(config_file), (), gpqa_dataset="gpqa.csv")
    previous = tmp_path / "previous"
    previous.mkdir()
    (previous / "server.yaml").write_text("port: 8000\n")
    (previous / "launch.json").write_text(json.dumps([
        {"role": "server", "commit": "abc123", "core_commit": "def456", "command": ["vllm", "serve", "m"]},
    ]))
    digest = hashlib.sha256(csv_content).hexdigest()
    (previous / stage.input_file).write_text(json.dumps({
        "expected": 4,
        "dataset_sha256": digest,
        "model": {"served": "m", "tokenizer": "m", "server": "m"},
        "native_config_sha256": native_config_digest(config_file),
        "aisbench_args": [],
    }))

    def make_row(idx, prediction, tokens, *, success=True):
        prompt, gold = questions[idx]
        return {
            "data_abbr": "GPQA_diamond", "id": idx, "success": success,
            "uuid": f"u-{idx}", "origin_prompt": [{"prompt": prompt}],
            "prediction": prediction, "output_tokens": tokens, "gold": gold,
        }

    # Incomplete archive: q0 normal, q1 hit max_out_len (keep), q2 premature cutoff (drop), q3 failed.
    rows = [
        make_row(0, "Reasoning done </think>\nAnswer: A", 400),
        make_row(1, "Long reasoning hitting cap", 8192),
        make_row(2, "Cut off mid-word during crash", 1500),
        make_row(3, "", 0, success=False),
    ]
    pred_file = tmp_path / "GPQA_diamond.jsonl"
    pred_file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg_dump = tmp_path / "20261227_000001.py"
    cfg_dump.write_text("cli_args = dict({'max_out_len': None})\nmodels = [dict(max_out_len=8192)]\n")
    with tarfile.open(previous / "aisbench-results.tar.gz", "w:gz") as archive:
        archive.add(cfg_dump, arcname="run/g/accuracy/native/configs/20261227_000001.py")
        archive.add(pred_file, arcname="run/g/accuracy/native/predictions/test-model/GPQA_diamond.jsonl")

    resumed = resume_predictions(
        previous, stage, config_file, {"server": previous / "server.yaml"},
        {"served": "m", "tokenizer": "m", "server": "m"}, ["abc123"], digest, questions, core_commits=["def456"],
    )
    assert sorted(resumed.predictions) == [0, 1]
    assert resumed.dropped_premature_ids == [2]
    assert resumed.max_out_len == 8192

    # Complete archive must preserve every prediction without dropping anything.
    rows[3] = make_row(3, "Done </think>\nAnswer: A", 300)
    pred_file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    score_file = tmp_path / "GPQA_diamond.json"
    score_file.write_text(json.dumps({"accuracy": 75.0}))
    with tarfile.open(previous / "aisbench-results.tar.gz", "w:gz") as archive:
        archive.add(cfg_dump, arcname="run/g/accuracy/native/configs/20261227_000001.py")
        archive.add(pred_file, arcname="run/g/accuracy/native/predictions/test-model/GPQA_diamond.jsonl")
        archive.add(score_file, arcname="run/g/accuracy/native/results/test-model/GPQA_diamond.json")

    completed = resume_predictions(
        previous, stage, config_file, {"server": previous / "server.yaml"},
        {"served": "m", "tokenizer": "m", "server": "m"}, ["abc123"], digest, questions, core_commits=["def456"],
    )
    assert sorted(completed.predictions) == [0, 1, 2, 3]
    assert completed.dropped_premature_ids == []


@pytest.mark.parametrize("target", [5, None])
def test_archive_keeps_named_accuracy_separate_and_checks_request_target(tmp_path, monkeypatch, target):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import benchmark

    args = ["--mode", "perf", "--batch-size", "2"]
    if target is not None:
        args.extend(("--num-prompts", str(target)))
    tasks = [{"name": "short", "config": "p.py", "aisbench_args": args},
             *[{"name": name, "config": "a.py", "aisbench_args": ["--mode", "all"]} for name in ("first", "second")],
             {"name": "infer", "config": "a.py", "aisbench_args": ["--mode=infer"]}]
    config = {"benchmark": {"tasks": tasks}, "runtime_dir": str(tmp_path), "decode": {"host": "d", "container": "d"}}
    group = Path("group")
    root = tmp_path / "run/results" / group
    perf = root / "perf-short-c02/time/performances/model"
    perf.mkdir(parents=True)
    (perf / "dataset.csv").touch()
    (perf / "dataset.json").write_text(json.dumps({
        "Total Requests": {"total": 2}, "Success Requests": {"total": 2}, "Failed Requests": {"total": 0}}))
    for name, result in (("first", {"f1": 0.0}), ("second", {"details": []})):
        directory = root / f"accuracy-{name}/time/results/model"
        directory.mkdir(parents=True)
        (directory / "dataset.json").write_text(json.dumps(result))
    for stage in root.iterdir():
        (tmp_path / f"{stage.name}.log").touch()
    (tmp_path / "accuracy-infer.log").touch()
    monkeypatch.setattr(benchmark, "container_home", lambda _: tmp_path)
    monkeypatch.setattr(benchmark, "in_container", lambda _host, _container, *command: command)
    assert benchmark._archive_and_check(config, group, tmp_path, "run") == 1
    report = json.loads((tmp_path / "benchmark-results.json").read_bytes())
    assert report["perf-short-c02"] == {"expected": target, "successful": 2, "failed": 0, "complete": target is None}
    assert "accuracy-infer" not in report
    assert report["accuracy-first"] == {"complete": True, "scored": True, "scores": {"model/dataset": {"f1": 0.0}}}
    assert not report["accuracy-second"]["complete"]


def test_a3_deployment_uses_sdma_with_matched_int8_scenarios(monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = load_manifest_offline(DEV / "configs/experiment/manifests/a3/suzhou-hisparse-133-135.pkl", monkeypatch)
    a5 = load_manifest_offline(A5_MANIFEST, monkeypatch)
    config["coordinator"] = a5["coordinator"] = "example-proxy"
    launches = []
    for group, a5_group in (("p-dcp1-d-hisparse", "p-dcp-d"), ("p-dcp16-d-hisparse", "p-dcp-d-hisparse")):
        prefill, decode, proxy = deploy.services(config, group, EXPERIMENT, dry_run=True)
        a5_proxy = deploy.services(a5, a5_group, EXPERIMENT, dry_run=True)[2]
        assert Path(proxy.command[1]).parts[-3:] == Path(a5_proxy.command[1]).parts[-3:]
        assert Path(proxy.command[1]).parts[-4] == Path(a5_proxy.command[1]).parts[-4]
        launches.extend((prefill, decode))
    for index, service in enumerate(launches):
        argv = service.command
        scenario = yaml.safe_load(service.config_file)
        assert scenario["tensor-parallel-size"] == 16
        assert scenario["data-parallel-size"] == 1
        assert scenario["kv-cache-dtype"] == "int8"
        assert scenario["attention-config"]["indexer_kv_dtype"] == "int8"
        assert scenario["decode-context-parallel-size"] == (16 if index == 2 else 1)
        transfer = json.loads(argv[argv.index("--kv-transfer-config") + 1])
        if index % 2:
            assert scenario["compilation-config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
            assert not scenario.get("enforce-eager", False)
            assert scenario["additional-config"]["enable_fused_mc2"] == 1
            assert scenario["attention-config"]["hisparse_config"]["eager_host_mirror"] is True
            assert transfer["kv_load_failure_policy"] == "fail"
            children = transfer["kv_connector_extra_config"]["connectors"]
            assert [child["kv_connector"] for child in children] == ["HiSparseConnector", "MooncakeConnectorV2"]
            assert all(child["kv_port"] == 23700 for child in children)
            transfer = children[1]
        else:
            assert transfer["kv_port"] == 23600
        assert transfer["kv_connector_extra_config"] == {
            "transfer_backend": "memfabric", "memfabric_transfer_protocol": "sdma",
        }


def test_a3_device_override_requires_cards_for_effective_tp(tmp_path):
    manifest = tmp_path / "a3.pkl"
    manifest.write_text(
        f'amends "{(DEV / "configs/experiment/manifests/a3/suzhou-hisparse-133-135.pkl").as_uri()}"\n'
        'image_tag = "test-a3"\n'
    )
    result = subprocess.run(
        [sys.executable, "-B", str(ASCEND / "deploy.py"),
         str(manifest),
         "--group", "p-dcp16-d-hisparse", "--devices", "0,1", "--dry-run"],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 1
    assert "TP×PP×PCP（16）的整数倍" in result.stderr
