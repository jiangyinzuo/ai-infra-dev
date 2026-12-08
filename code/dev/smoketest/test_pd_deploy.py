import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from threading import Event
from time import monotonic

import pytest

DEV = Path(__file__).resolve().parents[1]
EXPERIMENT = DEV / "experiment"
ASCEND = EXPERIMENT / "vllm-ascend"
A5_MANIFEST = EXPERIMENT / "deployment-a5-128-129.pkl"
PERF_MANIFEST = EXPERIMENT / "deployment-a5-perf-128-129.pkl"
GPQA_SOURCE = Path("ais_bench/datasets/gpqa/gpqa_diamond.csv")


def _preview(*options):
    return subprocess.run(
        [sys.executable, "-B", str(ASCEND / "deploy.py"), str(A5_MANIFEST),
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
    result = _preview("--tiny-random", str(path), "--devices", "2,3:6,7")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)

    def values(flag):
        return [value for key, value in zip(argv, argv[1:]) if key == flag]

    assert [arg for arg in argv if arg.startswith("ASCEND_RT_VISIBLE_DEVICES=")] == [
        "ASCEND_RT_VISIBLE_DEVICES=2,3", "ASCEND_RT_VISIBLE_DEVICES=6,7",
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


def test_tiny_hidevlab_recipe_survives_snapshot(tmp_path, monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(ASCEND))
    from deploy import services
    from experiment.deployment import load_deployment, load_snapshot
    from experiment.orchestration.snapshot import freeze

    path = EXPERIMENT / "deployment-a5-tiny-glm53-hidevlab-3-51-4-52.pkl"
    config = load_deployment(path)
    group = "tiny-glm53-pd"
    for role, address in (("prefill", "192.0.2.20"), ("decode", "192.0.2.21")):
        config[role].update(home=f"/home/{role}", address=address)
    snapshot = tmp_path / "ai-infra-dev"
    freeze(snapshot, config, EXPERIMENT)
    (tmp_path / "deployment.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "prepared.json").write_text(json.dumps({
        "runtime_layout": 1,
        "prepared_groups": [group],
        "revisions": {config["vllm_ascend_worktree"]: "a" * 40},
        "script_snapshot": {"remote": {role: f"/frozen/{role}/ai-infra-dev" for role in ("prefill", "decode")}},
    }))
    result = subprocess.run(
        [sys.executable, "-B", str(snapshot / "code/dev"), "experiment", "run", "--prepared", str(tmp_path), "--dry-run"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    argv = shlex.split(result.stdout)

    def values(flag):
        return [value for key, value in zip(argv, argv[1:]) if key == flag]

    assert "hidevlab-3-51/" in result.stdout and "hidevlab-4-52/" in result.stdout
    plan = services(load_snapshot(tmp_path / "deployment.yaml"), group, tmp_path, dry_run=True)
    assert [service.environment["ASCEND_RT_VISIBLE_DEVICES"] for service in plan] == ["0", "0", ""]
    assert all(yaml.safe_load(Path(service.config_file).read_bytes())["tensor-parallel-size"] == 1 for service in plan[:2])
    assert values("--load-format") == ["dummy", "dummy"]
    assert values("--served-model-name") == ["tiny-glm-5.3", "tiny-glm-5.3"]
    assert [json.loads(value)["kv_role"] for value in values("--kv-transfer-config")] == ["kv_producer", "kv_consumer"]
    assert "http://192.0.2.21:18300" in result.stdout
    assert "Step " not in result.stdout and "MemCache MetaService" not in result.stdout


def test_devices_override_without_switching_to_dummy():
    result = _preview("--devices", "0,2,3,5")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)
    assert argv.count("ASCEND_RT_VISIBLE_DEVICES=0,2,3,5") == 2
    assert [value for key, value in zip(argv, argv[1:]) if key == "--data-parallel-size"] == ["2", "2"]
    assert argv.count("serve") == 2
    assert "--load-format" not in argv


@pytest.mark.parametrize("devices", ["0", "1,1", "0,1:"])
def test_deployment_rejects_invalid_device_lists(devices):
    result = _preview("--devices", devices)
    assert result.returncode != 0
    assert "--devices" in result.stderr


def test_deployment_preview_uses_pkl_role_override(tmp_path, monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(ASCEND))
    from deploy import load_deployment, services

    manifest = tmp_path / "custom deployment.pkl"
    manifest.write_text(f'''amends "{A5_MANIFEST.as_uri()}"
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
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment

    groups = load_deployment(PERF_MANIFEST)["groups"]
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
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment

    groups = load_deployment(PERF_MANIFEST)["groups"]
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
    from experiment.deployment import load_deployment
    from experiment.vllm_serve_config_validate import (
        validate_vllm_serve_group,
    )

    group = load_deployment(PERF_MANIFEST)["groups"]["dcp-4"]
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
    from deploy import load_deployment, services

    config = load_deployment(PERF_MANIFEST)
    plan = services(
        config, "kvoffload", PERF_MANIFEST.parent,
        devices={"prefill": [0, 1], "decode": [0, 1]}, dry_run=True,
    )
    assert Path(plan[2].command[1]).name == "load_balance_proxy_layerwise_server_example.py"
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
    from deploy import load_deployment, services
    from experiment import remote_process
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
    config = load_deployment(A5_MANIFEST)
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
    root = EXPERIMENT.parents[2]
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


@pytest.mark.parametrize("manifest", [A5_MANIFEST.name, "deployment-126-127.pkl"])
def test_experiment_preview_shares_worktree_but_keeps_group_configs(manifest):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "run", "--dry-run",
         "--config", str(EXPERIMENT / manifest)],
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "1. p-dcp-d" in result.stdout and "2. p-dcp-d-hisparse" in result.stdout
    workspace = "~/ai-infra-dev/code/vllm-ascend-workspace"
    assert result.stdout.count(f"{workspace}/vllm-ascend-p-dcp-d-hisparse-v2/") == 2
    for group in ("p-dcp-d", "p-dcp-d-hisparse"):
        for role in ("prefill", "decode"):
            assert f"<generated>/{group}-{role}.yaml" in result.stdout
    assert result.stdout.count("runtime-<HEAD前12位>/bin/python") == 4
    assert "--prefiller-hosts '<prefill IPv4 on auto-detected data interface>'" in result.stdout
    assert "--host-ip '<decode IPv4 on auto-detected data interface>'" in result.stdout


def test_deployment_amends_nested_defaults_and_can_replace_lists(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment

    intermediate = tmp_path / "site" / "a5.pkl"
    intermediate.parent.mkdir()
    intermediate.write_text(f'''amends "{A5_MANIFEST.as_uri()}"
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
    from experiment.deployment import load_deployment

    leaf = tmp_path / "deployment.pkl"
    leaf.write_text('amends "base.pkl"\n')
    (tmp_path / "base.pkl").write_text('amends "alias.pkl"\n')
    (tmp_path / "alias.pkl").symlink_to(leaf)

    with pytest.raises(ValueError, match="Pkl 求值失败"):
        load_deployment(leaf)


@pytest.mark.parametrize("extension", ["yaml", "py"])
def test_prepare_rejects_legacy_authored_formats(tmp_path, extension):
    manifest = tmp_path / f"deployment.{extension}"
    manifest.write_text("{}")
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "prepare",
         "--config", str(manifest), "--dry-run"], capture_output=True, text=True, timeout=5, check=False,
    )
    assert result.returncode == 2 and "部署清单须为 .pkl" in result.stderr


def test_prepare_explains_missing_pkl_before_provisioning(tmp_path):
    output = tmp_path / "ai-infra-dev-runtime-data"
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "prepare"],
        env={**os.environ, "HOME": str(tmp_path), "PATH": str(tmp_path)}, capture_output=True, text=True, timeout=5, check=False,
    )
    assert result.returncode == 2 and "控制端 PATH 中未找到 pkl" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("name", ["../other", "/tmp/worktree", "nested/worktree", ".git"])
def test_deployment_rejects_nonleaf_worktree_paths(tmp_path, monkeypatch, name):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment

    manifest = tmp_path / "deployment.pkl"
    manifest.write_text(f'amends "{A5_MANIFEST.as_uri()}"\ngroups {{ ["p-dcp-d"] {{ vllm_ascend_worktree = {json.dumps(name)} }} }}\n')
    with pytest.raises(ValueError, match="vllm_ascend_worktree"):
        load_deployment(manifest)


@pytest.mark.parametrize(("overrides", "field"), [
    ('decode { port = "18200" }', 'port'),
    ('decode { port = 65536 }', 'port'),
    ('prefill { devices = new { 0; 0 } }', 'devices'),
    ('image_tag = null', 'image_tag'),
    ('decode { image_tag = " " }', 'image_tag'),
    ('decode { image_url = "quay.io/ascend/vllm-ascend:bundled-tag" }', 'image_url'),
    ('decode { image_pull_min_free_bytes = 0 }', 'image_pull_min_free_bytes'),
    ('prefill { native_artifacts_dir = "relative" }', 'native_artifacts_dir'),
    ('prefill { repo_dir = "~/old-deploy" }', 'repo_dir'),
    ('parallel_start = "false"', 'parallel_start'),
    ('prefill { address = "127.0.0.1" }', '必须可供 P/D 节点互访'),
    ('proxy { port = 18200 }', 'Proxy 与 D 共用容器'),
    ('server { host = "single"; container = "test"; model = "/weights"; devices { 0 }; port = 10000 }',
     '部署须指定 server，或同时指定 prefill、decode 和 proxy'),
    ('proxy = null', '部署须指定 server，或同时指定 prefill、decode 和 proxy'),
    ('prefill { rpc_port = null }', 'prefill 缺少 rpc_port'),
    ('groups { ["p-dcp-d"] { decode = null } }', '服务配置必须与部署角色一致'),
    ('groups { ["p-dcp-d"] { server { `tensor-parallel-size` = 8 } } }', '服务配置必须与部署角色一致'),
    ('prefill { env { ["HCCL_SOCKET_IFNAME"] = "" } }', 'prefill 请设置单一网卡名'),
    ('vllm_worktree = "../core"', 'vllm_worktree'),
    ('vllm_worktree = "vllm-ascend-p-dcp-d-hisparse-v2"', 'vllm_worktree 需要与 vllm_ascend_worktree 分别指定不同目录'),
    ('groups { ["p-dcp-d"] { prefill { `decode-context-parallel-size` = 3 } } }', '必须能被 DCP=3 整除'),
    ('prefill { model = read("env:HOME").text }', 'resource allowlist'),
])
def test_invalid_manifest_is_rejected_before_remote_setup(tmp_path, monkeypatch, capsys, overrides, field):
    import argparse

    monkeypatch.syspath_prepend(str(DEV))
    from experiment.orchestration import host_prepare, run

    def forbid_remote(*args, **kwargs):
        pytest.fail("清单无效时不应准备远端宿主机")

    monkeypatch.setattr(host_prepare, "prepare_hosts", forbid_remote)
    manifest = tmp_path / "deployment.pkl"
    manifest.write_text(f'amends "{A5_MANIFEST.as_uri()}"\n{overrides}\n')
    monkeypatch.setenv("HOME", str(tmp_path))
    output = tmp_path / "ai-infra-dev-runtime-data"
    parser = argparse.ArgumentParser()
    run.add_arguments(parser)
    args = parser.parse_args(["prepare", "--config", str(manifest)])
    with pytest.raises(SystemExit) as error:
        run.execute(args, parser)
    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert str(manifest) in diagnostic and field in diagnostic
    assert not output.exists()


def test_worktree_head_selects_runtime_and_detects_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = deploy.load_deployment(A5_MANIFEST)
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

    config = deploy.load_deployment(A5_MANIFEST)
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

    config = deploy.load_deployment(A5_MANIFEST)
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


def test_historical_prepared_controller_receives_its_native_output_option(tmp_path):
    prepared = tmp_path / "old snapshot"
    dev = prepared / "ai-infra-dev/code/dev"
    (dev / "experiment").mkdir(parents=True)
    (prepared / "prepared.json").write_text(json.dumps({
        "script_snapshot": {"remote": {"server": "/frozen/server"}}, "prepared_groups": ["single"], "revisions": {},
    }))
    (prepared / "deployment.yaml").write_text('runtime_dir: "~/runtime data"\n')
    # The frozen CLI runs in another interpreter and still requires its historical arguments.
    (dev / "__main__.py").write_text(
        'import argparse\nfrom pathlib import Path\n'
        'p = argparse.ArgumentParser()\np.add_argument("resource")\np.add_argument("action")\n'
        'p.add_argument("--prepared", required=True)\np.add_argument("--output", type=Path, required=True)\n'
        'p.add_argument("--step", required=True)\na = p.parse_args()\n'
        'a.output.mkdir(parents=True)\n(a.output / "resumed-stage").write_text(a.step)\n'
    )
    cmd = [sys.executable, str(DEV), "experiment", "run", "--prepared", str(prepared), "--step", "2"]
    subprocess.run(cmd, env={**os.environ, "HOME": str(tmp_path)}, check=True, timeout=10)
    result, = (tmp_path / "runtime data/runs").glob("*/resumed-stage")
    assert result.read_text() == "2"


def test_experiment_help_distinguishes_orchestration_and_native_reuse():
    result = subprocess.run(
        [sys.executable, "-B", str(DEV / "__main__.py"), "experiment", "run", "--help"],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0
    orchestration, native = result.stdout.split("\nAISBench 原生参数\n", 1)
    assert "实验编排参数:" in orchestration
    assert "--stage" in orchestration and "--reuse RUN_DIR" in orchestration
    assert "--output" not in orchestration
    assert "--reuse TIMESTAMP" in native and "--work-dir" in native
    assert "--dry-run" in native and "<stage>.log" in native
    assert "--window-start" not in result.stdout and "--window-end" not in result.stdout
    assert "coordinator" not in result.stdout


@pytest.mark.parametrize("options", [[], ["experiment"], ["experiment", "prepare"]])
def test_cli_help_links_to_pkl_without_requiring_it(tmp_path, options):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), *options, "-h"],
        env={**os.environ, "PATH": str(tmp_path)}, capture_output=True, text=True, timeout=5, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Pkl CLI" in result.stdout and "https://pkl-lang.org/" in result.stdout


@pytest.mark.parametrize(("options", "diagnostic"), [
    ([], "{run,prepare,return-time,status}"), (["--dry-run"], "{run,prepare,return-time,status}"),
    (["prepare", "--stage", "accuracy"], "--stage accuracy"),
    (["prepare", "--output", "/tmp/old"], "--output"),
    (["run", "--output", "/tmp/old"], "--output"),
    (["return-time", "--output", "/tmp/old"], "--output"),
])
def test_experiment_requires_an_explicit_action_and_rejects_mixed_options(options, diagnostic):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", *options],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2, result.stderr
    assert diagnostic in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(("step", "expected"), [(1, range(1, 15)), (6, range(6, 15)), (8, range(8, 15)), (14, [14])])
def test_experiment_preview_starts_at_requested_measurement(step, expected):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "run", "--dry-run", "--step", str(step)],
        capture_output=True, text=True, timeout=8,
    )
    assert result.returncode == 0, result.stderr
    rows = [line.split(maxsplit=3) for line in result.stdout.splitlines() if line.startswith("  Step ")]
    assert [int(row[1]) for row in rows] == list(expected)
    labels = ["perf-c01", "perf-c08", "perf-c16", "perf-c32", "perf-c48", "perf-c64", "accuracy"]
    assert [row[2] for row in rows] == [f"[{labels[(n - 1) % len(labels)]}]" for n in expected]


@pytest.mark.parametrize("step", [0, 15])
def test_experiment_rejects_step_outside_measurement_plan(step):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "run", "--dry-run", "--step", str(step)],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2
    assert "--step 必须在 1 到 14 之间" in result.stderr


@pytest.mark.parametrize("outcome", ["complete", "missing-inputs", "deadline", "empty-plan", "serve-only", "startup-only"])
def test_resume_checks_each_group_before_running_its_measurements(tmp_path, monkeypatch, capsys, outcome):
    from contextlib import contextmanager
    from datetime import datetime, timedelta, timezone

    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.setenv("OBSERVABILITY_STATE_DIR", str(tmp_path / "observability"))
    from experiment import remote_process
    from experiment.deployment import load_deployment, load_snapshot
    from experiment.orchestration import benchmark, run, systemd_source
    from experiment.orchestration import snapshot as freezing
    from experiment.orchestration.deadline import return_time

    unit = {"unit": "example.service", "scope": "user", "invocation_id": "a" * 32}
    monkeypatch.setattr(systemd_source, "launching_service", lambda: unit if outcome == "complete" else None)

    events = []
    discovered = {"lianqiuhu-a5-128": "192.0.2.10", "lianqiuhu-a5-129": "192.0.2.11"}
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    root = prepared / "ai-infra-dev"
    config = load_deployment(A5_MANIFEST)
    config["runtime_dir"] = str(tmp_path / "experiment data")
    monkeypatch.setattr(run, "new_id", lambda: "test-run")
    output = Path(config["runtime_dir"]) / "runs/test-run"
    original_task = tmp_path / "external perf.py"
    original_task.write_text("# frozen performance task\n")
    for task in config["benchmark"]["tasks"]:
        if task["name"] == "perf":
            task["config"] = str(original_task)
    if outcome == "empty-plan":
        config["benchmark"]["tasks"] = []
    for role in ("prefill", "decode"):
        config[role].update(address=discovered[config[role]["host"]], home=str(tmp_path))
    commit = "a" * 40
    remote_p, remote_d = (tmp_path / role / "ai-infra-dev" for role in ("prefill", "decode"))
    frozen_files = freezing.freeze(root, config, EXPERIMENT)
    if outcome != "empty-plan":
        config["benchmark"]["gpqa_inputs"] = {"accuracy": str(tmp_path / "cache" / GPQA_SOURCE)}
    (prepared / "deployment.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (prepared / "prepared.json").write_text(json.dumps({
        "ai_infra_dev_commit": "frozen-driver", "prepared_groups": list(config["groups"]),
        "revisions": {config["vllm_ascend_worktree"]: commit},
        "core_revisions": {},
        "script_snapshot": {"remote": {"prefill": str(remote_p), "decode": str(remote_d)}},
    }))
    monkeypatch.setattr(run, "_enter_snapshot", lambda *_: None)
    frozen_pd = root / freezing.EXPERIMENT_DIR

    @contextmanager
    def hold(command, *, check):
        check()
        group = command[command.index("--group") + 1]
        assert Path(command[3]).is_relative_to(frozen_pd)
        assert command[command.index("--expected-commit") + 1] == commit
        snapshot = load_snapshot(Path(command[4]))
        assert [snapshot[role]["address"] for role in ("prefill", "decode")] == list(discovered.values())
        assert (output / ".active-group").resolve() == output / group
        events.append(("check", group))
        if outcome == "startup-only":
            assert "--require-fresh-start" in command
        if outcome in {"serve-only", "empty-plan"}:
            return_time(output, datetime.now(timezone.utc) + timedelta(minutes=1))
        try:
            yield group
        finally:
            original_task.unlink(missing_ok=True)
            events.append(("release", group))

    def run_group(command, *, active, check):
        check()
        step = int(command[command.index("--step") + 1])
        assert Path(command[3]).is_relative_to(frozen_pd)
        monkeypatch.setattr(sys, "argv", command[3:])
        assert step == 6
        if outcome == "deadline":
            return_time(output, datetime.now(timezone.utc) + timedelta(minutes=1))
            check()
        return benchmark.main()

    def run_measurement(_host, _container, command, log, *, checkout, config_file, **_kwargs):
        assert checkout == remote_d
        rel = config_file.relative_to(root)
        assert rel in frozen_files
        if log.stem.startswith("perf"):
            assert config_file.read_text() == "# frozen performance task\n"
        assert command[command.index("--host-ip") + 1] == discovered["lianqiuhu-a5-129"]
        events.append((log.parent.name, log.stem))
        return 0

    monkeypatch.setattr(remote_process, "hold_script", hold)
    monkeypatch.setattr(remote_process, "run_script", run_group)

    def check_inputs(_config, local_snapshot, checkout, keys):
        assert local_snapshot == root and checkout == remote_d
        events.append(("inputs", keys))
        if outcome == "missing-inputs":
            raise RuntimeError("GPQA input is missing")
        return {"accuracy": str(tmp_path / "cache" / GPQA_SOURCE)}

    monkeypatch.setattr(benchmark, "check_inputs", check_inputs)
    monkeypatch.setattr(benchmark, "_run", run_measurement)
    monkeypatch.setattr(benchmark, "_prepare_accuracy", lambda *args: None)
    archive_groups = []

    def run_archive(command, **kwargs):
        assert Path(command[3]).is_relative_to(frozen_pd) and command[5] == "archive"
        archive_groups.append(command[command.index("--group") + 1])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run.subprocess, "run", run_archive)
    monkeypatch.setattr(run.signal, "signal", lambda *_: None)
    import argparse

    parser = argparse.ArgumentParser()
    run.add_arguments(parser)
    if outcome == "startup-only":
        args = parser.parse_args(["run", "--prepared", str(prepared), "--startup-only"])
        assert run.execute(args, parser) == 0
        assert events == [(action, group) for group in config["groups"] for action in ("check", "release")]
        assert not archive_groups and not (output / "aisbench-performance-summary.csv").exists()
        first_record = (output / "run-source.json").read_bytes()
        monkeypatch.setattr(run, "new_id", lambda: "second-run")
        output = output.with_name("second-run")
        assert run.execute(args, parser) == 0
        assert (output / "run-id").read_text().strip() == "second-run"
        assert (output.with_name("test-run") / "run-source.json").read_bytes() == first_record
        return
    if outcome in {"serve-only", "empty-plan"}:
        args = parser.parse_args(["run", "--prepared", str(prepared), "--group", "p-dcp-d",
                                  *(["--serve-only"] if outcome == "serve-only" else [])])
        assert run.execute(args, parser) == 124
        assert events == [("check", "p-dcp-d"), ("release", "p-dcp-d")]
        assert not archive_groups and not (output / "aisbench-performance-summary.csv").exists()
        assert load_snapshot(output / "deployment.yaml")["benchmark"]["tasks"] == []
        return
    args = parser.parse_args(["run", "--prepared", str(prepared), "--step", "6"])
    input_check = ("inputs", {"perf-c01", "perf-c08", "perf-c16", "perf-c32", "perf-c48", "perf-c64", "accuracy"})
    if outcome == "missing-inputs":
        with pytest.raises(RuntimeError, match="GPQA input is missing"):
            run.execute(args, parser)
        assert events == [input_check]
        assert not archive_groups
        return
    if outcome == "deadline":
        assert run.execute(args, parser) == 124
        assert events == [input_check, ("check", "p-dcp-d"), ("release", "p-dcp-d")]
        assert archive_groups == ["p-dcp-d"]
        assert json.loads((output / "return-time.json").read_bytes())["status"] == "stopped"
        return
    assert run.execute(args, parser) == 0
    run_id = (output / "run-id").read_text().strip()
    assert (tmp_path / "observability" / "runs" / run_id).resolve() == output
    assert not (output / ".active-group").is_symlink()
    stdout = capsys.readouterr().out
    headings = [line.split("】")[0] for line in stdout.splitlines() if line.startswith("【run")]
    assert headings == ["【run · 使用已固化的实验目录", "【run 1/4",
                        *["【run 2/4", "【run 3/4", "【run 4/4"] * 2, "【run 完成"]

    snapshot = yaml.safe_load((output / "deployment.yaml").read_bytes())
    assert snapshot["prefill"]["port"] == 18100
    assert snapshot["env"]["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    source = json.loads((output / "run-source.json").read_bytes())
    assert source["ai_infra_dev_commit"] == "frozen-driver"
    assert source["prepared_dir"] == str(prepared)
    assert source["systemd"] == unit
    base, experiment = "p-dcp-d", "p-dcp-d-hisparse"
    assert archive_groups == [base, experiment]
    assert events == [
        input_check,
        ("check", base), (base, "perf-c64"), (base, "accuracy"), ("release", base),
        ("check", experiment), *[(experiment, f"perf-c{n:02}") for n in (1, 8, 16, 32, 48, 64)],
        (experiment, "accuracy"), ("release", experiment),
    ]


@pytest.mark.parametrize("explicit_core", [False, True])
def test_prepared_preview_uses_frozen_cli_when_original_task_is_gone(tmp_path, monkeypatch, explicit_core):
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment
    from experiment.orchestration.snapshot import freeze

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    config = load_deployment(A5_MANIFEST)
    group = "p-dcp-d-hisparse"
    if explicit_core:
        config["groups"][group]["vllm_worktree"] = "core-dev"
    task = tmp_path / "external-task.py"
    task.write_text("# frozen task\n")
    next(t for t in config["benchmark"]["tasks"] if t["name"] == "accuracy")["config"] = str(task)
    for role, address in (("prefill", "192.0.2.20"), ("decode", "192.0.2.21")):
        config[role].update(home=f"/original-home/{role}", address=address)
    freeze(prepared / "ai-infra-dev", config, EXPERIMENT)
    (prepared / "deployment.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    task.unlink()
    command = [sys.executable, "-B", str(DEV), "experiment", "run", "--dry-run",
               "--prepared", str(prepared), "--stage", "accuracy"]
    missing = subprocess.run(command, check=False, text=True, capture_output=True, timeout=8)
    assert missing.returncode == 2 and "未找到有效的 prepare 就绪记录" in missing.stderr
    commit = "a" * 40
    name = config["vllm_ascend_worktree"]
    roots = {role: f"/frozen/{role}/ai-infra-dev" for role in ("prefill", "decode")}
    (prepared / "prepared.json").write_text(json.dumps({
        "prepared_groups": [group], "revisions": {name: commit},
        "core_revisions": {"core-dev": "b" * 40} if explicit_core else {},
        "script_snapshot": {"remote": roots},
    }))
    result = subprocess.run(command, check=False, text=True, capture_output=True, timeout=8,
                            env={**os.environ, "PATH": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    assert "使用已固化的实验目录" in result.stdout
    for role, root in roots.items():
        assert f"vLLM-Ascend：{root}/code/vllm-ascend-workspace/{name}" in result.stdout
        runtime = f"core/core-dev/runtime-{commit[:12]}-core-{'b' * 12}" if explicit_core else f"runtime-{commit[:12]}"
        assert f"Python：/frozen/{role}/runtimes/{name}/{runtime}/bin/python" in result.stdout
    assert "/frozen/decode/ai-infra-dev/run-configs/" in result.stdout
    assert "/original-home/decode/ai-infra-dev-runtime-data/glm53-hisparse-pd/results/" in result.stdout
    for role in roots:
        assert f"/original-home/{role}/ai-infra-dev/" not in result.stdout
    assert [row.split()[1] for row in result.stdout.splitlines() if row.startswith("  Step ")] == ["14"]


def test_deployment_reuses_matching_roles_and_refuses_unknown_listener(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = deploy.load_deployment(A5_MANIFEST)
    plan = deploy.services(config, "p-dcp-d", EXPERIMENT, dry_run=True)
    events = []
    occupied = {"prefill": deploy._service_id(plan[0]), "decode": "occupied"}
    (tmp_path / "prefill.log").write_text("Loading weights took 999.00 seconds\n")

    def control(service, action, identity):
        events.append((action, service.role))
        return occupied.get(service.role, "free")

    def launch(_host, _container, _command, log, **_kwargs):
        events.append(("launch", log.stem))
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
            ("launch", "proxy"), ("health", "proxy"),
        ]
        startup = json.loads((tmp_path / "startup.json").read_text())
        assert startup["status"] == "ready"
        assert startup["parallel_start"] is False
        prefill = startup["services"]["prefill"]
        decode = startup["services"]["decode"]
        proxy = startup["services"]["proxy"]
        assert prefill["reused"] is True
        assert prefill["launch_to_ready_seconds"] is None
        assert prefill["log"] is None and not prefill["load_samples"]
        assert prefill["ready_offset_seconds"] <= decode["launch_offset_seconds"]
        assert decode["launch_to_ready_seconds"] >= 0
        assert decode["ready_offset_seconds"] <= proxy["launch_offset_seconds"]
        assert proxy["ready_offset_seconds"] <= startup["elapsed_seconds"]
    assert events[-3:] == [("stop", "proxy"), ("stop", "decode"), ("stop", "prefill")]


@pytest.mark.parametrize("health", ["OK", "Warning", "Critical"])
@pytest.mark.parametrize("busy", [False, True])
def test_deployment_checks_processes_without_rejecting_health_or_utilization(monkeypatch, capsys, health, busy):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    service = SimpleNamespace(role="decode", host="test-host", environment={"ASCEND_RT_VISIBLE_DEVICES": "1"})
    table = "\n".join((
        "| NPU ID | Name | Health | NPU Util(%) |",
        f"| 1 | Ascend950DT | {health} | - |",
        "|   | NA | 0 | 0 | 37 0 / 0 5000 / 98304 |",
        "| NPU ID | Process id | Process name |",
        "| 1 | 46428 | Worker |" if busy else "",
    ))
    monkeypatch.setattr(deploy.subprocess, "check_output", lambda *_args, **_kwargs: table)
    if busy:
        with pytest.raises(RuntimeError, match="decode test-host.*目标 NPU 不可用"):
            deploy._check_devices(service)
    else:
        deploy._check_devices(service)
        assert f"Runtime=1 NPU=1 Processes=0 Health={health}" in capsys.readouterr().out


@pytest.mark.parametrize("fail_role", [None, "prefill", "decode", "busy-decode"])
def test_parallel_deployment_launches_both_backends_before_probing(tmp_path, monkeypatch, fail_role):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    class Process:
        def __init__(self, role):
            self.role = role

        def poll(self):
            return 1 if self.role == fail_role else None

    config = deploy.load_deployment(EXPERIMENT / "deployment-126-127.pkl")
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

    def check_devices(service, **kwargs):
        events.append(("npu", service.role))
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
        assert events == [("npu", "prefill"), ("npu", "decode")]
        startup = json.loads((tmp_path / "startup.json").read_text())
        assert startup["status"] == "failed"
        assert startup["services"]["decode"]["launch_offset_seconds"] is None
    elif fail_role is not None:
        with pytest.raises(RuntimeError, match=rf"{fail_role} 已退出"):
            with deploy.running_services(plan, tmp_path, parallel_start=True):
                pytest.fail("服务退出后不能开始测评")
        assert events == [("npu", "prefill"), ("npu", "decode"), ("launch", "prefill"),
                          ("launch", "decode"), ("stop", "decode"), ("stop", "prefill")]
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
            assert events[:4] == [
                ("npu", "prefill"), ("npu", "decode"),
                ("launch", "prefill"), ("launch", "decode"),
            ]
            assert set(events[4:6]) == {("health", f"{service.url}/health") for service in plan[:2]}
            assert events[6:] == [
                ("launch", "proxy"), ("health", f"{plan[2].url}/healthcheck"),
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

    service = SimpleNamespace(role="prefill", url="http://192.0.2.10:18100")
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


@pytest.mark.parametrize(("stage", "step", "group"), [
    ("accuracy", 14, "p-dcp-d-hisparse"), ("perf-c64", 6, "p-dcp-d"),
])
def test_experiment_preview_selects_one_named_measurement(stage, step, group):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "run", "--dry-run",
         "--group", group, "--stage", stage],
        capture_output=True, text=True, timeout=8,
    )
    assert result.returncode == 0, result.stderr
    rows = [line for line in result.stdout.splitlines() if line.startswith("  Step ")]
    assert len(rows) == 1 and rows[0].startswith(f"  Step {step} [{stage}]")


@pytest.mark.parametrize("options", [
    ["--stage", "unknown"], ["--stage", "accuracy", "--step", "1"],
    ["--stage", "accuracy", "--reuse", "previous"],
])
def test_experiment_rejects_invalid_stage_selection(options):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "run", "--dry-run", *options],
        capture_output=True, text=True, timeout=8,
    )
    assert result.returncode == 2
    assert "Step " not in result.stdout


def test_gpqa_resume_rejects_native_reuse_collision(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.orchestration import benchmark

    config = benchmark.load_deployment(A5_MANIFEST)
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
    from experiment.deployment import load_deployment
    from experiment.orchestration import benchmark

    config = load_deployment(A5_MANIFEST)
    config["decode"]["home"] = str(tmp_path)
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
    task.update(name="selected", config=f"ai-infra-dev/{filename}")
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
    local_snapshot = tmp_path / "prepared/ai-infra-dev"
    checkout = tmp_path / "decode/ai-infra-dev"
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
    source = f"datasets = {datasets!r}\nmodels = [{{'abbr': 'model'}}]\n"
    if mode == "perf":
        source += (
            "prepare_from_tokenizer = True\n"
            "def prepare(source, output):\n"
            "    output.write_text((source / 'question.jsonl').read_text())\n"
        )
        if selection == "broken-generator":
            source += "    raise ValueError('generator failed after writing')\n"
    (checkout / filename).write_text(source)
    if prepare_inputs:
        package = checkout / "code/dev/aisbench"
        package.mkdir(parents=True)
        (package / "prepare.py").symlink_to(DEV / "aisbench/prepare.py")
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
            benchmark.check_inputs(config, local_snapshot, checkout, keys, prepare=prepare_inputs)
    else:
        expected = {"accuracy-selected": str(dataset)} if mode == "accuracy" and full else {}
        assert benchmark.check_inputs(config, local_snapshot, checkout, keys, prepare=prepare_inputs) == expected
        if generated:
            assert dataset.read_text() == synthetic_text
            assert benchmark.check_inputs(config, local_snapshot, checkout, keys, prepare=True) == expected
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
    from aisbench.plan import stages
    from experiment.deployment import load_deployment
    from experiment.orchestration import benchmark

    config = load_deployment(A5_MANIFEST)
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
    manifest = tmp_path / "deployment.yaml"
    group = "p-dcp-d-hisparse"
    artifacts = benchmark.dataset_cache(config, tmp_path).parent
    dataset = artifacts / "aisbench-inputs" / GPQA_SOURCE
    config["benchmark"]["gpqa_inputs"] = {label: str(dataset)}
    manifest.write_text(yaml.safe_dump(config, sort_keys=False))
    dataset.parent.mkdir(parents=True)
    with dataset.open("w", newline="") as file:
        csv.writer(file).writerows([[""] * 7 + [f"Question {i}", "right", "wrong1", "wrong2", "wrong3"] for i in range(2)])
    questions = benchmark.gpqa_questions(dataset.read_bytes())
    rows = [{"id": index, "data_abbr": "GPQA_diamond", "uuid": str(index), "success": True,
             "origin_prompt": [{"prompt": question}], "prediction": f"Answer: {gold}", "gold": gold}
            for index, (question, gold) in enumerate(questions)]
    previous, logs = tmp_path / "old group", artifacts / "runs/next" / group
    for output in (previous, logs):
        output.mkdir(parents=True)
        launch = [{"command": ["vllm", "serve", config[role]["model"]], "commit": "a" * 40}
                  for role in ("prefill", "decode")]
        (output / "launch.json").write_text(json.dumps(launch))
        for name in ("prefill.yaml", "decode.yaml"):
            (output / name).write_text("same config")
    (previous / f"{label}.py").write_bytes((EXPERIMENT / task["config"]).read_bytes())

    stage = next(stage for stage in stages(config["benchmark"]) if stage.id == label)
    model = {"served": config["served_model"], "tokenizer": config["decode"]["model"],
             **{role: config[role]["model"] for role in ("prefill", "decode")}}
    (previous / stage.input_file).write_text(json.dumps({
        "model": model, "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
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
    work = artifacts / "results" / "next" / group / label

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
    invocation += ["--config-dir", str(EXPERIMENT)]
    if successes:
        invocation += ["--reuse", str(previous)]
    monkeypatch.setattr(sys, "argv", invocation)
    assert benchmark.main() == 0
    assert json.loads((logs / stage.input_file).read_bytes())["aisbench_args"] == task["aisbench_args"]
    assert not (logs / ".active-stage").exists()
    assert benchmark._archive_and_check(config, Path("next") / group, logs) == int(not complete)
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


@pytest.mark.parametrize("target", [5, None])
def test_archive_keeps_named_accuracy_separate_and_checks_request_target(tmp_path, monkeypatch, target):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.orchestration import benchmark

    args = ["--mode", "perf", "--batch-size", "2"]
    if target is not None:
        args.extend(("--num-prompts", str(target)))
    tasks = [{"name": "short", "config": "p.py", "aisbench_args": args},
             *[{"name": name, "config": "a.py", "aisbench_args": ["--mode", "all"]} for name in ("first", "second")],
             {"name": "infer", "config": "a.py", "aisbench_args": ["--mode=infer"]}]
    config = {"benchmark": {"tasks": tasks}, "runtime_dir": str(tmp_path), "decode": {"host": "d", "container": "d"}}
    group = Path("run/group")
    root = tmp_path / "results" / group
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
    assert benchmark._archive_and_check(config, group, tmp_path) == 1
    report = json.loads((tmp_path / "benchmark-results.json").read_bytes())
    assert report["perf-short-c02"] == {"expected": target, "successful": 2, "failed": 0, "complete": target is None}
    assert "accuracy-infer" not in report
    assert report["accuracy-first"] == {"complete": True, "scored": True, "scores": {"model/dataset": {"f1": 0.0}}}
    assert not report["accuracy-second"]["complete"]


def test_a3_deployment_uses_sdma_with_matched_int8_scenarios(monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = deploy.load_deployment(EXPERIMENT / "deployment-suzhou-a3-team1-133-135.pkl")
    a5 = deploy.load_deployment(A5_MANIFEST)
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


def test_a3_device_override_requires_cards_for_effective_tp():
    result = subprocess.run(
        [sys.executable, "-B", str(ASCEND / "deploy.py"),
         str(EXPERIMENT / "deployment-suzhou-a3-team1-133-135.pkl"),
         "--group", "p-dcp16-d-hisparse", "--devices", "0,1", "--dry-run"],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 1
    assert "TP×PP×PCP（16）的整数倍" in result.stderr
