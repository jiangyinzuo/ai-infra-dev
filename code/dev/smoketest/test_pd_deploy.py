import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[1]
EXPERIMENT = DEV / "multi_machine_pd_experiment"
ASCEND = EXPERIMENT / "vllm-ascend"


def _preview(*options):
    return subprocess.run(
        [sys.executable, "-B", str(ASCEND / "deploy.py"), str(EXPERIMENT / "deployment.yaml"),
         "--group", "p-dcp-d-hisparse", "--dry-run", *options],
        capture_output=True, text=True, timeout=5,
    )


def test_tiny_deployment_uses_selected_cards_for_both_roles(tmp_path):
    preset = json.loads((DEV / "tinyrandom_model/glm-5.3.json").read_text())
    preset["served_model_name"] = "ci-tiny"
    preset["hf_overrides"]["hidden_size"] = 384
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
    assert [json.loads(value)["hidden_size"] for value in values("--hf-overrides")] == [384, 384]
    _, decode = map(json.loads, values("--kv-transfer-config"))
    assert decode["kv_connector"] == "MultiConnector"
    assert values("--quantization") == ["None", "None"]
    assert values("--quantization-config") == ["None", "None"]
    assert values("--model-loader-extra-config") == ["{}", "{}"]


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


def test_dummy_process_reuses_source_config_and_tokenizer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    from deploy import load_deployment, services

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
args, _ = parser.parse_known_args()
print(json.dumps({
    'verb': args.verb,
    'model': str(args.model),
    'files': sorted(path.name for path in args.model.iterdir()),
    'config': json.loads((args.model / 'config.json').read_bytes()),
    'generation': json.loads((args.model / 'generation_config.json').read_bytes()),
    'tokenizer': args.tokenizer,
    'load_format': args.load_format,
}))
''')
    cli.chmod(0o755)
    config = load_deployment(EXPERIMENT / "deployment.yaml")
    del config["setup"]
    config["prefill"]["model"] = str(source)
    group = "p-dcp-d-hisparse"
    config["groups"][group]["prefill"]["executable"] = str(cli)
    prefill, _, _ = services(
        config, group, EXPERIMENT, tiny_random=DEV / "tinyrandom_model/glm-5.3.json", dry_run=True,
    )
    command = [
        sys.executable, "-B", str(EXPERIMENT / "remote_process.py"), "", "", "", "",
        " ".join(prefill.temp_dirs), *prefill.command,
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        process.wait(timeout=5)
        output, error = process.communicate()
    assert process.returncode == 0, error.decode()
    observed = json.loads(output)
    assert observed["verb"] == "serve" and observed["load_format"] == "dummy"
    assert observed["files"] == ["config.json", "generation_config.json"]
    assert observed["config"] == {"model_type": "glm_moe_dsa"}
    assert observed["generation"] == {"temperature": 0.5}
    assert observed["tokenizer"] == str(source)
    assert not Path(observed["model"]).exists()


def test_experiment_preview_uses_workspace_worktrees():
    result = subprocess.run(
        [sys.executable, "-B", str(DEV / "__main__.py"), "multi-machine-pd-experiment", "--dry-run"],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "1. p-dcp-d" in result.stdout and "2. p-dcp-d-hisparse" in result.stdout
    assert "vllm-ascend-workspace/vllm-ascend-pd-baseline/" in result.stdout
    assert "vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/" in result.stdout
    assert "vllm-ascend-worktrees" not in result.stdout


def test_experiment_help_has_no_coordinator_option():
    result = subprocess.run(
        [sys.executable, "-B", str(DEV / "__main__.py"), "multi-machine-pd-experiment", "--help"],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0
    assert "--window-start" in result.stdout and "--window-end" in result.stdout
    assert "coordinator" not in result.stdout
