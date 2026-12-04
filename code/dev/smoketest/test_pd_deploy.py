import json
import os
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
    selected = config["groups"][group]
    del selected["worktree"]
    selected["proxy"] = {"command": ["proxy"]}
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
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
    assert result.stdout.count("runtime-<HEAD前12位>/bin/python") == 4


def test_worktree_head_selects_runtime_and_detects_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = deploy.load_deployment(EXPERIMENT / "deployment.yaml")
    p, d = config["prefill"], config["decode"]
    p["home"], d["home"] = "/home/p", "/data/d"
    heads = dict.fromkeys((p["host"], d["host"]), "a" * 40)
    monkeypatch.setattr(deploy, "_remote_revision", lambda node, _: heads[node["host"]])
    group = "p-dcp-d"

    def runtime_commands():
        return [service.command[4] for service in deploy.services(config, group, EXPERIMENT)[:2]]

    assert runtime_commands() == [f"{node['home']}/trace-python-log/glm53-hisparse-pd/runtime-{'a' * 12}/bin/python"
                                  for node in (p, d)]
    heads[p["host"]] = "b" * 40
    with pytest.raises(ValueError, match="P/D 提交不一致"):
        runtime_commands()
    heads[d["host"]] = "b" * 40
    assert all(path.endswith(f"/runtime-{'b' * 12}/bin/python") for path in runtime_commands())


def test_runtime_preflight_failure_preserves_diagnostic_and_blocks_launch(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = deploy.load_deployment(EXPERIMENT / "deployment.yaml")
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
        deploy.deploy(plan, 10, tmp_path)
    assert "missing libcust_opapi.so" in (tmp_path / "decode-preflight.log").read_text()
    launches = json.loads((tmp_path / "launch.json").read_text())
    assert [launch["commit"] for launch in launches[:2]] == [commit, commit]


def test_experiment_help_has_no_coordinator_option():
    result = subprocess.run(
        [sys.executable, "-B", str(DEV / "__main__.py"), "multi-machine-pd-experiment", "--help"],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0
    assert "--window-start" in result.stdout and "--window-end" in result.stdout
    assert "coordinator" not in result.stdout


@pytest.mark.parametrize(("step", "expected"), [(1, range(1, 15)), (6, range(6, 15)), (8, range(8, 15)), (14, [14])])
def test_experiment_preview_starts_at_requested_measurement(step, expected):
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "multi-machine-pd-experiment", "--dry-run", "--step", str(step)],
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
        [sys.executable, "-B", str(DEV), "multi-machine-pd-experiment", "--dry-run", "--step", str(step)],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2
    assert "--step 必须在 1 到 14 之间" in result.stderr


def test_resume_checks_each_group_before_running_its_measurements(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from datetime import datetime, timedelta

    monkeypatch.syspath_prepend(str(DEV))
    from multi_machine_pd_experiment import remote_process
    from multi_machine_pd_experiment.orchestration import benchmark, run

    events = []

    @contextmanager
    def hold(command, *, stop_at):
        group = command[command.index("--group") + 1]
        events.append(("check", group))
        yield group
        events.append(("release", group))

    def run_group(command, *, stop_at, active):
        group, = active
        step = int(command[command.index("--step") + 1])
        monkeypatch.setattr(sys, "argv", command[1:])
        monkeypatch.setattr(benchmark, "container_home", lambda *_a, **_kw: tmp_path)
        assert step == 6
        return benchmark.main()

    def run_measurement(_host, _container, command, log, **_kwargs):
        events.append((log.parent.name, log.stem))
        return 0

    monkeypatch.setattr(remote_process, "hold_script", hold)
    monkeypatch.setattr(remote_process, "run_script", run_group)
    monkeypatch.setattr(benchmark, "_run", run_measurement)
    monkeypatch.setattr(run.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 0))
    monkeypatch.setattr(run.signal, "signal", lambda *_: None)
    import argparse

    parser = argparse.ArgumentParser()
    run.add_arguments(parser)
    now = datetime.now().astimezone()
    args = parser.parse_args([
        "--step", "6", "--window-start", now.isoformat(),
        "--window-end", (now + timedelta(minutes=5)).isoformat(), "--output", str(tmp_path / "logs"),
    ])
    assert run.execute(args, parser) == 0
    base, experiment = "p-dcp-d", "p-dcp-d-hisparse"
    assert events == [
        ("check", base), (base, "perf-c64"), (base, "accuracy"), ("release", base),
        ("check", experiment), *[(experiment, f"perf-c{n:02}") for n in (1, 8, 16, 32, 48, 64)],
        (experiment, "accuracy"), ("release", experiment),
    ]


def test_deployment_reuses_matching_roles_and_refuses_unknown_listener(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy

    config = deploy.load_deployment(EXPERIMENT / "deployment.yaml")
    plan = deploy.services(config, "p-dcp-d", EXPERIMENT, dry_run=True)
    events = []
    occupied = {"prefill": deploy._service_id(plan[0]), "decode": "occupied"}

    def control(service, action, identity):
        events.append((action, service.role))
        return occupied.get(service.role, "free")

    def launch(_host, _container, _command, log, **_kwargs):
        events.append(("launch", log.stem))
        return object()

    monkeypatch.setattr(deploy, "_service_control", control)
    monkeypatch.setattr(deploy, "launch", launch)
    monkeypatch.setattr(deploy, "wait_ready", lambda service, *_: events.append(("health", service.role)))
    monkeypatch.setattr(deploy, "close_process", lambda _, role, _log: events.append(("stop", role)))
    with pytest.raises(RuntimeError, match="decode.*已占用"):
        with deploy.running_services(plan, 1, tmp_path):
            pytest.fail("已有未知身份的服务时不能开始测试")
    assert events == [("inspect", "prefill"), ("inspect", "decode")]
    del occupied["decode"]
    events.clear()
    with deploy.running_services(plan, 1, tmp_path):
        assert events == [
            ("inspect", "prefill"), ("inspect", "decode"), ("inspect", "proxy"),
            ("health", "prefill"), ("launch", "decode"), ("health", "decode"),
            ("launch", "proxy"), ("health", "proxy"),
        ]
    assert events[-3:] == [("stop", "proxy"), ("stop", "decode"), ("stop", "prefill")]
