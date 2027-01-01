"""Exercise deployment overrides and both P/D coordinators without remote services."""

import argparse
import importlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

DEV = Path(__file__).resolve().parents[2]
EXPERIMENT = DEV / "experiment"
BASE = DEV / "configs/experiment/manifests/a5-lianqiuhu/hisparse-128-129.pkl"
GROUP = "p-dcp-d"


@pytest.fixture
def deploy(monkeypatch):
    for path in (DEV, DEV.parents[1], DEV.parents[1] / "ssh"):
        monkeypatch.syspath_prepend(str(path))
    return importlib.import_module("ai_infra_dev.experiment.vllm-ascend.deploy")


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "experiment.pkl"
    path.write_text(f'''amends "{BASE.as_uri()}"
image_tag = "offline"
prefill {{ address = "192.0.2.10" }}
decode {{ address = "192.0.2.11"; home = "/home/d" }}
''')
    return path


def test_run_overrides_all_worktrees_before_image_selection_and_pins_snapshot(
    deploy, manifest, tmp_path, monkeypatch, capsys,
):
    from ai_infra_dev.experiment import cli, deployment
    from ai_infra_dev.experiment.orchestration import run

    with manifest.open("a") as file:
        file.write('coordinator = "example-proxy"\n')
    assert deploy.load_deployment(manifest, worktree="fixture-tree")["coordinator"] == "example-proxy"
    with manifest.open("a") as file:
        file.write('''groups {
  ["p-dcp-d"] { vllm_ascend_worktree = "group-tree"; vllm_worktree = "core-tree" }
  ["p-dcp-d-hisparse"] { vllm_ascend_worktree = null }
}
''')
    resolve = deployment.resolve_deployment_images
    selected = []

    def select(config, *args, **kwargs):
        selected.append(config["vllm_ascend_worktree"])
        selected.extend(group["vllm_ascend_worktree"] for group in config["groups"].values())
        return resolve(config, *args, **kwargs)

    monkeypatch.setattr(deployment, "resolve_deployment_images", select)
    monkeypatch.setattr(run, "require_controller_revision", lambda _: "a" * 40)
    monkeypatch.setattr(run, "experiment_directory", lambda *_: tmp_path)

    def prepare(_args, config, _manifest, runtime, run_id, driver, plan, worktrees):
        assert set(worktrees) == {("cli-tree", "core-tree"), ("cli-tree", None)}
        assert config["coordinator"] == "mindie-motor-coord"
        (runtime / "deployment.yaml").write_text(yaml.safe_dump(config))
        source = {
            "runtime_id": run_id, "ai_infra_dev_commit": driver,
            "run_options": {}, "stage_ids": sorted(plan.stage_ids),
        }
        (runtime / "runtime.json").write_text(json.dumps(source))
        return source

    monkeypatch.setattr(run, "_setup", prepare)
    parser = argparse.ArgumentParser()
    cli.add_arguments(parser)
    args = parser.parse_args(["run", "--config", str(manifest), "--worktree", "cli-tree",
                              "--coordinator", "mindie-motor-coord", "--npu-not-ready"])
    assert run.execute(args, parser) == 0
    assert selected == ["cli-tree"] * 3
    resume = capsys.readouterr().out.splitlines()[-1]
    assert "--runtime-dir" in resume and "--worktree" not in resume and "--coordinator" not in resume
    snapshot = deploy.load_snapshot(tmp_path / "deployment.yaml")
    assert snapshot["groups"][GROUP]["vllm_worktree"] == "core-tree"
    assert snapshot["coordinator"] == "mindie-motor-coord"
    assert manifest.read_text().count("cli-tree") == 0
    for override in (["--worktree", "other"], ["--coordinator", "example-proxy"]):
        with pytest.raises(SystemExit):
            run.execute(parser.parse_args(["run", "--runtime-dir", str(tmp_path), *override]), parser)
        assert "--runtime-dir" in capsys.readouterr().err

    def execute_groups(_args, config, _manifest, _plan, _source):
        assert config == snapshot
        return 0

    monkeypatch.setattr(run.source_prepare, "check_remote_controller", lambda *_: None)
    monkeypatch.setattr(run.benchmark, "check_inputs", lambda *_: {})
    monkeypatch.setattr(run.remote_controller, "probe_remote_controller", lambda _cfg: (None, None, "offline test"))
    monkeypatch.setattr(run, "_execute_groups", execute_groups)
    assert run.execute(parser.parse_args(["run", "--runtime-dir", str(tmp_path)]), parser) == 0
    assert selected == ["cli-tree"] * 3


def test_inspect_reproduces_override_flags(deploy, manifest, monkeypatch, capsys):
    from ai_infra_dev.experiment import cli
    from ai_infra_dev.experiment.inspection import context

    monkeypatch.setattr(context.host_prepare, "prepare_hosts", lambda *args, **kwargs: {})
    monkeypatch.setattr(context, "controller_revision", lambda: {})
    parser = argparse.ArgumentParser()
    cli.add_arguments(parser)
    flags = ["--worktree", "preview-tree", "--coordinator", "example-proxy"]
    args = parser.parse_args(["inspect", "--config", str(manifest), "--group", GROUP, *flags])
    assert cli.execute(args, parser) == 0
    output = capsys.readouterr().out
    assert "--worktree preview-tree --coordinator example-proxy" in output
    assert "preview-tree/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py" in output
    assert "--prefiller-hosts 192.0.2.10" in output
    with pytest.raises(ValueError, match="--evidence"):
        cli.execute(parser.parse_args(["inspect", "--evidence", str(manifest.parent), *flags]), parser)


@pytest.mark.parametrize("flags", [
    ["--worktree", "../escape"], ["--worktree", "."], ["--worktree", "  "],
    ["--worktree", "dir\\test"], ["--coordinator", "not-registered"],
])
def test_cli_rejects_invalid_overrides(deploy, flags):
    from ai_infra_dev.experiment.cli import add_arguments

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--config", "dummy.pkl", *flags])


def test_coordinator_rejected_for_standalone_deployments(deploy):
    manifest = DEV / "configs/experiment/manifests/a3/xiaoqiaoling-29-startup.pkl"
    with pytest.raises(ValueError, match="coordinator 仅适用于 P/D"):
        deploy.load_deployment(manifest, coordinator="mindie-motor-coord")


def test_motor_can_use_image_and_legacy_proxy_command_is_preserved(deploy, manifest):
    with manifest.open("a") as file:
        file.write('vllm_ascend_worktree = null\n')
    config = deploy.load_deployment(manifest)
    _, _, motor = deploy.services(config, GROUP, manifest.parent, dry_run=True)
    assert motor.name == "mindie-motor-coord" and motor.worktree is None
    with pytest.raises(ValueError, match="example-proxy.*vllm_ascend_worktree"):
        deploy.load_deployment(manifest, coordinator="example-proxy")
    with manifest.open("a") as file:
        file.write('''groups {
  ["p-dcp-d"] { proxy = new { command { "python3"; "~/custom.py" } } }
}
''')
    config = deploy.load_deployment(manifest)
    _, _, custom = deploy.services(config, GROUP, manifest.parent, dry_run=True)
    assert custom.name == "example-proxy"
    assert custom.command[:2] == ["python3", "/home/d/custom.py"]
    assert custom.readiness.path == "/healthcheck"
    config = deploy.load_deployment(manifest, coordinator="mindie-motor-coord")
    assert deploy.services(config, GROUP, manifest.parent, dry_run=True)[2].command == motor.command


def test_motor_waits_for_both_roles_and_reports_correct_log(deploy, manifest, tmp_path, monkeypatch):
    config = deploy.load_deployment(manifest)
    _, decode, motor = deploy.services(config, GROUP, manifest.parent, dry_run=True)
    monkeypatch.setattr(deploy, "in_container", lambda _host, _box, *command: command)
    responses = iter([b"{}", b"invalid", b'{"data":[{"p_instances_num":1,"d_instances_num":0}]}',
                      b'{"data":[{"p_instances_num":1,"d_instances_num":1}]}'])
    attempts = []

    def probe(command, **kwargs):
        assert kwargs["stdout"] == subprocess.PIPE
        attempts.append(command[-1])
        return subprocess.CompletedProcess(command, 0, stdout=next(responses))

    monkeypatch.setattr(deploy.subprocess, "run", probe)
    monkeypatch.setattr(deploy.time, "sleep", lambda _: None)
    deploy.wait_ready(motor, decode, [], tmp_path)
    assert attempts == ["http://192.0.2.11:18000/v1/models"] * 4
    with pytest.raises(TimeoutError, match="mindie-motor-coord.log"):
        deploy.wait_ready(motor, decode, [], tmp_path, stop_at=0)


def test_missing_motor_fails_before_npu_launch(deploy, manifest, tmp_path, monkeypatch):
    from dataclasses import replace

    config = deploy.load_deployment(manifest)
    p, d, motor = deploy.services(config, GROUP, manifest.parent, dry_run=True)
    monkeypatch.setattr(deploy, "in_container", lambda _host, _box, *command: command)
    monkeypatch.setattr(deploy, "launch", lambda *a, **kw: pytest.fail("unexpected launch"))
    monkeypatch.setattr(deploy, "_service_control", lambda *a: pytest.fail("unexpected service inspection"))
    # Run the actual preflight script against a stand-in Python interpreter.
    interpreter = tmp_path / "python3"
    interpreter.write_text('#!/bin/sh\necho "$@"\nexit 1\n')
    interpreter.chmod(0o755)
    motor = replace(motor, environment={**motor.environment, "PATH": f"{tmp_path}:/usr/bin"})
    with pytest.raises(RuntimeError, match="mindie-motor-coord runtime 预检失败"):
        deploy.deploy([replace(p, preflight=("true",)), replace(d, preflight=("true",)), motor], tmp_path)
    assert "--coordinator example-proxy" in (tmp_path / "mindie-motor-coord-preflight.log").read_text()
    assert json.loads((tmp_path / "launch.json").read_text())[-1]["coordinator"] == motor.name


def test_status_finds_preparation_log_before_launch(deploy, tmp_path):
    from ai_infra_dev.experiment.orchestration.run_source import RunSource
    from ai_infra_dev.experiment.orchestration.status import _log_paths

    logs = tmp_path / "setup-logs" / GROUP
    logs.mkdir(parents=True)
    log = logs / "mindie-motor-coord-prepare.log"
    log.touch()
    source = RunSource(None, None, group_dir=tmp_path / GROUP)
    assert _log_paths(source)["proxy_prepare"] == str(log)
    group = tmp_path / GROUP
    group.mkdir()
    paths = {
        "prefill_source_prepare": tmp_path / "prefill-source-prepare.log",
        "decode_source_freeze": tmp_path / "decode-source-freeze.log",
        "proxy_preflight": group / "mindie-motor-coord-preflight.log",
        "prefill_devices": group / "prefill-devices.log",
    }
    for path in paths.values():
        path.touch()
    assert _log_paths(source) == {"proxy_prepare": str(log), **{key: str(path) for key, path in paths.items()}}


@pytest.mark.parametrize("name", ["example-proxy", "mindie-motor-coord", None])
def test_inspect_and_status_keep_current_and_historical_logs(deploy, manifest, tmp_path, name):
    from ai_infra_dev.experiment.inspection.context import Context
    from ai_infra_dev.experiment.inspection.registry import build_plan
    from ai_infra_dev.experiment.orchestration.run_source import RunSource
    from ai_infra_dev.experiment.orchestration.status import _log_paths

    config = deploy.load_deployment(manifest, worktree="fixture-tree", coordinator=name)
    if not name:
        del config["coordinator"]
    config["benchmark"]["tasks"] = []
    root = tmp_path / GROUP
    root.mkdir()
    (tmp_path / "deployment.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "run-source.json").write_text("{}")
    log = root / f"{name or 'proxy'}.log"
    log.touch()
    record = {"role": "proxy", "command": ["coordinator"], "host": "test", "container": "box"}
    if name:
        record["coordinator"] = name
        (root / "proxy.log").touch()
    (root / "launch.json").write_text(json.dumps([record]))
    ctx = Context.load(config=None, evidence=tmp_path, groups=[GROUP])
    assert ctx.config["coordinator"] == (name or "example-proxy")
    entry = next(step for step in build_plan(ctx).ordered_commands() if step.component == GROUP + "/proxy")
    assert entry.log == log
    assert _log_paths(RunSource(None, None, group_dir=root))["proxy"] == str(log)


def test_coordinator_spec_comes_from_pkl_and_supports_manifest_amendments(deploy, manifest):
    with manifest.open("a") as file:
        file.write('''coordinators {
  ["mindie-motor-coord"] {
    env { ["MOTOR_EXTRA"] = "from-{decode_address}" }
    command { "--custom-flag"; "enabled" }
  }
}
''')
    config = deploy.load_deployment(manifest)
    assert set(config["coordinators"]) == {"mindie-motor-coord", "example-proxy"}
    _, _, motor = deploy.services(config, GROUP, manifest.parent, dry_run=True)
    assert motor.command[-2:] == ["--custom-flag", "enabled"]
    assert motor.environment["MOTOR_EXTRA"] == "from-192.0.2.11"
    assert motor.readiness.path == "/v1/models"
    assert motor.preflight[0] == "bash"
