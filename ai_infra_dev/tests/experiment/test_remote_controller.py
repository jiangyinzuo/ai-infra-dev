"""Tests for PyYAML-free stdlib execution, remote systemd controller hosting, and reuse archive recovery."""

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2]
REPO = DEV.parent


class _FakeFollowProcess:
    def __init__(self, returncode: int = 0, *, interrupt_once: bool = False) -> None:
        self._returncode = returncode
        self._interrupt_once = interrupt_once
        self.terminated = False
        self._exited: int | None = None

    def poll(self) -> int | None:
        return self._exited

    def wait(self, timeout: float | None = None) -> int:
        if self._interrupt_once and not self.terminated:
            raise KeyboardInterrupt
        self._exited = -15 if self.terminated else self._returncode
        return self._exited

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True


def test_execute_modules_work_without_pyyaml_or_pkl_cli(tmp_path):
    """Verify the entire remote execute path runs on pure Python stdlib without third-party packages."""
    script = f"""
import importlib.abc
import json
import sys
from pathlib import Path

_BLOCKED = ("yaml", "pydantic", "httpx", "argcomplete")

class BlockThirdParty(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == name or fullname.startswith(f"{{name}}.") for name in _BLOCKED):
            raise ImportError(f"{{fullname}} blocked for stdlib test")
        return None

sys.meta_path.insert(0, BlockThirdParty())
sys.path[:0] = [{str(DEV)!r}, {str(REPO)!r}]

from ai_infra_dev.experiment.deployment import load_snapshot
from ai_infra_dev.experiment.orchestration import benchmark, deadline, remote_controller, remote_state_probe, results, run, run_source, status
from ai_infra_dev.experiment.vllm_ascend import deploy
from ai_infra_dev.common.yaml_compat import YAMLError, dump_json_yaml, safe_dump, safe_load
from ai_infra_dev.common.vllm_config import render_scenario, scenario_file
from ai_infra_dev.dev.tiny_random import tiny_model_args

tmp = Path({str(tmp_path)!r})
manifest = tmp / "deployment.yaml"
payload = {{
    "served_model": "glm",
    "coordinator": "mindie-motor-coord",
    "prefill": {{"host": "h1", "container": "c1", "home": "/home/u"}},
    "decode": {{"host": "h2", "container": "c2", "home": "/home/u"}},
    "groups": {{"g1": {{"prefill": {{"config": {{"tensor-parallel-size": 2}}}}, "decode": {{"config": {{"data-parallel-size": 4}}}}}}}},
    "benchmark": {{"tasks": []}},
}}
manifest.write_text(dump_json_yaml(payload), encoding="utf-8")
loaded = load_snapshot(manifest)
assert loaded["groups"]["g1"]["prefill"]["config"]["tensor-parallel-size"] == 2
rendered = render_scenario({{"tensor-parallel-size": 2, "enforce-eager": True}})
assert json.loads(rendered)["enforce-eager"] is True
parsed, raw = scenario_file({{"block-size": 128}}, tmp)
assert parsed == {{"block-size": 128}} and json.loads(raw)["block-size"] == 128
assert tiny_model_args({{"served_model_name": "m", "load_format": "dummy", "dtype": "auto", "hf_overrides": {{"a": 1}}}})[0] == "--served-model-name"
assert callable(deploy.services)
assert run_source._deployment(tmp)["served_model"] == "glm"
assert safe_load(safe_dump({{"a": 1}})) == {{"a": 1}}
assert YAMLError is json.JSONDecodeError
assert callable(remote_state_probe.probe_state)
print("STDLIB_ONLY_OK")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "STDLIB_ONLY_OK" in result.stdout


def test_on_host_local_short_circuit_and_peer_ssh(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import remote_process

    peers = {"hidevlab-3-51": {"hostname": "195.161.3.51", "port": 22}, "custom": {"hostname": "10.0.0.2", "port": 2222}}
    monkeypatch.setenv(remote_process.CONTROLLER_HOST_ENV, "hidevlab-4-52")
    monkeypatch.setenv(remote_process.PEER_HOSTS_ENV, json.dumps(peers))

    assert remote_process.on_host("hidevlab-4-52", "docker", "exec", "box", "true") == [
        "docker", "exec", "box", "true",
    ]
    peer_cmd = remote_process.on_host("hidevlab-3-51", "docker", "exec", "box", "true")
    assert peer_cmd[0] == "ssh"
    assert "-oStrictHostKeyChecking=accept-new" in peer_cmd
    assert "-p" not in peer_cmd
    assert peer_cmd[-2] == f"{remote_process.REMOTE_USER}@195.161.3.51"
    assert peer_cmd[-1] == "docker exec box true"

    custom_cmd = remote_process.on_host("custom", "echo", "hi")
    assert "-p" in custom_cmd and "2222" in custom_cmd
    assert custom_cmd[-2] == f"{remote_process.REMOTE_USER}@10.0.0.2"


def test_stage_remote_runtime_normalizes_manifest_and_reuse_yaml_to_json(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import remote_controller

    local_runtime = tmp_path / "local-run"
    (local_runtime / "generated-memcache").mkdir(parents=True)
    (local_runtime / "generated-memcache" / "mmc-meta.conf").write_text("k = v\n")
    reuse_group = tmp_path / "old-run" / "pcp2-dcp4-kvoffload"
    reuse_group.mkdir(parents=True)
    (reuse_group / "prefill.yaml").write_text("tensor-parallel-size: 2\nenforce-eager: true\n")
    (reuse_group / "decode.yaml").write_text("data-parallel-size: 4\n")
    (reuse_group / "aisbench-results.tar.gz").write_bytes(b"fake-archive")
    (reuse_group / "launch.json").write_text("[]")

    captured_tar: dict[str, object] = {}

    def fake_run(cmd, *, input=None, **_kwargs):
        captured_tar["cmd"] = cmd
        captured_tar["bytes"] = input
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(remote_controller.subprocess, "run", fake_run)
    config = {"served_model": "glm", "groups": {"pcp2-dcp4-kvoffload": {}}}
    source = {
        "runtime_id": "20261227T100000-1",
        "source_manifest": "/laptop/only/manifest.pkl",
        "run_options": {"group": ["pcp2-dcp4-kvoffload"], "stage": "accuracy", "reuse": str(reuse_group.parent)},
    }
    remote_dir = "/home/jiangyinzuo/runtime/20261227T100000-1/controller"
    remote_controller.stage_remote_runtime(local_runtime, config, source, reuse_group, "hidevlab-4-52", remote_dir)

    raw_bytes = captured_tar["bytes"]
    assert isinstance(raw_bytes, bytes)
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as archive:
        names = set(archive.getnames())
        assert "deployment.yaml" in names
        assert "runtime.json" in names
        assert "generated-memcache/mmc-meta.conf" in names
        assert ".reuse/pcp2-dcp4-kvoffload/aisbench-results.tar.gz" in names

        staged_manifest = json.loads(archive.extractfile("deployment.yaml").read())
        assert staged_manifest == config
        staged_source = json.loads(archive.extractfile("runtime.json").read())
        assert "source_manifest" not in staged_source
        assert staged_source["run_options"]["reuse"] == f"{remote_dir}/.reuse"
        staged_prefill = json.loads(archive.extractfile(".reuse/pcp2-dcp4-kvoffload/prefill.yaml").read())
        assert staged_prefill == {"tensor-parallel-size": 2, "enforce-eager": True}


def test_launch_and_follow_remote_controller_detach_disconnect_and_complete(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import remote_controller
    from ai_infra_dev.experiment.orchestration.remote_controller import PeerEndpoint

    monkeypatch.setenv("OBSERVABILITY_STATE_DIR", str(tmp_path / "obs"))
    local_runtime = tmp_path / "run-dir"
    local_runtime.mkdir()
    config = {
        "runtime_dir": "~/ai-infra-dev-runtime-data/exp",
        "prefill": {"host": "hidevlab-3-51", "container": "box", "home": "/home/jiangyinzuo"},
        "decode": {"host": "hidevlab-4-52", "container": "box", "home": "/home/jiangyinzuo"},
        "groups": {"g1": {}},
    }
    source = {"runtime_id": "20261227T103000-99", "ai_infra_dev_commit": "a" * 40}
    peers = {"hidevlab-3-51": PeerEndpoint(hostname="195.161.3.51", port=22)}

    launch_calls = []
    monkeypatch.setattr(remote_controller, "stage_remote_runtime", lambda *a, **kw: None)

    def fake_run(cmd, **_kwargs):
        launch_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(remote_controller.subprocess, "run", fake_run)
    record = remote_controller.launch_remote_controller(
        local_runtime, config, source, None, datetime(2026, 12, 27, 15, 0, tzinfo=UTC), peers,
    )
    assert record.unit == "ai-infra-dev-exp-20261227T103000-99.service"
    assert record.host == "hidevlab-4-52"
    assert record.scope == "user"
    assert remote_controller.load_remote_controller(local_runtime) == record
    assert (tmp_path / "obs" / "runs" / "20261227T103000-99").resolve() == local_runtime.resolve()
    launched_shell = launch_calls[0][-1]
    assert "systemd-run --user" in launched_shell
    assert f"--unit={record.unit}" in launched_shell
    assert "--collect" not in launched_shell
    assert "StandardOutput=append:" not in launched_shell
    assert 'exec >>"$1" 2>&1' in launched_shell
    assert "XDG_RUNTIME_DIR=" in launched_shell
    assert f"{remote_controller.CONTROLLER_HOST_ENV}=hidevlab-4-52" in launched_shell
    assert "--return-at" in launched_shell

    # System-scope launch (e.g. openEuler without pam_systemd) uses sudo -n systemd-run --uid/--gid.
    sys_runtime = tmp_path / "sys-run"
    sys_runtime.mkdir()
    sys_source = {"runtime_id": "20261227T103100-99", "ai_infra_dev_commit": "a" * 40}
    sys_record = remote_controller.launch_remote_controller(
        sys_runtime, config, sys_source, None, None, peers, scope="system",
    )
    assert sys_record.scope == "system"
    sys_shell = launch_calls[-1][-1]
    assert "sudo -n systemd-run" in sys_shell
    assert f"--uid={remote_controller.REMOTE_USER}" in sys_shell
    assert "--setenv=HOME=/home/jiangyinzuo" in sys_shell

    # 1. Single Ctrl-C detaches locally without touching the remote systemd unit.
    proc = _FakeFollowProcess(interrupt_once=True)
    monkeypatch.setattr(remote_controller.subprocess, "Popen", lambda *a, **kw: proc)
    assert remote_controller.follow_remote_controller(local_runtime, record) == 130
    assert proc.terminated
    assert "远端实验仍在运行" in capsys.readouterr().out

    # 2. SSH disconnect (255) reports failure so an agent can wait for reboot and resume.
    monkeypatch.setattr(remote_controller.subprocess, "Popen", lambda *a, **kw: _FakeFollowProcess(returncode=255))
    assert remote_controller.follow_remote_controller(local_runtime, record) == 1
    assert "与远端控制器失联" in capsys.readouterr().err

    # 3. Clean remote completion syncs artifacts, marks .remote-synced, and returns exit_code.
    synced = []
    monkeypatch.setattr(remote_controller.subprocess, "Popen", lambda *a, **kw: _FakeFollowProcess(returncode=0))
    monkeypatch.setattr(remote_controller, "remote_controller_state", lambda _r: ("finished", 0))
    monkeypatch.setattr(
        remote_controller, "sync_remote_artifacts",
        lambda p, include_logs=False: synced.append((p, include_logs)) or True,
    )
    assert remote_controller.follow_remote_controller(local_runtime, record) == 0
    assert synced == [(local_runtime, True)]
    assert (local_runtime / ".remote-synced").read_text().strip() == "finished"

    # 4. Early systemd startup failure (empty log, state=failed) returns non-zero and hints journalctl.
    monkeypatch.setattr(remote_controller, "remote_controller_state", lambda _r: ("failed", 209))
    assert remote_controller.follow_remote_controller(local_runtime, sys_record) == 209
    assert "journalctl -u" in capsys.readouterr().err


def test_remote_state_probe_distinguishes_unloaded_failure_and_live_process(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import remote_state_probe

    remote_dir = tmp_path / "ctrl"
    remote_dir.mkdir()
    monkeypatch.setattr(
        remote_state_probe.subprocess, "check_output",
        lambda *_a, **_kw: "LoadState=not-found\nActiveState=inactive\nResult=success\nExecMainStatus=0\n",
    )
    missing = remote_state_probe.probe_state(remote_dir, "ai-infra-dev-exp-missing.service", "system")
    assert missing == {"state": "failed", "exit_code": 1}

    # Live running process with string start_time (matching deadline.py's return-time.json format).
    pid = os.getpid()
    proc_start = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    (remote_dir / "return-time.json").write_text(json.dumps({
        "return_at": None, "status": "running", "pid": pid, "start_time": proc_start, "boot_id": boot_id,
    }))
    live = remote_state_probe.probe_state(remote_dir, "ai-infra-dev-exp-live.service", "system")
    assert live["state"] == "running"


def test_sync_remote_artifacts_clears_stale_active_markers(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import remote_controller

    local_runtime = tmp_path / "run"
    group_dir = local_runtime / "g1"
    group_dir.mkdir(parents=True)
    (local_runtime / ".active-group").symlink_to("g1")
    (group_dir / ".active-stage").write_text("accuracy\n")
    record = remote_controller.RemoteController("hidevlab-4-52", "ai-infra-dev-exp-1.service", "user", "/remote/ctrl", {})
    (local_runtime / remote_controller.REMOTE_CONTROLLER_FILE).write_text(json.dumps(record.to_dict()))

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as archive:
        info = tarfile.TarInfo(name="return-time.json")
        data = json.dumps({"status": "finished", "return_at": None, "exit_code": 0}).encode()
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    def fake_run(cmd, *, stdout=None, **_kwargs):
        stdout.write(tar_buf.getvalue())
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(remote_controller.subprocess, "run", fake_run)
    assert remote_controller.sync_remote_artifacts(local_runtime, include_logs=True) is True
    assert not (local_runtime / ".active-group").exists()
    assert not (group_dir / ".active-stage").exists()
    assert json.loads((local_runtime / "return-time.json").read_text())["status"] == "finished"


def test_return_time_and_controller_state_forward_for_remote_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import deadline, remote_controller

    local_runtime = tmp_path / "run"
    local_runtime.mkdir()
    record = remote_controller.RemoteController("hidevlab-4-52", "ai-infra-dev-exp-2.service", "user", "/remote/ctrl", {})
    (local_runtime / remote_controller.REMOTE_CONTROLLER_FILE).write_text(json.dumps(record.to_dict()))

    forwarded = []
    monkeypatch.setattr(remote_controller, "forward_return_time", lambda p, at: forwarded.append((p, at)))
    new_at = datetime(2026, 12, 27, 18, 0, tzinfo=UTC)
    deadline.return_time(local_runtime, new_at)
    assert forwarded == [(local_runtime.resolve(), new_at)]

    monkeypatch.setattr(remote_controller, "remote_controller_state", lambda _r: ("running", None))
    assert deadline.controller_state(local_runtime) == "running"

    # Once local return-time.json is terminal, controller_state works offline without SSH.
    (local_runtime / "return-time.json").write_text(json.dumps({"status": "finished", "return_at": None}))
    monkeypatch.setattr(remote_controller, "remote_controller_state",
                        lambda _r: pytest.fail("should not SSH for finished run"))
    assert deadline.controller_state(local_runtime) == "finished"


def test_recover_archive_pulls_missing_archive_with_host_fallback_and_plan_accepts_it(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import benchmark, run

    old_run = tmp_path / "old-run"
    old_group = old_run / "pcp2-dcp4-kvoffload"
    old_group.mkdir(parents=True)
    (old_run / "run-id").write_text("20261227T020642-1\n")
    (old_run / "deployment.yaml").write_text(json.dumps({
        "runtime_dir": "~/ai-infra-dev-runtime-data/exp",
        "decode": {"host": "hidevlab-4-52", "container": "box", "home": "/home/jiangyinzuo"},
        "groups": {"pcp2-dcp4-kvoffload": {}},
    }))

    assert benchmark.has_recoverable_archive(old_group) is True
    # _plan accepts a recoverable directory lacking local aisbench-results.tar.gz.
    config = {
        "groups": {"pcp2-dcp4-kvoffload": {}},
        "benchmark": {"tasks": [{"name": "accuracy", "config": "ai_infra_dev/aisbench/gpqa/config.py", "aisbench_args": ["--mode", "all"]}]},
    }
    args = argparse.Namespace(group=["pcp2-dcp4-kvoffload"], step=None, stage="accuracy",
                              reuse=old_run, serve_only=False, startup_only=False, npu_not_ready=False)
    plan = run._plan(args, config, {})
    assert plan.reuse == old_group.resolve()

    # Container tar fails (e.g. container stopped after reboot), host fallback succeeds.
    calls = []

    def fake_run(cmd, *, stdout=None, **_kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 1)
        stdout.write(b"recovered-tar-bytes")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(benchmark, "in_container", lambda h, c, *a: ["in_container", h, c, *a])
    monkeypatch.setattr(benchmark, "on_host", lambda h, *a: ["on_host", h, *a])
    monkeypatch.setattr(benchmark.subprocess, "run", fake_run)

    recovered = benchmark.recover_archive(old_group)
    assert recovered == old_group / "aisbench-results.tar.gz"
    assert recovered.read_bytes() == b"recovered-tar-bytes"
    assert calls[0][0] == "in_container"
    assert calls[1][0] == "on_host"


def test_gpqa_questions_matches_aisbench_sequential_brace_substitution():
    sys.path.insert(0, str(DEV))
    from ai_infra_dev.experiment.orchestration.results import gpqa_questions

    csv_data = (
        "0,1,2,3,4,5,6,Question,Correct,Wrong1,Wrong2,Wrong3\n"
        '0,1,2,3,4,5,6,"Find vector potential (\\vec{A})?",ans_right,opt_a,opt_b,opt_c\n'
    ).encode("utf-8")
    [(prompt, gold)] = gpqa_questions(csv_data)
    # Row 0 rotates by 1 -> A=opt_a, B=opt_b, C=opt_c, D=ans_right; {A} in \vec{A} expands to opt_a.
    assert "(\\vecopt_a)?" in prompt
    assert gold == "D"


def test_experiment_attach_cli_reattaches_with_tail_lines_and_rejects_local_dir(tmp_path, monkeypatch, capsys):
    import runpy

    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import cli as experiment_cli
    from ai_infra_dev.experiment.orchestration import remote_controller

    local_runtime = tmp_path / "run"
    local_runtime.mkdir()
    with pytest.raises(ValueError, match="不是远端托管实验目录"):
        remote_controller.attach_remote_controller(local_runtime)

    record = remote_controller.RemoteController("hidevlab-4-52", "ai-infra-dev-exp-attach.service", "system", "/remote/ctrl", {})
    (local_runtime / remote_controller.REMOTE_CONTROLLER_FILE).write_text(json.dumps(record.to_dict()))

    popen_cmds = []

    def fake_popen(cmd, **_kwargs):
        popen_cmds.append(cmd)
        return _FakeFollowProcess(returncode=0)

    synced = []
    monkeypatch.setattr(remote_controller, "on_host", lambda host, *a: [host, *a])
    monkeypatch.setattr(remote_controller.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(remote_controller, "remote_controller_state", lambda _r: ("finished", 0))
    monkeypatch.setattr(remote_controller, "sync_remote_artifacts", lambda p, include_logs=True: synced.append((p, include_logs)) or True)

    from ai_infra_dev import cli as root_cli

    parser = root_cli.build_parser()
    args = parser.parse_args(["experiment", "attach", str(local_runtime)])
    assert experiment_cli.execute(args, args.command_parser) == 0
    assert "tail -n 40 -f" in popen_cmds[0][3]
    assert synced == [(local_runtime.resolve(), True)]
    assert (local_runtime / ".remote-synced").read_text().strip() == "finished"
    assert f"experiment attach {local_runtime.resolve()}" in capsys.readouterr().out

    # Group subdirectory resolves to its parent run directory; --lines 0 streams from line 1; negative --lines fails.
    group_dir = local_runtime / "pcp2-dcp4-kvoffload"
    group_dir.mkdir()
    args_full = parser.parse_args(["experiment", "attach", str(group_dir), "-n", "0"])
    assert experiment_cli.execute(args_full, args_full.command_parser) == 0
    assert "tail -n +1 -f" in popen_cmds[1][3]
    assert synced[-1] == (local_runtime.resolve(), True)
    with pytest.raises(ValueError, match="非负整数"):
        remote_controller.attach_remote_controller(local_runtime, tail_lines=-1)
