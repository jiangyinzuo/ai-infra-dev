import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ASCEND = Path(__file__).resolve().parents[2] / "experiment" / "vllm-ascend"


@pytest.fixture
def deploy(monkeypatch):
    monkeypatch.syspath_prepend(str(ASCEND))
    import deploy
    return deploy


@pytest.fixture
def config(tmp_path):
    return {
        "server": {
            "address": "127.0.0.1", "host": "single-endpoint", "container": "box", "port": 18123,
            "home": str(tmp_path), "model": str(tmp_path / "weights with spaces"), "devices": [0, 1, 2, 3],
            "image": "registry/ascend:example",
        },
        "served_model": "example",
        "groups": {"default": {"server": {"config": {"tensor-parallel-size": 2, "pipeline-parallel-size": 2}}}},
    }


def test_single_runtime_deploy_command_keeps_tp_and_pp(deploy, config, tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "runtime.yaml"
    manifest.write_text(yaml.safe_dump(config))
    sources = tmp_path / "sources"
    command = ["deploy.py", str(manifest), "--group", "default", "--source-dirs", str(sources), "--dry-run"]
    monkeypatch.setattr(sys, "argv", [*command, "--prepare"])
    assert deploy.main() == 0
    assert "容器镜像中的 vLLM runtime" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*command, "--devices", "0,1,2,3,4,5,6,7"])
    assert deploy.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "server  single-endpoint/box  http://127.0.0.1:18123"
    argv = shlex.split(next(line for line in lines if line.startswith("env ")))
    assert "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" in argv[:argv.index("vllm")]
    assert argv[argv.index("vllm"):] == [
        "vllm", "serve", config["server"]["model"],
        "--served-model-name", "example", "--host", "127.0.0.1", "--port", "18123",
        "--data-parallel-size", "2", "--data-parallel-size-local", "2", "--config", "$experiment_tmp/serve.yaml",
    ]
    monkeypatch.setattr(sys, "argv", [*command, "--devices", "0,1"])
    assert deploy.main() == 1
    assert "TP×PP×PCP（4）的整数倍" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", [*command[:6], str(sources / "extra"), *command[6:]])
    assert deploy.main() == 1
    assert "--source-dirs 需要为 server 各指定一个路径" in capsys.readouterr().err


def test_single_worktree_runtime_selects_pinned_revision(deploy, config, tmp_path, monkeypatch):
    sources = tmp_path / "runtime" / "server" / "sources"
    config["vllm_ascend_worktree"] = "feature"
    checkout = sources / "code/vllm-ascend-workspace/feature"
    revision = "a" * 40

    def get_revision(node, path):
        assert node == config["server"] and path == checkout
        return revision

    monkeypatch.setattr(deploy, "_remote_revision", get_revision)
    (server,) = deploy.services(config, "default", tmp_path, source_dirs=[sources], expected_commit=revision)
    python = sources.parent / "runtimes/feature" / f"runtime-{revision[:12]}/bin/python"
    assert server.command[:4] == [str(python), "-m", "vllm.entrypoints.cli.main", "serve"]
    with pytest.raises(ValueError, match="固化工作树 feature"):
        deploy.services(config, "default", tmp_path, source_dirs=[sources], expected_commit="b" * 40)


def test_image_preflight_checks_model_index_before_launch(deploy, config, tmp_path, monkeypatch):
    model = Path(config["server"]["model"])
    model.mkdir()
    (model / "config.json").write_text("{}")
    shard = model / "model-00001-of-00001.safetensors"
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": shard.name}}))
    vllm = tmp_path / "vllm"
    vllm.write_text("#!/bin/sh\n")
    vllm.chmod(0o755)
    config["setup"] = f"export PATH={shlex.quote(str(tmp_path))}:$PATH"
    monkeypatch.setattr(deploy, "in_container", lambda _host, _container, *command: command)
    monkeypatch.setattr(deploy, "launch", lambda *_args, **_kwargs: pytest.fail("invalid model reached service launch"))
    plan = deploy.services(config, "default", tmp_path)
    with pytest.raises(RuntimeError, match="server runtime 预检失败"):
        deploy.deploy(plan, tmp_path)
    log = tmp_path / "server-preflight.log"
    assert str(shard) in log.read_text()
    shard.write_bytes(b"weights")
    deploy._preflight(plan, tmp_path)
    assert "1 个权重分片均可读且非空" in log.read_text()


@pytest.mark.parametrize("busy", [False, True])
def test_single_startup_checks_npus_then_hands_off_and_releases(deploy, config, tmp_path, monkeypatch, busy):
    from ai_infra_dev.experiment import network, remote_process

    del config["server"]["address"]
    config["server"]["env"] = {"HCCL_IF_IP": "192.0.2.9"}
    monkeypatch.setattr(network, "_interface_address", lambda *_: pytest.fail("standalone attempted NIC discovery"))
    plan = deploy.services(config, "default", tmp_path)
    ready = tmp_path / "ready"
    events = []

    def check_devices(service, **_kwargs):
        events.append(("npu", service.environment["ASCEND_RT_VISIBLE_DEVICES"]))
        if busy:
            raise RuntimeError("目标 NPU 不可用")

    def launch(_host, _container, _command, log, *, bind, environment, **_kwargs):
        events.append(("launch", bind, environment["HCCL_IF_IP"]))
        log.write_text("(Worker_TP2 pid=12) Loading weights took 1.25 seconds\n")
        return SimpleNamespace(poll=lambda: None)

    def run(command, *, stdout, **_kwargs):
        if command[2] == "curl":
            events.append(command[-1])
            if command[-1].endswith("/metrics"):
                assert ready.is_file()
                stdout.write(b"vllm:num_requests_running 0\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(deploy, "_service_control", lambda *_: "free")
    monkeypatch.setattr(deploy, "_check_devices", check_devices)
    monkeypatch.setattr(deploy, "launch", launch)
    monkeypatch.setattr(deploy, "close_process", lambda _process, role, _log: events.append(("stop", role)))
    def transport(host, container, *command):
        return ["true"] if command[0] == "bash" else (host, container, *command)

    monkeypatch.setattr(deploy, "in_container", transport)
    monkeypatch.setattr(deploy.subprocess, "run", run)
    with open(os.devnull) as stdin:
        monkeypatch.setattr(remote_process.sys, "stdin", stdin)
        if busy:
            with pytest.raises(RuntimeError, match="目标 NPU 不可用"):
                deploy.deploy(plan, tmp_path, ready_file=ready)
        else:
            deploy.deploy(plan, tmp_path, ready_file=ready)

    startup = json.loads((tmp_path / "startup.json").read_text())
    assert list(startup["services"]) == ["server"]
    assert events[0] == ("npu", "0,1,2,3")
    if busy:
        assert startup["status"] == "failed" and not ready.exists()
        assert len(events) == 1
    else:
        assert startup["status"] == "ready"
        assert startup["services"]["server"]["load_samples"][0]["seconds"] == 1.25
        assert (tmp_path / "server-metrics.txt").read_bytes() == b"vllm:num_requests_running 0\n"
        assert events[1:] == [
            ("launch", ("127.0.0.1", 18123), "192.0.2.9"),
            "http://127.0.0.1:18123/health", "http://127.0.0.1:18123/metrics", ("stop", "server"),
        ]
