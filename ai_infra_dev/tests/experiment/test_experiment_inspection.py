"""Exercise generic inspect plans and saved run evidence without remote services."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from conftest import load_manifest_offline

DEV = Path(__file__).resolve().parents[2]
SSH = DEV.parent / "ssh"


def _base_deployment():
    return {
        "served_model": "fixture-model",
        "server": {
            "host": "fixture-host", "container": "fixture-box", "image": "registry/a3:test",
            "address": "127.0.0.1", "home": "/home/fixture", "model": "/models/fixture",
            "devices": [0], "port": 8100, "env": {},
        },
        "groups": {"single": {"server": {"config": {"tensor-parallel-size": 1}}}},
        "benchmark": {"tasks": []}, "runtime_dir": "/tmp/inspect-test",
    }


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-B", str(DEV.parent), "experiment", "inspect", *map(str, args)],
        check=False, capture_output=True, text=True, timeout=15,
    )


def test_perf_plan_renders_proxy_steps_and_handles_absent_containers(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(SSH))
    from ai_infra_dev.experiment.inspection import cli, context
    from ai_infra_dev.experiment.orchestration import host_prepare

    manifest = DEV / "configs/experiment/manifests/a5-lianqiuhu/perf-126-129.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    monkeypatch.setattr(context, "load_deployment", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(context, "controller_revision", lambda: {"ai_infra_dev_commit": "f" * 40})
    monkeypatch.setattr(
        host_prepare,
        "prepare_hosts",
        lambda *_args, **_kwargs: {
            "prefill": {"action": "create", "pull_min_free_bytes": 100},
            "decode": {"action": "create", "pull_min_free_bytes": None},
        },
    )

    args = SimpleNamespace(config=manifest, evidence=None, group=["kvoffload,pcp2-dcp4-kvoffload"])
    assert cli.inspect_experiment(args) == 0
    output = capsys.readouterr().out
    assert "mindie-motor-coord" in output and "--dispatch-mode cdp" in output
    assert "--prefill " in output and "--decode " in output
    assert "# step 19–24\n" in output
    assert "for batch_size in 1 8 16 32 48 64; do" in output
    assert "Step 19: kvoffload/perf-c01" in output
    assert "Step 25: pcp2-dcp4-kvoffload/perf-c01" in output
    assert "--group kvoffload --group pcp2-dcp4-kvoffload" in output
    assert "尚未创建，run 时将拉取镜像并创建" in output
    assert "尚未创建（宿主机已有镜像），run 时将直接创建" in output
    assert "目标容器尚未运行" in output


def test_prepared_inspection_uses_saved_environment_and_frozen_commands(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    frozen = prepared / "ai-infra-dev"
    configs = frozen / "generated-scenarios"
    configs.mkdir(parents=True)
    (configs / "single-server.yaml").write_text("tensor-parallel-size: 1\n")
    config = _base_deployment()
    # Prepared manifests persist the adapter identifier that existed at prepare time.
    config["reproducibility"] = {"adapters": ["experiment.orchestration.inspect_adapters.vllm_ascend:build"]}
    config["groups"]["single"]["server"]["config"] = "ai-infra-dev/generated-scenarios/single-server.yaml"
    (prepared / "deployment.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    evidence = {
        "server": {
            "timestamp": "2026-01-01T00:00:00+00:00",
            "host": {"hostname": "actual-a3-01", "os": "openEuler", "npu": {"generation": "a3", "model": "Atlas 800I A3"}},
            "container": {
                "docker": {"configured_image": "registry/a3:test", "image_id": "sha256:immutable",
                           "repo_digests": ["registry/a3@sha256:repo"]},
                "facts": {"python": "/usr/bin/python3", "hostname": "container-a3"},
            },
            "software": {"versions": {"vllm": "0.34.0"}},
            "git": {"worktree": {"revision": "a" * 40}},
            "model": {"path": "/models/fixture", "filesystem": "nfs", "index_shards": 4,
                      "index_total_bytes": 4096},
            "configs": [{"path": "/frozen/server.yaml", "size_bytes": 24, "sha256": "b" * 64}],
        },
    }
    (prepared / "prepared.json").write_text(json.dumps({
        "prepared_groups": ["single"], "revisions": {}, "core_revisions": {},
        "ai_infra_dev_commit": "e" * 40, "experiment_files_dirty": False,
        "script_snapshot": {"local": "ai-infra-dev", "remote": {"server": "/frozen/server/ai-infra-dev"},
                            "remote_bundle_sha256": "sha256:immutable-control"},
        "environments": {"single": evidence},
    }))

    result = _cli("--evidence", prepared)

    assert result.returncode == 0, result.stderr
    assert "actual-a3-01" in result.stdout and "a3" in result.stdout
    assert "sha256:immutable" in result.stdout and "0.34.0" in result.stdout
    assert "vllm serve /models/fixture" in result.stdout
    assert "tensor-parallel-size: 1" in result.stdout
    assert "ai-infra-dev commit" in result.stdout and "sha256:immutable-control" in result.stdout
    assert "b" * 64 in result.stdout
    assert "准备" in result.stdout and "服务" in result.stdout


def test_paused_runtime_uses_the_recorded_commit_and_client_paths(tmp_path):
    runtime = tmp_path / 'moved-evidence'
    runtime.mkdir()
    deployment = _base_deployment()
    deployment['groups']['unselected'] = deployment['groups']['single'].copy()
    deployment['benchmark'] = {'tasks': [{
        'kind': 'accuracy', 'name': 'accuracy', 'config': 'repo:code/dev/fixtures/native.py',
        'aisbench_args': ['--mode', 'all'],
    }]}
    (runtime / 'deployment.yaml').write_text(yaml.safe_dump(deployment, sort_keys=False))
    commit = 'a' * 40
    (runtime / 'runtime.json').write_text(json.dumps({
        'runtime_id': 'original-id', 'ai_infra_dev_commit': commit, 'groups': ['single'],
    }))

    result = _cli('--evidence', runtime)

    assert result.returncode == 0, result.stderr
    assert f'experiment run --runtime-dir {runtime}' in result.stdout
    assert f'ai-infra-dev commit {commit}:code/dev/fixtures/native.py' in result.stdout
    assert '/home/fixture/ai-infra-dev/code/dev/fixtures/native.py' in result.stdout
    assert '/tmp/inspect-test/original-id/results/single/accuracy' in result.stdout
    assert 'unselected' not in result.stdout and '远端快照 SHA-256' not in result.stdout


def test_run_inspection_uses_saved_native_commands_and_configs(tmp_path):
    run = tmp_path / "run"
    group = run / "single"
    group.mkdir(parents=True)
    deployment = _base_deployment()
    deployment["groups"]["single"]["server"]["config"] = "scenario.yaml"
    deployment["benchmark"] = {"tasks": [{
        "name": "accuracy", "kind": "accuracy", "config": "aisbench-gpqa.py",
        "gpqa_dataset": "gpqa_diamond.csv", "aisbench_args": ["--mode", "all"],
    }]}
    (run / "deployment.yaml").write_text(yaml.safe_dump(deployment, sort_keys=False))
    (group / "server.yaml").write_text("tensor-parallel-size: 1\n")
    (run / "aisbench-gpqa.py").write_text("datasets = []\nmodels = []\n")
    benchmark_copy = group / "accuracy.py"
    benchmark_copy.write_text("datasets = []\nmodels = []\n")
    vllm_argv = ["/runtime/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", "/models/fixture",
                 "--host", "127.0.0.1", "--port", "8100", "--config", "/snapshot/scenario.yaml"]
    (group / "launch.json").write_text(json.dumps([{
        "role": "server", "host": "fixture-host", "container": "fixture-box", "command": vllm_argv,
        "env": {"ASCEND_RT_VISIBLE_DEVICES": "0"}, "commit": "b" * 40,
        "core_commit": "c" * 40, "cwd": "/snapshot/worktree", "config_file": "/snapshot/scenario.yaml",
        "temp_dirs": ["TRITON_CACHE_DIR"],
    }]))
    (group / "startup.json").write_text(json.dumps({"services": {"server": {"reused": False,
                                                                                 "launch_offset_seconds": 0.0}}}))
    aisbench_argv = ["ais_bench", "--mode", "all", "--work-dir", "/remote/results/single/accuracy",
                     "/snapshot/aisbench-gpqa.py"]
    metadata = {
        "version": 1, "group": "single", "stage": "accuracy",
        "work_dir": "/remote/results/single/accuracy", "args": aisbench_argv[1:-1],
        "command": aisbench_argv, "environment": {"AIS_BENCH_DATASETS_CACHE": "/data/inputs"},
        "config_file": str(benchmark_copy),
        "config_sha256": hashlib.sha256(benchmark_copy.read_bytes()).hexdigest(),
    }
    stage_meta = group / ".stage-metadata"
    stage_meta.mkdir()
    (stage_meta / "accuracy.json").write_text(json.dumps(metadata))
    (group / "accuracy.log").write_text(
        "ais_bench --mode all --work-dir /remote/results/single/accuracy /snapshot/aisbench-gpqa.py\n"
    )
    (group / "benchmark-exits.json").write_text('{"accuracy": 0}\n')
    (group / "gpqa-input.json").write_text(json.dumps({"expected": 198, "dataset_sha256": "d" * 64}))
    environment = {
        "server": {"host": {"hostname": "actual-host", "npu": {"generation": "a3"}},
                   "container": {"docker": {"configured_image": "registry/a3:test", "image_id": "sha256:actual"}}}
    }
    (run / "run-source.json").write_text(json.dumps({
        "ai_infra_dev_commit": "e" * 40, "experiment_files_dirty": False,
        "environments": {"single": environment},
    }))

    result = _cli("--evidence", run)

    assert result.returncode == 0, result.stderr
    assert "actual-host" in result.stdout and "sha256:actual" in result.stdout
    assert "vLLM-Ascend：bbbb" in result.stdout and "vLLM Core：cccc" in result.stdout
    assert "vllm.entrypoints.cli.main serve /models/fixture" in result.stdout
    assert "AIS_BENCH_DATASETS_CACHE=/data/inputs ais_bench --mode all" in result.stdout
    assert "198" in result.stdout and "d" * 64 in result.stdout
    assert str(run) in result.stdout and "[实验目录] single/accuracy.py" in result.stdout
    assert hashlib.sha256(benchmark_copy.read_bytes()).hexdigest() in result.stdout
    assert "datasets = []" not in result.stdout


def test_inspect_config_checks_hosts_and_samples_live_containers_by_default(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(SSH))
    from ai_infra_dev.experiment.inspection import cli, context, environment
    from ai_infra_dev.experiment.orchestration import host_prepare

    manifest = tmp_path / "deployment.pkl"
    manifest.write_text("fixture pkl source\n")
    captured = []
    config = _base_deployment()
    monkeypatch.setattr(context, "load_deployment", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(context, "controller_revision", lambda: {"ai_infra_dev_commit": "f" * 40})
    monkeypatch.setattr(
        host_prepare, "prepare_hosts", lambda *_args, **_kwargs: {"server": {"action": "reuse"}}
    )
    monkeypatch.setattr(context, "container_home", lambda _: Path("/home/fixture"))
    monkeypatch.setattr(context, "deployment_networks", lambda _: (SimpleNamespace(
        address="192.0.2.10", env={"HCCL_SOCKET_IFNAME": "data0"}),))

    def capture(service, model, config_paths):
        captured.append((service.host, service.container, model, config_paths))
        return {
            "host": {"hostname": "live-a3", "npu": {"generation": "a3", "model": "Atlas 800I A3"}},
            "container": {"docker": {"configured_image": "registry/a3:test", "image_id": "sha256:live"},
                          "facts": {"python": "/usr/bin/python3"}},
            "software": {"versions": {"vllm": "0.34.0"}},
            "model": {"path": model, "filesystem": "nfs", "index_shards": 0, "index_total_bytes": 0},
            "git": {}, "configs": [], "errors": [],
        }

    monkeypatch.setattr(environment, "capture_environment", capture)
    args = SimpleNamespace(config=manifest, evidence=None, group=None)

    assert cli.inspect_experiment(args) == 0
    output = capsys.readouterr().out
    assert captured == [("fixture-host", "fixture-box", "/models/fixture", ())]
    assert "live-a3" in output and "sha256:live" in output and "Atlas 800I A3" in output
    assert "已运行，可直接复用" in output
    assert "192.0.2.10" in output and "启动服务" not in output


def test_inspect_config_falls_back_when_hosts_unreachable_during_image_selection(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(SSH))
    from ai_infra_dev.experiment import deployment, image_selection
    from ai_infra_dev.experiment.inspection import cli, context
    from ai_infra_dev.experiment.orchestration import host_prepare

    # Build a minimal valid local git worktree so hard-constraint validation runs locally without network.
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-q", "-b", "main", str(origin)], check=True)
    workspace = tmp_path / "workspace"
    main = workspace / "vllm-ascend"
    subprocess.run(["git", "clone", "-q", str(origin), str(main)], check=True)
    git_env = {
        "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.invalid",
        "PATH": "/usr/bin:/bin",
    }
    subprocess.run(["git", "-C", str(main), "checkout", "-b", "main"], check=True, env=git_env)
    files = {
        ".github/vllm-main-verified.commit": f"{'1' * 40}\n",
        ".gitmodules": "",
        "csrc/custom_op.cpp": "// op\n",
        "Dockerfile.a5.openEuler": "FROM swr.cn-north-12.myhuaweicloud.com/atlas_inference/cann:9.3.0-950-openeuler24.03-py3.12\n",
        "requirements.txt": "torch==2.13.0\n",
        "pyproject.toml": '[build-system]\nrequires = ["torch==2.13.0"]\n',
    }
    for rel, content in files.items():
        path = main / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(main), "add", *files], check=True, env=git_env)
    subprocess.run(["git", "-C", str(main), "commit", "-qm", "init"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(main), "push", "-q", "-u", "origin", "main"], check=True, env=git_env)
    worktree = workspace / "wt-offline"
    subprocess.run(["git", "-C", str(main), "worktree", "add", "-q", "-b", "wt-offline", str(worktree), "HEAD"], check=True, env=git_env)

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/accuracy.pkl"
    real_load = deployment.load_deployment

    def load_with_unreachable(path, **kwargs):
        assert kwargs.get("allow_remote_fallback") is True
        return real_load(
            path,
            **kwargs,
            workspace=workspace,
            host_prober=lambda _hosts: (_ for _ in ()).throw(
                RuntimeError("查询远程宿主机 hidevlab-3-51 已有镜像失败：ssh: Could not resolve hostname hidevlab-3-51")
            ),
            build_iterator=lambda *_: (_ for _ in ()).throw(AssertionError("should not query OBS")),
        )

    monkeypatch.setattr(context, "load_deployment", load_with_unreachable)
    monkeypatch.setattr(context, "controller_revision", lambda: {"ai_infra_dev_commit": "f" * 40})
    monkeypatch.setattr(
        host_prepare,
        "prepare_hosts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should skip Ansible when hosts already unreachable")),
    )
    monkeypatch.setattr(image_selection, "_default_workspace", lambda: workspace)

    args = SimpleNamespace(config=manifest, evidence=None, group=["kvoffload"], worktree="wt-offline", coordinator=None)
    assert cli.inspect_experiment(args) == 0
    output = capsys.readouterr().out
    assert "auto（远端不可达，已回退离线预览）" in output
    assert "<不确定（无法连接远程宿主机 hidevlab-3-51、hidevlab-4-52）>" in output
    assert "<不确定（镜像未确定，无法计算容器名）>" in output
    assert "<不确定（未连接宿主机，未探测服务地址）>" in output
    assert "<不确定（无法连接远程宿主机，未采集实机环境）>" in output
    assert "Could not resolve hostname hidevlab-3-51" in output
    assert "mindie-motor-coord" in output
    assert "ais_bench" in output
    assert "mmc-local.conf" in output
    assert "--worktree wt-offline" in output


def test_inspect_config_falls_back_when_host_prepare_reports_unreachable(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(SSH))
    from ai_infra_dev.experiment.inspection import cli, context
    from ai_infra_dev.experiment.orchestration import host_prepare

    manifest = tmp_path / "deployment.pkl"
    manifest.write_text("fixture pkl source\n")
    config = _base_deployment()
    config["image_selection"] = {"mode": "explicit"}
    monkeypatch.setattr(context, "load_deployment", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(context, "controller_revision", lambda: {"ai_infra_dev_commit": "f" * 40})

    def fake_prepare_hosts(_cfg, _logs, *, check_only=False, allow_unreachable=False):
        assert check_only is True and allow_unreachable is True
        return {
            "server": {
                "action": "unreachable",
                "error": "Failed to connect to the host via ssh: ssh: Could not resolve hostname fixture-host",
            },
        }

    monkeypatch.setattr(host_prepare, "prepare_hosts", fake_prepare_hosts)
    args = SimpleNamespace(config=manifest, evidence=None, group=None)

    assert cli.inspect_experiment(args) == 0
    output = capsys.readouterr().out
    flattened = " ".join(output.split())
    assert "fixture-box" in output
    assert "registry/a3:test" in output
    assert "<不确定（无法连接远程宿主机：Failed to connect to the host via ssh: ssh: Could not resolve hostname fixture-host）>" in flattened
    assert "<不确定（无法连接远程宿主机，未采集实机环境）>" in output
    assert "vllm serve /models/fixture" in output
