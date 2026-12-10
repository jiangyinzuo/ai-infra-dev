import hashlib
import json
import os
import runpy
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

DEV = Path(__file__).resolve().parents[1]
EXPERIMENT = DEV / "experiment"
INSTALLER = EXPERIMENT / "vllm-ascend/runtime_prepare.py"
MANIFEST = EXPERIMENT / "deployment-suzhou-a3-team1-133-135.pkl"


@pytest.mark.parametrize(("manifest", "hosts", "use_swr"), [
    (MANIFEST.name, ("suzhou-a3-team1-133", "suzhou-a3-team1-135"), False),
    ("deployment-xiaoqiaoling-a3-24-25.pkl", ("xiaoqiaoling-a3-24", "xiaoqiaoling-a3-25"), False),
    ("deployment-a5-128-129.pkl", ("lianqiuhu-a5-128", "lianqiuhu-a5-129"), False),
    ("deployment-126-127.pkl", ("lianqiuhu-a5-126", "lianqiuhu-a5-127"), False),
    ("deployment-a5-perf-hidevlab-3-51-4-52.pkl", ("hidevlab-3-51", "hidevlab-4-52"), True),
])
def test_prepare_preview_plans_one_shared_runtime_with_configured_image_tag(
    tmp_path, monkeypatch, manifest, hosts, use_swr,
):
    monkeypatch.syspath_prepend(str(DEV))
    from pkl_config import evaluate

    path = EXPERIMENT / manifest
    config = evaluate(path, EXPERIMENT / "deployment-schema.pkl")
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "prepare",
         "--config", str(path), "--dry-run"],
        env={**os.environ, "HOME": str(tmp_path)}, check=False, capture_output=True, text=True, timeout=8,
    )
    assert result.returncode == 0, result.stderr
    worktree = config["vllm_ascend_worktree"]
    assert result.stdout.count(f"工作树 {worktree} 的 runtime") == 1
    repository = ("swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend" if use_swr
                  else "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend")
    for role, host in zip(("prefill", "decode"), hosts, strict=True):
        node = config[role]
        tag = node["image_tag"] or config["image_tag"]
        assert f"{role}  {host}/{node['container']}  镜像 {repository}:{tag}，" in result.stdout
    assert "固化脚本和源码 → 准备并检查 AISBench 输入 → 安装隔离 runtime" in result.stdout
    assert "用 bindfs 创建" in result.stdout
    assert "模型配置与分片" in result.stdout
    assert "Python 导入路径" in result.stdout
    assert "复用容器内已有的 vLLM Core，不同步、固化或安装 Core" in result.stdout
    assert not (tmp_path / "ai-infra-dev-runtime-data").exists()


def test_prepare_check_preview_routes_mixed_hosts_and_respects_tag_overrides(tmp_path):
    manifest = tmp_path / "mixed.pkl"
    manifest.write_text(f'''amends "{MANIFEST.as_uri()}"
image_tag = "test-shared"
prefill {{ host = "hidevlab-3-51" }}
decode {{ image_tag = "test-decode" }}
''')
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "prepare",
         "--config", str(manifest), "--check", "--dry-run"],
        check=True, capture_output=True, text=True, timeout=8,
    )
    prefill, decode = (line for line in result.stdout.splitlines() if " 镜像 " in line)
    assert prefill.startswith("prefill  hidevlab-3-51/")
    assert prefill.endswith(" 镜像 swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:test-shared")
    assert decode.startswith("decode  suzhou-a3-team1-135/")
    assert decode.endswith(" 镜像 harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend:test-decode")


def test_freeze_materializes_each_pkl_variant_as_native_yaml(tmp_path, monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment
    from experiment.orchestration.snapshot import freeze
    from pkl_config import evaluate

    manifest = EXPERIMENT / "deployment-a5-perf-128-129.pkl"
    config = load_deployment(manifest)
    variants = {"dcp-2": (2, 4, 2), "dcp-4": (4, 2, 4), "dcp-8": (8, 1, 8)}
    root = tmp_path / "prepared" / "ai-infra-dev"
    root.parent.mkdir()
    files = freeze(root, config, EXPERIMENT)
    frozen_manifest = root / "code/dev/experiment" / manifest.name
    frozen = evaluate(frozen_manifest, frozen_manifest.with_name("deployment-schema.pkl"))
    for group, (tp, dp, dcp) in variants.items():
        for role in ("prefill", "decode"):
            settings = config["groups"][group][role]
            reference = Path(settings["config"])
            relative = reference.relative_to(root.name)
            assert relative in files
            generated = yaml.safe_load((root.parent / reference).read_text())
            assert generated == frozen["groups"][group][role]
            assert generated["tensor-parallel-size"] == tp
            assert generated["data-parallel-size"] == dp
            if role == "prefill":
                assert generated["decode-context-parallel-size"] == dcp
            else:
                assert "hisparse_config" in generated["attention-config"]


def test_image_only_server_publishes_amended_serve_config_without_a_home_checkout(tmp_path, monkeypatch):
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    from experiment import service_state
    from experiment.deployment import load_deployment
    from experiment.orchestration import snapshot, source_prepare

    home = tmp_path / "container-home"
    base = tmp_path / "base.pkl"
    base.write_text(f'''amends "{(EXPERIMENT / "deployment-schema.pkl").as_uri()}"
server {{
  host = "one-host"
  container = "glm"
  image_url = "registry.test:5000/project/vllm-ascend"
  image_tag = "glm"
  model = "/mnt/models/GLM-5.3"
  devices {{ 0; 1 }}
  port = 8100
  home = {json.dumps(str(home))}
}}
groups {{ ["glm53"] {{ server = new Dynamic {{ `tensor-parallel-size` = 2; `max-model-len` = 4096 }} }} }}
benchmark {{ tasks {{}} }}
served_model = "glm53"
runtime_dir = "~/runtime"
''')
    manifest = tmp_path / "deployment.pkl"
    manifest.write_text('''amends "base.pkl"
server { port = 8200 }
groups { ["glm53"] { server { `max-model-len` = 8192 } } }
''')
    config = load_deployment(manifest)
    assert config["server"]["image"] == "registry.test:5000/project/vllm-ascend:glm"
    assert config["server"]["port"] == 8200
    assert config["server"]["model"] == "/mnt/models/GLM-5.3"

    # Reused images need neither a controller Git HEAD nor an ai-infra-dev checkout in the container.
    def unexpected_git(*args, **kwargs):
        pytest.fail("image-only prepare accessed Git source staging")

    monkeypatch.setattr(source_prepare, "git", unexpected_git)
    revisions, cores = source_prepare.prepare_sources(config, [], [])

    root = tmp_path / "ai-infra-dev"
    files = snapshot.freeze(root, config, tmp_path)
    monkeypatch.setattr(snapshot, "in_container", lambda _host, _container, _python, *args, **kwargs: (sys.executable, *args))
    roots, _ = snapshot.publish(root, config, "prep-test", files, revisions, cores, groups=["glm53"])

    target = home / "runtime/prepared/prep-test/server/ai-infra-dev"
    assert roots == {"server": target}
    assert not (target / "code/vllm-ascend-workspace").exists()
    relative = Path(config["groups"]["glm53"]["server"]["config"]).relative_to(root.name)
    assert yaml.safe_load((target / relative).read_text()) == {"tensor-parallel-size": 2, "max-model-len": 8192}

    # The controller invokes this file by path in a container with a separate sys.path.
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(service_state, "_STATE_DIR", tmp_path)
    with service_state.record(0, "frozen-service"):
        owner = subprocess.check_output([
            sys.executable, str(target / "code/dev/experiment/service_state.py"),
            "inspect", "127.0.0.1", "0", "frozen-service",
        ], cwd=tmp_path, text=True, timeout=5)
    assert owner.strip() == "frozen-service"


@pytest.mark.parametrize("mixed_core", [False, True])
@pytest.mark.parametrize("failure", [None, "inputs", "runtime", "serve-only"])
def test_prepare_publishes_ready_only_after_inputs_and_runtime_pass(tmp_path, monkeypatch, failure, mixed_core, capsys):
    import argparse

    monkeypatch.syspath_prepend(str(DEV.parents[1]))
    from experiment import network
    from experiment.orchestration import (
        benchmark,
        host_prepare,
        run,
        snapshot,
        source_prepare,
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(run, "new_id", lambda: "prepare-test")
    output = tmp_path / "ai-infra-dev-runtime-data/glm53-a3-hisparse-pd/prepared/prepare-test"
    ready = output / "prepared.json"
    group = "p-dcp16-d-hisparse"
    tree = "vllm-ascend-p-dcp-d-hisparse-v2"
    revisions = {tree: "a" * 40}
    cores = {"core-dev": "b" * 40} if mixed_core else {}
    manifest = MANIFEST
    if mixed_core:
        manifest = tmp_path / "deployment.pkl"
        perf_configs = "\n".join(f'[{idx}] {{ config = "{EXPERIMENT.parent}/aisbench/perf/config.py" }}' for idx in range(6))
        manifest.write_text(f'''amends "{MANIFEST.as_uri()}"
env = Map("HCCL_BUFFSIZE", "200").toMapping()
vllm_worktree = "core-dev"
groups {{ ["{group}"] {{ vllm_worktree = null }} }}
benchmark {{
  tasks {{
    {perf_configs}
    [6] {{ config = "{EXPERIMENT.parent}/aisbench/gpqa/config.py" }}
  }}
}}
''')
    baseline = "p-dcp1-d-hisparse"
    expected_groups = [baseline, group] if mixed_core else [group]
    prepared_groups = []
    roots = {role: tmp_path / role / "ai-infra-dev" for role in ("prefill", "decode")}
    monkeypatch.setattr(host_prepare, "prepare_hosts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(source_prepare, "prepare_sources", lambda *_: (revisions, cores))
    addresses = {"suzhou-a3-team1-133": "192.0.2.10", "suzhou-a3-team1-135": "192.0.2.11"}
    monkeypatch.setattr(network, "_interface_address", lambda host, _box, _nic: addresses[host])
    interfaces = {"suzhou-a3-team1-133": "data0.172", "suzhou-a3-team1-135": "data0.3001"}
    monkeypatch.setattr(network, "_discover_data_interface", lambda host, _box: (interfaces[host], addresses[host]))

    def publish(root, config, _preparation_id, files, selected, selected_cores, *, groups):
        assert groups == expected_groups
        assert selected == revisions
        assert selected_cores == cores
        scenario = config["groups"][group]["decode"]["config"]
        assert (output / scenario).is_file() and Path(scenario).relative_to(root.name) in files
        return roots, "digest"

    def check_inputs(config, local_snapshot, checkout, keys, *, prepare):
        assert prepare
        assert failure != "serve-only", "纯部署无需 AISBench 输入"
        assert local_snapshot == output / "ai-infra-dev" and checkout == roots["decode"]
        assert keys == {"perf-c01", "perf-c08", "perf-c16", "perf-c32", "perf-c48", "perf-c64", "accuracy"}
        if failure == "inputs":
            raise RuntimeError(f"{config['decode']['host']} 缺少 synthetic.jsonl")
        return {"accuracy": str(tmp_path / "gpqa_diamond.csv")}

    monkeypatch.setattr(benchmark, "check_inputs", check_inputs)

    def run_runtime(command, **kwargs):
        if command[0] in {"git", "pkl"}:
            return real_run(command, **kwargs)
        assert Path(command[3]).is_relative_to(output / "ai-infra-dev")
        name = command[command.index("--group") + 1]
        prepared_groups.append(name)
        if mixed_core and name == baseline:
            assert command[command.index("--expected-core-commit") + 1] == cores["core-dev"]
        else:
            assert "--expected-core-commit" not in command
        assert not ready.exists()
        if failure == "runtime":
            raise subprocess.CalledProcessError(1, command)
        evidence = output / "prepare-logs" / name / "environment.json"
        evidence.parent.mkdir(parents=True)
        evidence.write_text(json.dumps({"decode": {"host": {"hostname": "actual-d"}}}))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(snapshot, "publish", publish)
    real_run = subprocess.run
    monkeypatch.setattr(run.subprocess, "run", run_runtime)
    parser = argparse.ArgumentParser()
    run.add_arguments(parser)
    args = parser.parse_args(["prepare", "--config", str(manifest),
                              *([] if mixed_core else ["--group", group]), *(["--serve-only"] if failure == "serve-only" else [])])
    if failure in {"inputs", "runtime"}:
        diagnostic = "缺少 synthetic.jsonl" if failure == "inputs" else "修复后重新 prepare"
        with pytest.raises(RuntimeError, match=diagnostic):
            run.execute(args, parser)
        assert not ready.exists()
        assert "prepare 就绪" not in capsys.readouterr().out
        if failure == "inputs":
            assert not prepared_groups
    else:
        assert run.execute(args, parser) == 0
        record = json.loads(ready.read_bytes())
        assert record["prepared_groups"] == prepared_groups == expected_groups
        assert record["source_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
        prepare_invocation = record["prepare_invocation"]
        assert prepare_invocation[prepare_invocation.index("experiment") + 1] == "prepare"
        assert prepare_invocation[prepare_invocation.index("--config") + 1] == str(manifest)
        assert ("--group" in prepare_invocation) is not mixed_core
        assert ("--serve-only" in prepare_invocation) == (failure == "serve-only")
        assert record["revisions"] == revisions and record["core_revisions"] == cores
        assert all(record["environments"][g]["decode"]["host"]["hostname"] == "actual-d" for g in expected_groups)
        from experiment.deployment import load_snapshot

        config = load_snapshot(output / "deployment.yaml")
        for role in ("prefill", "decode"):
            node = config[role]
            assert node["address"] == addresses[node["host"]]
            effective_env = {**config["env"], **node["env"]}
            for name in ("HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
                assert effective_env[name] == interfaces[node["host"]]
        benchmark = config["benchmark"]
        if failure == "serve-only":
            assert benchmark["tasks"] == []
        else:
            assert benchmark["gpqa_inputs"] == {"accuracy": str(tmp_path / "gpqa_diamond.csv")}
        printed = capsys.readouterr().out
        commands = [line for line in printed.splitlines() if " experiment run --prepared " in line]
        assert "prepare 就绪" in printed and commands
        assert all("--output" not in shlex.split(cmd) and str(output) in shlex.split(cmd) for cmd in commands)


@pytest.mark.parametrize("check_only", [False, True])
@pytest.mark.parametrize(("status", "cached", "enough", "explicit_budget"), [
    ("running", True, False, False),
    ("mismatch", True, True, False),
    ("absent", True, False, False),
    ("absent", False, True, False),
    ("absent", False, False, False),
    ("absent", False, True, True),
])
def test_prepare_finishes_image_checks_before_bindfs_creation(
    tmp_path, monkeypatch, status, cached, enough, explicit_budget, check_only,
):
    prepare = runpy.run_path(str(EXPERIMENT / "container_prepare.py"))["_prepare"]
    host_home = tmp_path / "host home"
    monkeypatch.setattr(Path, "home", lambda: host_home)
    bindfs_home = tmp_path / "mounted home"
    image = "registry.test/project/image:test-build"
    model = "/mnt/weight/model"
    node = {"container": "test-pd", "image": image, "bindfs_home": str(bindfs_home), "model": model, "host": "pd-host"}
    if explicit_budget:
        node["image_pull_min_free_bytes"] = 300
    events = []
    root = str(tmp_path / "docker-data")

    def create_on_host(*, name, image, test_home, connection_host):
        assert (name, image, test_home, connection_host) == ("test-pd", node["image"], str(bindfs_home), "pd-host")
        events.append("create")

    monkeypatch.setitem(prepare.__globals__, "_load_host_create", lambda: create_on_host)

    def run(command, **kwargs):
        if command[:3] == ["docker", "container", "inspect"]:
            if status == "absent" and "create" not in events:
                return subprocess.CompletedProcess(command, 1, "", "Error: No such container: test-pd")
            container_image = "sha256:other" if status == "mismatch" else "sha256:installed"
            result = [{"Image": container_image, "State": {"Status": "running"},
                       "Mounts": [{"Type": "bind", "Source": "/mnt", "Destination": "/mnt"}]}]
        elif command[:3] == ["docker", "image", "inspect"]:
            assert command[-1] == image
            if not cached:
                return subprocess.CompletedProcess(command, 1, "", f"Error: No such image: {image}")
            result = [{"Id": "sha256:installed"}]
        elif command[:2] == ["docker", "pull"]:
            assert command[2] == image
            events.append("pull")
            return subprocess.CompletedProcess(command, 0)
        else:
            pytest.fail(f"unexpected command: {command!r}")
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    def check_output(command, **kwargs):
        stat = ["stat", "-f", "-c", "%T", "--", model]
        if command == stat:
            events.append("host-nfs")
            return "nfs\n"
        if command == ["docker", "exec", "test-pd", *stat]:
            events.append("container-nfs")
            return "nfs\n"
        if command[-1] == "{{.DockerRootDir}}":
            return root
        if command[-1] == "{{.OSType}}/{{.Architecture}}":
            return "linux/aarch64"
        assert command == ["docker", "manifest", "inspect", "--verbose", image]
        events.append("manifest")
        return json.dumps([
            {"Descriptor": {"platform": {"os": "linux", "architecture": architecture}},
             "SchemaV2Manifest": {"layers": [{"size": size}]}}
            for architecture, size in (("amd64", 1000), ("arm64", 100))
        ])

    def statvfs(path):
        assert path == root
        events.append("space")
        return SimpleNamespace(f_frsize=10, f_bavail=40 if enough else 39)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", check_output)
    monkeypatch.setattr(prepare.__globals__["os"], "statvfs", statvfs)
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/bindfs")
    if status == "mismatch":
        with pytest.raises(ValueError, match="镜像.*不匹配"):
            prepare(node, check_only=check_only)
        assert events == []
    elif not cached and not enough:
        with pytest.raises(ValueError, match="空间不足，缺少 10 字节"):
            prepare(node, check_only=check_only)
        assert events == ["manifest", "space"]
    else:
        plan = prepare(node, check_only=check_only)
        expected = [] if cached else [*([] if explicit_budget else ["manifest"]), "space"]
        if status == "running":
            assert plan == {"action": "reuse"}
            expected.append("container-nfs")
        else:
            need = None if cached else 300 if explicit_budget else 400
            assert plan == {"action": "create", "pull_min_free_bytes": need}
            expected.append("host-nfs")
            if not check_only:
                expected += [*(["pull"] if not cached else []), "create", "container-nfs"]
        assert events == expected


@pytest.mark.parametrize("old_checkout", [False, True])
def test_create_preflight_requests_checkout_before_pulling(tmp_path, monkeypatch, old_checkout):
    node = {"container": "test-pd", "image": "new-image", "image_pull_min_free_bytes": 1}
    monkeypatch.setenv("HOME", str(tmp_path))
    docker = tmp_path / "docker"
    docker.write_text('''#!/bin/sh
case "$1 $2" in
  'container inspect'|'image inspect') echo "No such $1: $3" >&2; exit 1 ;;
  'info --format') echo "$HOME" ;;
  *) touch "$HOME/unexpected-command"; exit 2 ;;
esac
''')
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    if old_checkout:
        cli = tmp_path / "ai-infra-dev/ssh/container-dev"
        commands = cli / "containers/commands"
        commands.mkdir(parents=True)
        (cli / "__main__.py").touch()
        (commands.parent / "__init__.py").touch()
        (commands / "__init__.py").touch()
        (commands / "create.py").write_text("def execute(args): pass\n")
    result = subprocess.run([sys.executable, "-I", str(EXPERIMENT / "container_prepare.py"), json.dumps(node), "--check"],
                            text=True, capture_output=True, check=True)
    assert json.loads(result.stdout.split("__PD_CONTAINER_PLAN__")[1]) == {"action": "sync-repo"}
    assert ("无法加载 containers create" if old_checkout else "宿主机缺少容器管理入口") in result.stderr
    assert not (tmp_path / "unexpected-command").exists()


@pytest.mark.parametrize(("mount", "model", "fstype", "submounts", "error"), [
    ({"Type": "bind", "Source": "/tmp/bindfs/view"}, "/mnt/weight/glm", "nfs", "", "直接挂载"),
    ({"Type": "volume", "Source": "/mnt"}, "/mnt/weight/glm", "nfs", "", "直接挂载"),
    (None, "/mnt/weight/glm", "nfs", "", "缺少挂载"),
    ({"Type": "bind", "Source": "/mnt"}, "/mnt/weight/glm", "ext4", "nfs /mnt/other", "实际文件系统为 ext4"),
    ({"Type": "bind", "Source": "/mnt"}, "/mnt/weight/glm", "nfs4", "", None),
    ({"Type": "bind", "Source": "/mnt"}, "/data/glm", "xfs", "nfs4 /mnt/weight", None),
    ({"Type": "bind", "Source": "/mnt"}, "/data/glm", "xfs", "nfs /mnt-other", "未检测到所需 NFS"),
])
def test_prepare_checks_the_effective_nfs_mount(monkeypatch, mount, model, fstype, submounts, error):
    prepare = runpy.run_path(str(EXPERIMENT / "container_prepare.py"))["_prepare"]
    node = {"container": "box", "image": "image", "model": model}
    mounts = [dict(mount, Destination="/mnt")] if mount else []
    container = {"Image": "image", "State": {"Status": "running"}, "Mounts": mounts}
    monkeypatch.setitem(prepare.__globals__, "_inspect", lambda kind, _: container if kind == "container" else {"Id": "image"})

    def output(command, **kwargs):
        assert command[:3] == ["docker", "exec", "box"]
        path = model if model.startswith("/mnt/") else "/mnt"
        if command[3:] == ["stat", "-f", "-c", "%T", "--", path]:
            return fstype
        assert path == "/mnt" and command[3:] == ["findmnt", "-rn", "-o", "FSTYPE,TARGET"]
        return submounts

    monkeypatch.setattr(subprocess, "check_output", output)
    if error:
        with pytest.raises(ValueError, match=error):
            prepare(node, check_only=True)
    else:
        assert prepare(node, check_only=True) == {"action": "reuse"}


def test_tiny_model_runtime_preflight_needs_only_model_config(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"weight":"missing.safetensors"}}')
    command = [sys.executable, "-B", str(INSTALLER), "--model-only"]
    tiny = subprocess.run([*command, "--tiny-model", str(tmp_path)], check=False, capture_output=True, text=True, timeout=5)
    assert tiny.returncode == 0, tiny.stderr
    full = subprocess.run([*command, str(tmp_path)], check=False, capture_output=True, text=True, timeout=5)
    assert full.returncode != 0 and "missing.safetensors" in full.stderr


@pytest.mark.parametrize("explicit_core", [False, True])
def test_prepare_can_retry_after_install_failure_without_reinstalling_a_ready_runtime(tmp_path, monkeypatch, explicit_core):
    prepare = runpy.run_path(str(INSTALLER))["_prepare"]
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors.index.json").write_text('{"weight_map":{"weight":"shard.safetensors"}}')
    worktree = tmp_path / "vllm-ascend"
    core = tmp_path / "core-dev" if explicit_core else None
    projects = [str(worktree), *([str(core)] if core else [])]
    runtime = tmp_path / "runtime"
    python = str(runtime / "bin/python")
    phase = "fail"
    installations = 0

    def run(command, *, check, env=None):
        nonlocal installations
        if command[0] == "git":
            subprocess.run(command, check=check)
        elif command[1:3] == ["-m", "venv"]:
            (runtime / "bin").mkdir()
        elif command[1:3] == ["-m", "pip"]:
            installations += 1
            assert env["COMPILE_CUSTOM_KERNELS"] == "0"
            assert command[6:] == [arg for project in projects for arg in ("-e", project)]
            trust = Path(env["XDG_CONFIG_HOME"]) / "git/config"
            assert subprocess.check_output(
                ["git", "config", "--file", str(trust), "--get-all", "safe.directory"], text=True,
            ).splitlines() == projects
            if phase == "fail":
                raise subprocess.CalledProcessError(1, command)
            (runtime / "installed").touch()
        elif not (runtime / "installed").is_file():
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setitem(prepare.__globals__, "subprocess", SimpleNamespace(run=run))
    options = (model, python, "verify import", str(worktree), "revision", str(core) if core else "", "a" * 40 if core else "")
    with pytest.raises(FileNotFoundError, match="shard.safetensors"):
        prepare(*options)
    assert not runtime.exists()
    (model / "shard.safetensors").write_bytes(b"shard")
    with pytest.raises(subprocess.CalledProcessError):
        prepare(*options)
    assert not runtime.exists()

    phase = "success"
    prepare(*options)
    prepare(*options)
    assert installations == 2

    (runtime / "installed").unlink()
    (runtime / "keep").touch()
    with pytest.raises(subprocess.CalledProcessError):
        prepare(*options)
    assert (runtime / "keep").is_file()
    assert installations == 2


@pytest.mark.parametrize("mode", ["unfrozen", "prebuilt", "build"])
def test_prepare_native_artifacts_are_required_before_editable_install(tmp_path, monkeypatch, mode):
    prepare = runpy.run_path(str(INSTALLER))["_prepare"]
    state = prepare.__globals__
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    worktree = tmp_path / "frozen/vllm-ascend"
    package = worktree / "vllm_ascend"
    api = package / state["_OPAPI"]
    extension = package / "vllm_ascend_C.abi3.so"
    runtime = tmp_path / "runtime"
    python = str(runtime / "bin/python")
    installed, built = [], []

    def copy_vendor(checkout, revision, dst):
        assert (checkout, revision, dst) == (worktree, "a" * 40, package)
        api.parent.mkdir(parents=True)
        api.write_bytes(b"vendor")

    def build_extension(executable, checkout):
        assert (executable, checkout) == (python, worktree)
        extension.write_bytes(b"extension")
        built.append(True)

    def run(command, *, check, env=None):
        if command[1:3] == ["-m", "pip"]:
            assert api.read_bytes() == b"vendor"
            assert extension.read_bytes() == b"extension"
            assert command[-2:] == ["-e", str(worktree)] and env["COMPILE_CUSTOM_KERNELS"] == "0"
            installed.append(True)

    monkeypatch.setitem(state, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setitem(state, "_reuse_image_vendor", copy_vendor)
    monkeypatch.setitem(state, "_build_extension", build_extension)
    options = (model, python, "verify import", str(worktree), "a" * 40, "", "", "aclnnExample")
    if mode == "unfrozen":
        with pytest.raises(FileNotFoundError, match="工作树缺少原生产物.*在冻结目录准备产物"):
            prepare(*options)
        assert not runtime.exists() and not installed
    else:
        if mode == "prebuilt":
            copy_vendor(worktree, "a" * 40, package)
            extension.write_bytes(b"extension")
        prepare(*options, frozen=True)
        assert installed == [True]
    assert built == ([True] if mode == "build" else [])


@pytest.mark.parametrize("changed", ["binding", "kernel", "unrelated-adapter"])
def test_native_vendor_reuse_checks_operator_sources(tmp_path, monkeypatch, changed):
    reuse = runpy.run_path(str(INSTALLER))["_reuse_image_vendor"]
    state = reuse.__globals__
    image = tmp_path / "image"
    image.mkdir()

    def git(repo, *args):
        return subprocess.check_output(["git", "-C", str(repo), "-c", "user.name=Smoke",
                                        "-c", "user.email=smoke@example.test", *args], text=True).strip()

    paths = {
        "binding": "csrc/torch_binding.cpp",
        "kernel": "csrc/ops/op_kernel/kernel.cpp",
        "unrelated-adapter": "csrc/ops/op_kernel/example_torch_adpt.h",
    }
    for name in paths.values():
        path = image / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("image source\n")
    git(image, "init", "-q")
    git(image, "add", "csrc")
    git(image, "commit", "-qm", "image native sources")
    deploy = tmp_path / "deploy"
    git(image, "worktree", "add", "-q", "--detach", str(deploy))
    (deploy / paths[changed]).write_text("changed source\n")
    git(deploy, "commit", "-qam", "change native source")
    api = image / "vllm_ascend" / state["_OPAPI"]
    api.parent.mkdir(parents=True)
    api.write_bytes(b"image vendor")
    (api.parent / "api-link.so").symlink_to(api.name)
    monkeypatch.setitem(state, "find_spec", lambda _: SimpleNamespace(origin=str(image / "vllm_ascend/__init__.py")))
    target = deploy / "vllm_ascend"
    commit = git(deploy, "rev-parse", "HEAD")
    if changed != "binding":
        with pytest.raises(ValueError, match="ACLNN 构建源码.*不一致"):
            reuse(deploy, commit, target)
        assert not target.exists()
    else:
        reuse(deploy, commit, target)
        assert (target / state["_OPAPI"]).read_bytes() == b"image vendor"
        link = target / state["_OPAPI"].parent / "api-link.so"
        assert link.is_symlink() and link.resolve() == target / state["_OPAPI"]


@pytest.mark.parametrize("installed", [False, True])
def test_runtime_check_reuses_image_core_or_reports_missing_distribution(tmp_path, monkeypatch, capsys, installed):
    from importlib.metadata import PackageNotFoundError

    check = runpy.run_path(str(INSTALLER.with_name("runtime_check.py")))["_check_image_core"]
    site = tmp_path / "container" / "site-packages"
    origin = site / "vllm/__init__.py"
    monkeypatch.setitem(check.__globals__, "find_spec", lambda _: SimpleNamespace(origin=str(origin)) if installed else None)

    def distribution(_):
        if not installed:
            raise PackageNotFoundError("vllm")
        return SimpleNamespace(locate_file=lambda name: site / name, version="0.34.0+empty")

    monkeypatch.setitem(check.__globals__, "distribution", distribution)
    if not installed:
        with pytest.raises(ValueError, match="容器内未安装 vLLM Core.*vllm_worktree"):
            check()
    else:
        check()
        assert f"{origin}（容器内安装，版本 0.34.0+empty）" in capsys.readouterr().out


def test_prepare_shows_remote_diagnostics_and_keeps_them_in_each_log(tmp_path, monkeypatch, capfdbinary):
    monkeypatch.syspath_prepend(str(EXPERIMENT / "vllm-ascend"))
    import deploy

    config = deploy.load_deployment(MANIFEST)
    plan = deploy.services(config, "p-dcp16-d-hisparse", EXPERIMENT, dry_run=True)
    diagnostics = {
        config["prefill"]["host"]: ("model shards checked", "import path verified", 0),
        config["decode"]["host"]: ("model config checked", "missing operator symbol", 17),
    }
    script = "import sys; print(sys.argv[1], flush=True); print(sys.argv[2], file=sys.stderr); sys.exit(int(sys.argv[3]))"

    def transport(host, _container, *_command):
        first, second, status = diagnostics[host]
        return [sys.executable, "-c", script, first, second, str(status)]

    monkeypatch.setattr(deploy, "in_container", transport)
    with pytest.raises(RuntimeError, match=r"decode runtime 准备失败（17）"):
        deploy._preflight(plan, tmp_path, prepare=True)

    terminal = capfdbinary.readouterr().out
    prefill = (tmp_path / "prefill-prepare.log").read_bytes()
    decode = (tmp_path / "decode-prepare.log").read_bytes()
    assert prefill == b"model shards checked\nimport path verified\n"
    assert decode == b"model config checked\nmissing operator symbol\n"
    assert terminal.index(prefill) < terminal.index(decode)
    assert "prefill runtime 准备通过".encode() in terminal
    assert "decode runtime 准备通过".encode() not in terminal


@pytest.mark.parametrize("mode", [
    "check", "standalone-check", "apply", "wrong-image", "wrong-network", "missing-bindfs", "dead", "paused", "explicit-address",
    "repair-bindfs", "repair-repo", "repo-read-only", "repo-sync-failure",
])
def test_ansible_checks_both_hosts_before_creating_or_starting_containers(tmp_path, monkeypatch, capfdbinary, mode):
    if shutil.which("ansible-playbook") is None:
        pytest.skip("ansible-playbook is required for this integration check")
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.orchestration import host_prepare

    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/sh
case "$1 $2 $3" in
  'container inspect pd-p')
    if test ! -f "$HOME/created"; then echo 'Error: No such container: pd-p' >&2; exit 1; fi
    printf '[{"Image":"sha256:ready","State":{"Status":"running"},"Mounts":[{"Type":"bind","Source":"/mnt","Destination":"/mnt"}]}]\\n' ;;
  'container inspect jiangyinzuo-pd-d')
    printf '[{"Id":"decode-id","Image":"sha256:ready","State":{"Status":"%s"},"HostConfig":{"NetworkMode":"%s"},"Mounts":[{"Type":"bind","Source":"/mnt","Destination":"/mnt"}]}]\\n' "$PD_STATUS_D" "$PD_NETWORK_D" ;;
  'exec pd-p stat'|'exec jiangyinzuo-pd-d stat') echo nfs ;;
  'image inspect image-p')
    if test ! -f "$HOME/pulled"; then echo 'Error: No such image: image-p' >&2; exit 1; fi
    printf '%s\\n' '[{"Id":"sha256:ready"}]' ;;
  'image inspect image-d') printf '[{"Id":"sha256:%s"}]\\n' "$PD_IMAGE_D" ;;
  'info --format '*) printf '%s\\n' "$HOME" ;;
  'pull image-p ') touch "$HOME/pulled"; echo 'pulled image-p' ;;
  *) exit 22 ;;
esac
""")
    docker.chmod(0o755)
    stat_cli = tmp_path / "stat"
    stat_cli.write_text('#!/bin/sh\nif [ "$*" = "-f -c %T -- /mnt/weight/glm" ]; then echo nfs; else exec /usr/bin/stat "$@"; fi\n')
    stat_cli.chmod(0o755)
    bindfs = tmp_path / "bindfs"
    bindfs.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PD_IMAGE_D", "wrong" if mode == "wrong-image" else "ready")
    monkeypatch.setenv("PD_NETWORK_D", "bridge" if mode in ("wrong-network", "explicit-address", "standalone-check") else "host")
    monkeypatch.setenv("PD_STATUS_D", mode if mode in ("dead", "paused") else "exited")
    if mode in {"missing-bindfs", "repair-bindfs"}:
        (tmp_path / "bindfs-missing-on-decode").touch()
    monkeypatch.setenv("ANSIBLE_LOCAL_TEMP", str(tmp_path / "ansible-tmp"))
    cli = tmp_path / "ai-infra-dev/ssh/container-dev/__main__.py"
    cli.parent.mkdir(parents=True)
    cli.touch()
    recovery = cli.parent / "containers/commands/recovery_and_start.py"
    recovery.parent.mkdir(parents=True)
    (recovery.parent / "create.py").write_text('''\
from pathlib import Path

def create_on_host(*, name, image, connection_host, test_home):
    assert (name, image, connection_host) == ('pd-p', 'image-p', 'pd-prefill')
    Path.home().joinpath('created').touch()
    print('bindfs ready', flush=True)
''')
    recovery.write_text('''\
from pathlib import Path

class ContainerRebuildRequired(ValueError):
    pass

class BindfsRequired(ContainerRebuildRequired):
    pass

def recover_and_start(name, *, expected_stopped_id, check_only):
    assert (name, expected_stopped_id) == ('jiangyinzuo-pd-d', 'decode-id')
    if Path.home().joinpath('bindfs-missing-on-decode').exists():
        raise BindfsRequired('宿主机缺少 bindfs')
    if check_only:
        print('plan recover pd-d', flush=True)
    else:
        Path.home().joinpath('started').touch()
        print('recovered pd-d', flush=True)
''')
    config = {
        "prefill": {"host": "pd-prefill", "container": "pd-p", "image": "image-p", "image_pull_min_free_bytes": 1, "model": "/mnt/weight/glm"},
        "decode": {"host": "pd-decode", "container": "jiangyinzuo-pd-d", "image": "image-d", "model": "/mnt/weight/glm"},
    }
    if mode == "explicit-address":
        config["decode"]["address"] = "192.0.2.2"
    if mode == "standalone-check":
        config = {"server": config["decode"]}
    build_inventory = host_prepare._inventory

    def inventory(nodes):
        data = build_inventory(nodes)
        data["all"]["vars"]["ansible_connection"] = "local"
        return data

    monkeypatch.setattr(host_prepare, "_inventory", inventory)
    monkeypatch.setattr(host_prepare, "on_host", lambda _host, _python, *args: [sys.executable, *args])
    monkeypatch.syspath_prepend(str(host_prepare.CONTAINER_DEV_DIR))
    from workflow import bindfs, update_git_repo
    repairs = []
    if mode in {"repair-repo", "repo-read-only", "repo-sync-failure"}:
        recovery.unlink()

    def repair(action, host):
        assert host == "pd-decode"
        repairs.append(action)
        assert not any((tmp_path / name).exists() for name in ("pulled", "created", "started"))
        if mode == "repo-sync-failure":
            raise subprocess.CalledProcessError(2, ["git"], stderr="remote checkout has local changes\n")
        if mode == "repair-bindfs":
            assert action == "install-bindfs"
            (tmp_path / "bindfs-missing-on-decode").unlink()
        else:
            assert action == "sync-repo"
            recovery.write_text("class ContainerRebuildRequired(ValueError): pass\n"
                                "def recover_and_start(name, *, expected_stopped_id, check_only):\n"
                                "    from pathlib import Path\n"
                                "    if not check_only: Path.home().joinpath('started').touch()\n"
                                "    print('recovered pd-d')\n")
        print("repaired", flush=True)
        subprocess.run(["sh", "-c", "echo native-stdout; echo native-stderr >&2"], check=True)
        return 0

    def update(host, *, ai_infra_dev_only):
        assert ai_infra_dev_only
        return repair("sync-repo", host)

    monkeypatch.setattr(update_git_repo, "update", update)
    monkeypatch.setattr(bindfs, "install", lambda host: repair("install-bindfs", host))
    applies = mode in {"apply", "repair-bindfs", "repair-repo"}
    replacements = {
        "wrong-image": "与清单的 image-d 不匹配",
        "wrong-network": "自动发现地址需要 host 网络",
        "missing-bindfs": "宿主机缺少 bindfs",
        "dead": "当前为 dead，不能恢复启动",
    }
    blocked = {**replacements, "paused": "当前为 paused，不能自动启动"}
    if mode == "missing-bindfs":
        with pytest.raises(RuntimeError, match="install-bindfs"):
            host_prepare.prepare_hosts(config, tmp_path, check_only=True)
    elif mode in {"repo-read-only", "repo-sync-failure"}:
        diagnostic = "sync-repo.*失败（2）" if mode == "repo-sync-failure" else "sync-repo"
        with pytest.raises(RuntimeError, match=diagnostic):
            host_prepare.prepare_hosts(config, tmp_path, check_only=mode == "repo-read-only")
    elif mode in blocked:
        with pytest.raises(RuntimeError, match="宿主机检查失败.*未开始准备操作"):
            host_prepare.prepare_hosts(config, tmp_path)
    else:
        host_prepare.prepare_hosts(config, tmp_path, check_only=not applies)
    host_log = (tmp_path / "host-prepare.log").read_bytes()
    terminal = capfdbinary.readouterr().out
    assert host_log in terminal
    assert ("计划使用 bindfs 创建容器 pd-p".encode() in host_log) == (mode != "standalone-check")
    expected = ("无法加载 recover-and-start" if mode in {"repair-repo", "repo-read-only", "repo-sync-failure"}
                else "宿主机缺少 bindfs" if mode == "repair-bindfs" else blocked.get(mode, "plan recover pd-d"))
    assert expected.encode() in host_log
    command = (b'python3 "$HOME/ai-infra-dev/ssh/container-dev" '
               b'containers delete --host pd-decode --name jiangyinzuo-pd-d --keep-bindfs')
    assert (command in {line.strip() for line in host_log.splitlines()}) == (mode in replacements or mode == "repair-bindfs")
    assert b"containers delete --host pd-prefill" not in host_log
    assert len(repairs) == int(mode in {"repair-bindfs", "repair-repo", "repo-sync-failure"})
    if repairs:
        repair_log = (tmp_path / f"pd-decode-{repairs[0]}.log").read_bytes()
        assert repair_log in terminal
        if mode == "repo-sync-failure":
            assert b"remote checkout has local changes" in repair_log
        else:
            assert b"repaired\nnative-stdout\nnative-stderr\n" in repair_log
    else:
        assert not list(tmp_path.glob("pd-decode-*.log"))
    for name in ("pulled", "created", "started"):
        assert (tmp_path / name).is_file() == applies
    if applies:
        action_log = (tmp_path / "prefill-container-prepare.log").read_bytes()
        assert action_log in terminal
        assert action_log.index(b"pulled image-p") < action_log.index(b"bindfs ready")
        recovery_log = (tmp_path / "decode-container-prepare.log").read_bytes()
        assert recovery_log in terminal and b"recovered pd-d" in recovery_log
    else:
        assert not (tmp_path / "decode-container-prepare.log").exists()


@pytest.mark.parametrize(("problem", "diagnostic"), [
    (None, "可复用 1/1 条成功预测"),
    ("explicit-stage", "可复用 1/1 条成功预测"),
    ("local-not-diamond", "--reuse 需要完整 GPQA Diamond 精度任务"),
    ("scenario", "续跑要求部署配置一致：prefill.yaml"),
    ("model", "续跑要求模型和 tokenizer 一致"),
    ("revision", "续跑要求 P/D 工作树提交一致"),
    ("core", "续跑要求 P/D 的 Core 工作树提交一致"),
    ("dataset", "续跑要求 GPQA 数据集一致"),
])
def test_prepare_reuse_checks_the_selected_archive_without_provisioning(tmp_path, monkeypatch, capsys, problem, diagnostic):
    import yaml

    monkeypatch.syspath_prepend(str(EXPERIMENT / "vllm-ascend"))
    monkeypatch.syspath_prepend(str(DEV))
    import deploy
    from experiment.orchestration import benchmark

    group = "p-dcp16-d-hisparse"
    config = deploy.load_deployment(MANIFEST)
    task = next(t for t in config["benchmark"]["tasks"] if t["name"] == "accuracy")
    native = {"abbr": "GPQA_diamond", "path": "ais_bench/datasets/gpqa/", "name": "gpqa_diamond.csv",
              "type": "ais_bench.benchmark.datasets.gpqa.GPQADataset"}
    task_file = tmp_path / "local task.py"
    other = {**native, "type": "ais_bench.benchmark.datasets.gpqa.GPQASimpleEvalDataset"}
    datasets = [other if problem == "local-not-diamond" else native]
    task_file.write_text(f"datasets = {datasets!r}\nmodels = [{{'abbr': 'model'}}]\n")
    task["config"] = str(task_file)
    label, input_file = "accuracy", "gpqa-input.json"
    if problem in (None, "explicit-stage"):
        config["benchmark"]["tasks"].append({**task, "name": "diamond"})
        label, input_file = "accuracy-diamond", "accuracy-diamond-input.json"
        other_config = tmp_path / "different task.py"
        other_config.write_text(f"datasets = {[other]!r}\nmodels = [{{'abbr': 'model'}}]\n")
        task["config"] = str(other_config)
    monkeypatch.setattr(deploy, "load_deployment", lambda _: config)
    dataset = b",,,,,,,Question?,Right,Wrong1,Wrong2,Wrong3\n"
    source = benchmark.dataset_cache(config, tmp_path) / native["path"] / native["name"]
    source.parent.mkdir(parents=True)
    source.write_bytes(dataset)
    stale_task = tmp_path / "ai-infra-dev" / task_file.name
    stale_task.parent.mkdir()
    stale_task.write_text(f"datasets = {[native]!r}\nmodels = [{{'abbr': 'model'}}]\n")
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
    executable = bin_dir / "ais_bench"
    executable.touch(mode=0o755)
    prompt, gold = benchmark.gpqa_questions(dataset)[0]
    predictions = tmp_path / "GPQA_diamond.jsonl"
    predictions.write_text(json.dumps({"data_abbr": "GPQA_diamond", "id": 0, "uuid": "saved", "success": True,
                                       "prediction": "Answer: " + gold, "origin_prompt": [{"prompt": prompt}], "gold": gold}) + "\n")
    with tarfile.open(tmp_path / "aisbench-results.tar.gz", "w:gz") as archive:
        archive.add(predictions, arcname=f"old/{group}/{label}/time/predictions/model/{predictions.name}")
    (tmp_path / f"{label}.py").write_bytes(task_file.read_bytes())
    for role in ("prefill", "decode"):
        scenario = config["groups"][group][role]["config"].copy()
        if problem == "scenario" and role == "prefill":
            scenario["max-num-seqs"] += 1
        (tmp_path / f"{role}.yaml").write_text("# original YAML\n" + yaml.safe_dump(scenario))
    launch = {"commit": "a" * 40}
    if problem == "core":
        launch["core_commit"] = "b" * 40
    (tmp_path / "launch.json").write_text(json.dumps([launch] * 2))
    model_path = config["decode"]["model"] if problem != "model" else "/different/weights"
    (tmp_path / input_file).write_text(json.dumps({
        "model": {"served": config["served_model"], **dict.fromkeys(("prefill", "decode", "tokenizer"), model_path)},
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "aisbench_args": task["aisbench_args"],
    }))

    def container_home(_node):
        assert problem not in ("model", "scenario"), "配置不兼容时应在 SSH 前失败"
        return tmp_path

    def in_container(_host, _container, *command, attach_stdin=False):
        if command[0] == "bash":
            assert attach_stdin
            args = shlex.split(command[-1])
            offset = args.index("python3")
            return [*args[:offset], f"PATH={bin_dir}", f"PYTHONPATH={tmp_path}", sys.executable, *args[offset + 1:]]
        assert command == ("cat", "--", str(source))
        assert problem != "local-not-diamond"
        content = dataset.replace(b"Right", b"Different") if problem == "dataset" else dataset
        return [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({content!r})"]

    monkeypatch.setattr(deploy, "container_home", container_home)
    monkeypatch.setattr(deploy, "_remote_revision", lambda *_: ("b" if problem == "revision" else "a") * 40)
    monkeypatch.setattr(benchmark, "in_container", in_container)
    monkeypatch.chdir(tmp_path)
    options = ["--stage", label] if problem == "explicit-stage" else []
    monkeypatch.setattr(sys, "argv", ["deploy.py", str(MANIFEST), "--group", group, "--prepare", "--reuse", str(tmp_path), *options])
    compatible = problem in (None, "explicit-stage")
    assert deploy.main() == int(not compatible)
    captured = capsys.readouterr()
    assert diagnostic in (captured.out if compatible else captured.err)
    assert not list(tmp_path.glob("*-prepare.log"))
