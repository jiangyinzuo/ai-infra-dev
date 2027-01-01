import hashlib
import json
import runpy
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import load_manifest_offline

DEV = Path(__file__).resolve().parents[2]
EXPERIMENT = DEV / "experiment"
INSTALLER = EXPERIMENT / "vllm-ascend/runtime_prepare.py"
MANIFESTS = DEV / "configs/experiment/manifests"
MANIFEST = MANIFESTS / "a3/suzhou-hisparse-133-135.pkl"


@pytest.mark.parametrize(("manifest", "hosts", "use_swr"), [
    ("a3/suzhou-hisparse-133-135.pkl", ("suzhou-a3-team1-133", "suzhou-a3-team1-135"), False),
    ("a3/xiaoqiaoling-hisparse-24-25.pkl", ("xiaoqiaoling-a3-24", "xiaoqiaoling-a3-25"), False),
    ("a5-lianqiuhu/hisparse-128-129.pkl", ("lianqiuhu-a5-128", "lianqiuhu-a5-129"), False),
    ("a5-lianqiuhu/hisparse-126-127.pkl", ("lianqiuhu-a5-126", "lianqiuhu-a5-127"), False),
    ("a5-hidevlab/perf.pkl", ("hidevlab-3-51", "hidevlab-4-52"), True),
])
def test_manifest_routes_swr_or_harbor_and_computes_deterministic_container_names(monkeypatch, manifest, hosts, use_swr):
    config = load_manifest_offline(MANIFESTS / manifest, monkeypatch, tag="test-auto")
    repository = ("swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend" if use_swr
                  else "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend")
    for role, host in zip(("prefill", "decode"), hosts, strict=True):
        node = config[role]
        assert node["host"] == host
        assert node["image"] == f"{repository}:test-auto"
        assert node["container"].startswith("jiangyinzuo-bindfs-test-auto-")
        assert node["container"].endswith("-v1")
    if MANIFESTS / manifest == MANIFEST:
        # suzhou-133 指定了 bindfs_home，容器名 hash 必须与默认 HOME 的 decode 节点区分。
        assert config["prefill"]["container"] != config["decode"]["container"]
    else:
        assert config["prefill"]["container"] == config["decode"]["container"]


def test_explicit_tag_overrides_route_mixed_hosts_without_remote_calls(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.deployment import load_deployment
    from ai_infra_dev.common.container import container_name

    manifest = tmp_path / "mixed.pkl"
    manifest.write_text(f'''amends "{MANIFEST.as_uri()}"
image_tag = "test-shared"
prefill {{ host = "hidevlab-3-51" }}
decode {{ image_tag = "test-decode" }}
''')
    config = load_deployment(manifest)
    assert config["prefill"]["image"] == "swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:test-shared"
    assert config["decode"]["image"] == "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend:test-decode"
    assert config["prefill"]["container"] == container_name(
        config["prefill"]["image"], bindfs=True, home=config["prefill"]["bindfs_home"]
    )
    assert config["decode"]["container"] == container_name(config["decode"]["image"], bindfs=True)


def test_controller_revision_requires_a_clean_matching_checkout(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import provenance

    repo = tmp_path / "controller"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "test"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.invalid"], check=True)
    tracked = repo / "tracked.py"
    tracked.write_text("value = 1\n")
    subprocess.run(["git", "-C", str(repo), "add", "tracked.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "initial"], check=True)
    expected = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(provenance, "REPO_ROOT", repo)
    assert provenance.require_controller_revision(expected) == expected

    (repo / "untracked.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="未提交改动"):
        provenance.require_controller_revision(expected)
    (repo / "untracked.py").unlink()
    tracked.write_text("value = 2\n")
    with pytest.raises(ValueError, match="未提交改动"):
        provenance.require_controller_revision(expected)
    subprocess.run(["git", "-C", str(repo), "add", "tracked.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "second"], check=True)
    with pytest.raises(ValueError, match="runtime 记录要求"):
        provenance.require_controller_revision(expected)


def test_run_creates_one_runtime_and_resumes_without_a_repo_snapshot(tmp_path, monkeypatch, capsys):
    import argparse
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(DEV.parents[1]))
    monkeypatch.setenv("HOME", str(tmp_path))
    from ai_infra_dev.experiment.cli import add_arguments
    from ai_infra_dev.experiment.orchestration import host_prepare, run, source_prepare

    manifest = MANIFESTS / "a5-lianqiuhu/perf-128-129.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    config["runtime_dir"] = str(tmp_path / "experiments")
    config["benchmark"]["tasks"] = []
    group = "dcp-2"
    config["groups"] = {group: config["groups"][group]}
    tree = config["vllm_ascend_worktree"]
    commit = "a" * 40
    runtime = tmp_path / "experiments" / "test-run"
    source_dirs = {role: runtime / role / "sources" for role in ("prefill", "decode")}
    monkeypatch.setattr(run, "new_id", lambda: "test-run")
    monkeypatch.setattr(run, "load_deployment", lambda _path: config)
    monkeypatch.setattr(run, "require_controller_revision", lambda _expected=None: commit)
    monkeypatch.setattr(run, "_deploy_command", lambda _config, _manifest, name, _source, *opts:
                        ["fake-deploy", "--group", name, *map(str, opts)])
    monkeypatch.setattr(host_prepare, "prepare_hosts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(source_prepare, "prepare_sources", lambda *_args, **_kwargs:
                        ({tree: commit}, {}, source_dirs))
    monkeypatch.setattr(run, "publish_memcache_configs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run, "deployment_networks", lambda *_args, **_kwargs: [
        SimpleNamespace(address="192.0.2.10", env={}), SimpleNamespace(address="192.0.2.11", env={}),
    ])

    def execute_deploy(command, **_kwargs):
        assert command[0] == "fake-deploy"
        if "--prepare" in command:
            evidence = runtime / "setup-logs" / group / "environment.json"
            evidence.parent.mkdir(parents=True, exist_ok=True)
            evidence.write_text(json.dumps({role: {"host": {"hostname": role}} for role in ("prefill", "decode")}))
        else:
            assert "--dry-run" in command
        return 0

    monkeypatch.setattr(run, "run_script", execute_deploy)
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["run", "--config", str(manifest), "--group", group, "--npu-not-ready"])
    assert run.execute(args, parser) == 0

    record = json.loads((runtime / "runtime.json").read_text())
    resolved = yaml.safe_load((runtime / "deployment.yaml").read_bytes())
    assert record["ai_infra_dev_commit"] == commit
    assert record["groups"] == [group]
    assert set(resolved["groups"]) == {group}
    assert not (runtime / "ai-infra-dev").exists()
    assert not (runtime / "prefill" / "ai-infra-dev").exists()
    output = capsys.readouterr().out
    assert "环境就绪，等待 NPU" in output
    assert f"experiment run --runtime-dir {runtime}" in output

    args = parser.parse_args(["inspect", "--evidence", str(runtime)])
    from ai_infra_dev.experiment.inspection import cli as inspect_cli

    assert inspect_cli.inspect_experiment(args) == 0
    assert f"experiment run --runtime-dir {runtime}" in capsys.readouterr().out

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

    def create_on_host(*, image, test_home, connection_host):
        assert (image, test_home, connection_host) == (node["image"], str(bindfs_home), "pd-host")
        events.append("create")
        return "test-pd"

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
        repo = tmp_path / "ai-infra-dev"
        commands = repo / "ai_infra_dev/host/containers/commands"
        commands.mkdir(parents=True)
        (repo / "__main__.py").touch()
        for pkg in (repo / "ai_infra_dev", repo / "ai_infra_dev/host", commands.parent, commands):
            (pkg / "__init__.py").touch()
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
        with pytest.raises(FileNotFoundError, match="工作树缺少原生产物.*在独立部署工作树准备产物"):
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


def test_prepare_shows_only_failed_diagnostics_and_keeps_each_log(tmp_path, monkeypatch, capfdbinary):
    monkeypatch.syspath_prepend(str(EXPERIMENT / "vllm-ascend"))
    import deploy

    config = load_manifest_offline(MANIFEST, monkeypatch)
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
    assert prefill not in terminal and decode in terminal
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
    from ai_infra_dev.experiment.orchestration import host_prepare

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
    repo = tmp_path / "ai-infra-dev"
    repo.mkdir(parents=True)
    (repo / "__main__.py").touch()
    recovery = repo / "ai_infra_dev/host/containers/commands/recovery_and_start.py"
    recovery.parent.mkdir(parents=True)
    for pkg in (repo / "ai_infra_dev", repo / "ai_infra_dev/host", recovery.parents[1], recovery.parent):
        (pkg / "__init__.py").touch()
    (recovery.parent / "create.py").write_text('''\
from pathlib import Path

def create_on_host(*, image, connection_host, test_home):
    assert (image, connection_host) == ('image-p', 'pd-prefill')
    Path.home().joinpath('created').touch()
    print('bindfs ready', flush=True)
    return 'pd-p'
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
    if mode in {"repair-repo", "repo-read-only", "repo-sync-failure"}:
        recovery.rename(tmp_path / "original-recovery")
    # Use the real CLI arguments and the actual stdout/stderr redirection.
    helper = tmp_path / "repair.sh"
    helper.write_text("""set -eu
test "$1" = --no-hints
test ! -f pulled && test ! -f created && test ! -f started || exit 42
case "$*" in
  '--no-hints repo-update dev-env --ai-infra-dev-only --host pd-decode')
    if test "$MODE" = repo-sync-failure; then echo 'remote checkout has local changes' >&2; exit 2; fi
    mv original-recovery "$RECOVERY" ;;
  '--no-hints binaries install-bindfs --host pd-decode') rm bindfs-missing-on-decode ;;
  *) exit 43 ;;
esac
echo repaired
echo native-stdout
echo native-stderr >&2
""")
    monkeypatch.setenv("MODE", mode)
    monkeypatch.setenv("RECOVERY", str(recovery))
    original = host_prepare.devtools_command

    def devtools(*args, **kwargs):
        return ["sh", str(helper), *original(*args, **kwargs)[2:]]

    monkeypatch.setattr(host_prepare, "devtools_command", devtools)
    monkeypatch.chdir(tmp_path)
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
    assert str(tmp_path / "host-prepare.log").encode() in terminal
    if applies:
        assert host_log not in terminal
    elif mode in blocked:
        assert blocked[mode].encode() in terminal
    assert ("计划使用 bindfs 创建容器 pd-p".encode() in host_log) == (mode != "standalone-check")
    expected = ("无法加载 recover-and-start" if mode in {"repair-repo", "repo-read-only", "repo-sync-failure"}
                else "宿主机缺少 bindfs" if mode == "repair-bindfs" else blocked.get(mode, "plan recover pd-d"))
    assert expected.encode() in host_log
    command = (b'python3 "$HOME/ai-infra-dev" '
               b'containers delete --host pd-decode --name jiangyinzuo-pd-d --keep-bindfs')
    assert (command in {line.strip() for line in host_log.splitlines()}) == (mode in replacements or mode == "repair-bindfs")
    assert b"containers delete --host pd-prefill" not in host_log
    repairs = list(tmp_path.glob("pd-decode-*.log"))
    assert len(repairs) == int(mode in {"repair-bindfs", "repair-repo", "repo-sync-failure"})
    if repairs:
        repair_log = repairs[0].read_bytes()
        if mode == "repo-sync-failure":
            assert b"remote checkout has local changes" in repair_log and repair_log in terminal
        else:
            assert b"repaired\nnative-stdout\nnative-stderr\n" in repair_log and repair_log not in terminal
    else:
        assert not list(tmp_path.glob("pd-decode-*.log"))
    for name in ("pulled", "created", "started"):
        assert (tmp_path / name).is_file() == applies
    if applies:
        action_log = (tmp_path / "prefill-container-prepare.log").read_bytes()
        assert action_log not in terminal and b"prefill-container-prepare.log" in terminal
        assert action_log.index(b"pulled image-p") < action_log.index(b"bindfs ready")
        recovery_log = (tmp_path / "decode-container-prepare.log").read_bytes()
        assert recovery_log not in terminal and b"recovered pd-d" in recovery_log
        assert b"decode-container-prepare.log" in terminal
    else:
        assert not (tmp_path / "decode-container-prepare.log").exists()

@pytest.mark.parametrize(("problem", "diagnostic"), [
    (None, "GPQA 续跑兼容性检查通过：可复用 1/1 条成功预测"),
    ("non-gpqa", "--reuse 需要完整 GPQA Diamond 精度任务"),
    ("scenario", "续跑要求部署配置一致：prefill.yaml"),
    ("model", "续跑要求模型和 tokenizer 一致"),
    ("revision", "续跑要求 P/D 工作树提交一致"),
    ("core", "续跑要求 P/D 的 Core 工作树提交一致"),
    ("dataset", "续跑要求 GPQA 数据集一致"),
])
def test_run_reuse_checks_the_selected_archive_before_installing_runtime(
    tmp_path, monkeypatch, capsys, problem, diagnostic,
):
    import argparse
    import yaml

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.cli import add_arguments
    from ai_infra_dev.experiment.orchestration import benchmark, host_prepare, run, source_prepare

    manifest = MANIFEST
    config = load_manifest_offline(manifest, monkeypatch)
    group = "p-dcp16-d-hisparse"
    config["runtime_dir"] = str(tmp_path / "experiment-runtime")
    task = next(item for item in config["benchmark"]["tasks"] if item["name"] == "accuracy")
    task["name"] = "diamond"
    label = "accuracy-diamond"
    accuracy_config = benchmark.task_config_path(EXPERIMENT, task["config"])
    dataset = b",,,,,,,Question?,Right,Wrong1,Wrong2,Wrong3\n"
    cache = tmp_path / "cache"
    source_dataset = cache / "ais_bench/datasets/gpqa/gpqa_diamond.csv"
    source_dataset.parent.mkdir(parents=True)
    source_dataset.write_bytes(dataset)
    old_model = config["decode"]["model"]
    core_revisions = {}
    revisions = {config["vllm_ascend_worktree"]: "a" * 40}
    for role in ("prefill", "decode"):
        config[role]["home"] = str(tmp_path)
    if problem == "model":
        config["decode"]["model"] = "/different/weights"
    if problem == "core":
        config["groups"][group]["vllm_worktree"] = "core-dev"
        core_revisions["core-dev"] = "b" * 40

    answers = benchmark.gpqa_questions(dataset)
    prompt, gold = answers[0]
    predictions = tmp_path / "GPQA_diamond.jsonl"
    predictions.write_text(json.dumps({
        "data_abbr": "GPQA_diamond", "id": 0, "uuid": "saved", "success": True,
        "prediction": "Answer: " + gold, "origin_prompt": [{"prompt": prompt}], "gold": gold,
    }) + "\n")
    previous = tmp_path / "previous"
    previous_group = previous / group
    previous_group.mkdir(parents=True)
    with tarfile.open(previous_group / "aisbench-results.tar.gz", "w:gz") as archive:
        archive.add(predictions, arcname=f"old/{group}/{label}/time/predictions/model/GPQA_diamond.jsonl")
    for role in ("prefill", "decode"):
        scenario = config["groups"][group][role]["config"]
        if problem == "scenario" and role == "prefill":
            scenario = {**scenario, "max-num-seqs": scenario["max-num-seqs"] + 1}
        (previous_group / f"{role}.yaml").write_text("# old deployment\n" + yaml.safe_dump(scenario))
    old_launch = []
    for role in ("prefill", "decode"):
        command = ["vllm", "serve", old_model]
        commit = "b" * 40 if problem == "revision" and role == "decode" else "a" * 40
        launch = {"role": role, "command": command, "commit": commit}
        if core_revisions:
            launch.update(core="core-dev", core_commit="c" * 40 if role == "decode" else "b" * 40)
        old_launch.append(launch)
    (previous_group / "launch.json").write_text(json.dumps(old_launch))
    (previous_group / f"{label}-input.json").write_text(json.dumps({
        "model": {"served": config["served_model"], "tokenizer": old_model,
                  "prefill": old_model, "decode": old_model},
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "native_config_sha256": benchmark.native_config_digest(accuracy_config),
        "aisbench_args": task["aisbench_args"],
    }))

    runtime = tmp_path / "runtime"
    source_dirs = {role: runtime / role / "sources" for role in ("prefill", "decode")}
    monkeypatch.setattr(run, "new_id", lambda: "run-1")
    monkeypatch.setattr(run, "load_deployment", lambda _manifest: config)
    monkeypatch.setattr(run, "require_controller_revision", lambda _expected=None: "c" * 40)
    monkeypatch.setattr(run, "_deploy_command", lambda _config, _manifest, _group, _source, *opts:
                        ["fake-deploy", *map(str, opts)])
    monkeypatch.setattr(host_prepare, "prepare_hosts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(source_prepare, "prepare_sources", lambda *_args, **_kwargs:
                        (revisions, core_revisions, source_dirs))
    inputs = {} if problem == "non-gpqa" else {label: str(source_dataset)}
    monkeypatch.setattr(benchmark, "check_inputs", lambda *_args, **_kwargs: inputs)
    if problem == "dataset":
        source_dataset.write_bytes(dataset.replace(b"Right", b"Different"))
    monkeypatch.setattr(benchmark, "in_container", lambda _host, _box, *command: command)
    monkeypatch.setattr(run, "deployment_networks", lambda *_args, **_kwargs: [
        SimpleNamespace(address="192.0.2.10", env={}), SimpleNamespace(address="192.0.2.11", env={}),
    ])
    runtime_commands = []

    def install(command, **_kwargs):
        runtime_commands.append(command)
        return 0
    monkeypatch.setattr(run, "run_script", install)
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["run", "--config", str(manifest), "--group", group,
                              "--stage", label, "--reuse", str(previous), "--npu-not-ready"])
    if problem is None:
        assert run.execute(args, parser) == 0
        assert len(runtime_commands) == 1
        assert diagnostic in capsys.readouterr().out
    else:
        with pytest.raises(ValueError, match=diagnostic):
            run.execute(args, parser)
        assert not runtime_commands


def test_run_supports_multiple_groups_in_manifest_order_and_roundtrips_resume_command(tmp_path, monkeypatch):
    import argparse

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.cli import add_arguments
    from ai_infra_dev.experiment.orchestration import run

    manifest = MANIFESTS / "a5-hidevlab/perf.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    # 支持重复 --group 与逗号分隔混合，去重后按清单顺序保留 step 编号。
    args = parser.parse_args([
        "run", "--config", str(manifest),
        "--group", "pcp2-dcp4-kvoffload,dcp-4",
        "--group", "kvoffload",
        "--group", "dcp-4",
    ])
    plan = run._plan(args, config, {})
    assert plan.groups == [(2, "dcp-4"), (4, "kvoffload"), (5, "pcp2-dcp4-kvoffload")]

    command = run._run_command(args, "--runtime-dir", tmp_path / "run")
    group_flags = [command[i + 1] for i, token in enumerate(command) if token == "--group"]
    assert group_flags == ["pcp2-dcp4-kvoffload", "dcp-4", "kvoffload"]

    # --runtime-dir 恢复保存的多组选项；显式传入子集可进一步缩小范围。
    resumed = parser.parse_args(["run", "--runtime-dir", str(tmp_path / "run")])
    source = {"groups": ["dcp-4", "kvoffload", "pcp2-dcp4-kvoffload"], "stage_ids": sorted(plan.stage_ids),
              "run_options": run._options(args)}
    run._restore_options(resumed, source)
    assert run._plan(resumed, config, source).groups == [(2, "dcp-4"), (4, "kvoffload"), (5, "pcp2-dcp4-kvoffload")]

    narrowed = parser.parse_args(["run", "--runtime-dir", str(tmp_path / "run"), "--group", "kvoffload"])
    run._restore_options(narrowed, source)
    assert run._plan(narrowed, config, source).groups == [(4, "kvoffload")]

    # --serve-only 与 --reuse 拒绝多组。
    serve_multi = parser.parse_args(["run", "--config", str(manifest), "--group", "dcp-4,kvoffload", "--serve-only"])
    with pytest.raises(ValueError, match="选择一个部署组"):
        run._plan(serve_multi, config, {})

    accuracy_config = load_manifest_offline(MANIFESTS / "a5-hidevlab/accuracy.pkl", monkeypatch)
    reuse_multi = parser.parse_args([
        "run", "--config", str(MANIFESTS / "a5-hidevlab/accuracy.pkl"),
        "--group", "dcp-4", "--group", "kvoffload", "--stage", "accuracy", "--reuse", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="--reuse 需要指定 --group"):
        run._plan(reuse_multi, accuracy_config, {})


def test_prepare_hosts_allow_unreachable_handles_ssh_failures_and_preserves_strict_mode(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import host_prepare

    config = {
        "server": {
            "host": "unreachable-host",
            "container": "fixture-box",
            "image": "registry/a5:test",
            "model": "/mnt/weight/glm",
        },
    }

    with pytest.raises(ValueError, match="check_only"):
        host_prepare.prepare_hosts(config, tmp_path, check_only=False, allow_unreachable=True)

    # Missing ansible-playbook: strict mode raises, allow_unreachable returns skipped plan.
    real_which = host_prepare.shutil.which
    monkeypatch.setattr(host_prepare.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ansible-core"):
        host_prepare.prepare_hosts(config, tmp_path, check_only=True)
    skipped = host_prepare.prepare_hosts(config, tmp_path, check_only=True, allow_unreachable=True)
    assert skipped["server"]["action"] == "skipped"
    assert "ansible-playbook" in skipped["server"]["reason"]
    monkeypatch.setattr(host_prepare.shutil, "which", real_which)

    if real_which("ansible-playbook") is None:
        pytest.skip("ansible-playbook is required for Ansible unreachable checks")

    monkeypatch.setenv("ANSIBLE_LOCAL_TEMP", str(tmp_path / "ansible-tmp"))
    build_inventory = host_prepare._inventory

    def run_with_fake_ssh(script_body: str, *, allow_unreachable: bool):
        fake_ssh = tmp_path / "fake-ssh"
        fake_ssh.write_text("#!/bin/sh\n" + script_body + "\n", encoding="utf-8")
        fake_ssh.chmod(0o755)

        def fake_inventory(nodes):
            data = build_inventory(nodes)
            data["all"]["vars"]["ansible_ssh_executable"] = str(fake_ssh)
            return data

        monkeypatch.setattr(host_prepare, "_inventory", fake_inventory)
        return host_prepare.prepare_hosts(
            config, tmp_path, check_only=True, allow_unreachable=allow_unreachable,
        )

    # 1) OpenSSH exit 255 -> Ansible unreachable.
    ssh_255 = 'echo "ssh: Could not resolve hostname unreachable-host: Temporary failure in name resolution" >&2; exit 255'
    with pytest.raises(RuntimeError, match="宿主机检查失败"):
        run_with_fake_ssh(ssh_255, allow_unreachable=False)
    plan_255 = run_with_fake_ssh(ssh_255, allow_unreachable=True)
    assert plan_255["server"]["action"] == "unreachable"
    assert "Could not resolve hostname unreachable-host" in plan_255["server"]["error"]

    # 2) ssh2 local wrapper error (exit 2, empty stdout, stderr starts with 'error: ').
    ssh2_err = 'echo "error: unsupported SSH Host: bad-host" >&2; exit 2'
    plan_ssh2 = run_with_fake_ssh(ssh2_err, allow_unreachable=True)
    assert plan_ssh2["server"]["action"] == "unreachable"
    assert plan_ssh2["server"]["error"] == "error: unsupported SSH Host: bad-host"

    # 3) Reachable host succeeding with allow_unreachable=True returns normal container plan.
    reachable_ok = 'echo "检查容器 fixture-box"; echo \'__PD_CONTAINER_PLAN__{"action": "reuse"}\'; exit 0'
    plan_ok = run_with_fake_ssh(reachable_ok, allow_unreachable=True)
    assert plan_ok == {"server": {"action": "reuse"}}

    # 4) Reachable host failing container check (non-empty stdout, rc=1) must STILL raise even with allow_unreachable=True.
    container_fail = 'echo "检查容器 fixture-box"; echo "NFS 检查失败" >&2; exit 1'
    with pytest.raises(RuntimeError, match="宿主机检查失败"):
        run_with_fake_ssh(container_fail, allow_unreachable=True)
