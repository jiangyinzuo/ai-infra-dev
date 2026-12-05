import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DEV = Path(__file__).resolve().parents[1]
EXPERIMENT = DEV / "multi_machine_pd_experiment"
INSTALLER = EXPERIMENT / "vllm-ascend/runtime_prepare.py"
MANIFEST = EXPERIMENT / "deployment-suzhou-a3-team1-133-135.yaml"


def test_prepare_preview_plans_both_a3_worktrees(tmp_path):
    output = tmp_path / "logs"
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "multi-machine-pd-experiment", "prepare",
         "--config", str(MANIFEST), "--output", str(output), "--dry-run"],
        capture_output=True, text=True, timeout=8,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("suzhou-a3-team1-133/") == 2
    assert result.stdout.count("suzhou-a3-team1-135/") == 2
    assert "工作树 vllm-ascend-pd-baseline 的 runtime" in result.stdout
    assert "工作树 vllm-ascend-p-dcp-d-hisparse-v2-20261205 的 runtime" in result.stdout
    assert "nightly-ci-main-a3-cann9.3.0_20261203200000-20261204-r223" in result.stdout
    assert "用 bindfs 创建" in result.stdout
    assert "模型配置与分片" in result.stdout
    assert "Python 导入路径" in result.stdout
    assert not output.exists()


@pytest.mark.parametrize(("status", "cached", "enough", "explicit_budget"), [
    ("running", True, False, False),
    ("mismatch", True, True, False),
    ("absent", True, False, False),
    ("absent", False, True, False),
    ("absent", False, False, False),
    ("absent", False, True, True),
])
def test_prepare_finishes_image_checks_before_bindfs_creation(tmp_path, monkeypatch, status, cached, enough, explicit_budget):
    prepare = runpy.run_path(str(EXPERIMENT / "container_prepare.py"))["_prepare"]
    home = tmp_path / "mounted home"
    cli = home / "repo/ssh/container-dev/devtools/cli.py"
    cli.parent.mkdir(parents=True)
    cli.touch()
    image = "registry.test/project/image:r223"
    node = {"container": "test-pd", "image": image, "repo_dir": "~/repo", "bindfs_home": str(home)}
    if explicit_budget:
        node["image_pull_min_free_bytes"] = 300
    events = []
    root = str(tmp_path / "docker-data")

    def run(command, **kwargs):
        if command[:3] == ["docker", "container", "inspect"]:
            if status == "absent":
                return subprocess.CompletedProcess(command, 1, "", "Error: No such container: test-pd")
            container_image = "sha256:other" if status == "mismatch" else "sha256:installed"
            result = [{"Image": container_image, "State": {"Running": True}}]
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
            assert command == [sys.executable, str(cli), "--no-hints", "containers", "create", "--name", "test-pd",
                               "--image", image, "--no-download-package", "--test-home", str(home)]
            events.append("create")
            return subprocess.CompletedProcess(command, 0)
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    def check_output(command, **kwargs):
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
    if status == "mismatch":
        with pytest.raises(ValueError, match="镜像.*不匹配"):
            prepare(node)
        assert events == []
    elif not cached and not enough:
        with pytest.raises(ValueError, match="空间不足，缺少 10 字节"):
            prepare(node)
        assert events == ["space", "manifest"]
    else:
        prepare(node)
        expected = [] if status == "running" else ["create"]
        if not cached:
            expected = ["space", *([] if explicit_budget else ["manifest"]), "pull", "create"]
        assert events == expected


def test_prepare_can_retry_after_install_failure_without_reinstalling_a_ready_runtime(tmp_path, monkeypatch):
    prepare = runpy.run_path(str(INSTALLER))["_prepare"]
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors.index.json").write_text('{"weight_map":{"weight":"shard.safetensors"}}')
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
            trust = Path(env["XDG_CONFIG_HOME"]) / "git/config"
            assert subprocess.check_output(
                ["git", "config", "--file", str(trust), "--get-all", "safe.directory"], text=True,
            ).splitlines() == ["/workspace/vllm-ascend", "/workspace/vllm"]
            if phase == "fail":
                raise subprocess.CalledProcessError(1, command)
            (runtime / "installed").touch()
        elif not (runtime / "installed").is_file():
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setitem(prepare.__globals__, "subprocess", SimpleNamespace(run=run))
    options = (model, python, "verify import", "/workspace/vllm-ascend", "revision")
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


def test_deploy_prepare_checks_host_containers_before_probing_runtime(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT / "vllm-ascend"))
    import deploy

    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/sh
case "$1 $2" in
  'container inspect') printf '%s\\n' '[{"Image":"sha256:ready","State":{"Running":true}}]' ;;
  'image inspect') printf '%s\\n' '[{"Id":"sha256:ready"}]' ;;
  *) exit 22 ;;
esac
""")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setattr(deploy, "on_host", lambda _host, _python, *args: [sys.executable, *args])

    def container_home(_node, *, dry_run):
        assert not dry_run
        for role in ("prefill", "decode"):
            assert "复用容器 jiangyinzuo-glm53-a3-r223" in (tmp_path / f"{role}-container-prepare.log").read_text()
        return tmp_path

    monkeypatch.setattr(deploy, "container_home", container_home)
    monkeypatch.setattr(deploy, "_remote_revision", lambda *_: "a" * 40)
    monkeypatch.setattr(deploy, "in_container", lambda *_: [sys.executable, "-c", "print('runtime ready')"])
    monkeypatch.setattr(sys, "argv", ["deploy.py", str(MANIFEST), "--group", "p-dcp16-d-hisparse",
                                     "--prepare", "--output", str(tmp_path)])
    assert deploy.main() == 0
    for role in ("prefill", "decode"):
        assert (tmp_path / f"{role}-prepare.log").read_text() == "runtime ready\n"
