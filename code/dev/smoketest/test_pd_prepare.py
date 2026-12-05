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
    cli = host_home / "ai-infra-dev/ssh/container-dev/devtools/cli.py"
    cli.parent.mkdir(parents=True)
    cli.touch()
    image = "registry.test/project/image:r223"
    node = {"container": "test-pd", "image": image, "bindfs_home": str(bindfs_home)}
    if explicit_budget:
        node["image_pull_min_free_bytes"] = 300
    events = []
    root = str(tmp_path / "docker-data")

    def run(command, **kwargs):
        if command[:3] == ["docker", "container", "inspect"]:
            if status == "absent":
                return subprocess.CompletedProcess(command, 1, "", "Error: No such container: test-pd")
            container_image = "sha256:other" if status == "mismatch" else "sha256:installed"
            result = [{"Image": container_image, "State": {"Status": "running"}}]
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
                               "--image", image, "--no-download-package", "--test-home", str(bindfs_home)]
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
        else:
            need = None if cached else 300 if explicit_budget else 400
            assert plan == {"action": "create", "pull_min_free_bytes": need}
            if not check_only:
                expected += [*(["pull"] if not cached else []), "create"]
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


@pytest.mark.parametrize("mode", [
    "check", "apply", "wrong-image", "wrong-network", "missing-bindfs", "dead", "paused", "explicit-address",
])
def test_ansible_checks_both_hosts_before_creating_or_starting_containers(tmp_path, monkeypatch, capfdbinary, mode):
    if shutil.which("ansible-playbook") is None:
        pytest.skip("ansible-playbook is required for this integration check")
    monkeypatch.syspath_prepend(str(DEV))
    from multi_machine_pd_experiment.orchestration import host_prepare

    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/sh
case "$1 $2 $3" in
  'container inspect pd-p') echo 'Error: No such container: pd-p' >&2; exit 1 ;;
  'container inspect jiangyinzuo-pd-d')
    printf '[{"Id":"decode-id","Image":"sha256:ready","State":{"Status":"%s"},"HostConfig":{"NetworkMode":"%s"}}]\\n' "$PD_STATUS_D" "$PD_NETWORK_D" ;;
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
    bindfs = tmp_path / "bindfs"
    bindfs.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PD_IMAGE_D", "wrong" if mode == "wrong-image" else "ready")
    monkeypatch.setenv("PD_NETWORK_D", "bridge" if mode in ("wrong-network", "explicit-address") else "host")
    monkeypatch.setenv("PD_STATUS_D", mode if mode in ("dead", "paused") else "exited")
    monkeypatch.setenv("PD_BIND_FS_D", "missing" if mode == "missing-bindfs" else "ready")
    monkeypatch.setenv("ANSIBLE_LOCAL_TEMP", str(tmp_path / "ansible-tmp"))
    cli = tmp_path / "ai-infra-dev/ssh/container-dev/devtools/cli.py"
    cli.parent.mkdir(parents=True)
    cli.write_text("from pathlib import Path\nPath.home().joinpath('created').touch()\nprint('bindfs ready', flush=True)\n")
    recovery = cli.parent / "containers/commands/recovery_and_start.py"
    recovery.parent.mkdir(parents=True)
    recovery.write_text('''\
import os
from pathlib import Path

class ContainerRebuildRequired(ValueError):
    pass

def recover_and_start(name, *, expected_stopped_id, check_only):
    assert (name, expected_stopped_id) == ('jiangyinzuo-pd-d', 'decode-id')
    if os.environ['PD_BIND_FS_D'] == 'missing':
        raise ContainerRebuildRequired('宿主机缺少 bindfs')
    if check_only:
        print('plan recover pd-d', flush=True)
    else:
        Path.home().joinpath('started').touch()
        print('recovered pd-d', flush=True)
''')
    config = {
        "prefill": {"host": "pd-prefill", "container": "pd-p", "image": "image-p", "image_pull_min_free_bytes": 1},
        "decode": {"host": "pd-decode", "container": "jiangyinzuo-pd-d", "image": "image-d"},
    }
    if mode == "explicit-address":
        config["decode"]["address"] = "192.0.2.2"
    build_inventory = host_prepare._inventory

    def inventory(nodes):
        data = build_inventory(nodes)
        data["all"]["vars"]["ansible_connection"] = "local"
        return data

    monkeypatch.setattr(host_prepare, "_inventory", inventory)
    monkeypatch.setattr(host_prepare, "on_host", lambda _host, _python, *args: [sys.executable, *args])
    replacements = {
        "wrong-image": "与清单的 image-d 不匹配",
        "wrong-network": "自动发现地址需要 host 网络",
        "missing-bindfs": "宿主机缺少 bindfs",
        "dead": "当前为 dead，不能恢复启动",
    }
    blocked = {**replacements, "paused": "当前为 paused，不能自动启动"}
    if mode in blocked:
        with pytest.raises(RuntimeError, match="宿主机检查失败.*未开始准备操作"):
            host_prepare.prepare_hosts(config, tmp_path)
    else:
        host_prepare.prepare_hosts(config, tmp_path, check_only=mode != "apply")
    host_log = (tmp_path / "host-prepare.log").read_bytes()
    terminal = capfdbinary.readouterr().out
    assert host_log in terminal
    assert "计划使用 bindfs 创建容器 pd-p".encode() in host_log
    expected = blocked.get(mode, "plan recover pd-d")
    assert expected.encode() in host_log
    command = (b'python3 "$HOME/ai-infra-dev/ssh/container-dev/devtools/cli.py" '
               b'containers delete --host pd-decode --name jiangyinzuo-pd-d --keep-bindfs')
    assert (command in {line.strip() for line in host_log.splitlines()}) == (mode in replacements)
    assert b"containers delete --host pd-prefill" not in host_log
    assert (tmp_path / "pulled").is_file() == (mode == "apply")
    assert (tmp_path / "created").is_file() == (mode == "apply")
    assert (tmp_path / "started").is_file() == (mode == "apply")
    if mode == "apply":
        action_log = (tmp_path / "prefill-container-prepare.log").read_bytes()
        assert action_log in terminal
        assert action_log.index(b"pulled image-p") < action_log.index(b"bindfs ready")
        recovery_log = (tmp_path / "decode-container-prepare.log").read_bytes()
        assert recovery_log in terminal and b"recovered pd-d" in recovery_log
    else:
        assert not (tmp_path / "decode-container-prepare.log").exists()


@pytest.mark.parametrize(("problem", "diagnostic"), [
    (None, "可复用 1/1 条成功预测"),
    ("model", "续跑要求模型和 tokenizer 一致"),
    ("revision", "续跑要求 P/D 工作树提交一致"),
    ("dataset", "续跑要求 GPQA 数据集一致"),
])
def test_prepare_reuse_checks_the_selected_archive_without_provisioning(tmp_path, monkeypatch, capsys, problem, diagnostic):
    monkeypatch.syspath_prepend(str(EXPERIMENT / "vllm-ascend"))
    monkeypatch.syspath_prepend(str(DEV))
    import deploy
    from multi_machine_pd_experiment.orchestration import benchmark

    group = "p-dcp16-d-hisparse"
    config = deploy.load_deployment(MANIFEST)
    settings = config["benchmark"]
    dataset = b",,,,,,,Question?,Right,Wrong1,Wrong2,Wrong3\n"
    prompt, gold = benchmark.gpqa_questions(dataset)[0]
    predictions = tmp_path / "GPQA_diamond.jsonl"
    predictions.write_text(json.dumps({"data_abbr": "GPQA_diamond", "id": 0, "uuid": "saved", "success": True,
                                       "prediction": "Answer: " + gold, "origin_prompt": [{"prompt": prompt}], "gold": gold}) + "\n")
    with tarfile.open(tmp_path / "aisbench-results.tar.gz", "w:gz") as archive:
        archive.add(predictions, arcname=f"old/{group}/accuracy/time/predictions/model/{predictions.name}")
    (tmp_path / "accuracy.py").write_bytes((EXPERIMENT / settings["accuracy_config"]).read_bytes())
    for role in ("prefill", "decode"):
        (tmp_path / f"{role}.yaml").write_bytes((EXPERIMENT / config["groups"][group][role]["config"]).read_bytes())
    (tmp_path / "launch.json").write_text(json.dumps([{"commit": "a" * 40}] * 2))
    model_path = config["decode"]["model"] if problem != "model" else "/different/weights"
    (tmp_path / "gpqa-input.json").write_text(json.dumps({
        "model": {"served": config["served_model"], **dict.fromkeys(("prefill", "decode", "tokenizer"), model_path)},
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
    }))

    def container_home(_node):
        assert problem != "model", "模型路径不兼容时应在 SSH 前失败"
        return tmp_path

    def read_dataset(_host, _container, program, delimiter, path):
        assert (program, delimiter) == ("cat", "--")
        content = dataset.replace(b"Right", b"Different") if problem == "dataset" else dataset
        source = tmp_path / settings["artifacts_dir"] / "aisbench-inputs" / settings["gpqa_dataset"]
        assert Path(path) == source
        return [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({content!r})"]

    monkeypatch.setattr(deploy, "container_home", container_home)
    monkeypatch.setattr(deploy, "_remote_revision", lambda *_: ("b" if problem == "revision" else "a") * 40)
    monkeypatch.setattr(benchmark, "in_container", read_dataset)
    monkeypatch.setattr(sys, "argv", ["deploy.py", str(MANIFEST), "--group", group, "--prepare", "--reuse", str(tmp_path)])
    assert deploy.main() == int(problem is not None)
    captured = capsys.readouterr()
    assert diagnostic in (captured.err if problem else captured.out)
    assert not list(tmp_path.glob("*-prepare.log"))
