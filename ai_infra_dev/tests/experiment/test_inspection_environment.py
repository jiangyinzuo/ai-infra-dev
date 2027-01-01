import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

DEV = Path(__file__).resolve().parents[2]


def _git_repo(path):
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Fixture"], check=True)
    return path


def _commit(path, filename, content):
    target = path / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    subprocess.run(["git", "-C", str(path), "add", filename], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "fixture"], check=True)
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def test_environment_capture_reads_container_configs_and_image_provenance(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import remote_process
    from ai_infra_dev.experiment.inspection.environment import capture_environment

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        "if [ \"$1 $2\" = 'inspect fixture-container' ]; then\n"
        "  printf '%s\\n' '[{\"Config\":{\"Image\":\"registry/test:tag\"},\"Image\":\"sha256:fixture\",\"HostConfig\":{\"NetworkMode\":\"host\"}}]'\n"
        "elif [ \"$1 $2 $3\" = 'image inspect sha256:fixture' ]; then\n"
        "  printf '%s\\n' '[{\"RepoDigests\":[\"registry/test@sha256:repo\"]}]'\n"
        "else exit 1; fi\n"
    )
    docker.chmod(0o755)
    npu_smi = bin_dir / "npu-smi"
    npu_smi.write_text(
        "#!/bin/sh\n"
        "printf '  PCI Device ID : 0xd803  \\n  Model : Atlas 800I A3  \\n  Software Version : 25.3.RC1  \\n'\n"
    )
    npu_smi.chmod(0o755)
    sudo = bin_dir / "sudo"
    sudo.write_text("#!/bin/sh\n[ \"$1\" = -n ] && shift\nexec \"$@\"\n")
    sudo.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])

    package_repo = _git_repo(tmp_path / "image-source")
    package_revision = _commit(package_repo, "vllm.py", "__version__ = 'fixture'\n")
    monkeypatch.setenv("PYTHONPATH", str(package_repo))
    checkout = _git_repo(tmp_path / "pinned-worktree")
    checkout_revision = _commit(checkout, "source.py", "source = 1\n")

    model = tmp_path / "model"
    model.mkdir()
    for name, content in (("config.json", '{"model_type":"fixture"}'),
                          ("tokenizer_config.json", "{}"),
                          ("generation_config.json", "{}"),
                          ("quant_model_description.json", "{}")):
        (model / name).write_text(content)
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 17}, "weight_map": {"a": "shard.safetensors"}})
    )

    controller_config = tmp_path / "mmc.yaml"
    controller_config.write_text("controller-only: true\n")
    container_config = tmp_path / "container-mmc.yaml"
    container_config.write_text("remote: different bytes\n")

    def local_host(host, *args):
        assert host == "fixture-host"
        assert args[0] == "env"
        environment = dict(argument.split("=", 1) for argument in args[1:-2])
        assert environment["INSPECT_MODE"] == "host"
        assert environment["INSPECT_CONTAINER"] == "fixture-container"
        assert environment["INSPECT_MACHINE_PROBE"]
        assert args[-2:] == ("python3", "-")
        return list(args)

    def local_container(host, container, *args, **kwargs):
        assert (host, container) == ("fixture-host", "fixture-container")
        args = list(args)
        for index, item in enumerate(args):
            if item.startswith("INSPECT_CONFIG_PATHS="):
                args[index] = "INSPECT_CONFIG_PATHS=" + json.dumps([str(container_config)])
        return args

    monkeypatch.setattr(remote_process, "on_host", local_host)
    monkeypatch.setattr(remote_process, "in_container", local_container)
    workload_modules = {"torch", "torch_npu", "vllm", "vllm_ascend"} & sys.modules.keys()
    service = SimpleNamespace(host="fixture-host", container="fixture-container", checkout=checkout,
                              worktree=checkout, core=None, python=Path(sys.executable), environment={})
    report = capture_environment(service, str(model), (str(controller_config),))

    assert report["git"]["worktree"]["revision"] == checkout_revision
    assert report["git"]["worktree"]["dirty"] is False
    assert report["host"]["npu"]["generation"] == "a3"
    assert report["host"]["npu"]["model"] == "Atlas 800I A3"
    assert report["container"]["docker"]["configured_image"] == "registry/test:tag"
    assert report["container"]["docker"]["image_id"] == "sha256:fixture"
    assert report["container"]["docker"]["repo_digests"] == ["registry/test@sha256:repo"]
    assert Path(report["container"]["facts"]["python"]).resolve() == Path(sys.executable).resolve()
    assert report["container"]["selected_python"]["available"] is True
    assert report["container"]["fallback_python"] is None
    assert report["model"]["index_total_bytes"] == 17
    assert "quant_model_description.json" in [Path(item["path"]).name for item in report["model"]["files"]]
    assert report["configs"][0]["content"] == "remote: different bytes\n"
    assert report["configs"][0]["sha256"] != __import__("hashlib").sha256(controller_config.read_bytes()).hexdigest()
    assert report["software"]["package_revisions"]["vllm"]["revision"] == package_revision

    service.worktree = None
    image_only = capture_environment(service, str(model), ())
    assert image_only["git"]["worktree"] is None
    assert image_only["software"]["package_revisions"]["vllm"]["revision"] == package_revision
    assert {"torch", "torch_npu", "vllm", "vllm_ascend"} & sys.modules.keys() == workload_modules


def test_host_failure_keeps_container_fallback_python_evidence(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import remote_process
    from ai_infra_dev.experiment.inspection.environment import capture_environment

    def failed_host(host, *args):
        return [str(tmp_path / "missing-ssh")]

    monkeypatch.setattr(remote_process, "on_host", failed_host)
    monkeypatch.setattr(remote_process, "in_container", lambda host, container, *args, **kwargs: list(args))
    service = SimpleNamespace(host="unreachable", container="fallback-box", checkout=tmp_path,
                              worktree=None, core=None, python=Path("/missing/container/python"), environment={})
    report = capture_environment(service)

    assert "error" in report["host"]
    assert report["container"]["selected_python"]["available"] is False
    assert report["container"]["fallback_python"]["available"] is True
    assert Path(report["container"]["facts"]["python"]).resolve() == Path(sys.executable).resolve()
    assert report["git"]["worktree"] is None


def test_prepare_saves_model_config_paths_and_native_build_commands(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.inspection import environment
    from ai_infra_dev.experiment.vllm_ascend import environment as writer

    command = {"argv": ["nice", "-n", "10", "cmake", "--build", "/native build"], "cwd": "/src"}
    (tmp_path / "server-prepare.log").write_text(
        "configure complete\nVLLM_ASCEND_PREPARE_COMMAND " + json.dumps(command) + "\n"
    )
    service = SimpleNamespace(
        role="server",
        environment={"MMC_LOCAL_CONFIG_PATH": "/meta"},
        config_file=tmp_path / "config",
        command=["vllm", "serve", "/mnt/my model", "--config", "/scenario.yaml"],
    )
    config = {"server": {"model": "/mnt/my model"}, "memcache_meta_service": {"role": "server", "config": "/meta"}}
    monkeypatch.setattr(environment, "capture_environment", lambda service, model, paths: {"model": model, "paths": paths})
    writer.save_prepared_environment(config, [service, SimpleNamespace(role="proxy")], tmp_path)
    assert json.loads((tmp_path / "environment.json").read_bytes()) == {
        "server": {"model": "/mnt/my model", "paths": ["/meta", "/scenario.yaml"], "native_build_commands": [command]},
    }
