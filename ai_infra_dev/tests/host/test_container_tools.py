import importlib
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ai_infra_dev.cli import build_parser, main
from ai_infra_dev.host.containers import interface
from ai_infra_dev.host.containers.commands import create
from ai_infra_dev.host.containers.core import remote as common
from ai_infra_dev.common import container as shared_container
from ai_infra_dev.common import remote as shared_remote
from ai_infra_dev.common.config import SESSION_PROXY_ENV_KEYS
from ai_infra_dev.common.images import select_image


def load(name):
    return importlib.import_module(f"ai_infra_dev.host.containers.commands.{name}")


def test_create_interactive_defaults_and_image_selection(monkeypatch, capsys):
    module = load("create")
    rows = (
        "2026-10-16 10:00:00 +0000 UTC\tvllm-ascend:newest",
        "2026-10-15 10:00:00 +0000 UTC\tvllm-ascend:older",
    )

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "\n".join(rows))

    monkeypatch.setattr(subprocess, "run", run)
    answers = iter(("invalid", "2"))
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert select_image() == "vllm-ascend:older"
    assert "1) vllm-ascend:newest" in capsys.readouterr().out

    swr = "swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261210-r283"
    harbor = "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261210-r283"
    swr_name = shared_container.container_name(swr, bindfs=True)
    harbor_name = shared_container.container_name(harbor, bindfs=True)
    assert swr_name == harbor_name
    assert swr_name.startswith("jiangyinzuo-bindfs-a5-oe-261210-r283-")
    assert swr_name.endswith(f"-{shared_container.CONTAINER_SPEC_VERSION}")
    assert shared_container.container_name(swr, bindfs=False).startswith("jiangyinzuo-nobindfs-a5-oe-261210-r283-")
    assert shared_container.container_name(swr, bindfs=True, home="/home/custom") != swr_name
    assert shared_container.container_name(swr, bindfs=True, version="v2").endswith("-v2")


def test_create_image_selection_rejects_empty_image_list(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, ""),
    )
    with pytest.raises(ValueError, match="没有可用的 vllm-ascend 镜像"):
        select_image()


def test_create_selects_quay_image_with_real_subprocess(monkeypatch, tmp_path, capsys):
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        + """\
import sys
filters = [sys.argv[i + 1] for i, arg in enumerate(sys.argv) if arg == "--filter"]
for repo, created, tag in [
    ("vllm-ascend", "2026-10-14", "old"),
    ("quay.io/ascend/vllm-ascend", "2026-10-19", "nightly-main-a3-openeuler-20261019"),
    ("swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend", "2026-10-18", "nightly-ci-main-a5-openeuler"),
]:
    if f"reference={repo}:*" in filters:
        print(f"{created}\\t{repo}:{tag}")
"""
    )
    docker.chmod(0o755)
    import os

    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    selected = select_image()
    assert selected == "quay.io/ascend/vllm-ascend:nightly-main-a3-openeuler-20261019"
    output = capsys.readouterr().out
    assert (
        "2) swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler"
        in output
    )
    assert "3) vllm-ascend:old" in output


def test_create_prepare_uses_interactive_defaults(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    module = load("create")
    monkeypatch.setattr(module, "require_host", lambda: None)
    calls = []

    def run(command, **kwargs):
        command = tuple(command)
        calls.append(command)
        if command[:2] == ("docker", "images"):
            return subprocess.CompletedProcess(
                command, 0, "2026-10-16 10:00:00 +0000 UTC\tvllm-ascend:newest"
            )
        if command[:3] == ("docker", "container", "ls"):
            return subprocess.CompletedProcess(
                command, 0, "jiangyinzuo-dev2\njiangyinzuo-dev5\n"
            )
        if command[:3] == ("docker", "image", "inspect"):
            assert command[3] == "vllm-ascend:newest"
            return subprocess.CompletedProcess(command, 0, '[{"Id":"sha256:selected"}]')
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/bindfs")
    monkeypatch.setattr(module.Path, "home", lambda: tmp_path)
    answers = iter(("",))
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    store = MagicMock()
    store.acquire.side_effect = lambda source, _: "/views/" + source.name
    monkeypatch.setattr(module, "MappingStore", lambda: store)
    monkeypatch.setattr(module, "discover_devices", lambda: [{"path": "/dev/davinci0"}])
    monkeypatch.setattr(module, "verify_identity", lambda *_: None)
    created = module.create_on_host(npu_platform="a3")

    expected_name = shared_container.container_name("vllm-ascend:newest", bindfs=True)
    command, = (call for call in calls if call[:2] == ("docker", "create"))
    assert created == expected_name
    assert command[command.index("--name") + 1] == expected_name
    assert f"ai-infra-dev.container.version={shared_container.CONTAINER_SPEC_VERSION}" in command
    assert "ai-infra-dev.container.bindfs=true" in command
    assert command[-1] == "sha256:selected"
    assert f"/views/{tmp_path.name}:{tmp_path}" in command
    assert "/mnt:/mnt" in command
    assert not any(value.endswith(":/tmp") for flag, value in zip(command, command[1:]) if flag == "--volume")
    assert ("sudo", "-n", "true") in calls


@pytest.mark.parametrize("existing", [False, True])
def test_missing_bindfs_only_suggests_deleting_an_existing_container(monkeypatch, existing):
    module = load("create")
    monkeypatch.setattr(module, "require_host", lambda: None)
    monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    name = shared_container.container_name("image", bindfs=True)

    def list_names(*command, **kwargs):
        assert command[:3] == ("docker", "container", "ls")
        return subprocess.CompletedProcess(command, 0, name if existing else "")

    monkeypatch.setattr(module, "run", list_names)
    with pytest.raises(ValueError, match="宿主机缺少 bindfs") as error:
        module.create_on_host(image="image", connection_host="a3-smoke", npu_platform="a3")
    assert (f"containers delete --host a3-smoke --name {name} --keep-bindfs" in str(error.value)) == existing


@pytest.mark.parametrize("distribution", ["openeuler", "ubuntu"])
def test_direct_create_without_bindfs_sudo_or_package_setup(
    monkeypatch, tmp_path, distribution,
):
    module = load("create")
    monkeypatch.setattr(module, "require_host", lambda: None)
    monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    monkeypatch.setattr(interface, "is_wsl", lambda: False)

    def detect_platform():
        if distribution == "ubuntu":
            pytest.fail("explicit platform should skip probe")
        return "a5"

    monkeypatch.setattr(module, "detect_local_platform", detect_platform)
    monkeypatch.setenv("SSH_HOSTNAME_ALIAS", "suzhou-one")
    monkeypatch.setenv("LESSCHARSET", "ascii")
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected create prompt"))
    for key in ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_TRUSTED_HOST"):
        monkeypatch.setenv(key, "host-value")
    image = f"registry.example/vllm-ascend:nightly-main-a5-{distribution}"
    devices = [f"/dev/davinci{index}" for index in range(8)] + [
        "/dev/davinci_manager",
        "/dev/devmm_svm",
        "/dev/hisi_hdc",
        "/dev/ummu",
        "/dev/uburma",
    ]
    expected_name = shared_container.container_name(image, bindfs=False)
    commands = []

    def run(*command, **kwargs):
        if command[0] != "docker":
            pytest.fail("direct mode ran a non-Docker command")
        commands.append(command)
        if command[:3] == ("docker", "image", "inspect"):
            assert command[3] == image
            return subprocess.CompletedProcess(
                command, 0, json.dumps([{"Id": "sha256:test", "RepoTags": [image]}])
            )
        if command[:4] == ("docker", "exec", expected_name, "python3") and kwargs.get(
            "capture_output"
        ):
            home = str(tmp_path)
            return subprocess.CompletedProcess(
                command, 0, json.dumps([0, 0, home, home, home])
            )
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(
        module,
        "discover_devices",
        lambda include_communication=False: [
            {"path": device, "gid": 1000} for device in (devices if include_communication else devices[:-2])
        ],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "devtools",
            "--no-hints",
            "containers",
            "create",
            *(["--npu-platform", "a5"] if distribution == "ubuntu" else []),
            "--image",
            image,
            "--no-bindfs",
        ],
    )
    original = tmp_path / "keep"
    original.write_text("user data")

    assert main() == 0
    (command,) = (call for call in commands if call[:2] == ("docker", "create"))
    assert command[command.index("--name") + 1] == expected_name
    assert ("docker", "start", expected_name) in commands
    assert [call[3] for call in commands if call[:3] == ("docker", "exec", expected_name)] == [
        "python3", "mkdir", "python3",
    ]
    assert all(call[:3] != ("docker", "exec", "-i") for call in commands)
    assert command[-1] == "sha256:test"
    environment = [
        value for flag, value in zip(command, command[1:]) if flag == "--env"
    ]
    assert not any(value.startswith("PIP_") for value in environment)
    assert "SSH_HOSTNAME_ALIAS" in environment
    assert "LESSCHARSET=utf-8" in environment
    assert f"{tmp_path}:{tmp_path}" in command
    assert "/tmp:/tmp" not in command
    assert [
        command[index + 1] for index, flag in enumerate(command) if flag == "--device"
    ] == devices
    assert original.read_text() == "user data"
    assert "--ipc=host" in command
    assert "--shm-size" not in command


@pytest.fixture
def setup(tmp_path, monkeypatch):
    ssh_dir = tmp_path / "ssh"
    ssh_dir.mkdir()
    monkeypatch.setattr(common, "SSH_DIR", ssh_dir)
    monkeypatch.setattr(interface, "is_wsl", lambda: True)
    return ssh_dir


def args(host=None, npu=None):
    from argparse import Namespace

    return Namespace(host=host, npu_platform=npu)


@pytest.mark.parametrize("options", [[], ["--host", "localhost", "--npu-platform", "a3"]])
def test_wsl_create_requires_server_target(setup, options):
    parsed = build_parser().parse_args(["containers", "create", *options])
    with pytest.raises(ValueError, match="--host"):
        interface.execute(parsed)


def test_server_local_platform_uses_real_machine_probe(monkeypatch, tmp_path):
    import os

    binary = tmp_path / "npu-smi"
    sudo = tmp_path / "sudo"
    sudo.write_text('#!/bin/sh\n[ "$1" = -n ] || exit 2\nshift\nexec "$@"\n')
    sudo.chmod(0o755)
    fixture = Path(__file__).resolve().parents[3] / "ssh/machine-info/smoketest/fixtures/npu-board-a3.txt"
    import shlex

    binary.write_text(
        '#!/bin/sh\n[ "$*" = "info -t board -i 0" ] || exit 2\ncat '
        + shlex.quote(str(fixture))
        + "\n"
    )
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    assert common.detect_local_platform() == "a3"
    binary.write_text("#!/bin/sh\nprintf 'PCI Device ID : 0xD802\\n'\n")
    assert common.detect_local_platform() == "a2"
    binary.write_text("#!/bin/sh\nprintf 'PCI Device ID : 0xFFFF\\n'\n")
    with pytest.raises(ValueError, match="无法识别本地"):
        common.detect_local_platform()


@pytest.mark.parametrize(
    "repository",
    [
        "swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend",
        "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend",
    ],
)
def test_remote_listing_and_create_find_cached_images(setup, monkeypatch, capsys, repository):
    directory = setup / "machine-info"
    directory.mkdir()
    with (directory / "machines-output.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Host", "OS", "Arch", "NPUPlatform", "HDKVersion"])
        writer.writerow(["suzhou-one", "openEuler", "aarch64", "a3", "26.1.0"])
    image = f"{repository}:nightly-a3"

    def run(command, **kwargs):
        import shlex

        remote_command = shlex.split(command[-1].rsplit("; fi; ", 1)[1])
        if remote_command[:2] == ["docker", "images"]:
            rows = ["2026-10-16\tvllm-ascend:old"]
            if f"reference={repository}:*" in remote_command:
                rows.append(f"2026-10-19\t{image}")
            if kwargs.get("stdout") is None:
                print(*(row.split("\t", 1)[1] for row in rows), sep="\n")
            return subprocess.CompletedProcess(command, 0, "\n".join(rows))
        parser = build_parser()
        parsed = parser.parse_args(remote_command[2:])
        assert parsed.image == image
        assert parsed.npu_platform == "a3"
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(shared_remote, "local_commit", lambda: "a" * 40)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    parser = build_parser()
    listing = parser.parse_args(["images", "ls", "--host", "suzhou-one"])
    assert listing.handler(listing) == 0
    assert image in capsys.readouterr().out.splitlines()
    parsed = parser.parse_args(["containers", "create", "--host", "suzhou-one"])
    assert interface.execute(parsed) == 7
    assert f"1) {image}" in capsys.readouterr().out
    parsed.host = "missing"
    with pytest.raises(ValueError, match="没有主机"):
        interface.execute(parsed)


@pytest.mark.parametrize(
    "options, platform, image",
    [
        (
            ["--share", "/data/extra"],
            "a3",
            "image with spaces",
        ),
        (
            ["--no-bindfs"],
            "a2",
            "registry.example/vllm-ascend:a2",
        ),
    ],
)
def test_remote_create_places_subcommand_before_options(
    setup, monkeypatch, options, platform, image
):
    directory = setup / "machine-info"
    directory.mkdir()
    with (directory / "machines-output.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Host", "OS", "Arch", "NPUPlatform"])
        writer.writerow(["suzhou-one", "openEuler", "aarch64", platform])
    calls = []

    def run_remote_cli(host, arguments):
        calls.append((host, arguments))
        return 7

    monkeypatch.setattr(common, "run_remote_cli", run_remote_cli)
    monkeypatch.setattr(common, "select_image", lambda *_: pytest.fail("unexpected image picker"))
    target = args("suzhou-one")
    target.image = image
    assert common.dispatch_create(target, options) == 7
    assert calls == [
        (
            "suzhou-one",
            ["containers", "create", "--npu-platform", platform, "--image", image, *options],
        )
    ]


def test_docker_command_uses_host_ipc():
    command = create.docker_command("example", "/home/user")
    assert "--ipc=host" in command
    assert "--shm-size" not in command


def test_docker_command_does_not_freeze_session_proxy_env(monkeypatch):
    for key in SESSION_PROXY_ENV_KEYS:
        monkeypatch.setenv(key, "http://proxy.example:8888")
    monkeypatch.setenv("SOC_VERSION", "ascend910_9382")
    monkeypatch.setenv("SSH_HOSTNAME_ALIAS", "xiaoqiaoling-a3-24")
    monkeypatch.setenv("GOPROXY", "http://mirrors.example/goproxy/")

    command = create.docker_command("example", "/home/user")
    env_args = [value for flag, value in zip(command, command[1:]) if flag == "--env"]

    for key in SESSION_PROXY_ENV_KEYS:
        assert key not in env_args
        assert not any(arg.startswith(f"{key}=") for arg in env_args)
    assert "SOC_VERSION" in env_args
    assert "SSH_HOSTNAME_ALIAS" in env_args
    assert "GOPROXY" in env_args


def test_identity_mismatch_rejected(monkeypatch):
    monkeypatch.setattr(
        create,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, 0, json.dumps([0, 0, "/root", "/root", "/root"])
        ),
    )
    with pytest.raises(ValueError, match="校验失败"):
        create.verify_identity("container", "/home/user")


def test_no_devices_refused_before_mount_or_create(monkeypatch, tmp_path):
    monkeypatch.setattr(create, "_image_id", lambda ref: "sha256:fixed")
    monkeypatch.setattr(create, "discover_devices", lambda: [])
    monkeypatch.setattr(
        create, "run", lambda *a, **kw: pytest.fail("must not create resources")
    )
    with pytest.raises(ValueError, match="没有发现"):
        create._create_container(
            name="name",
            image="image",
            home=str(tmp_path),
            sources=[tmp_path],
            bindfs="/bin/bindfs",
            store=None,
            npu_platform="a3",
            connection_host=None,
        )


@pytest.mark.parametrize("mapped", [True, False])
def test_create_mounts_mnt_and_its_shares_directly(monkeypatch, tmp_path, mapped):
    from unittest.mock import Mock

    sources = [tmp_path, Path("/mnt"), Path("/mnt/weight"), Path("/mnt-backup")]
    store = Mock()
    store.acquire.side_effect = lambda path, _: Path("/views") / path.name
    commands = []
    monkeypatch.setattr(create, "_image_id", lambda _: "image-id")
    monkeypatch.setattr(create, "runtime_mounts", lambda *_: [])
    monkeypatch.setattr(create, "run", lambda *args, **kwargs: commands.append(args))
    monkeypatch.setattr(create, "verify_identity", lambda *_: None)
    create._create_container(
        name="box",
        image="test",
        home=str(tmp_path),
        sources=sources,
        bindfs="/bin/bindfs" if mapped else None,
        store=store,
        npu_platform="a3",
        connection_host=None,
    )

    (command,) = (args for args in commands if args[:2] == ("docker", "create"))
    volumes = [value for flag, value in zip(command, command[1:]) if flag == "--volume"]
    home_source = Path("/views") / tmp_path.name if mapped else tmp_path
    backup_source = "/views/mnt-backup" if mapped else "/mnt-backup"
    assert volumes == [
        f"{home_source}:{tmp_path}",
        "/mnt:/mnt",
        "/mnt/weight:/mnt/weight",
        f"{backup_source}:/mnt-backup",
    ]
    assert [call.args[0] for call in store.acquire.call_args_list] == (
        [tmp_path, sources[-1]] if mapped else []
    )


def test_create_refuses_unknown_platform_before_creating_resources(monkeypatch):
    monkeypatch.setattr(interface, "is_wsl", lambda: False)

    def unknown_platform():
        raise ValueError("无法识别本地 NPU 平台")

    monkeypatch.setattr(create, "detect_local_platform", unknown_platform)
    monkeypatch.setattr(
        create, "run", lambda *a, **kw: pytest.fail("must not create resources")
    )
    parsed = build_parser().parse_args(["containers", "create", "--image", "image"])
    with pytest.raises(ValueError, match="无法识别本地 NPU 平台"):
        interface.execute(parsed)
