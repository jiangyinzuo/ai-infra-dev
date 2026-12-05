import importlib
import csv
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

import pytest

CONTAINERS = Path(__file__).resolve().parents[1] / "devtools/containers"
sys.path.insert(0, str(CONTAINERS.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from containers import interface
from containers.core import remote as common
from cli import build_parser, main
from ssh_common import remote as shared_remote
from ssh_common.images import select_image


def load(name):
    return importlib.import_module(f"containers.commands.{name}")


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

    assert (
        module.next_container_name(
            ["jiangyinzuo-dev2", "other", "jiangyinzuo-dev10"], mapped=False
        )
        == "jiangyinzuo-dev11"
    )
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert (
        module.select_container_name(["jiangyinzuo-bindfs-dev2"])
        == "jiangyinzuo-bindfs-dev3"
    )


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
        """\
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
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/bindfs")
    monkeypatch.setattr(module.Path, "home", lambda: tmp_path)
    answers = iter(("", "", ""))
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    args, home, sources, bindfs = module.prepare(
        build_parser().parse_args(["containers", "create"])
    )

    assert args.image == "vllm-ascend:newest"
    assert args.name == "jiangyinzuo-bindfs-dev1"
    assert home == str(tmp_path)
    assert sources[0] == tmp_path
    assert Path("/tmp") not in sources and Path("/mnt") in sources
    assert bindfs == "/usr/bin/bindfs"
    assert calls[-1] == ("sudo", "-n", "true")


@pytest.mark.parametrize("existing", [False, True])
def test_missing_bindfs_only_suggests_deleting_an_existing_container(monkeypatch, existing):
    module = load("create")
    monkeypatch.setattr(module, "require_host", lambda: None)
    monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    name = "jiangyinzuo-existing"

    def list_names(*command, **kwargs):
        assert command[:3] == ("docker", "container", "ls")
        return subprocess.CompletedProcess(command, 0, name if existing else "")

    monkeypatch.setattr(module, "run", list_names)
    options = ["containers", "create", "--name", name, "--image", "image", "--connection-host", "a3-smoke"]
    with pytest.raises(ValueError, match="宿主机缺少 bindfs") as error:
        module.prepare(build_parser().parse_args(options))
    assert (f"containers delete --host a3-smoke --name {name} --keep-bindfs" in str(error.value)) == existing


@pytest.mark.parametrize("direct", [False, True])
def test_default_shares_do_not_mount_container_tmp(monkeypatch, tmp_path, direct):
    module = load("create")
    monkeypatch.setattr(module, "require_host", lambda: None)
    monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/bindfs")
    monkeypatch.setattr(
        module,
        "run",
        lambda *command, **kwargs: subprocess.CompletedProcess(command, 0, ""),
    )
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    options = ["containers", "create", "--image", "image", "--name", "test-container"]
    if direct:
        options.append("--no-bindfs")
    _, _, sources, _ = module.prepare(build_parser().parse_args(options))
    assert Path("/tmp") not in sources
    assert sources[0] == tmp_path


@pytest.mark.parametrize(
    "answers,skip_download,ssh_alias,openeuler,download_packages,use_internal_mirrors",
    [
        ("y\ny\n", False, None, True, True, True),
        ("yes\nyes\n", False, "hidevlab-2", True, True, True),
        ("y\nn\n", False, "suzhou-a3-130", True, True, False),
        ("y\n\n", False, None, True, True, False),
        ("y\n", False, None, True, True, False),
        ("y\ny\n", False, None, False, True, True),
        ("n\n", False, None, True, False, False),
        ("\n", False, None, True, False, False),
        ("", False, None, True, False, False),
        ("y\ny\n", True, None, True, False, False),
    ],
)
def test_direct_create_needs_neither_bindfs_nor_sudo(
    monkeypatch, tmp_path, capsys, answers, skip_download, ssh_alias, openeuler,
    download_packages, use_internal_mirrors,
):
    module = load("create")
    monkeypatch.setattr(module, "require_host", lambda: None)
    monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    monkeypatch.setattr(interface, "is_wsl", lambda: False)
    monkeypatch.setattr(common, "is_wsl", lambda: False)
    monkeypatch.setattr(sys, "stdin", StringIO(answers))
    if ssh_alias is None:
        monkeypatch.delenv("SSH_HOSTNAME_ALIAS", raising=False)
    else:
        monkeypatch.setenv("SSH_HOSTNAME_ALIAS", ssh_alias)
    pip_settings = (
        "PIP_INDEX_URL=https://mirrors.tools.huawei.com/pypi/simple",
        "PIP_EXTRA_INDEX_URL=",
        "PIP_TRUSTED_HOST=mirrors.tools.huawei.com",
    )
    for setting in pip_settings:
        monkeypatch.setenv(setting.partition("=")[0], "host-value")
    image = "registry.example/vllm-ascend:nightly-main-a5-" + (
        "openeuler" if openeuler else "ubuntu"
    )
    devices = [f"/dev/davinci{index}" for index in range(8)] + [
        "/dev/davinci_manager",
        "/dev/devmm_svm",
        "/dev/hisi_hdc",
        "/dev/ummu",
        "/dev/uburma",
    ]
    commands = []
    repo_writes = []

    def run(*command, **kwargs):
        if command[0] != "docker":
            pytest.fail("direct mode requires a non-Docker command")
        commands.append(command)
        if command[:3] == ("docker", "image", "inspect"):
            assert command[3] == image
            return subprocess.CompletedProcess(
                command, 0, json.dumps([{"Id": "sha256:test", "RepoTags": [image]}])
            )
        if command[:2] == ("docker", "exec") and "input" in kwargs:
            repo_writes.append((command[-1], kwargs["input"]))
        if command[:4] == ("docker", "exec", "test", "python3") and kwargs.get(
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
            {"path": device, "gid": 1000} for device in devices
        ],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "devtools/cli.py",
            "--no-hints",
            "containers",
            "create",
            "--npu-platform",
            "a5",
            "--image",
            image,
            "--name",
            "test",
            "--no-bindfs",
            *(["--no-download-package"] if skip_download else []),
        ],
    )
    original = tmp_path / "keep"
    original.write_text("user data")

    assert main() == 0
    transcript = capsys.readouterr().out
    assert ("是否下载yum/pip等安装包" in transcript) == (not skip_download)
    assert ("是否使用内网镜像源" in transcript) == download_packages
    assert ("\n".join(pip_settings) + "\n" in transcript) == download_packages
    (command,) = (call for call in commands if call[:2] == ("docker", "create"))
    assert ("docker", "start", "test") in commands
    packages = [call[-1] for call in commands if call[:4] == ("docker", "exec", "test", "yum")]
    assert packages == (["nmap-ncat"] if openeuler and download_packages else [])
    assert command[-1] == "sha256:test"
    environment = [
        value for flag, value in zip(command, command[1:]) if flag == "--env"
    ]
    pip_options = [value for value in environment if value.startswith("PIP_")]
    assert pip_options == (list(pip_settings) if use_internal_mirrors else [])
    assert ("SSH_HOSTNAME_ALIAS" in environment) == (ssh_alias is not None)
    if openeuler and use_internal_mirrors:
        ((install_command, repo),) = repo_writes
        assert "/etc/yum.repos.d/openEuler.repo" in install_command
        assert "baseurl=https://mirrors.tools.huawei.com/openeuler/" in repo
    else:
        assert repo_writes == []
    assert f"{tmp_path}:{tmp_path}" in command
    assert [
        command[index + 1] for index, flag in enumerate(command) if flag == "--device"
    ] == devices
    assert original.read_text() == "user data"
    assert "--ipc=host" in command
    assert "--shm-size" not in command


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path / "ssh/container-dev/devtools/containers"
    root.mkdir(parents=True)
    monkeypatch.setattr(common, "ROOT", root)
    monkeypatch.setattr(common, "is_wsl", lambda: True)
    return root


def args(host=None, npu=None):
    from argparse import Namespace

    return Namespace(host=host, npu_platform=npu)


def test_wsl_requires_explicit_target_and_local_platform(setup):
    with pytest.raises(ValueError, match="--host"):
        common.dispatch(args(), "download", [])
    with pytest.raises(ValueError, match="--npu-platform"):
        common.dispatch(args("localhost"), "download", [])
    assert common.dispatch(args("localhost", "a3"), "download", []) is None


def test_server_local_platform_uses_real_machine_probe(setup, monkeypatch, tmp_path):
    monkeypatch.setattr(common, "is_wsl", lambda: False)
    import os

    binary = tmp_path / "npu-smi"
    sudo = tmp_path / "sudo"
    sudo.write_text('#!/bin/sh\n[ "$1" = -n ] || exit 2\nshift\nexec "$@"\n')
    sudo.chmod(0o755)
    fixture = CONTAINERS.parents[2] / "machine-info/smoketest/fixtures/npu-board-a3.txt"
    import shlex

    binary.write_text(
        '#!/bin/sh\n[ "$*" = "info -t board -i 0" ] || exit 2\ncat '
        + shlex.quote(str(fixture))
        + "\n"
    )
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    options = args()
    assert common.dispatch(options, "download", []) is None
    assert options.npu_platform == "a3"
    binary.write_text("#!/bin/sh\nprintf 'PCI Device ID : 0xD802\\n'\n")
    options = args()
    assert common.dispatch(options, "create", []) is None
    assert options.npu_platform == "a2"
    binary.write_text("#!/bin/sh\nprintf 'PCI Device ID : 0xFFFF\\n'\n")
    with pytest.raises(ValueError, match="无法识别本地"):
        common.dispatch(args(), "download", [])


@pytest.mark.parametrize(
    "repository",
    [
        "swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend",
        "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend",
    ],
)
def test_remote_listing_and_create_find_cached_images(setup, monkeypatch, capsys, repository):
    directory = setup.parents[2] / "machine-info"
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
    "subcommand, options, platform, image",
    [
        (
            "create",
            ["--name", "jiangyinzuo-dev1"],
            "a3",
            "image with spaces",
        ),
        (
            "create",
            ["--no-bindfs"],
            "a2",
            "registry.example/vllm-ascend:a2",
        ),
        ("delete", ["--name", "jiangyinzuo-dev1", "--yes"], "a3", None),
        ("download", ["--date", "20261012"], "a3", None),
        ("ls", ["--json"], "a3", None),
    ],
)
def test_remote_dispatch_places_subcommand_before_options(
    setup, monkeypatch, subcommand, options, platform, image
):
    directory = setup.parents[2] / "machine-info"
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
    assert common.dispatch(target, subcommand, options) == 7
    image_option = ["--image", image] if image is not None else []
    assert calls == [
        (
            "suzhou-one",
            ["containers", subcommand, "--npu-platform", platform, *image_option, *options],
        )
    ]
