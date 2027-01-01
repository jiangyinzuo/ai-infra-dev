import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ssh_common import npu_devices, remote as remote_exec
from ssh_common.arguments import add_jobs_argument
from ssh_common.inventory import machine_record, read_machines

CONTAINER_DEV = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "host, expected",
    [(None, False), ("", False), ("localhost", False), ("suzhou-one", True)],
)
def test_target_classification(host, expected):
    assert remote_exec.is_remote_host(host) is expected


def test_remote_cli_adds_entrypoint_and_disables_hints(monkeypatch):
    calls = []

    def run_remote(host, script, args):
        calls.append((host, script, args))
        return 7

    monkeypatch.setattr(remote_exec, "run_remote", run_remote)
    arguments = ["containers", "create", "--image", "image with spaces"]
    assert remote_exec.run_remote_cli("suzhou-one", arguments) == 7
    assert calls == [("suzhou-one", ".", ["--no-hints", *arguments])]
    assert arguments == ["containers", "create", "--image", "image with spaces"]


def test_remote_cli_quotes_arguments_and_preserves_exit_status(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 19)

    monkeypatch.setattr(remote_exec.subprocess, "run", run)
    monkeypatch.setattr(remote_exec, "local_commit", lambda: "a" * 40)
    arguments = ["containers", "create", "--name", "a b;$(touch unwanted)"]
    assert remote_exec.run_remote_cli("suzhou-one", arguments) == 19
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[1] == "jiangyinzuo@suzhou-one"
    assert 'actual=$(git -C "$repo" rev-parse HEAD' in command[2]
    assert shlex.split(command[2].rsplit("; fi; ", 1)[1]) == [
        "python3",
        "$HOME/ai-infra-dev/ssh/container-dev",
        "--no-hints",
        *arguments,
    ]
    assert kwargs == {"check": False}


def test_remote_cli_rejects_invalid_host_before_execution(monkeypatch):
    monkeypatch.setattr(
        remote_exec.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("invalid host reached SSH"),
    )
    with pytest.raises(ValueError, match="--host"):
        remote_exec.run_remote_cli("user@host", ["containers", "ls"])


@pytest.mark.parametrize(
    "release, expected", [("Microsoft-WSL2", True), ("Linux", False)]
)
def test_wsl_detection(monkeypatch, release, expected):
    monkeypatch.setattr(remote_exec.platform, "release", lambda: release)
    assert remote_exec.is_wsl() is expected


@pytest.mark.parametrize("args", [[], ["--jobs", "2"]])
def test_extract_dispatches_once_as_fixed_user(tmp_path, args):
    tools = tmp_path / "ssh/container-dev"
    shutil.copytree(
        CONTAINER_DEV,
        tools,
        ignore=shutil.ignore_patterns("__pycache__", "devtools", "smoketest"),
    )
    shutil.copytree(CONTAINER_DEV.parent / "ssh_common", tools.parent / "ssh_common")
    for arguments in (
        ["init"],
        [
            "-c",
            "user.name=Smoke",
            "-c",
            "user.email=smoke@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "fixture",
        ],
    ):
        subprocess.run(
            ["git", "-C", str(tmp_path), *arguments], check=True, capture_output=True
        )
    ssh = tools.parent / "ssh2"
    ssh.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    ssh.chmod(0o755)
    result = subprocess.run(
        [
            sys.executable,
            str(tools),
            "--no-hints",
            "binaries",
            "extract",
            "--host",
            "suzhou-one",
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "jiangyinzuo@suzhou-one" in result.stdout
    remote_command = (
        'python3 "$HOME"/ai-infra-dev/ssh/container-dev --no-hints '
        + "binaries extract"
    )
    assert remote_command in result.stdout
    assert result.stdout.count(remote_command) == 1
    if args:
        assert "--jobs 2" in result.stdout
    assert "No supported archives" not in result.stdout
    assert "No plugin archives" not in result.stdout


def test_commit_guard_matches_mismatch_and_missing(tmp_path, monkeypatch):
    repo = tmp_path / "ai-infra-dev"
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], env=env, text=True
        ).strip()

    repo.mkdir()
    git("init")
    git(
        "-c",
        "user.name=Smoke",
        "-c",
        "user.email=smoke@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    head = git("rev-parse", "HEAD")
    monkeypatch.setattr(remote_exec, "local_commit", lambda: head)
    command = remote_exec.checked_command("suzhou-test", "printf EXECUTED")
    result = subprocess.run(
        ["sh", "-c", command], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0 and result.stdout == "EXECUTED"
    monkeypatch.setattr(remote_exec, "local_commit", lambda: "f" * 40)
    result = subprocess.run(
        ["sh", "-c", remote_exec.checked_command("suzhou-test", "printf EXECUTED")],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and not result.stdout
    assert "git-repo update --host suzhou-test" in result.stderr
    env["HOME"] = str(tmp_path / "missing")
    result = subprocess.run(
        ["sh", "-c", command], env=env, capture_output=True, text=True
    )
    assert result.returncode == 2 and "remote=missing" in result.stderr


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_invalid_concurrency_rejected(value):
    parser = argparse.ArgumentParser()
    add_jobs_argument(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--jobs", value])


def test_inventory_required_columns_and_missing_host(tmp_path):
    path = tmp_path / "machines.csv"
    path.write_text("Host,OS,Arch\na,openEuler,arm64\n")
    machines = read_machines(path, ("OS", "Arch"))
    assert machine_record(machines, "a", path)["Arch"] == "arm64"
    with pytest.raises(ValueError, match="missing machine record"):
        machine_record(machines, "absent", path)
    with pytest.raises(ValueError, match="NPUPlatform"):
        read_machines(path, ("NPUPlatform",))


def test_discovers_supported_npu_devices(tmp_path):
    # 使用真实字符设备的符号链接，避免创建设备节点或需要 root。
    for name in (
        "davinci0",
        "davinci17",
        "davinci_manager",
        "devmm_svm",
        "hisi_hdc",
        "davinci_bad",
        "unrelated",
    ):
        (tmp_path / name).symlink_to("/dev/null")
    (tmp_path / "ummu").mkdir()
    (tmp_path / "uburma").mkdir()
    (tmp_path / "davinci99").write_text("not a character device")
    null_gid = os.stat("/dev/null").st_gid
    expected = {
        **{
            name: null_gid
            for name in (
                "davinci0",
                "davinci17",
                "davinci_manager",
                "devmm_svm",
                "hisi_hdc",
            )
        },
        "ummu": (tmp_path / "ummu").stat().st_gid,
        "uburma": (tmp_path / "uburma").stat().st_gid,
    }
    devices = npu_devices.discover_devices(tmp_path, include_communication=True)
    assert {Path(device["path"]).name: device["gid"] for device in devices} == expected


def test_group_ids_deduplicate_and_reuse_existing_names(monkeypatch):
    def lookup(gid):
        if gid == 4321:
            return SimpleNamespace(gr_name="driver-group")
        raise KeyError(gid)

    monkeypatch.setattr(npu_devices.grp, "getgrgid", lookup)
    assert npu_devices.device_groups([{"gid": 4321}, {"gid": 7654}, {"gid": 4321}]) == [
        {"name": "driver-group", "gid": 4321},
        {"name": "npu-device-7654", "gid": 7654},
    ]
    assert npu_devices.device_groups([]) == []
