"""Offline tests for the NFS CLI. No mounts, SSH or Docker required."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def nfs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import nfs

    return nfs


def test_mount_only_starts_the_configured_unit_and_rechecks(nfs, tmp_path, monkeypatch):
    source = "fileserver:/Share"
    events = []

    def query(root, *, fstab=False):
        assert root == tmp_path
        events.append("fstab" if fstab else "kernel")
        return source if fstab or "start" in events else None

    def output(cmd, **kwargs):
        if cmd[0] == "systemd-escape":
            assert cmd[-1] == str(tmp_path)
            return "mnt-share.mount\n"
        assert cmd == ["systemctl", "show", "--value", "-p", "What", "mnt-share.mount"]
        return source + "\n"

    def start(cmd):
        assert cmd == ["sudo", "-n", "systemctl", "start", "mnt-share.mount"]
        events.append("start")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(nfs, "find_mount", query)
    monkeypatch.setattr(subprocess, "check_output", output)
    monkeypatch.setattr(subprocess, "run", start)
    nfs.probe("mount", tmp_path)
    assert events == ["fstab", "kernel", "start", "kernel"]
    nfs.probe("mount", tmp_path)
    assert events.count("start") == 1


@pytest.mark.parametrize(
    "action,current,expected",
    [
        ("check", None, "未挂载"),
        ("mount", "unexpected:/Share", "不一致"),
        ("mount", None, "空的挂载目录"),
    ],
)
def test_no_overmount_or_implicit_repair(
    nfs, monkeypatch, tmp_path, action, current, expected
):
    (tmp_path / "existing").touch()
    monkeypatch.setattr(
        nfs, "find_mount", lambda _, fstab=False: "host:/Share" if fstab else current
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: pytest.fail("unexpected command")
    )
    with pytest.raises((RuntimeError, ValueError), match=expected):
        nfs.probe(action, tmp_path)


def test_missing_or_stale_mount_config(nfs, tmp_path, monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: pytest.fail("unexpected mount")
    )
    with pytest.raises(ValueError, match="未配置"):
        nfs.start_mount(tmp_path, None)
    monkeypatch.setattr(subprocess, "check_output", lambda *_a, **_k: "unexpected")
    with pytest.raises(ValueError, match="不一致"):
        nfs.start_mount(tmp_path, "host:/Share")


def test_container_without_fstab_checks_real_mount(nfs, tmp_path, monkeypatch):
    def findmnt(cmd, **kwargs):
        assert "-M" in cmd and "--fstab" not in cmd
        record = {"target": str(tmp_path), "source": "host:/Share", "fstype": "nfs4"}
        return subprocess.CompletedProcess(
            cmd, 0, json.dumps({"filesystems": [record]}), ""
        )

    monkeypatch.setattr(Path, "exists", lambda _: False)
    monkeypatch.setattr(subprocess, "run", findmnt)
    nfs.probe("check", tmp_path)


def test_speed_test_stays_on_share_and_respects_limit(nfs, tmp_path, capsys):
    root = tmp_path / "share"
    root.mkdir()
    shard = root / "weights.safetensors"
    shard.write_bytes(b"x" * (2 * nfs.MIB))
    nfs.speed_test(root, root, 1, buffered=True)
    output = capsys.readouterr().out
    assert "读取 1.00 MiB" in output and "MiB/s" in output and "首块" in output
    assert shard.stat().st_size == 2 * nfs.MIB
    outside = tmp_path / "outside"
    outside.write_bytes(b"local")
    (root / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="共享"):
        nfs.speed_test(root, "link", 1, buffered=True)


def test_cli_reports_any_failed_host_and_continues(nfs, monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["nfs.py", "check", "--host", "p", "--host", "d"])

    def run(host, container, options):
        calls.append(host)
        return int(host == "p")

    monkeypatch.setattr(nfs, "run_probe", run)
    assert nfs.main() == 1
    assert calls == ["p", "d"]
