"""Tests for remote createuser helper payloads (home_plan and ssh_selinux)."""

import errno
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import pytest

from ai_infra_dev.common import home_plan
from ai_infra_dev.ops.createuser import ssh_selinux


@pytest.fixture
def disks(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("home", "data", "data3")]
    for path in paths:
        path.mkdir()
    monkeypatch.setattr(home_plan, "CANDIDATES", tuple(map(str, paths)))
    monkeypatch.setattr(
        home_plan.pwd, "getpwnam", lambda name: (_ for _ in ()).throw(KeyError(name))
    )
    free = {
        path: (index + 1) * home_plan.HOME_MIN_FREE for index, path in enumerate(paths)
    }
    monkeypatch.setattr(home_plan, "available", lambda path: free[path])
    return paths, free


def test_new_user_selects_largest_existing_directory(disks):
    paths, _ = disks
    assert home_plan.plan_home("jiangyinzuo") == {
        "home": str(paths[2] / "jiangyinzuo"),
        "move": False,
    }


def test_low_space_and_existing_destination_rejected(disks):
    paths, free = disks
    (paths[2] / "jiangyinzuo").mkdir()
    with pytest.raises(ValueError, match="已存在"):
        home_plan.plan_home("jiangyinzuo")
    for path in paths:
        free[path] = home_plan.HOME_MIN_FREE - 1
    with pytest.raises(ValueError, match="不足 40 GiB"):
        home_plan.plan_home("jiangyinzuo")


def test_existing_home_with_space_stays_put(disks, monkeypatch):
    paths, free = disks
    current = paths[0] / "jiangyinzuo"
    current.mkdir()
    free[current] = home_plan.HOME_MIN_FREE
    monkeypatch.setattr(
        home_plan.pwd, "getpwnam", lambda name: SimpleNamespace(pw_dir=str(current))
    )
    assert home_plan.plan_home("jiangyinzuo") == {"home": str(current), "move": False}


def test_same_filesystem_cannot_resolve_low_space(disks, monkeypatch):
    paths, free = disks
    current = paths[0] / "jiangyinzuo"
    current.mkdir()
    free[current] = home_plan.HOME_MIN_FREE - 1
    monkeypatch.setattr(
        home_plan.pwd,
        "getpwnam",
        lambda name: SimpleNamespace(pw_dir=str(current), pw_uid=current.stat().st_uid),
    )
    with pytest.raises(ValueError, match="其他.*文件系统"):
        home_plan.plan_home("jiangyinzuo")


def test_cross_disk_migration_requires_room_for_home(disks, monkeypatch):
    paths, free = disks
    current = paths[0] / "jiangyinzuo"
    current.mkdir()
    free[current] = 1
    monkeypatch.setattr(
        home_plan.pwd,
        "getpwnam",
        lambda name: SimpleNamespace(pw_dir=str(current), pw_uid=999999),
    )
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        value = original_stat(path, *args, **kwargs)
        return SimpleNamespace(st_uid=999999, st_dev=-1) if path == current else value

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "is_dir", lambda path: True)
    monkeypatch.setattr(Path, "is_symlink", lambda path: False)
    monkeypatch.setattr(
        home_plan.subprocess,
        "check_output",
        lambda *a, **k: str(home_plan.HOME_MIN_FREE),
    )
    assert home_plan.plan_home("jiangyinzuo") == {
        "home": str(paths[2] / "jiangyinzuo"),
        "move": True,
    }
    free[paths[2]] = home_plan.HOME_MIN_FREE
    free[paths[1]] = home_plan.HOME_MIN_FREE
    free[paths[0]] = home_plan.HOME_MIN_FREE
    with pytest.raises(ValueError, match="保留 40 GiB"):
        home_plan.plan_home("jiangyinzuo")


@pytest.fixture
def selinux(tmp_path, monkeypatch):
    enforce = tmp_path / "enforce"
    enforce.write_text("0")  # Permissive mode still needs consistent labels.
    monkeypatch.setattr(ssh_selinux, "SELINUX_ENFORCE", enforce)
    state = SimpleNamespace(
        enforce=enforce,
        rule=None,
        default_type="default_t",
        labels={},
        missing=set(),
        relabel_works=True,
    )

    def policy_type(path):
        if state.rule and re.fullmatch(state.rule, str(path)):
            return "ssh_home_t"
        return state.default_type

    def context(file_type):
        return f"system_u:object_r:{file_type}:s0"

    def getxattr(path, name, **kwargs):
        if path not in state.labels:
            raise OSError(errno.ENODATA, "no label")
        return context(state.labels[path]).encode()

    def run(argv, **kwargs):
        stdout = ""
        if argv[0] == "matchpathcon":
            stdout = context(policy_type(Path(argv[-1]))) + "\n"
        elif argv[0] == "semanage":
            state.rule = argv[-1]
        elif argv[0] == "restorecon" and state.relabel_works:
            for path in map(Path, argv[2:]):
                state.labels[path] = policy_type(path)
        return subprocess.CompletedProcess(argv, 0, stdout)

    monkeypatch.setattr(ssh_selinux.os, "getxattr", getxattr)
    monkeypatch.setattr(
        ssh_selinux.shutil,
        "which",
        lambda tool: None if tool in state.missing else tool,
    )
    monkeypatch.setattr(ssh_selinux.subprocess, "run", run)
    return state


@pytest.fixture
def ssh_dir(tmp_path):
    directory = tmp_path / "data [1]" / "account" / ".ssh"
    directory.mkdir(parents=True)
    (directory / "authorized_keys").touch()
    return directory


def test_repairs_existing_nonstandard_home_then_converges(ssh_dir, selinux):
    key = ssh_dir / "authorized_keys"
    selinux.labels.update({ssh_dir: "default_t", key: "default_t"})

    assert ssh_selinux._ensure_ssh_labels(ssh_dir.parent, check=True)
    assert selinux.rule is None
    assert selinux.labels[key] == "default_t"

    assert ssh_selinux._ensure_ssh_labels(ssh_dir.parent, check=False)
    assert selinux.labels == {ssh_dir: "ssh_home_t", key: "ssh_home_t"}
    assert not re.fullmatch(selinux.rule, str(ssh_dir / "id_ed25519"))
    assert not ssh_selinux._ensure_ssh_labels(ssh_dir.parent, check=False)


def test_existing_policy_only_needs_relabel(ssh_dir, selinux):
    selinux.default_type = "ssh_home_t"
    selinux.missing.add("semanage")

    assert ssh_selinux._ensure_ssh_labels(ssh_dir.parent, check=False)
    assert selinux.labels[ssh_dir / "authorized_keys"] == "ssh_home_t"
    assert selinux.rule is None


def test_preview_new_home_does_not_create_it(tmp_path, selinux):
    home = tmp_path / "data" / "account"
    assert ssh_selinux._ensure_ssh_labels(home, check=True)
    assert not home.exists()
    assert selinux.rule is None


def test_disabled_selinux_needs_no_tools_or_ssh_files(tmp_path, selinux):
    selinux.enforce.unlink()
    selinux.missing.update({"semanage", "matchpathcon", "restorecon"})

    assert not ssh_selinux._ensure_ssh_labels(tmp_path / "account", check=False)


def test_missing_restorecon_does_not_install_half_a_fix(ssh_dir, selinux):
    selinux.missing.add("restorecon")

    with pytest.raises(ValueError, match="restorecon"):
        ssh_selinux._ensure_ssh_labels(ssh_dir.parent, check=False)
    assert selinux.rule is None


def test_relabel_without_expected_result_fails(ssh_dir, selinux):
    selinux.relabel_works = False

    with pytest.raises(ValueError, match="标签未更新"):
        ssh_selinux._ensure_ssh_labels(ssh_dir.parent, check=False)


def test_symlinked_ssh_directory_is_rejected(tmp_path, ssh_dir, selinux):
    home = tmp_path / "symlinked-user"
    home.mkdir()
    (home / ".ssh").symlink_to(ssh_dir, target_is_directory=True)

    with pytest.raises(ValueError, match="不是实际的 dir"):
        ssh_selinux._ensure_ssh_labels(home, check=False)
    assert selinux.rule is None
