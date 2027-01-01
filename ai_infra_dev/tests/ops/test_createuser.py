"""Tests for ai_infra_dev.ops.createuser (plan, root bootstrap, and Ansible invocation)."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from ai_infra_dev.cli import main as cli_main
from ai_infra_dev.ops.createuser import bootstrap, cli


@pytest.fixture
def target(tmp_path):
    (tmp_path / "id_ed25519").write_text("smoke-private")
    (tmp_path / "id_ed25519.pub").write_text("ssh-ed25519 AAAA smoke")
    config = tmp_path / "config"
    config.write_text(
        'Host xiaoqiaoling-one\n User other\n IgnoreUnknown Password\n Password "test-password"\n'
    )
    return {
        "host": "xiaoqiaoling-one",
        "public_key": str(tmp_path / "id_ed25519.pub"),
        "config": str(config),
        "ssh": "/usr/bin/ssh",
    }


@pytest.fixture
def targets(tmp_path, monkeypatch):
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir(parents=True)
    (ssh_dir / "config").write_text("Host suzhou-1 hidevlab-1\n")
    (ssh_dir / "id_ed25519").write_text("private fixture")
    (ssh_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAA fixture")
    monkeypatch.setenv("HOME", str(tmp_path))
    resolved = cli.load_targets(
        SimpleNamespace(group=["suzhou", "hidevlab"], host_glob=None)
    )
    return {item["group"]: item for item in resolved}


def _response(code, stderr=""):
    return subprocess.CompletedProcess([], code, "", stderr)


def test_existing_key_skips_password_and_upload(target, monkeypatch):
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda *a, **k: _response(0))
    monkeypatch.setattr(
        bootstrap, "copy_key", lambda *a: pytest.fail("uploaded existing key")
    )
    monkeypatch.setattr(
        bootstrap,
        "host_passwords",
        lambda *a: pytest.fail("read password unnecessarily"),
    )
    bootstrap.ensure_root_access(target)


def test_password_install_then_verify_and_skip_on_repeat(target, monkeypatch):
    results = iter(
        [
            _response(255, "Permission denied (publickey,password)."),
            _response(0),
            _response(0),
        ]
    )
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda *a, **k: next(results))
    uploads = []
    monkeypatch.setattr(bootstrap, "copy_key", lambda *args: uploads.append(args) or 0)
    bootstrap.ensure_root_access(target)
    bootstrap.ensure_root_access(target)
    assert len(uploads) == 1
    assert uploads[0][0][-1] == "root@xiaoqiaoling-one"
    assert uploads[0][1] == "test-password"
    assert target["public_key"] in uploads[0][0]


@pytest.mark.parametrize(
    "check,message",
    [(True, "Permission denied"), (False, "Host key verification failed")],
)
def test_check_and_transport_errors_never_upload(target, monkeypatch, check, message):
    monkeypatch.setattr(
        bootstrap.subprocess, "run", lambda *a, **k: _response(255, message)
    )
    monkeypatch.setattr(
        bootstrap, "copy_key", lambda *a: pytest.fail("unexpected upload")
    )
    with pytest.raises(ValueError):
        bootstrap.ensure_root_access(target, check=check)


def test_password_config_error_explains_ignore_unknown(target, monkeypatch):
    monkeypatch.setattr(
        bootstrap.subprocess,
        "run",
        lambda *a, **k: _response(255, "Bad configuration option: password"),
    )
    with pytest.raises(ValueError, match="IgnoreUnknown Password"):
        bootstrap.ensure_root_access(target)


def test_plan_displays_wsl_key_and_proxy_policy(targets, capsys):
    assert cli_main(["createuser", "--group", "suzhou", "--group", "hidevlab"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["hosts"] == [
        {"host": "suzhou-1", "group": "suzhou", "github_proxy": True},
        {"host": "hidevlab-1", "group": "hidevlab", "github_proxy": False},
    ]
    public_key = targets["suzhou"]["public_key"]
    assert output["users"] == [
        {
            "name": "jiangyinzuo",
            "ssh_key_files": [
                {
                    "src": str(Path(public_key).with_suffix("")),
                    "name": "id_ed25519",
                    "mode": "0600",
                },
                {"src": public_key, "name": "id_ed25519.pub", "mode": "0644"},
            ],
        }
    ]


@pytest.mark.parametrize("mode", ["--apply", "--check"])
def test_missing_local_socat_stops_before_connecting(
    targets, tmp_path, monkeypatch, capsys, mode
):
    data_root = tmp_path / "resources"
    monkeypatch.setenv("DEVTOOLS_DATA_DIR", str(data_root))
    monkeypatch.setattr(cli, "load_targets", lambda args: [targets["suzhou"]])
    monkeypatch.setattr(
        cli,
        "ensure_root_access",
        lambda *a, **kw: pytest.fail("connected before preflight"),
    )

    assert cli_main(["createuser", "--group", "suzhou", mode]) == 1
    error = capsys.readouterr().err
    assert str(data_root / "openeuler24.03-lts-aarch64/socat") in error
    assert "binaries download" in error


@pytest.mark.parametrize("uses_proxy", [True, False])
def test_apply_uses_downloaded_socat_for_proxy_hosts(
    targets, tmp_path, monkeypatch, uses_proxy
):
    data_root = tmp_path / "downloaded tools"
    source = data_root / "openeuler24.03-lts-aarch64/socat"
    if uses_proxy:
        source.parent.mkdir(parents=True)
        source.write_bytes(b"arm64 socat fixture")
    selected = targets["suzhou" if uses_proxy else "hidevlab"]
    public_key = Path(selected["public_key"])
    monkeypatch.setenv("DEVTOOLS_DATA_DIR", str(data_root))
    monkeypatch.setattr(cli, "load_targets", lambda args: [selected])
    monkeypatch.setattr(cli, "ensure_root_access", lambda *a, **kw: None)

    def ansible(command, *, check):
        inventory = Path(command[command.index("-i") + 1])
        inventory_data = json.loads(inventory.read_text())["all"]
        variables = inventory_data.get("vars", {})
        host = inventory_data["children"]["target_0"]["hosts"][selected["host"]]
        assert host["ansible_python_interpreter"] == "/usr/bin/python3"
        assert host["ansible_private_key_file"] == str(public_key.with_suffix(""))
        [user] = host["managed_users"]
        assert user["authorized_keys"] == public_key.read_text()
        assert [file["src"] for file in user["ssh_key_files"]] == [
            str(public_key.with_suffix("")),
            str(public_key),
        ]
        if uses_proxy:
            assert Path(variables["github_proxy_socat_src"]) == source
        else:
            assert "github_proxy_socat_src" not in variables
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", ansible)
    assert cli_main(["createuser", "--group", selected["group"], "--apply"]) == 0
