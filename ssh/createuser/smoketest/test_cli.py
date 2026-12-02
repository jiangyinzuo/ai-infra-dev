from pathlib import Path
import importlib.util
import json
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
spec = importlib.util.spec_from_file_location("createuser_cli", ROOT / "cli.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def targets(tmp_path, monkeypatch):
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    (ssh / "id_ed25519").write_text("private")
    (ssh / "id_ed25519.pub").write_text("ssh-ed25519 AAAA test")
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    base = {
        "host": "host",
        "public_key": str(ssh / "id_ed25519.pub"),
        "group": "suzhou",
        "ssh": "ssh2",
        "ssh_config": str(ssh / "config"),
        "python": "python3",
        "password_method": "sshpass",
    }
    return [{**base, "group": "hidevlab", "host": "hidevlab-1"}, base]


def test_github_connection_mode_follows_host_group(targets):
    plan = cli.build_plan(targets)

    assert plan[0]["users"][0]["github_proxy"] is False
    assert plan[1]["users"][0]["github_proxy"] is True
    assert cli.describe_plan(plan, "plan")["hosts"] == [
        {"host": "hidevlab-1", "group": "hidevlab", "github_proxy": False},
        {"host": "host", "group": "suzhou", "github_proxy": True},
    ]


@pytest.mark.parametrize("mode", ["--apply", "--check"])
def test_missing_local_socat_stops_before_connecting(
    targets, tmp_path, monkeypatch, capsys, mode
):
    data_root = tmp_path / "resources"
    monkeypatch.setenv("DEVTOOLS_DATA_DIR", str(data_root))
    monkeypatch.setattr(cli, "load_targets", lambda args: targets)
    monkeypatch.setattr(
        cli,
        "ensure_root_access",
        lambda *a, **kw: pytest.fail("connected before preflight"),
    )
    monkeypatch.setattr(sys, "argv", ["createuser", "--group", "suzhou", mode])

    assert cli.main() == 1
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
    target = targets[int(uses_proxy)]
    monkeypatch.setenv("DEVTOOLS_DATA_DIR", str(data_root))
    monkeypatch.setattr(cli, "load_targets", lambda args: [target])
    monkeypatch.setattr(cli, "ensure_root_access", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys, "argv", ["createuser", "--group", target["group"], "--apply"]
    )

    def ansible(command, *, check):
        inventory = Path(command[command.index("-i") + 1])
        variables = json.loads(inventory.read_text())["all"].get("vars", {})
        if uses_proxy:
            assert Path(variables["github_proxy_socat_src"]) == source
        else:
            assert "github_proxy_socat_src" not in variables
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", ansible)
    assert cli.main() == 0
