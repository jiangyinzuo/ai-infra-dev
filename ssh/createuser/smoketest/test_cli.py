from pathlib import Path
import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

spec = importlib.util.spec_from_file_location("createuser_cli", ROOT / "cli.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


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
    return {target["group"]: target for target in resolved}


def test_plan_displays_wsl_key_and_proxy_policy(targets, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["createuser", "--group", "suzhou", "--group", "hidevlab"]
    )
    assert cli.main() == 0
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
    target = targets["suzhou" if uses_proxy else "hidevlab"]
    public_key = Path(target["public_key"])
    monkeypatch.setenv("DEVTOOLS_DATA_DIR", str(data_root))
    monkeypatch.setattr(cli, "load_targets", lambda args: [target])
    monkeypatch.setattr(cli, "ensure_root_access", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys, "argv", ["createuser", "--group", target["group"], "--apply"]
    )

    def ansible(command, *, check):
        inventory = Path(command[command.index("-i") + 1])
        inventory_data = json.loads(inventory.read_text())["all"]
        variables = inventory_data.get("vars", {})
        host = inventory_data["children"]["target_0"]["hosts"][target["host"]]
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
    assert cli.main() == 0
