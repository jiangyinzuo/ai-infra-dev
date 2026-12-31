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
import ssh_hosts

spec = importlib.util.spec_from_file_location("createuser_cli", ROOT / "cli.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def targets(tmp_path, monkeypatch):
    windows = tmp_path / "Windows profile/.ssh"
    wsl = tmp_path / ".ssh"
    for directory, host in ((windows, "suzhou-1"), (wsl, "hidevlab-1")):
        directory.mkdir(parents=True)
        (directory / "config").write_text(f"Host {host}\n")
        (directory / "id_ed25519").write_text(f"private fixture for {host}")
        (directory / "id_ed25519.pub").write_text(f"ssh-ed25519 AAAA {host}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        ssh_hosts,
        "windows_paths",
        lambda: {
            "WINDOWS_SSH_HOME": str(windows),
            "WINDOWS_SSH_CONFIG": str(windows / "config"),
            "WINDOWS_SSH_CONFIG_NATIVE": r"C:\Users\Windows profile\.ssh\config",
        },
    )
    resolved = cli.load_targets(
        SimpleNamespace(group=["suzhou", "hidevlab"], host_glob=None)
    )
    return {target["group"]: target for target in resolved}


@pytest.mark.parametrize("groups", [("suzhou",), ("suzhou", "hidevlab")])
def test_plan_displays_selected_key_sources(targets, monkeypatch, capsys, groups):
    if len(groups) == 1:
        Path(targets["hidevlab"]["public_key"]).with_suffix("").unlink()
    args = ["createuser"]
    for group in groups:
        args.extend(["--group", group])
    monkeypatch.setattr(sys, "argv", args)

    assert cli.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["hosts"] == [
        {
            "host": targets[group]["host"],
            "group": group,
            "github_proxy": group == "suzhou",
        }
        for group in groups
    ]
    assert len(output["users"]) == len(groups)
    for group, user in zip(groups, output["users"]):
        public_key = targets[group]["public_key"]
        assert user["ssh_key_files"] == [
            {
                "src": str(Path(public_key).with_suffix("")),
                "name": "id_ed25519",
                "mode": "0600",
            },
            {"src": public_key, "name": "id_ed25519.pub", "mode": "0644"},
        ]
        assert "authorized_keys" not in user
        assert user.get("groups") == ([group] if len(groups) > 1 else None)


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

    if uses_proxy:
        monkeypatch.setattr(
            cli.subprocess,
            "check_output",
            lambda *args, **kwargs: r"C:\Users\Windows profile\.ssh\id_ed25519",
        )

    def ansible(command, *, check):
        inventory = Path(command[command.index("-i") + 1])
        inventory_data = json.loads(inventory.read_text())["all"]
        variables = inventory_data.get("vars", {})
        host = inventory_data["children"]["target_0"]["hosts"][target["host"]]
        assert host["ansible_python_interpreter"] == "/usr/bin/python3"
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
