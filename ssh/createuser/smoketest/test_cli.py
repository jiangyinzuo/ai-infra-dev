from pathlib import Path
import importlib.util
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
