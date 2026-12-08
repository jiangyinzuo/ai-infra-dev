"""离线冒烟测试：不连接 SSH，不读取真实模型目录。"""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devtools.__main__ import main
import models as discovery


def run_cli(arguments):
    with patch.object(
        sys, "argv", ["devtools", "--no-hints", "models", "discovery", *arguments]
    ):
        return main()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(discovery, "is_wsl", lambda: False)


def make_model(path, weight="model.safetensors"):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / weight).write_bytes(b"smoke fixture")
    return str(path)


def test_remote_discovery_preserves_quoted_roots_and_revision_check(tmp_path, monkeypatch):
    import subprocess
    from ssh_common import remote

    repo = tmp_path / "ai-infra-dev"
    tools = repo / "ssh/container-dev/devtools"
    tools.parent.mkdir(parents=True)
    tools.symlink_to(Path(discovery.__file__).parent, target_is_directory=True)
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "-c", "user.name=Smoke", "-c", "user.email=smoke@example.test",
                    "commit", "--allow-empty", "-qm", "fixture"], check=True)
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    ssh = tmp_path / "ssh2"
    ssh.write_text('#!/bin/sh\n[ "$1" = -T ] || exit 1\nexec sh -c "$3"\n')
    ssh.chmod(0o755)
    monkeypatch.setattr(remote, "SSH_DIR", tmp_path)
    monkeypatch.setattr(remote, "local_commit", lambda: revision)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "sitecustomize.py").write_text('import platform\nplatform.release = lambda: "Linux"\n')
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    root = tmp_path / "models $(echo literal); 'quoted'"
    expected = make_model(root / "candidate")
    assert discovery.discover_models("suzhou-one", [root]) == [str(expected)]
    monkeypatch.setattr(remote, "local_commit", lambda: "0" * 40)
    with pytest.raises(subprocess.CalledProcessError) as error:
        discovery.discover_models("suzhou-one", [root])
    assert "远程仓库 commit 不一致" in error.value.stderr


def test_discovers_models_at_default_roots(server, tmp_path, monkeypatch):
    roots = json.loads(discovery._MODEL_ROOTS_PATH.read_text(encoding="utf-8"))
    config = tmp_path / "model_roots.json"
    config.write_text(
        json.dumps([str(tmp_path / Path(root).relative_to("/")) for root in roots]),
        encoding="utf-8",
    )
    monkeypatch.setattr(discovery, "_MODEL_ROOTS_PATH", config)
    expected = []
    for suffix in ("", "1", "2", "3"):
        root = tmp_path / f"data{suffix}"
        expected.append(make_model(root))
        for name in ("weight", "weights", "model", "models"):
            child = root / name
            expected.append(make_model(child / "模型 with spaces"))
        make_model(root / "other" / "nested", "pytorch_model-00001.bin")
    expected.append(make_model(tmp_path / "mnt/share/weights" / "shared"))
    home = tmp_path / "home/jiangyinzuo"
    expected.append(make_model(home / "direct"))
    make_model(home / "nested" / "model")
    assert discovery.discover_models() == sorted(expected)


def test_ignores_incomplete_candidates(server, tmp_path):
    config_only = tmp_path / "config-only"
    config_only.mkdir()
    (config_only / "config.json").write_text("{}", encoding="utf-8")
    weight_only = tmp_path / "weight-only"
    weight_only.mkdir()
    (weight_only / "model.safetensors").write_bytes(b"fixture")
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text("{}", encoding="utf-8")
    (broken / "model.safetensors").symlink_to(tmp_path / "absent")
    assert discovery.discover_models(roots=[tmp_path]) == []


def test_supports_weight_links_without_following_directory_links(server, tmp_path):
    source = tmp_path / "weights.bin"
    source.write_bytes(b"fixture")
    root = tmp_path / "search"
    root.mkdir()
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "pytorch_model.bin").symlink_to(source)
    outside = tmp_path / "outside"
    make_model(outside)
    (root / "linked-directory").symlink_to(outside, target_is_directory=True)
    (root / "loop").symlink_to(root, target_is_directory=True)
    assert discovery.discover_models(roots=[root]) == [str(root)]


def test_only_immediate_children_and_explicit_link_roots(server, tmp_path):
    parent = tmp_path / "data"
    direct = make_model(parent / "direct")
    nested = make_model(parent / "weights" / "model")
    assert discovery.discover_models(roots=[parent]) == [direct]
    outside = tmp_path / "outside"
    make_model(outside / "other")
    link = parent / "linked"
    link.symlink_to(outside, target_is_directory=True)
    assert discovery.discover_models(
        roots=[parent, parent / "weights", link]
    ) == sorted([direct, nested, str(link / "other")])


@pytest.mark.parametrize("host", [None, "", "localhost"])
def test_wsl_rejects_local_scan_before_accessing_roots(monkeypatch, host):
    monkeypatch.setattr(discovery, "is_wsl", lambda: True)

    def roots():
        pytest.fail("WSL local scan accessed roots")
        yield

    with pytest.raises(ValueError):
        discovery.discover_models(host=host, roots=roots())


def test_cli_requires_remote_host_on_wsl(monkeypatch, capsys):
    monkeypatch.setattr(discovery, "is_wsl", lambda: True)
    assert run_cli([]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "--host" in output.err


def test_server_cli_outputs_json_without_host(server, tmp_path, capsys):
    expected = make_model(tmp_path / "model")
    assert run_cli(["--root", str(tmp_path), "--json"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == [expected]
    assert output.err == ""


def test_file_root_is_an_error(server, tmp_path, capsys):
    root = tmp_path / "not-a-directory"
    root.write_text("fixture", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        discovery.discover_models(roots=[root])
    assert run_cli(["--root", str(root)]) == 1
    assert capsys.readouterr().out == ""


def test_empty_roots_do_not_use_defaults(server):
    assert discovery.discover_models(roots=[]) == []


def test_skips_permission_denied_directories(server, tmp_path, capsys):
    import os

    allowed = make_model(tmp_path / "allowed")
    denied = tmp_path / "lost+found"
    make_model(denied / "hidden")
    denied.chmod(0)
    try:
        if os.access(denied, os.R_OK | os.X_OK):
            pytest.skip("当前用户可绕过目录权限")
        assert discovery.discover_models(roots=[tmp_path, denied]) == [allowed]
        assert run_cli(["--root", str(tmp_path), "--json"]) == 0
        output = capsys.readouterr()
        assert json.loads(output.out) == [allowed]
        assert output.err == ""
    finally:
        denied.chmod(0o700)
