"""离线冒烟测试：不连接 SSH，不读取真实模型目录。"""

import json
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

import pytest

from ai_infra_dev.cli import build_parser, main
from ai_infra_dev.host import model_paths, models
from ai_infra_dev.common import remote, transfer


def run_discovery_cli(arguments):
    with patch(
        "sys.argv", ["ai-infra-dev", "--no-hints", "models", "discovery", *arguments]
    ):
        return main()


def fetch_args(tmp_path):
    return build_parser().parse_args(
        [
            "models",
            "fetch",
            "--host",
            "suzhou-one",
            "--output",
            str(tmp_path / "downloads"),
        ]
    )


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(models, "is_wsl", lambda: False)


def make_model(path, weight="model.safetensors"):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / weight).write_bytes(b"smoke fixture")
    return str(path)


def test_remote_discovery_preserves_quoted_roots_and_revision_check(
    tmp_path, monkeypatch
):
    repo = tmp_path / "ai-infra-dev"
    repo.mkdir(parents=True)
    real_repo = Path(__file__).resolve().parents[3]
    (repo / "__main__.py").symlink_to(real_repo / "__main__.py")
    (repo / "ai_infra_dev").symlink_to(real_repo / "ai_infra_dev", target_is_directory=True)
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Smoke",
            "-c",
            "user.email=smoke@example.test",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    ssh = tmp_path / "ssh2"
    ssh.write_text('#!/bin/sh\n[ "$1" = -T ] || exit 1\nexec sh -c "$3"\n')
    ssh.chmod(0o755)
    monkeypatch.setattr(remote, "SCRIPTS_DIR", tmp_path)
    monkeypatch.setattr(remote, "local_commit", lambda: revision)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "sitecustomize.py").write_text(
        'import platform\nplatform.release = lambda: "Linux"\n'
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    root = tmp_path / "models $(echo literal); 'quoted'"
    expected = make_model(root / "candidate")
    assert models.discover_models("suzhou-one", [root]) == [str(expected)]
    monkeypatch.setattr(remote, "local_commit", lambda: "0" * 40)
    with pytest.raises(subprocess.CalledProcessError) as error:
        models.discover_models("suzhou-one", [root])
    assert "远程仓库 commit 不一致" in error.value.stderr


def test_discovers_models_at_default_roots(server, tmp_path, monkeypatch):
    roots = json.loads(models._MODEL_ROOTS_PATH.read_text(encoding="utf-8"))
    config = tmp_path / "model_roots.json"
    config.write_text(
        json.dumps([str(tmp_path / Path(root).relative_to("/")) for root in roots]),
        encoding="utf-8",
    )
    monkeypatch.setattr(models, "_MODEL_ROOTS_PATH", config)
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
    assert models.discover_models() == sorted(expected)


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
    assert models.discover_models(roots=[tmp_path]) == []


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
    assert models.discover_models(roots=[root]) == [str(root)]


def test_only_immediate_children_and_explicit_link_roots(server, tmp_path):
    parent = tmp_path / "data"
    direct = make_model(parent / "direct")
    nested = make_model(parent / "weights" / "model")
    assert models.discover_models(roots=[parent]) == [direct]
    outside = tmp_path / "outside"
    make_model(outside / "other")
    link = parent / "linked"
    link.symlink_to(outside, target_is_directory=True)
    assert models.discover_models(roots=[parent, parent / "weights", link]) == sorted(
        [direct, nested, str(link / "other")]
    )


@pytest.mark.parametrize("host", [None, "", "localhost"])
def test_wsl_rejects_local_scan_before_accessing_roots(monkeypatch, host):
    monkeypatch.setattr(models, "is_wsl", lambda: True)

    def roots():
        pytest.fail("WSL local scan accessed roots")
        yield

    with pytest.raises(ValueError):
        models.discover_models(host=host, roots=roots())


def test_cli_requires_remote_host_on_wsl(monkeypatch, capsys):
    monkeypatch.setattr(models, "is_wsl", lambda: True)
    assert run_discovery_cli([]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "--host" in output.err


def test_server_cli_outputs_json_without_host(server, tmp_path, capsys):
    expected = make_model(tmp_path / "model")
    assert run_discovery_cli(["--root", str(tmp_path), "--json"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == [expected]
    assert output.err == ""


def test_file_root_is_an_error(server, tmp_path, capsys):
    root = tmp_path / "not-a-directory"
    root.write_text("fixture", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        models.discover_models(roots=[root])
    assert run_discovery_cli(["--root", str(root)]) == 1
    assert capsys.readouterr().out == ""


def test_empty_roots_do_not_use_defaults(server):
    assert models.discover_models(roots=[]) == []


def test_skips_permission_denied_directories(server, tmp_path, capsys):
    allowed = make_model(tmp_path / "allowed")
    denied = tmp_path / "lost+found"
    make_model(denied / "hidden")
    denied.chmod(0)
    try:
        if os.access(denied, os.R_OK | os.X_OK):
            pytest.skip("当前用户可绕过目录权限")
        assert models.discover_models(roots=[tmp_path, denied]) == [allowed]
        assert run_discovery_cli(["--root", str(tmp_path), "--json"]) == 0
        output = capsys.readouterr()
        assert json.loads(output.out) == [allowed]
        assert output.err == ""
    finally:
        denied.chmod(0o700)


def test_fetch_selected_model_with_real_rsync(monkeypatch, tmp_path):
    if not shutil.which("rsync"):
        pytest.skip("rsync not installed")
    source = tmp_path / "remote" / "model with spaces"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    weight = tmp_path / "cache-blob"
    weight.write_bytes(b"weight fixture")
    (source / "model.safetensors").symlink_to(weight)
    ssh = tmp_path / "ssh2"
    ssh.write_text('#!/bin/sh\nif [ "$1" = -l ]; then shift 2; fi\nshift\nexec "$@"\n')
    ssh.chmod(0o755)
    monkeypatch.setattr(models, "SCRIPTS_DIR", tmp_path)
    monkeypatch.setattr(transfer, "checked_command", lambda host, command: "rsync")
    monkeypatch.setattr(models, "is_wsl", lambda: True)
    monkeypatch.setattr(
        models, "discover_models", lambda *a, **kw: ["/not-selected", str(source)]
    )
    answers = iter(["bad", "2"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    options = fetch_args(tmp_path)
    assert models.fetch_model(options) == 0
    target = Path(options.output) / source.name
    assert (target / "config.json").read_text() == "{}"
    assert not (target / "model.safetensors").is_symlink()
    assert (target / "model.safetensors").read_bytes() == b"weight fixture"
    (target / "keep").write_text("local data")
    options.model = str(source)
    monkeypatch.setattr(
        models, "discover_models", lambda *a, **kw: pytest.fail("direct mode scanned")
    )
    monkeypatch.setattr(
        "builtins.input", lambda prompt: pytest.fail("direct mode prompted")
    )
    assert models.fetch_model(options) == 0
    assert (target / "keep").read_text() == "local data"


def test_cancel_does_not_create_destination(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "is_wsl", lambda: True)
    monkeypatch.setattr(models.shutil, "which", lambda cmd: "/usr/bin/rsync")
    monkeypatch.setattr(models, "discover_models", lambda *a, **kw: ["/data/model"])
    monkeypatch.setattr("builtins.input", lambda prompt: "q")
    assert models.fetch_model(fetch_args(tmp_path)) == 0
    assert not (tmp_path / "downloads").exists()


def test_non_wsl_refused_before_discovery(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "is_wsl", lambda: False)
    monkeypatch.setattr(
        models, "discover_models", lambda *a, **kw: pytest.fail("unexpected discovery")
    )
    with pytest.raises(ValueError, match="WSL"):
        models.fetch_model(fetch_args(tmp_path))


def test_path_inspection(tmp_path):
    directory = tmp_path / "models"
    directory.mkdir()
    (directory / "existing").touch()
    link = tmp_path / "linked"
    link.symlink_to(directory, target_is_directory=True)
    row = model_paths.inspect_path(link)
    assert row["symlink"] and row["contents"] == "非空"
    assert row["read"] and row["enter"]
    missing = model_paths.inspect_path(directory / "new")
    assert not missing["exists"] and missing["usable"]
    directory.chmod(0o700)
    assert not model_paths.public_access(directory)


def test_upload_real_rsync_public_permissions(monkeypatch, tmp_path):
    if not shutil.which("rsync"):
        pytest.skip("rsync not installed")
    source = tmp_path / "local" / "model with spaces"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    (source / "config.json").chmod(0o600)
    blob = tmp_path / "blob"
    blob.write_bytes(b"weights")
    (source / "model.safetensors").symlink_to(blob)
    parent = tmp_path / "remote dir; $(echo literal)"
    parent.mkdir(mode=0o755)
    ssh = tmp_path / "ssh2"
    ssh.write_text(
        '#!/bin/sh\ncase "$1" in -T) shift ;; -l) shift 2 ;; esac\nshift\nexec sh -c "$*"\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setattr(models, "SCRIPTS_DIR", tmp_path)
    monkeypatch.setattr(models, "is_wsl", lambda: True)
    monkeypatch.setattr(remote, "SCRIPTS_DIR", tmp_path)
    monkeypatch.setattr(transfer, "checked_command", lambda host, command: command)
    monkeypatch.setenv("HOME", str(tmp_path))
    tools = tmp_path / "ai-infra-dev/ai_infra_dev/host"
    tools.mkdir(parents=True)
    shutil.copy2(model_paths.__file__, tools / "model_paths.py")
    monkeypatch.setattr(remote, "checked_command", lambda host, command: command)
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    args = build_parser().parse_args(
        [
            "models",
            "upload",
            "--host",
            "suzhou-one",
            "--model",
            str(source),
            "--root",
            str(parent),
        ]
    )
    assert models.upload_model(args) == 0
    destination = parent / source.name
    assert (destination / "model.safetensors").read_bytes() == b"weights"
    assert not (destination / "model.safetensors").is_symlink()
    assert destination.stat().st_mode & 0o777 == 0o755
    assert (destination / "config.json").stat().st_mode & 0o777 == 0o644
    assert parent.stat().st_mode & 0o777 == 0o755
