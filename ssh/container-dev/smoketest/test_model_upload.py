from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devtools.__main__ import build_parser
import models
import model_paths
from ssh_common import remote, transfer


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
    monkeypatch.setattr(models, "SSH_DIR", tmp_path)
    monkeypatch.setattr(models, "is_wsl", lambda: True)
    monkeypatch.setattr(remote, "SSH_DIR", tmp_path)
    monkeypatch.setattr(transfer, "checked_command", lambda host, command: command)
    # Use the actual remote path probe in an isolated HOME, including roots with shell metacharacters.
    monkeypatch.setenv("HOME", str(tmp_path))
    tools = tmp_path / "ai-infra-dev/ssh/container-dev/devtools"
    tools.mkdir(parents=True)
    shutil.copy2(model_paths.__file__, tools / "model_paths.py")
    monkeypatch.setattr(remote, "checked_command", lambda host, command: command)
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    args = build_parser().parse_args(
        ["models", "upload", "--host", "suzhou-one", "--model", str(source), "--root", str(parent)]
    )
    assert models.upload_model(args) == 0
    destination = parent / source.name
    assert (destination / "model.safetensors").read_bytes() == b"weights"
    assert not (destination / "model.safetensors").is_symlink()
    assert destination.stat().st_mode & 0o777 == 0o755
    assert (destination / "config.json").stat().st_mode & 0o777 == 0o644
    assert parent.stat().st_mode & 0o777 == 0o755
