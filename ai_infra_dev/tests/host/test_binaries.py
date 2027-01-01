from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess

import pytest

from ai_infra_dev.cli import build_parser
from ai_infra_dev.common import remote
from ai_infra_dev.host import binaries, sync_all


@pytest.mark.parametrize("name", ["bindfs", "socat"])
@pytest.mark.parametrize("cached", [False, True])
def test_runtime_binary_download_verifies_and_caches(
    tmp_path, monkeypatch, name, cached
):
    payload = f"{name} release binary".encode()
    checksum = hashlib.sha256(payload).hexdigest()
    binary = tmp_path / name
    if cached:
        binary.write_bytes(payload)
    monkeypatch.setitem(
        binaries.BINARIES,
        name,
        replace(
            binaries.BINARIES[name],
            url=f"https://example.invalid/{name}",
            sha256=checksum,
        ),
    )
    calls = []

    def fake_run(command, *, check):
        assert not cached
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        output.write_bytes(payload)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(binaries.shutil, "which", lambda _cmd: "/usr/bin/curl")
    monkeypatch.setattr(binaries.subprocess, "run", fake_run)

    path = binaries.download_binary(name, tmp_path)

    assert path == binary
    assert binary.read_bytes() == payload
    assert binary.stat().st_mode & 0o777 == 0o755
    assert len(calls) == int(not cached)


def _setup_fake_remote(tmp_path, monkeypatch, name, payload, *, truncated=False):
    tools = tmp_path / "tools"
    tools.mkdir()
    uname = tools / "uname"
    uname.write_text("#!/bin/sh\necho aarch64\n")
    uname.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tools), prepend=":")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / name).write_bytes(payload)
    checksum = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(
        binaries.BINARIES, name, replace(binaries.BINARIES[name], sha256=checksum)
    )
    monkeypatch.setattr(binaries, "PLATFORM_DIR", cache)
    ssh = tools / "ssh2"
    ssh.write_text(
        "#!/bin/bash\n"
        + ("head -c -1 | " if truncated else "exec ")
        + 'bash -c "${!#}"\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setattr(remote, "SCRIPTS_DIR", tools)


@pytest.mark.parametrize("existing", ["absent", "same", "different", "truncated"])
def test_install_bindfs_validates_and_preserves_existing_files(
    tmp_path, monkeypatch, existing
):
    payload = b"verified release"
    _setup_fake_remote(
        tmp_path, monkeypatch, "bindfs", payload, truncated=existing == "truncated"
    )
    target = tmp_path / ".local/bin/bindfs"
    if existing in {"same", "different"}:
        target.parent.mkdir(parents=True)
        target.write_bytes(payload if existing == "same" else b"keep custom bindfs")
        target.chmod(0o755)

    args = build_parser().parse_args(
        ["binaries", "install-bindfs", "--host", "suzhou-test"]
    )
    status = args.handler(args)
    if existing == "different":
        assert status and target.read_bytes() == b"keep custom bindfs"
    elif existing == "truncated":
        assert status and not target.exists()
    else:
        assert status == 0
        assert target.read_bytes() == payload and target.stat().st_mode & 0o777 == 0o755
    assert not list(target.parent.glob(".bindfs.*"))


@pytest.mark.parametrize("truncated", [False, True])
def test_install_socat_streams_verified_binary_to_ssh_dir(
    tmp_path, monkeypatch, truncated
):
    payload = b"verified socat binary"
    _setup_fake_remote(tmp_path, monkeypatch, "socat", payload, truncated=truncated)

    args = build_parser().parse_args(
        ["binaries", "install-socat", "--host", "suzhou-test"]
    )
    status = args.handler(args)
    target = tmp_path / ".ssh/socat"
    if truncated:
        assert status != 0 and not target.exists()
    else:
        assert status == 0
        assert target.read_bytes() == payload
        assert target.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("flags", [[], ["--pull-from-github"]])
@pytest.mark.parametrize("fail", [None, 0, 1, 2])
def test_sync_all_order_and_stop_on_failure(monkeypatch, fail, flags):
    monkeypatch.setattr(sync_all, "is_wsl", lambda: True)
    calls = []

    def step(index, payload):
        calls.append((index, payload))
        return 23 if index == fail else 0

    def update(checkouts, host, *, pull_from_github, **_):
        assert host == "suzhou-one"
        assert pull_from_github == ("--pull-from-github" in flags)
        return step(0, [repo.path.as_posix() for repo in checkouts])

    monkeypatch.setattr(sync_all.repo, "update_repositories", update)
    monkeypatch.setattr(
        binaries,
        "install",
        lambda host, name: step(1 if name == "bindfs" else 2, (host, name)),
    )

    args = build_parser().parse_args(["sync-all", "--host", "suzhou-one", *flags])
    assert sync_all.execute(args) == (0 if fail is None else 23)
    assert [i for i, _ in calls] == list(range(3 if fail is None else fail + 1))
    assert calls[0][1] == [
        "ai-infra-dev",
        "vimrc",
        "ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend",
    ]
    if len(calls) > 1:
        assert calls[1][1] == ("suzhou-one", "bindfs")
    if len(calls) > 2:
        assert calls[2][1] == ("suzhou-one", "socat")


def test_sync_all_rejects_server_before_actions(monkeypatch):
    monkeypatch.setattr(sync_all, "is_wsl", lambda: False)
    args = build_parser().parse_args(["sync-all", "--host", "suzhou-one"])
    with pytest.raises(ValueError, match="WSL"):
        sync_all.execute(args)
