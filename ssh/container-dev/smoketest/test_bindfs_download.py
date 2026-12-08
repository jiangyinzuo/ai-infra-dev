import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
from workflow import binaries_download
from workflow.binaries_download import Downloader, Display, download


def test_tree_sitter_uses_glibc_238_compatible_release(tmp_path, monkeypatch):
    downloader = Downloader(tmp_path, Display(["tree-sitter"]))
    calls = []
    monkeypatch.setattr(downloader, "github", lambda *args: calls.append(args))

    downloader.tasks()["tree-sitter"]()

    assert calls == [
        (
            "tree-sitter",
            "tree-sitter/tree-sitter",
            r"tree-sitter-linux-arm64\.gz",
            "v0.25.10",
            None,
        )
    ]


@pytest.mark.parametrize("cached", [False, True])
def test_bindfs_download_reuses_verified_binary(tmp_path, monkeypatch, cached):
    binary = tmp_path / "bindfs"
    payload = b"release binary"
    if cached:
        binary.write_bytes(payload)
    monkeypatch.setattr(binaries_download, "_BINDFS_SHA256", hashlib.sha256(payload).hexdigest())

    def transfer(name, url, output, size=None):
        assert not cached
        assert url == "https://github.com/jiangyinzuo/ai-infra-dev/releases/download/0.0.1/bindfs"
        output.write_bytes(payload)

    downloader = Downloader(tmp_path, Display(["bindfs"]))
    monkeypatch.setattr(downloader, "transfer", transfer)
    downloader.tasks()["bindfs"]()

    assert binary.read_bytes() == payload
    assert binary.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("existing", ["absent", "same", "different", "truncated"])
@pytest.mark.parametrize("via_cli", [False, True])
def test_install_bindfs_validates_and_preserves_existing_files(tmp_path, monkeypatch, existing, via_cli):
    from ssh_common import remote
    from workflow import bindfs, binaries

    tools = tmp_path / "tools"
    tools.mkdir()
    uname = tools / "uname"
    uname.write_text("#!/bin/sh\necho aarch64\n")
    uname.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tools), prepend=":")
    payload = b"verified release"
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "bindfs").write_bytes(payload)
    checksum = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(binaries_download, "_BINDFS_SHA256", checksum)
    monkeypatch.setattr(bindfs, "_BINDFS_SHA256", checksum)
    monkeypatch.setattr(bindfs, "PLATFORM_DIR", cache)
    ssh = tools / "ssh2"
    ssh.write_text('#!/bin/bash\n' + ('head -c -1 | ' if existing == "truncated" else 'exec ') + 'bash -c "${!#}"\n')
    ssh.chmod(0o755)
    monkeypatch.setattr(remote, "SSH_DIR", tools)
    target = tmp_path / ".local/bin/bindfs"
    if existing in {"same", "different"}:
        target.parent.mkdir(parents=True)
        target.write_bytes(payload if existing == "same" else b"keep custom bindfs")
        target.chmod(0o755)
    if via_cli:
        parser = argparse.ArgumentParser()
        binaries.register(parser.add_subparsers(dest="command", required=True))
        args = parser.parse_args(["binaries", "install-bindfs", "--host", "suzhou-test"])
        status = args.handler(args)
    else:
        status = bindfs.install("suzhou-test")
    if existing == "different":
        assert status and target.read_bytes() == b"keep custom bindfs"
    elif existing == "truncated":
        assert status and not target.exists()
    else:
        assert status == 0
        assert target.read_bytes() == payload and target.stat().st_mode & 0o777 == 0o755
    assert not list(target.parent.glob(".bindfs.*"))


@pytest.mark.parametrize("gh_mode", ["success", "missing", "failed", "invalid"])
def test_github_release_uses_gh_then_curl_fallback(
    tmp_path, monkeypatch, capsys, gh_mode
):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    monkeypatch.setenv("PATH", str(binaries))
    release_url = "https://api.github.com/repos/example/tool/releases/latest"
    asset_url = "https://github.com/example/tool/releases/download/v1/tool.tar.gz"
    asset = b"verified asset"
    metadata = json.dumps(
        {
            "assets": [
                {
                    "name": "tool.tar.gz",
                    "browser_download_url": asset_url,
                    "digest": "sha256:" + hashlib.sha256(asset).hexdigest(),
                }
            ]
        }
    )

    curl_log = tmp_path / "curl.log"
    curl = binaries / "curl"
    curl.write_text(
        f"#!{sys.executable}\n"
        + "import sys\nfrom pathlib import Path\n"
        + f"with open({str(curl_log)!r}, 'a') as log: print(sys.argv[-1], file=log)\n"
        + f"responses = {{ {release_url!r}: {metadata.encode()!r}, {asset_url!r}: {asset!r} }}\n"
        + "Path(sys.argv[sys.argv.index('--output') + 1]).write_bytes(responses[sys.argv[-1]])\n"
    )
    curl.chmod(0o755)

    if gh_mode != "missing":
        gh_log = tmp_path / "gh.log"
        gh = binaries / "gh"
        gh_output = metadata if gh_mode == "success" else "not JSON"
        gh.write_text(
            f"#!{sys.executable}\n"
            + "import sys\nfrom pathlib import Path\n"
            + f"Path({str(gh_log)!r}).write_text(' '.join(sys.argv[1:]))\n"
            + f"print({gh_output!r})\n"
            + "print('private gh diagnostic', file=sys.stderr)\n"
            + f"sys.exit({int(gh_mode == 'failed')})\n"
        )
        gh.chmod(0o755)

    monkeypatch.setattr(
        Downloader,
        "tasks",
        lambda downloader: {
            "tool": lambda: downloader.github("tool", "example/tool", r"tool\.tar\.gz")
        },
    )
    output = tmp_path / "download"
    assert download(output, jobs=1) == (0, ["tool.tar.gz"])
    assert (output / "tool.tar.gz").read_bytes() == asset
    requests = curl_log.read_text().splitlines()
    assert requests == (
        [asset_url] if gh_mode == "success" else [release_url, asset_url]
    )
    if gh_mode != "missing":
        assert (
            gh_log.read_text()
            == "api --hostname github.com repos/example/tool/releases/latest"
        )
    errors = capsys.readouterr().err
    assert errors.count("WARNING:") == int(gh_mode != "success")
    assert ("回退到 curl" in errors) == (gh_mode != "success")
    assert "private gh diagnostic" not in errors
