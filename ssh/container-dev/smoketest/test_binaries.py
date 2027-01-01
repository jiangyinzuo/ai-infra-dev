import argparse
import hashlib
import io
import json
import sys
import tarfile

import pytest

from container_cli import build_parser
from workflow import binaries, binaries_download, nvim_plugins
from workflow.binaries_download import Display, Downloader, download


def archive_bytes(payload, root="sample-commit"):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        entry = tarfile.TarInfo(root + "/plugin.lua")
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    return buffer.getvalue()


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
    monkeypatch.setattr(
        binaries_download, "_BINDFS_SHA256", hashlib.sha256(payload).hexdigest()
    )

    def transfer(name, url, output, size=None):
        assert not cached
        assert (
            url
            == "https://github.com/jiangyinzuo/ai-infra-dev/releases/download/0.0.1/bindfs"
        )
        output.write_bytes(payload)

    downloader = Downloader(tmp_path, Display(["bindfs"]))
    monkeypatch.setattr(downloader, "transfer", transfer)
    downloader.tasks()["bindfs"]()

    assert binary.read_bytes() == payload
    assert binary.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("existing", ["absent", "same", "different", "truncated"])
@pytest.mark.parametrize("via_cli", [False, True])
def test_install_bindfs_validates_and_preserves_existing_files(
    tmp_path, monkeypatch, existing, via_cli
):
    from ssh_common import remote
    from workflow import bindfs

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
    ssh.write_text(
        "#!/bin/bash\n"
        + ("head -c -1 | " if existing == "truncated" else "exec ")
        + 'bash -c "${!#}"\n'
    )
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
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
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
    curl = bin_dir / "curl"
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
        gh = bin_dir / "gh"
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


def test_plugin_download_reuses_matching_url_and_hash(tmp_path, monkeypatch):
    destination = tmp_path / "sample.tar.gz"
    destination.write_bytes(archive_bytes(b"return true"))
    url = "https://example.invalid/sample/archive/commit.tar.gz"
    original = destination.read_bytes()
    initial_mtime = destination.stat().st_mtime_ns

    def unexpected_request(*args, **kwargs):
        pytest.fail("cached plugin must not make a network request")

    monkeypatch.setattr(nvim_plugins.urllib.request, "urlopen", unexpected_request)
    assert nvim_plugins.download(url, destination, "commit") is None
    assert destination.read_bytes() == original
    assert destination.stat().st_mtime_ns == initial_mtime


@pytest.mark.parametrize("change", ["corrupt", "url", "missing"])
def test_plugin_download_refreshes_invalid_cache(tmp_path, monkeypatch, change):
    destination = tmp_path / "sample.tar.gz"
    destination.write_bytes(archive_bytes(b"return true"))
    url = "https://example.invalid/sample/archive/commit.tar.gz"
    commit = "commit"
    if change == "corrupt":
        destination.write_bytes(b"corrupt")
    elif change == "url":
        url = "https://example.invalid/sample/archive/new-commit.tar.gz"
        commit = "new-commit"
    else:
        destination.unlink()
    replacement = archive_bytes(b"return false", "sample-" + commit)
    requests = []

    def urlopen(request, timeout):
        requests.append((request.full_url, timeout))
        return io.BytesIO(replacement)

    monkeypatch.setattr(nvim_plugins.urllib.request, "urlopen", urlopen)
    result = nvim_plugins.download(url, destination, commit)
    assert requests == [(url, 120)]
    assert destination.read_bytes() == replacement
    assert result is None
    assert list(tmp_path.glob("sample.tar.gz.tmp.*")) == []


@pytest.mark.parametrize("action", ["download", "extract"])
def test_merged_binaries_remote_forwards_plugin_options(monkeypatch, action):
    calls = []
    monkeypatch.setattr(
        binaries,
        "run_remote_cli",
        lambda host, args: calls.append((host, args)) or 7,
    )
    options = (
        ["--lock", "lock file.json", "--repos", "repo file.json"]
        if action == "download"
        else []
    )
    args = build_parser().parse_args(
        [
            "binaries",
            action,
            "--host",
            "suzhou-one",
            "--jobs",
            "2",
            *options,
            "--output",
            "plugin archives",
        ]
    )
    assert args.handler(args) == 7
    assert calls == [
        (
            "suzhou-one",
            [
                "binaries",
                action,
                "--jobs",
                "2",
                *options,
                "--output",
                "plugin archives",
            ],
        )
    ]


def test_binaries_download_runs_tools_and_plugins(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        binaries.binaries_download,
        "download",
        lambda output, jobs: (0, calls.append(("tools", output, jobs)) or []),
    )
    monkeypatch.setattr(
        binaries.nvim_plugins,
        "download_plugins",
        lambda args: calls.append(("plugins", args.output, args.jobs)),
    )
    output = tmp_path / "plugin archives"
    args = build_parser().parse_args(
        ["binaries", "download", "--jobs", "2", "--output", str(output)]
    )
    assert args.handler(args) == 0
    assert calls == [
        ("tools", binaries.PLATFORM_DIR, 2),
        ("plugins", output, 2),
    ]


@pytest.mark.parametrize("failure", [None, "tools", "plugins"])
def test_download_prunes_after_all_downloads_succeed(monkeypatch, tmp_path, failure):
    old = tmp_path / "fd-v10.5.2-aarch64-unknown-linux-musl.tar.gz"
    selected = tmp_path / "fd-v10.5.0-aarch64-unknown-linux-musl.tar.gz"
    custom = tmp_path / "fd-custom-aarch64-unknown-linux-musl.tar.gz"
    for path in (old, selected, custom):
        path.write_bytes(b"archive")
    digest = "invalid" if failure == "tools" else hashlib.sha256(b"archive").hexdigest()

    def tasks(downloader):
        return {
            "fd": lambda: downloader.download(
                "fd", selected.name, "https://example.invalid", digest
            )
        }

    def plugins(args):
        if failure == "plugins":
            raise OSError("plugin download failed")

    monkeypatch.setattr(binaries, "PLATFORM_DIR", tmp_path)
    monkeypatch.setattr(binaries.binaries_download.Downloader, "tasks", tasks)
    monkeypatch.setattr(binaries.nvim_plugins, "download_plugins", plugins)
    args = build_parser().parse_args(["binaries", "download"])
    if failure is None:
        assert args.handler(args) == 0
    else:
        with pytest.raises(OSError, match="failed"):
            args.handler(args)
    assert old.exists() is (failure is not None)
    assert selected.read_bytes() == custom.read_bytes() == b"archive"


@pytest.mark.parametrize(
    "option", [["--lock", "unused.json"], ["--repos", "unused.json"]]
)
def test_binaries_extract_rejects_download_only_options(option):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["binaries", "extract", *option])
    assert error.value.code == 2


def test_binaries_download_cancellation_does_not_start_plugins(monkeypatch):
    monkeypatch.setattr(binaries.binaries_download, "download", lambda *args: (130, []))

    def unexpected_plugins(args):
        pytest.fail("cancellation must not start plugin downloads")

    monkeypatch.setattr(binaries.nvim_plugins, "download_plugins", unexpected_plugins)
    args = build_parser().parse_args(["binaries", "download"])
    assert args.handler(args) == 130
