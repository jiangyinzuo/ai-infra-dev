import hashlib
import io
from pathlib import Path
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devtools.__main__ import build_parser
from workflow import nvim_plugins
from workflow import binaries


def archive_bytes(payload, root="sample-commit"):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        entry = tarfile.TarInfo(root + "/plugin.lua")
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    return buffer.getvalue()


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
            *(["--prune"] if action == "download" else []),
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
                *(["--prune"] if action == "download" else []),
            ],
        )
    ]


def test_removed_nvim_plugins_command_is_rejected():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["nvim-plugins", "download"])
    assert error.value.code == 2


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
    args = build_parser().parse_args(["binaries", "download", "--prune"])
    if failure is None:
        assert args.handler(args) == 0
    else:
        with pytest.raises(OSError, match="failed"):
            args.handler(args)
    assert old.exists() is (failure is not None)
    assert selected.read_bytes() == custom.read_bytes() == b"archive"


@pytest.mark.parametrize(
    "option", [["--lock", "unused.json"], ["--repos", "unused.json"], ["--prune"]]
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
