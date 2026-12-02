import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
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


@pytest.mark.parametrize(
    "extra", [None, "bindfs-1.18.4/../escape", "/absolute", "other/file"]
)
def test_bindfs_root_directory_and_unsafe_paths(tmp_path, monkeypatch, extra):
    archive = tmp_path / "bindfs-1.18.4.tar.gz"
    archive.write_bytes(b"previous archive")
    downloader = Downloader(tmp_path, Display(["bindfs"]))
    monkeypatch.setattr(downloader, "metadata", lambda *a, **kw: "bindfs-1.18.4.tar.gz")

    def transfer(name, url, output):
        with tarfile.open(output, "w:gz") as tar:
            root = tarfile.TarInfo("bindfs-1.18.4/")
            root.type = tarfile.DIRTYPE
            tar.addfile(root)
            configure = tarfile.TarInfo("bindfs-1.18.4/configure")
            configure.size = 2
            tar.addfile(configure, io.BytesIO(b"#!"))
            if extra:
                tar.addfile(tarfile.TarInfo(extra))

    monkeypatch.setattr(downloader, "transfer", transfer)
    if extra:
        with pytest.raises(ValueError, match="unexpected archive paths"):
            downloader.bindfs()
        assert archive.read_bytes() == b"previous archive"
    else:
        downloader.bindfs()
        with tarfile.open(archive) as tar:
            assert tar.extractfile("bindfs-1.18.4/configure").read() == b"#!"
        import hashlib

        checksum = archive.with_name(archive.name + ".sha256")
        assert (
            checksum.read_text().strip()
            == hashlib.sha256(archive.read_bytes()).hexdigest()
        )
        monkeypatch.setattr(
            downloader,
            "transfer",
            lambda *a, **kw: pytest.fail("cache downloaded again"),
        )
        downloader.bindfs()
        archive.write_bytes(b"corrupted")
        monkeypatch.setattr(downloader, "transfer", transfer)
        downloader.bindfs()
        with tarfile.open(archive) as tar:
            assert tar.extractfile("bindfs-1.18.4/configure").read() == b"#!"
        assert (
            checksum.read_text().strip()
            == hashlib.sha256(archive.read_bytes()).hexdigest()
        )
    assert not list(tmp_path.glob("*.tmp.*"))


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
