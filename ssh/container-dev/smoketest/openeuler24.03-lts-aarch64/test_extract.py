import gzip
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

DEVTOOLS = Path(__file__).resolve().parents[2] / "devtools"


@pytest.fixture
def workspace(tmp_path):
    home = tmp_path / "home with spaces"
    tools = home / "devtools/openeuler24.03-lts-aarch64"
    tools.mkdir(parents=True)
    code = home / "ai-infra-dev/ssh/container-dev/devtools"
    code.mkdir(parents=True)
    shutil.copytree(DEVTOOLS.parents[1] / "ssh_common", code.parents[1] / "ssh_common")
    (code / "openeuler24.03-lts-aarch64").mkdir()
    for source in DEVTOOLS.glob("*.py"):
        shutil.copy2(source, code / source.name)
    for package in ("workflow", "containers"):
        shutil.copytree(
            DEVTOOLS / package,
            code / package,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.tar", "*.tar.gz", "*.tar.zst"
            ),
        )
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for utility in (
        "dirname",
        "tar",
        "gzip",
        "mkdir",
        "rm",
        "mktemp",
        "mv",
        "rmdir",
        "chmod",
        "cp",
        "cat",
        "env",
        "printf",
        "bash",
        "grep",
    ):
        (binaries / utility).symlink_to(shutil.which(utility))
    uname = binaries / "uname"
    uname.write_text("#!/bin/sh\necho Linux\n")
    uname.chmod(0o755)
    env = {**os.environ, "HOME": str(home), "PATH": str(binaries)}
    env["DEVTOOLS_DATA_DIR"] = str(tools.parent)
    env["TEST_CODE_DIR"] = str(code)
    hooks = tmp_path / "python-hooks"
    hooks.mkdir()
    (hooks / "sitecustomize.py").write_text(
        'import platform\nplatform.release = lambda: "Linux"\n'
    )
    env["PYTHONPATH"] = str(hooks)
    return home, tools, env


def extract(workspace):
    home, tools, env = workspace
    return subprocess.run(
        [
            sys.executable,
            str(Path(env["TEST_CODE_DIR"]) / "cli.py"),
            "--no-hints",
            "binaries",
            "extract",
        ],
        cwd=home,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def bindfs_archive(tools):
    with tarfile.open(tools / "bindfs-1.17.7.tar.gz", "w:gz") as archive:
        entry = tarfile.TarInfo("bindfs-1.17.7/configure")
        entry.size = 0
        archive.addfile(entry, io.BytesIO())


@pytest.mark.parametrize("location", ["path", "local"])
def test_bindfs_build_runs_only_when_bindfs_is_missing(workspace, location):
    home, tools, env = workspace
    bindfs_archive(tools)
    builder = home / "vimrc/install/build_bindfs.sh"
    builder.parent.mkdir(parents=True)
    builder.write_text(
        'set -eu\ntest -f "$1/configure"\nprintf built > "$HOME/bindfs-build"\n'
    )
    sudo = Path(env["PATH"]) / "sudo"
    sudo.write_text('#!/bin/sh\nprintf installed > "$HOME/packages-installed"\n')
    sudo.chmod(0o755)

    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    assert (home / "bindfs-build").read_text() == "built"
    assert (home / "packages-installed").read_text() == "installed"

    (home / "bindfs-build").unlink()
    (home / "packages-installed").unlink()
    builder.unlink()
    directory = Path(env["PATH"]) if location == "path" else home / ".local/bin"
    directory.mkdir(parents=True, exist_ok=True)
    installed = directory / "bindfs"
    installed.write_text("#!/bin/sh\nexit 0\n")
    installed.chmod(0o755)

    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    assert not (home / "bindfs-build").exists()
    assert not (home / "packages-installed").exists()


def test_bindfs_yum_receives_proxy_after_sudo_clears_environment(workspace):
    home, tools, env = workspace
    bindfs_archive(tools)
    builder = home / "vimrc/install/build_bindfs.sh"
    builder.parent.mkdir(parents=True)
    builder.write_text('printf built > "$HOME/build-completed"\n')
    binaries = Path(env["PATH"])
    sudo = binaries / "sudo"
    sudo.write_text('#!/bin/sh\nexec /usr/bin/env -i PATH="$PATH" "$@"\n')
    sudo.chmod(0o755)
    yum = binaries / "yum"
    yum.write_text(
        "#!/bin/sh\n"
        + 'test "$http_proxy" = "http://proxy:3128" || exit 81\n'
        + 'test "$https_proxy" = "http://proxy:3128" || exit 82\n'
        + 'test "$NO_PROXY" = "localhost,.internal" || exit 83\n'
        + 'test -z "${UNRELATED_SECRET+x}" || exit 84\n'
        + 'test "$*" = "install -y gcc make pkgconf-pkg-config fuse-devel" || exit 85\n'
    )
    yum.chmod(0o755)
    env.update(
        http_proxy="http://proxy:3128",
        https_proxy="http://proxy:3128",
        NO_PROXY="localhost,.internal",
        UNRELATED_SECRET="not-forwarded",
    )
    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    assert (home / "build-completed").read_text() == "built"


def test_bindfs_package_failure_prevents_build(workspace):
    home, tools, env = workspace
    bindfs_archive(tools)
    builder = home / "vimrc/install/build_bindfs.sh"
    builder.parent.mkdir(parents=True)
    builder.write_text('touch "$HOME/unexpected-build"\n')
    sudo = Path(env["PATH"]) / "sudo"
    sudo.write_text("#!/bin/sh\nexit 42\n")
    sudo.chmod(0o755)
    result = extract(workspace)
    assert result.returncode != 0
    assert "platform tools failed (exit 42)" in result.stderr
    assert not (home / "unexpected-build").exists()
    assert not (home / ".bashrc").exists()


def test_fzf_installs_all_three_tools_in_plugin_bin(workspace):
    home, tools, env = workspace
    for version in ("0.9.0", "0.10.0"):
        support = tools / f"fzf-{version}-support"
        support.mkdir()
        for name in ("fzf-preview.sh", "fzf-tmux"):
            (support / name).write_text(f"#!/bin/sh\nprintf '{name} {version}'\n")
        binary = f"#!/bin/sh\nprintf 'fzf {version}'\n".encode()
        with tarfile.open(
            tools / f"fzf-{version}-linux_arm64.tar.gz", "w:gz"
        ) as archive:
            entry = tarfile.TarInfo("fzf")
            entry.size = len(binary)
            archive.addfile(entry, io.BytesIO(binary))
    destination = home / "plugged/fzf/bin"
    destination.mkdir(parents=True)
    (destination / "keep").write_text("preserved")
    for _ in range(2):
        result = extract(workspace)
        assert result.returncode == 0, result.stderr
    for name, expected in (
        ("fzf", "fzf 0.10.0"),
        ("fzf-preview.sh", "fzf-preview.sh 0.10.0"),
        ("fzf-tmux", "fzf-tmux 0.10.0"),
    ):
        result = subprocess.run(
            [str(destination / name)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout == expected
    assert (destination / "keep").read_text() == "preserved"
    assert not (tools / "fzf").exists()
    assert (tools / "fzf-0.9.0-linux_arm64.tar.gz").is_file()


def test_no_archives_configures_bashrc_once(workspace):
    home, tools, env = workspace
    bashrc = home / ".bashrc"
    bashrc.write_text("# existing configuration without final newline")
    for _ in range(3):
        result = extract(workspace)
        assert result.returncode == 0, result.stderr
    content = bashrc.read_text()
    assert content.startswith("# existing configuration without final newline\n")
    assert content.count(" || source ") == 1
    assert "ai-infra-dev/ssh/container-dev/devtools/" in content
    # Missing repository template is safe; the data directory cannot supply code.
    (tools / "bashrc").write_text("export EXTRACT_SMOKE=wrong\n")
    command = ["bash", "-c", 'source "$HOME/.bashrc"']
    subprocess.run(command, env=env, check=True, timeout=30)
    template = Path(env["TEST_CODE_DIR"]) / "openeuler24.03-lts-aarch64/bashrc"
    template.write_text("export EXTRACT_SMOKE=loaded\n")
    result = subprocess.run(
        ["bash", "-c", 'source "$HOME/.bashrc"; printf "%s" "$EXTRACT_SMOKE"'],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout == "loaded"


def test_tar_overwrites_files_preserving_extras_and_archive(workspace):
    home, tools, env = workspace
    directory = tools / "tool"
    directory.mkdir(mode=0o700)
    (directory / "binary").write_bytes(b"old")
    (directory / "extra").write_bytes(b"keep")
    archive = tools / "tool.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        entry = tarfile.TarInfo("tool/binary")
        entry.size = len(b"updated")
        entry.mode = 0o755
        tar.addfile(entry, io.BytesIO(b"updated"))
    original = archive.read_bytes()
    env["TAR_OPTIONS"] = "--keep-old-files"
    for _ in range(2):
        result = extract(workspace)
        assert result.returncode == 0, result.stderr
    assert (directory / "binary").read_bytes() == b"updated"
    assert (directory / "extra").read_bytes() == b"keep"
    assert directory.stat().st_mode & 0o777 == 0o700
    assert archive.read_bytes() == original
    assert (home / ".bashrc").read_text().count(" || source ") == 1


def test_tree_sitter_upgrades_on_path_and_survives_failed_extraction(workspace):
    _, tools, env = workspace
    template = Path("openeuler24.03-lts-aarch64/bashrc")
    shutil.copy2(DEVTOOLS / template, Path(env["TEST_CODE_DIR"]) / template)
    archive = tools / "tree-sitter-linux-arm64.gz"
    (tools / "notes.gz").write_bytes(gzip.compress(b"notes\n"))

    def tree_sitter_version():
        return subprocess.check_output(
            ["bash", "-c", 'source "$HOME/.bashrc"; tree-sitter --version'],
            env=env,
            text=True,
            timeout=30,
        ).strip()

    for version in ("0.26.0", "0.27.2"):
        payload = f"#!/bin/sh\necho 'tree-sitter {version}'\n".encode()
        archive.write_bytes(gzip.compress(payload))
        result = extract(workspace)
        assert result.returncode == 0, result.stderr
        assert tree_sitter_version() == f"tree-sitter {version}"

    assert not (tools / "tree-sitter-linux-arm64").exists()
    assert (tools / "notes").read_bytes() == b"notes\n"
    assert archive.is_file()
    for corrupt_archive in (b"", gzip.compress(b"partial executable")[:-4]):
        archive.write_bytes(corrupt_archive)
        assert extract(workspace).returncode != 0
        assert tree_sitter_version() == "tree-sitter 0.27.2"


def test_github_cli_upgrades_on_path_and_survives_failed_extraction(workspace):
    _, tools, env = workspace
    template = Path("openeuler24.03-lts-aarch64/bashrc")
    shutil.copy2(DEVTOOLS / template, Path(env["TEST_CODE_DIR"]) / template)
    archive = tools / "gh-linux-arm64.tar.gz"

    def gh_version():
        return subprocess.check_output(
            ["bash", "-c", 'source "$HOME/.bashrc"; gh --version'],
            env=env,
            text=True,
            timeout=30,
        ).strip()

    for version in ("2.9.0", "2.10.0"):
        payload = f"#!/bin/sh\necho 'gh version {version}'\n".encode()
        with tarfile.open(archive, "w:gz") as tar:
            entry = tarfile.TarInfo(f"gh_{version}_linux_arm64/bin/gh")
            entry.mode = 0o755
            entry.size = len(payload)
            tar.addfile(entry, io.BytesIO(payload))
        result = extract(workspace)
        assert result.returncode == 0, result.stderr
        assert gh_version() == f"gh version {version}"

    archive.write_bytes(b"corrupt archive")
    assert extract(workspace).returncode != 0
    assert gh_version() == "gh version 2.10.0"


def test_corrupt_archive_fails_before_bashrc_changes(workspace):
    home, tools, _ = workspace
    (tools / "broken.tar.gz").write_bytes(b"not an archive")
    result = extract(workspace)
    assert result.returncode != 0
    assert not (home / ".bashrc").exists()


def test_repository_path_template_uses_resource_directory(workspace):
    _, tools, env = workspace
    (tools / "nvim-linux-arm64/bin").mkdir(parents=True)
    template = DEVTOOLS / "openeuler24.03-lts-aarch64/bashrc"
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; printf "%s" "$PATH"', "bash", str(template)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert str(tools / "nvim-linux-arm64/bin") in result.stdout.split(":")
    assert str(DEVTOOLS / "openeuler24.03-lts-aarch64") not in result.stdout.split(":")


def test_plugins_extract_from_data_not_code(workspace):
    home, tools, env = workspace
    plugins = tools.parent / "nvim-plugins"
    plugins.mkdir()
    with tarfile.open(plugins / "sample.tar.gz", "w:gz") as archive:
        entry = tarfile.TarInfo("sample-commit/plugin.lua")
        entry.size = len(b"return true")
        archive.addfile(entry, io.BytesIO(b"return true"))
    code_plugins = Path(env["TEST_CODE_DIR"]) / "nvim-plugins"
    code_plugins.mkdir()
    (code_plugins / "bad.tar.gz").write_bytes(b"not a plugin archive")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(env["TEST_CODE_DIR"]) / "cli.py"),
            "--no-hints",
            "binaries",
            "extract",
            "--jobs",
            "2",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (home / "plugged/sample/plugin.lua").read_bytes() == b"return true"
    assert (plugins / "sample.tar.gz").is_file()
    assert not (home / "plugged/bad").exists()


def plugin_archive(workspace, name="sample", payload=b"return true"):
    _, tools, _ = workspace
    plugins = tools.parent / "nvim-plugins"
    plugins.mkdir(exist_ok=True)
    archive = plugins / f"{name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        entry = tarfile.TarInfo(f"{name}-commit/plugin.lua")
        entry.size = len(payload)
        tar.addfile(entry, io.BytesIO(payload))
    return archive


def record_tar_calls(workspace, fail=False):
    home, _, env = workspace
    wrapper = Path(env["PATH"]) / "tar"
    wrapper.unlink()
    env["REAL_TAR"] = shutil.which("tar")
    wrapper.write_text(
        '#!/bin/sh\nprintf "called\\n" >> "$HOME/tar-calls"\n'
        + ("exit 42\n" if fail else 'exec "$REAL_TAR" "$@"\n')
    )
    wrapper.chmod(0o755)
    return home / "tar-calls"


def test_plugin_cache_skips_unchanged_archive_and_preserves_build_files(workspace):
    home, _, _ = workspace
    plugin_archive(workspace)
    calls = record_tar_calls(workspace)
    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    first_calls = calls.read_text()
    assert first_calls
    destination = home / "plugged/sample"
    installed = destination / "plugin.lua"
    initial_mtime = installed.stat().st_mtime_ns
    (destination / "build-output").write_text("keep")

    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    assert calls.read_text() == first_calls
    assert installed.stat().st_mtime_ns == initial_mtime
    assert (destination / "build-output").read_text() == "keep"


def test_plugin_cache_reextracts_changed_archive(workspace):
    home, _, _ = workspace
    plugin_archive(workspace)
    calls = record_tar_calls(workspace)
    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    first_calls = calls.read_text()
    plugin_archive(workspace, payload=b"return false")

    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    assert len(calls.read_text()) > len(first_calls)
    assert (home / "plugged/sample/plugin.lua").read_bytes() == b"return false"


@pytest.mark.parametrize("missing", ["directory", "file"])
def test_plugin_cache_reextracts_missing_target(workspace, missing):
    home, _, _ = workspace
    plugin_archive(workspace)
    calls = record_tar_calls(workspace)
    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    first_calls = calls.read_text()
    destination = home / "plugged/sample"
    if missing == "directory":
        shutil.rmtree(destination)
    else:
        (destination / "plugin.lua").unlink()

    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    assert len(calls.read_text()) > len(first_calls)
    assert (destination / "plugin.lua").read_bytes() == b"return true"


def test_failed_plugin_tar_does_not_write_success_stamp(workspace):
    home, _, env = workspace
    plugin_archive(workspace)
    calls = record_tar_calls(workspace, fail=True)
    result = extract(workspace)
    assert result.returncode != 0
    assert calls.read_text()
    assert not (home / "plugged/.sample.extract-stamp.json").exists()

    wrapper = Path(env["PATH"]) / "tar"
    wrapper.write_text('#!/bin/sh\nexec "$REAL_TAR" "$@"\n')
    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    assert (home / "plugged/sample/plugin.lua").read_bytes() == b"return true"
    assert (home / "plugged/.sample.extract-stamp.json").is_file()


def test_lazy_nvim_extracts_to_lazy_data_directory_and_uses_cache(workspace):
    home, _, _ = workspace
    plugin_archive(workspace, name="lazy.nvim")
    calls = record_tar_calls(workspace)
    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    first_calls = calls.read_text()
    destination = home / ".local/share/nvim/lazy/lazy.nvim"
    assert (destination / "plugin.lua").read_bytes() == b"return true"
    assert not (home / "plugged/lazy.nvim").exists()

    result = extract(workspace)
    assert result.returncode == 0, result.stderr
    assert calls.read_text() == first_calls
