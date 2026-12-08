import os
from pathlib import Path
import subprocess
import sys
import pytest
import shutil


@pytest.fixture(autouse=True)
def ncat_available(tmp_path, monkeypatch):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    ncat = binaries / "ncat"
    ncat.write_text("#!/bin/sh\nexit 0\n")
    ncat.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries) + ":" + os.environ["PATH"])


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devtools.__main__ import build_parser
from ssh_common import remote
from workflow import update_git_repo


def run_update(host, *flags):
    args = build_parser().parse_args(["git-repo", "update", "--host", host, *flags])
    return args.handler(args)


@pytest.mark.parametrize("from_github, setup_status", [(False, 0), (True, 0), (False, 23)])
def test_updates_three_remote_checkouts(tmp_path, monkeypatch, from_github, setup_status):
    local = tmp_path / "local"
    home = tmp_path / "remote HOME"
    origins = tmp_path / "origins"
    for directory in (local, home, origins):
        directory.mkdir()
    for key, value in {
        "HOME": str(local),
        "TEST_REPO_UPDATE_HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(tmp_path / "git-config"),
    }.items():
        monkeypatch.setenv(key, value)

    def git(path, *args):
        return subprocess.check_output(
            ["git", "-C", str(path), "-c", "user.name=Smoke",
             "-c", "user.email=smoke@example.test", *args], text=True,
        ).strip()

    ssh = tmp_path / "ssh2"
    ssh.write_text(
        '#!/bin/bash\n'
        'test "${@: -2:1}" = jiangyinzuo@suzhou-test || exit 81\n'
        'export HOME="$TEST_REPO_UPDATE_HOME"\n'
        'exec bash -c "${!#}"\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setattr(remote, "SSH_DIR", tmp_path)
    monkeypatch.setattr(update_git_repo, "REPO_ROOT", local / "ai-infra-dev")
    repo_paths = {
        "ai-infra-dev": "ai-infra-dev",
        "vimrc": "vimrc",
        "vllm-ascend": "ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend",
    }
    for name, path in repo_paths.items():
        origin = origins / name
        branch = "master" if name == "vimrc" else "main"
        git(origins, "init", "-q", "--initial-branch=" + branch, name)
        (origin / "content").write_text("first\n")
        if name == "vimrc":
            (origin / "install").mkdir()
            setup = origin / "install/setup.sh"
            setup.write_text(f'#!/bin/sh\necho setup >> "$HOME/setup-runs"\nexit {setup_status}\n')
            setup.chmod(0o755)
        git(origin, "add", ".")
        git(origin, "commit", "-qm", "initial")
        owner = "vllm-project" if name == "vllm-ascend" else "jiangyinzuo"
        git(tmp_path, "config", "--global", "--add", f"url.{origin.as_uri()}.insteadOf",
            f"git@github.com:{owner}/{name}.git")
        if not from_github:
            git(local, "clone", "-q", origin.as_uri(), str(local / path))
            git(local / path, "commit", "--allow-empty", "-qm", "local-only commit")

    def update():
        flags = ["--with-vllm-ascend"]
        if from_github:
            flags.append("--pull-from-github")
        with monkeypatch.context() as context:
            if not from_github:
                context.setenv("GIT_ALLOW_PROTOCOL", "ssh")
            return run_update("suzhou-test", *flags)

    status = update()
    if setup_status:
        assert status != 0
        assert (home / "vimrc/.git").is_dir()
        assert (home / "setup-runs").read_text().splitlines() == ["setup"]
        assert not (home / repo_paths["vllm-ascend"]).exists()
        return
    assert status == 0
    for name, path in repo_paths.items():
        assert (home / path / "content").read_text() == "first\n"
        assert git(home / path, "rev-parse", "HEAD") == git(origins / name, "rev-parse", "HEAD")
        (origins / name / "content").write_text("second\n")
        git(origins / name, "commit", "-qam", "advance upstream")
        if not from_github:
            git(local / path, "fetch", "origin")

    assert update() == 0
    for name, path in repo_paths.items():
        assert (home / path / "content").read_text() == "second\n"
        assert git(home / path, "rev-parse", "HEAD") == git(origins / name, "rev-parse", "HEAD")
    assert (home / "setup-runs").read_text().splitlines() == ["setup"]


@pytest.mark.parametrize("via_cli", [False, True])
def test_ai_infra_dev_only_push_preserves_untracked_remote_files(tmp_path, monkeypatch, via_cli):
    def git(repo, *args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    source = tmp_path / "source"
    home = tmp_path / "remote home"
    source.mkdir()
    home.mkdir()
    for key, value in {
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": str(tmp_path / "git-config"),
        "GIT_AUTHOR_NAME": "Smoke", "GIT_AUTHOR_EMAIL": "smoke@example.test",
        "GIT_COMMITTER_NAME": "Smoke", "GIT_COMMITTER_EMAIL": "smoke@example.test",
        "GIT_ALLOW_PROTOCOL": "ssh", "TEST_REPO_UPDATE_HOME": str(home),
    }.items():
        monkeypatch.setenv(key, value)
    ssh = tmp_path / "ssh2"
    ssh.write_text('#!/bin/bash\nexport HOME="$TEST_REPO_UPDATE_HOME"\nexec bash -c "${!#}"\n')
    ssh.chmod(0o755)
    monkeypatch.setattr(remote, "SSH_DIR", tmp_path)
    monkeypatch.setattr(update_git_repo, "REPO_ROOT", source)
    git(source, "init", "-q", "-b", "main")
    (source / "tracked").write_text("first\n")
    git(source, "add", "tracked")
    git(source, "commit", "-qm", "first")

    def sync():
        if via_cli:
            return run_update("suzhou-test", "--ai-infra-dev-only")
        return update_git_repo.update("suzhou-test", ai_infra_dev_only=True)

    assert sync() == 0
    checkout = home / "ai-infra-dev"
    assert (checkout / "tracked").read_text() == "first\n"
    assert not (home / "vimrc").exists()
    assert not (checkout / "code").exists()
    (checkout / "untracked").write_text("keep\n")
    (source / "tracked").write_text("next\n")
    git(source, "commit", "-qam", "next")
    assert sync() != 0
    assert (checkout / "tracked").read_text() == "first\n"
    assert (checkout / "untracked").read_text() == "keep\n"


def test_remote_debug_preserves_incoming_proxy(tmp_path, monkeypatch):
    proxy = "ssh -o 'ProxyCommand=ncat --proxy 192.0.2.10:3128 --proxy-type http %h %p'"
    home = tmp_path / "home"
    home.mkdir()
    binary = tmp_path / "git"
    binary.write_text(
        '#!/bin/sh\nif [ "$1" = rev-parse ]; then pwd -P; fi\n'
        'printf "%s\n" "$GIT_SSH_COMMAND" >> "$HOME/ssh-command-log"\n'
    )
    binary.chmod(0o755)
    for name in ("ai-infra-dev", "vimrc"):
        (home / name / ".git").mkdir(parents=True)
    env = dict(
        os.environ,
        HOME=str(home),
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
        GIT_SSH_COMMAND=proxy,
    )

    def execute(host, command):
        return subprocess.run(["sh", "-c", command], env=env, check=True).returncode

    monkeypatch.setattr(remote, "ssh_command", execute)
    assert run_update("suzhou-test", "--pull-from-github", "--debug") == 0
    assert set((home / "ssh-command-log").read_text().splitlines()) == {proxy + " -vvv"}


@pytest.mark.parametrize("action", ["clone", "pull"])
def test_remote_git_failure_preserves_diagnostic_and_suggests_proxy(
    tmp_path, monkeypatch, capfd, action
):
    home = tmp_path / "home with spaces"
    home.mkdir()
    if action == "pull":
        (home / "ai-infra-dev/.git").mkdir(parents=True)
    binary = tmp_path / "bin/git"
    binary.write_text(
        '#!/bin/sh\nif [ "$1" = rev-parse ]; then pwd -P; exit; fi\n'
        'if [ "${3:-}" = config ]; then exit 0; fi\n'
        + "printf '%s\\n' 'Ncat: Proxy returned status code 400.' >&2\nexit 128\n"
    )
    binary.chmod(0o755)
    monkeypatch.setenv("HOME", str(home))

    def execute(host, command):
        return subprocess.run(["sh", "-c", command], check=False).returncode

    monkeypatch.setattr(remote, "ssh_command", execute)
    assert run_update("lianqiuhu-test", "--pull-from-github") == 128
    output = capfd.readouterr()
    assert action in output.err
    assert "vimrc" not in output.err
    assert output.err.index("Ncat: Proxy returned status code 400.") < output.err.index(
        "DEVTOOLS_HTTP_PROXY"
    )


@pytest.mark.parametrize("available", [(), ("git",), ("ncat",)])
def test_missing_prerequisites_stop_before_repository_changes(
    tmp_path, monkeypatch, available
):
    binaries = tmp_path / "isolated-bin"
    binaries.mkdir()
    marker = tmp_path / "unexpected-git-run"
    (binaries / "bash").symlink_to(shutil.which("bash"))
    for name in available:
        executable = binaries / name
        executable.write_text(f"#!/bin/sh\nprintf called > '{marker}'\n")
        executable.chmod(0o755)
    shell = shutil.which("sh")
    results = []

    def execute(host, command):
        result = subprocess.run(
            [shell, "-c", command],
            env={"HOME": str(tmp_path), "PATH": str(binaries)},
            capture_output=True,
            text=True,
        )
        results.append(result)
        return result.returncode

    monkeypatch.setattr(remote, "ssh_command", execute)
    assert run_update("suzhou-test", "--pull-from-github") == 127
    for name in set(("git", "ncat")) - set(available):
        assert name in results[0].stderr
    assert not marker.exists()
    assert not (tmp_path / "ai-infra-dev").exists()
