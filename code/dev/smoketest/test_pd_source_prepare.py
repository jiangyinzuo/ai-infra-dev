"""Exercise source staging with real Git and local stand-ins for SSH/Docker."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("mode", [
    "repeat", "behind", "detached", "dirty", "untracked", "ignored", "ahead", "diverged", "other-branch",
])
def test_prepare_stages_selected_commits_without_copying_weights(tmp_path, monkeypatch, mode):
    root = Path(__file__).resolve().parents[3]
    for path in (root, root / "ssh", root / "code/dev"):
        monkeypatch.syspath_prepend(str(path))
    from multi_machine_pd_experiment.orchestration import source_prepare
    from multi_machine_pd_experiment.remote_process import on_host
    from ssh_common import remote

    def git(path, *args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Smoke")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "smoke@example.test")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Smoke")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "smoke@example.test")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "ssh")

    def init(path):
        path.mkdir(parents=True, exist_ok=True)
        git(path, "init", "-q", "-b", "main")
        (path / "tracked").write_text("original\n")
        (path / ".gitignore").write_text("generated\n")
        git(path, "add", "tracked", ".gitignore")
        git(path, "commit", "-qm", "initial")
        return git(path, "rev-parse", "HEAD")

    local = tmp_path / "controller"
    driver = init(local)
    core = local / "code/vllm-workspace/vllm"
    old_pin = init(core)
    (core / "tracked").write_text("new Core\n")
    git(core, "commit", "-qam", "new Core")
    new_pin = git(core, "rev-parse", "HEAD")
    workspace = Path("code/vllm-ascend-workspace")
    main = local / workspace / "vllm-ascend"
    main_commit = init(main)
    git(main, "update-ref", "refs/remotes/origin/main", main_commit)
    selected = {}
    for name, pin in (("feature-a", old_pin), ("feature-b", new_pin)):
        worktree = main.with_name(name)
        git(main, "worktree", "add", "-qb", name, str(worktree))
        pin_file = worktree / ".github/vllm-main-verified.commit"
        pin_file.parent.mkdir()
        pin_file.write_text(pin + "\n")
        git(worktree, "add", ".github")
        git(worktree, "commit", "-qm", "pin Core")
        (worktree / "model.safetensors").write_bytes(b"not for transfer")
        selected[name] = git(worktree, "rev-parse", "HEAD")
    git(main, "worktree", "add", "-qb", "unselected", str(main.with_name("unselected")))
    bin_path = tmp_path / "bin"
    bin_path.mkdir()
    ssh = bin_path / "ssh2"
    ssh.write_text('#!/bin/bash\nexec bash -c "${!#}"\n')
    ssh.chmod(0o755)

    docker = bin_path / "docker"
    docker.write_text('#!/bin/bash\n[[ $1 == exec && $2 == --user ]] || exit 81\nshift 3\n[[ $1 != -i ]] || shift\nshift\nexec "$@"\n')
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_path), prepend=":")
    monkeypatch.setattr(remote, "SSH_DIR", bin_path)
    monkeypatch.setattr(source_prepare, "REPO_ROOT", local)
    homes = {f"pd-{role}": tmp_path / f"{role} home" for role in ("prefill", "decode")}
    monkeypatch.setattr(source_prepare, "container_home", lambda node: homes[node["host"]])
    monkeypatch.setattr(source_prepare, "in_container", lambda host, container, *args: on_host(host, "docker", "exec", "--user", "root", container, *args))
    config = {role: {"host": f"pd-{role}", "container": role} for role in ("prefill", "decode")}
    destinations = [home / "ai-infra-dev" for home in homes.values()]

    source_prepare.prepare_sources(config, list(selected))
    for checkout in destinations:
        assert git(checkout, "rev-parse", "HEAD") == driver
        remote_workspace = checkout / workspace
        for name, commit in selected.items():
            assert git(remote_workspace / name, "rev-parse", "HEAD") == commit
            assert not (remote_workspace / name / "model.safetensors").exists()
        for pin in (old_pin, new_pin):
            assert git(remote_workspace / f"vllm-{pin}", "rev-parse", "HEAD") == pin
        assert not (remote_workspace / "unselected").exists()

    staging = destinations[0] / workspace
    target = staging / "feature-a"
    source = main.with_name("feature-a")
    if mode == "repeat":
        source_prepare.prepare_sources(config, list(selected))
        return
    if mode == "detached":
        git(target, "switch", "--detach")
    elif mode == "other-branch":
        git(target, "switch", "-c", "other-branch")
    elif mode == "dirty":
        (target / "tracked").write_text("remote edit\n")
    elif mode in {"untracked", "ignored"}:
        (target / ("generated" if mode == "ignored" else "remote-file")).write_text("keep remote file\n")
    elif mode in {"ahead", "diverged"}:
        (target / "tracked").write_text("remote-only commit\n")
        git(target, "commit", "-qam", "remote only")
    original_head = git(target, "rev-parse", "HEAD")
    original_branch = git(target, "branch", "--show-current")
    if mode != "ahead":
        (source / "tracked").write_text("new local commit\n")
        if mode == "ignored":
            (source / "generated").write_text("new tracked file\n")
            git(source, "add", "-f", "generated")
        git(source, "commit", "-qam", "advance local worktree")
    if mode in {"behind", "detached"}:
        source_prepare.prepare_sources(config, list(selected))
        for checkout in destinations:
            updated = checkout / workspace / "feature-a"
            assert git(updated, "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD")
            assert (updated / "tracked").read_text() == "new local commit\n"
            assert git(updated, "status", "--porcelain") == ""
    else:
        before = {file.name: file.read_bytes() for file in target.iterdir() if file.is_file()}
        with pytest.raises(RuntimeError, match="检查源码失败|工作树同步失败"):
            source_prepare.prepare_sources(config, list(selected))
        assert git(target, "rev-parse", "HEAD") == original_head
        assert {file.name: file.read_bytes() for file in target.iterdir() if file.is_file()} == before
    assert git(target, "branch", "--show-current") == original_branch
    assert not git(staging / "vllm-ascend", "for-each-ref", "refs/ai-infra-dev/worktree-sync/")
