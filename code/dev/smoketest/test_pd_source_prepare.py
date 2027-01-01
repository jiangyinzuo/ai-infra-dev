"""Exercise source staging with real Git and local stand-ins for SSH/Docker."""

import importlib.util
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("mode", [
    "repeat", "standalone", "behind", "detached", "dirty", "untracked", "ignored", "ahead", "diverged", "other-branch",
    "diverged-detached", "replace-ignored",
    "explicit-core",
])
def test_prepare_stages_selected_commits_without_copying_weights(tmp_path, monkeypatch, mode):
    root = Path(__file__).resolve().parents[3]
    for path in (root, root / "ssh", root / "code/dev"):
        monkeypatch.syspath_prepend(str(path))
    from experiment.orchestration import source_prepare
    from ai_infra_dev.common import remote

    def git(path, *args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Smoke")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "smoke@example.test")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Smoke")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "smoke@example.test")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "ssh")

    def init(path, *, ignore="generated"):
        path.mkdir(parents=True, exist_ok=True)
        git(path, "init", "-q", "-b", "main")
        (path / "tracked").write_text("original\n")
        (path / ".gitignore").write_text(ignore + "\n")
        git(path, "add", "tracked", ".gitignore")
        git(path, "commit", "-qm", "initial")
        return git(path, "rev-parse", "HEAD")

    local = tmp_path / "controller"
    driver = init(local, ignore="/code/vllm-ascend-workspace/")
    core_name = "core-dev" if mode == "explicit-core" else None
    workspace = Path("code/vllm-ascend-workspace")
    core_commit = init(local / workspace / core_name) if core_name else None
    main = local / workspace / "vllm-ascend"
    main_commit = init(main)
    git(main, "update-ref", "refs/remotes/origin/main", main_commit)
    selected = {}
    for name in ("feature-a", "feature-b"):
        worktree = main.with_name(name)
        git(main, "worktree", "add", "-qb", name, str(worktree))
        pin_file = worktree / ".github/vllm-main-verified.commit"
        pin_file.parent.mkdir()
        pin_file.write_text("not a selected Core commit\n")
        git(worktree, "add", ".github")
        git(worktree, "commit", "-qm", "create feature")
        (worktree / "model.safetensors").write_bytes(b"not for transfer")
        selected[name] = git(worktree, "rev-parse", "HEAD")
    git(main, "worktree", "add", "-qb", "unselected", str(main.with_name("unselected")))
    # The per-host workers run in their own Python processes. Give them a
    # self-contained controller with only the mock transport and real Git.
    for subdir in ("ai_infra_dev", "code/dev"):
        shutil.copytree(root / subdir, local / subdir, ignore=shutil.ignore_patterns(
            "__pycache__", ".pytest_cache", "smoketest", "*.pkl",
        ))
    bin_path = local / "ssh"
    bin_path.mkdir(exist_ok=True)
    ssh = bin_path / "ssh2"
    ssh.write_text('#!/bin/bash\nexec bash -c "${!#}"\n')
    ssh.chmod(0o755)

    docker = bin_path / "docker"
    docker.write_text('#!/bin/bash\n[[ $1 == exec && $2 == --user ]] || exit 81\nshift 3\n[[ $1 != -i ]] || shift\nshift\nexec "$@"\n')
    docker.chmod(0o755)
    git(local, "add", "ai_infra_dev", "ssh", "code/dev")
    git(local, "commit", "-qm", "add test controller and stand-in transports")
    driver = git(local, "rev-parse", "HEAD")
    monkeypatch.setenv("PATH", str(bin_path), prepend=":")
    monkeypatch.setattr(remote, "SSH_DIR", bin_path)
    monkeypatch.setattr(source_prepare, "REPO_ROOT", local)
    roles = ("server",) if mode == "standalone" else ("prefill", "decode")
    homes = {f"pd-{role}": tmp_path / f"{role} home" for role in roles}
    monkeypatch.setattr(source_prepare, "container_home", lambda node: homes[node["host"]])
    config = {"runtime_dir": "~/runtime", **{role: {"host": f"pd-{role}", "container": role} for role in roles}}
    core_names = [core_name] if core_name else []
    destinations = [home / "ai-infra-dev" for home in homes.values()]

    run_ids = iter(("source-test", "source-repeat"))

    def prepare():
        return source_prepare.prepare_sources(
            config, list(selected), core_names, driver=driver, run_id=next(run_ids), logs=tmp_path,
        )

    expected_source_dirs = {
        role: homes[config[role]["host"]] / "runtime" / "source-test" / role / "sources"
        for role in roles
    }
    assert prepare() == (selected, {core_name: core_commit} if core_name else {}, expected_source_dirs)
    for role, source_dir in expected_source_dirs.items():
        assert git(source_dir / workspace / "feature-a", "rev-parse", "HEAD") == selected["feature-a"]
        assert "固化 vLLM-Ascend" in (tmp_path / f"{role}-source-freeze.log").read_text()
        log = (tmp_path / f"{role}-source-prepare.log").read_text()
        assert f"pd-{role}/" in log
        assert all(f"pd-{other}/" not in log for other in roles if other != role)
    for checkout in destinations:
        assert git(checkout, "rev-parse", "HEAD") == driver
        remote_workspace = checkout / workspace
        for name, commit in selected.items():
            assert git(remote_workspace / name, "rev-parse", "HEAD") == commit
            assert not (remote_workspace / name / "model.safetensors").exists()
        if core_name:
            assert git(remote_workspace / f"vllm-{core_commit}", "rev-parse", "HEAD") == core_commit
        else:
            assert {path.name for path in remote_workspace.iterdir()} == {"vllm-ascend", *selected}
        assert not (remote_workspace / "unselected").exists()

    staging = destinations[0] / workspace
    target = staging / "feature-a"
    source = main.with_name("feature-a")
    if mode in {"repeat", "standalone", "explicit-core"}:
        prepare()
        return
    if mode == "detached":
        git(target, "switch", "--detach")
    elif mode == "other-branch":
        git(target, "switch", "-c", "other-branch")
    elif mode == "dirty":
        (target / "tracked").write_text("remote edit\n")
    elif mode in {"untracked", "ignored"}:
        (target / ("generated" if mode == "ignored" else "remote-file")).write_text("keep remote file\n")
    elif mode in {"ahead", "diverged", "diverged-detached", "replace-ignored"}:
        (target / "tracked").write_text("remote-only commit\n")
        git(target, "commit", "-qam", "remote only")
        if mode == "diverged-detached":
            git(target, "switch", "--detach")
        if mode == "replace-ignored":
            (target / "generated").write_text("keep ignored file\n")
    original_head = git(target, "rev-parse", "HEAD")
    original_branch = git(target, "branch", "--show-current")
    if mode != "ahead":
        (source / "tracked").write_text("new local commit\n")
        if mode in {"ignored", "replace-ignored"}:
            (source / "generated").write_text("new tracked file\n")
            git(source, "add", "-f", "generated")
        git(source, "commit", "-qam", "advance local worktree")
    if mode in {"behind", "detached"}:
        prepare()
        for checkout in destinations:
            updated = checkout / workspace / "feature-a"
            assert git(updated, "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD")
            assert (updated / "tracked").read_text() == "new local commit\n"
            assert git(updated, "status", "--porcelain") == ""
    else:
        before = {file.name: file.read_bytes() for file in target.iterdir() if file.is_file()}
        with pytest.raises(RuntimeError, match="prefill 源码同步失败"):
            prepare()
        error = (tmp_path / "prefill-source-prepare.log").read_text()
        assert "检查源码失败" in error or "工作树同步失败" in error
        assert git(target, "rev-parse", "HEAD") == original_head
        assert {file.name: file.read_bytes() for file in target.iterdir() if file.is_file()} == before
    assert git(target, "branch", "--show-current") == original_branch
    assert not git(staging / "vllm-ascend", "for-each-ref", "refs/ai-infra-dev/worktree-sync/")

    if mode in {"behind", "detached"}:
        return
    if mode not in {"ahead", "diverged", "diverged-detached", "replace-ignored"}:
        assert "--replace-head" not in error
        return

    # Execute the printed command through the real parser and the same mock SSH/Docker transport.
    _, entry, *args = shlex.split(error.splitlines()[-1])
    assert Path(entry) == local / "code/dev"
    spec = importlib.util.spec_from_file_location("pd_recovery_cli", root / "code/dev/__main__.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "__file__", str(Path(entry) / "__main__.py"))

    git(source, "commit", "--allow-empty", "-qm", "concurrent local change")
    with pytest.raises(ValueError, match="本机工作树 HEAD 已变化"):
        cli.main(args)
    git(source, "reset", "--hard", "HEAD^")
    assert git(target, "rev-parse", "HEAD") == original_head

    # A command copied from old output must not overwrite a newer remote commit.
    git(target, "commit", "--allow-empty", "-qm", "concurrent remote change")
    changed = git(target, "rev-parse", "HEAD")
    assert cli.main(args) != 0
    assert git(target, "rev-parse", "HEAD") == changed
    git(target, "reset", "--hard", original_head)

    (target / "guard-untracked").write_text("keep me\n")
    assert cli.main(args) != 0
    assert git(target, "rev-parse", "HEAD") == original_head
    assert (target / "guard-untracked").read_text() == "keep me\n"
    assert not git(staging / "vllm-ascend", "for-each-ref", "refs/ai-infra-dev/worktree-backup/")
    (target / "guard-untracked").unlink()

    if mode == "replace-ignored":
        assert cli.main(args) != 0
        assert git(target, "rev-parse", "HEAD") == original_head
        assert (target / "generated").read_text() == "keep ignored file\n"
        return

    assert cli.main(args) == 0
    assert git(target, "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD")
    assert (target / "tracked").read_bytes() == (source / "tracked").read_bytes()
    assert git(target, "branch", "--show-current") == original_branch
    assert git(target, "status", "--porcelain") == ""
    assert git(staging / "vllm-ascend", "for-each-ref", "--format=%(objectname)",
               "refs/ai-infra-dev/worktree-backup/") == original_head
    assert not git(staging / "vllm-ascend", "for-each-ref", "refs/ai-infra-dev/worktree-sync/")
