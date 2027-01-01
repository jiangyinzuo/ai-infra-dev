"""Pin the experiment controller checkout instead of copying it into each run."""

from __future__ import annotations

import subprocess

from ai_infra_dev.common.remote import REPO_ROOT


def controller_revision() -> dict[str, str | bool]:
    """Return the controller HEAD and whether its checkout has local edits."""
    commit = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "HEAD"], text=True, timeout=10,
    ).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=normal",
         "--ignore-submodules=none"],
        text=True, timeout=10,
    )
    return {"ai_infra_dev_commit": commit, "experiment_files_dirty": bool(changes)}


def require_controller_revision(expected: str | None = None) -> str:
    """Refuse to run mutable tooling or resume against a different controller commit."""
    state = controller_revision()
    commit = str(state["ai_infra_dev_commit"])
    if state["experiment_files_dirty"]:
        raise ValueError(f"{REPO_ROOT} 有未提交改动，请先提交或 stash。")
    if expected is not None and commit != expected:
        raise ValueError(
            f"ai-infra-dev 当前 HEAD={commit}，runtime 记录要求 {expected}；请用匹配提交的 worktree 继续。"
        )
    return commit
