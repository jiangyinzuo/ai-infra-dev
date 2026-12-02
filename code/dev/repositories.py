"""更新 vLLM 开发仓库，以及 Ascend 所需的 vLLM worktree。"""

from pathlib import Path
import re
import shlex
import subprocess
from typing import Literal, Optional

from ssh_common.git_command import git, git_command
from ssh_common.git_repositories import AI_INFRA_DEV, ASCEND, Repository, shell_path, update_repositories


REMOTE_CODE = AI_INFRA_DEV.path / "code"
VLLM = Repository(
    REMOTE_CODE / "vllm-workspace/vllm", "git@github.com:vllm-project/vllm.git", "main",
    fork="git@github.com:jiangyinzuo/vllm.git",
    parent_checkout=AI_INFRA_DEV.path,
)
PIN_FILE = ".github/vllm-main-verified.commit"
PIN_REF = "refs/ai-infra-dev/vllm-main-verified"


_WORKTREE = r"""
check_worktree() (
    base=$1 worktree=$2
    if [[ ! -e $worktree && ! -L $worktree ]]; then return; fi
    check_clean "$worktree"
    require_checkout "$base"
    base_git=$(run_git -C "$base" rev-parse --path-format=absolute --git-common-dir)
    worktree_git=$(run_git -C "$worktree" rev-parse --path-format=absolute --git-common-dir)
    [[ $base_git -ef $worktree_git ]] || fail "$worktree 不是 $base 的 worktree"
    [[ $(run_git -C "$worktree" rev-parse --abbrev-ref HEAD) = HEAD ]] ||
        fail "对齐 worktree 必须处于 detached HEAD：$worktree"
)

align_worktree() (
    vllm=$1 ascend=$2 worktree=$3 pin_file=$4
    check_worktree "$vllm" "$worktree"
    pin=$(run_git -C "$ascend" show "refs/heads/main:$pin_file")
    [[ $pin =~ ^[[:space:]]*([[:xdigit:]]{40})[[:space:]]*$ ]] ||
        fail "验证版本必须是完整的 40 位 Git SHA：$ascend/$pin_file"
    commit=${BASH_REMATCH[1],,}
    if ! git -C "$vllm" cat-file -e "$commit^{commit}" 2>/dev/null; then
        [[ $repo_update_mode = pull ]] || fail "远程 vLLM 缺少验证提交 $commit，请重新运行 repo-update all"
        github_git -C "$vllm" fetch --no-tags origin "$commit"
    fi
    if [[ -e $worktree ]]; then
        run_git -C "$worktree" checkout --detach "$commit"
    else
        run_git -C "$vllm" worktree add --detach "$worktree" "$commit"
    fi
    printf 'vLLM main：%s\n' "$(run_git -C "$vllm" rev-parse refs/heads/main)"
    printf 'Ascend main：%s\n' "$(run_git -C "$ascend" rev-parse refs/heads/main)"
    printf '已对齐 %s 到 %s\n' "$worktree" "$commit"
)
"""


def _pinned_vllm_refspec(vllm: Path, ascend: Path, ascend_tip: str) -> str:
    pin = git(ascend, "show", f"{ascend_tip}:{PIN_FILE}", capture=True).strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", pin):
        raise ValueError(f"验证版本必须是完整的 40 位 Git SHA：{PIN_FILE}")
    pin = pin.lower()
    if subprocess.run(
        git_command(vllm, "cat-file", "-e", f"{pin}^{{commit}}"),
        stderr=subprocess.DEVNULL, check=False,
    ).returncode:
        raise ValueError(f"本机 vLLM 缺少验证提交 {pin}。请先运行 repo-update all。")
    return f"+{pin}:{PIN_REF}"


def update(
    code_dir: Path, target: Literal["all", "vllm-ascend"], host: Optional[str], pull_from_github: bool,
) -> int:
    repositories = (VLLM, ASCEND) if target == "all" else (ASCEND,)
    sources = {repo: code_dir / repo.path.relative_to(REMOTE_CODE) for repo in repositories}
    destinations = {repo: repo.path for repo in repositories} if host else sources
    ascend = shell_path(destinations[ASCEND])
    if target == "vllm-ascend":
        summary = f'''printf 'Ascend main：%s\n' "$(run_git -C {ascend} rev-parse refs/heads/main)"'''
        return update_repositories(
            sources, host, pull_from_github=pull_from_github, after=[summary] if host is None else (),
        )

    vllm = shell_path(destinations[VLLM])
    worktree = shell_path(destinations[ASCEND].with_name("vllm"))
    return update_repositories(
        sources, host, pull_from_github=pull_from_github,
        before=[_WORKTREE, f"check_worktree {vllm} {worktree}"],
        after=[_WORKTREE, f"align_worktree {vllm} {ascend} {worktree} {shlex.quote(PIN_FILE)}"],
        push_refs=lambda tips: {VLLM: _pinned_vllm_refspec(sources[VLLM], sources[ASCEND], tips[ASCEND])},
    )
