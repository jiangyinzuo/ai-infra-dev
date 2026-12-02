"""更新本地开发仓库，或通过 Git SSH 推送 Ascend 的当前分支。"""

import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Literal

from git_command import git, git_command
from ssh_common.remote import ssh_arguments


ASCEND_PATH = Path("vllm-ascend-workspace/vllm-ascend")
VLLM_URL = "git@github.com:vllm-project/vllm.git"
ASCEND_URL = "git@github.com:vllm-project/vllm-ascend.git"
JYZ_VLLM_URL = "git@github.com:jiangyinzuo/vllm.git"
JYZ_ASCEND_URL = "git@github.com:jiangyinzuo/vllm-ascend.git"


def _check_checkout(repo: Path) -> None:
    # 检查 .git，防止 Git 将普通目录误识别为外层仓库的一部分。
    if not (repo / ".git").exists() or git(
        repo, "rev-parse", "--is-inside-work-tree", capture=True
    ) != "true":
        raise ValueError(f"不是 Git 仓库或 worktree：{repo}")


def check_clean(repo: Path) -> None:
    _check_checkout(repo)
    if git(repo, "status", "--porcelain", "--untracked-files=all", capture=True):
        raise ValueError(f"存在本地修改（包括未跟踪文件），请先提交或 stash：{repo}")


def check_main_repo(repo: Path, url: str) -> None:
    if not repo.exists():
        return
    check_clean(repo)
    # 读取原始 URL，允许 Git 的 insteadOf 配置将官方地址重写为镜像。
    origin = git(repo, "config", "--get", "remote.origin.url", capture=True).removesuffix(".git")
    ssh_url = url.removesuffix(".git")
    upstream = ssh_url.removeprefix("git@github.com:")
    if origin not in (ssh_url, f"ssh://git@github.com/{upstream}", f"https://github.com/{upstream}"):
        raise ValueError(f"origin 必须指向 GitHub 官方仓库 {upstream}：{repo}")
    if git(repo, "symbolic-ref", "--quiet", "--short", "HEAD", capture=True) != "main":
        raise ValueError(f"主仓库必须位于 main 分支：{repo}")


def common_dir(repo: Path) -> Path:
    return Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir", capture=True)).resolve()


def check_worktree(vllm: Path, worktree: Path) -> None:
    if not worktree.exists():
        return
    check_clean(worktree)
    if not vllm.exists() or common_dir(worktree) != common_dir(vllm):
        raise ValueError(f"{worktree} 不是 {vllm} 的 worktree")
    # 拒绝切走用户创建的分支；这里只维护 detached HEAD。
    if git(worktree, "rev-parse", "--abbrev-ref", "HEAD", capture=True) != "HEAD":
        raise ValueError(f"对齐 worktree 必须处于 detached HEAD：{worktree}")


def update_main(repo: Path, url: str, jyz_url: str) -> None:
    if not repo.exists():
        git(None, "clone", "--depth=1", "--branch", "main", url, str(repo))
    else:
        git(repo, "fetch", "origin", "main")
        git(repo, "merge", "--ff-only", "origin/main")
    if "jyz" not in git(repo, "remote", capture=True).splitlines():
        git(repo, "remote", "add", "jyz", jyz_url)


def update(code_dir: Path, target: Literal["all", "vllm-ascend"]) -> int:
    ascend = code_dir / ASCEND_PATH
    vllm = code_dir / "vllm-workspace/vllm"
    worktree = ascend.parent / "vllm"
    # 先检查所有现有目录，避免明知另一目录有修改时仍更新第一个仓库。
    if target == "all":
        check_main_repo(vllm, VLLM_URL)
    check_main_repo(ascend, ASCEND_URL)
    if target == "all":
        check_worktree(vllm, worktree)
        update_main(vllm, VLLM_URL, JYZ_VLLM_URL)
    update_main(ascend, ASCEND_URL, JYZ_ASCEND_URL)

    if target == "vllm-ascend":
        print(f"Ascend main：{git(ascend, 'rev-parse', 'HEAD', capture=True)}")
        return 0

    # 使用 Ascend 仓库记录的验证版本。
    commit_file = ascend / ".github/vllm-main-verified.commit"
    commit = commit_file.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError(f"验证版本必须是完整的 40 位 Git SHA：{commit_file}")
    commit = commit.lower()
    probe = subprocess.run(
        git_command(vllm, "cat-file", "-e", f"{commit}^{{commit}}"),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if probe.returncode:
        git(vllm, "fetch", "--no-tags", "origin", commit)
    if worktree.exists():
        git(worktree, "checkout", "--detach", commit)
    else:
        git(vllm, "worktree", "add", "--detach", str(worktree), commit)
    print(f"vLLM main：{git(vllm, 'rev-parse', 'HEAD', capture=True)}")
    print(f"Ascend main：{git(ascend, 'rev-parse', 'HEAD', capture=True)}")
    print(f"已对齐 {worktree} 到 {commit}")
    return 0


# Git 将目标 URL 的路径作为最后一个参数传给自定义 receive-pack。
# stdout 专用于 Git 协议，初始化的诊断写到 stderr。
_RECEIVE_PACK = r"""
set -eu
root="$HOME/ai-infra-dev"
repo="$HOME/$3"

is_checkout() (
    cd -- "$1" && [ "$(git rev-parse --show-toplevel)" = "$(pwd -P)" ]
)

if ! is_checkout "$root" 2>/dev/null; then
    printf '远程 ai-infra-dev Git 仓库不存在或无效：%s\n' "$root" >&2
    exit 2
fi
if ! is_checkout "$repo" 2>/dev/null; then
    parent=${repo%/*}
    mkdir -p -- "$parent"
    stage=$(mktemp -d -- "$parent/.git-push.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    git init -q --initial-branch="$1" --object-format="$2" -- "$stage/checkout" >&2
    # 原子安装到缺失或空目录。另一次推送先完成初始化时，复用其仓库。
    if ! mv -T -- "$stage/checkout" "$repo" && ! is_checkout "$repo" 2>/dev/null; then
        printf '远程目标已存在且不是可用的 Git 工作树：%s\n' "$repo" >&2
        exit 2
    fi
fi
git -c receive.denyCurrentBranch=updateInstead -c receive.shallowUpdate=true receive-pack "$repo"
"""


def push_remote(code_dir: Path, host: str) -> int:
    ascend = code_dir / ASCEND_PATH
    _check_checkout(ascend)
    ref = git(ascend, "rev-parse", "--symbolic-full-name", "--verify", "HEAD", capture=True)
    if not ref.startswith("refs/heads/"):
        raise ValueError(f"推送需要当前工作树签出一个分支：{ascend}")
    branch = ref.removeprefix("refs/heads/")
    object_format, shallow = git(
        ascend, "rev-parse", "--show-object-format", "--is-shallow-repository", capture=True,
    ).splitlines()
    receiver = shlex.join(["bash", "-c", _RECEIVE_PACK, "git-push-remote", branch, object_format])
    *transport, target, receiver = ssh_arguments(host, receiver, tty=False)
    destination = f"ai-infra-dev/code/{ASCEND_PATH.as_posix()}"
    env = dict(os.environ, GIT_SSH_COMMAND=shlex.join(transport), GIT_SSH_VARIANT="ssh")
    options = (
        "--recurse-submodules=no", f"--receive-pack={receiver}", "--",
        f"{target}:{destination}", f"{ref}:{ref}",
    )
    tag_options = ("--follow-tags",)
    if shallow == "true" and git(
        ascend, "for-each-ref", "--count=1", "--format=%(refname)", "refs/tags", capture=True,
    ):
        # Git 2.53.0 can drop subsequent refs while registering shallow boundaries.
        # Establish the branch history first so that the tag push needs no new boundaries.
        tag_options = ("--no-follow-tags", "--follow-tags")
    for tag_option in tag_options:
        result = subprocess.run(
            git_command(ascend, "push", tag_option, *options), env=env, check=False,
        )
        if result.returncode:
            return result.returncode
    return 0
