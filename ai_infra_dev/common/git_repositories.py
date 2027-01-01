"""从 GitHub 拉取 checkout，或经 SSH 推送本机缓存的 origin 主线。"""

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import subprocess
from typing import Callable, Mapping, Optional, Sequence

from . import remote
from .config import REMOTE_USER
from .git_command import git, git_command


@dataclass(frozen=True)
class Repository:
    path: Path  # 相对远端 HOME
    url: str
    branch: str = ""
    setup: str = ""
    fork: str = ""
    parent_checkout: Optional[Path] = None


AI_INFRA_DEV = Repository(Path("ai-infra-dev"), f"git@github.com:{REMOTE_USER}/ai-infra-dev.git")
VIMRC = Repository(Path("vimrc"), f"git@github.com:{REMOTE_USER}/vimrc.git", setup="./install/setup.sh")
ASCEND = Repository(
    AI_INFRA_DEV.path / "code/vllm-ascend-workspace/vllm-ascend",
    "git@github.com:vllm-project/vllm-ascend.git", "main",
    fork="git@github.com:jiangyinzuo/vllm-ascend.git",
    parent_checkout=AI_INFRA_DEV.path,
)


def add_update_arguments(parser, *, required_host=False):
    remote.add_host_argument(parser, required=required_host)
    parser.add_argument(
        "--pull-from-github", action="store_true",
        help="让远端从 GitHub 拉取，需要远程 --host。指定远端时默认推送本机缓存的 origin 主线",
    )


def update_host(args, parser) -> Optional[str]:
    if remote.is_remote_host(args.host):
        return args.host
    if args.pull_from_github:
        parser.error("--pull-from-github 需要指定远程 --host")
    return None


def shell_path(path: Path) -> str:
    quoted = shlex.quote(str(path))
    return quoted if path.is_absolute() else '"$HOME"/' + quoted


_SHELL = r"""
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

run_git() {
    { printf git; printf ' %q' "$@"; printf '\n'; } >&2
    git "$@"
}

is_checkout() (
    cd -- "$1" && [ -e .git ] && [ "$(git rev-parse --show-toplevel)" = "$(pwd -P)" ]
)

require_checkout() {
    is_checkout "$1" 2>/dev/null || fail "$1 exists but is not a Git repository"
}

require_parent_checkout() {
    is_checkout "$1" 2>/dev/null || fail "远程 ${1##*/} Git 仓库不存在或无效：$1"
}

check_clean() {
    local changes
    require_checkout "$1"
    changes=$(run_git -C "$1" status --porcelain --untracked-files=all)
    [[ -z $changes ]] || fail "存在本地修改（包括未跟踪文件），请先提交或 stash：$1"
}

ensure_remote() {
    if ! git -C "$1" config --get "remote.$2.url" >/dev/null; then
        run_git -C "$1" remote add "$2" "$3"
    fi
}
"""


_PULL = r"""
github_git() {
    run_git "$@" || { status=$?; printf '%s\n' "$proxy_hint" >&2; return "$status"; }
}

check_pull_checkout() (
    repo=$1 upstream=${2#git@github.com:} branch=$3
    if [[ ! -e $repo && ! -L $repo ]]; then return; fi
    if [[ -z $branch ]]; then
        require_checkout "$repo"
        return
    fi
    check_clean "$repo"
    # 使用原始 URL，允许 Git insteadOf 重写官方地址。
    origin=$(git -C "$repo" config --get remote.origin.url || :)
    upstream=${upstream%.git}
    case ${origin%.git} in
        ''|git@github.com:"$upstream"|ssh://git@github.com/"$upstream"|https://github.com/"$upstream") ;;
        *) fail "origin 必须指向 GitHub 官方仓库 $upstream：$repo" ;;
    esac
    actual=$(git -C "$repo" symbolic-ref --quiet HEAD || :)
    [[ $actual = "refs/heads/$branch" ]] || fail "主仓库必须位于 $branch 分支：$repo"
)

pull_checkout() (
    repo=$1 url=$2 branch=$3 setup=$4 fork=$5 parent=$6
    if [[ -n $parent ]]; then require_parent_checkout "$HOME/$parent"; fi
    if [[ -e $repo || -L $repo ]]; then
        ensure_remote "$repo" origin "$url"
        refs=()
        if [[ -n $branch ]]; then refs+=("$branch"); fi
        github_git -C "$repo" pull --ff-only origin "${refs[@]}"
    else
        options=()
        if [[ -n $branch ]]; then
            options+=(--depth=1 --branch "$branch")
        fi
        github_git clone "${options[@]}" "$url" "$repo"
        if [[ -n $setup ]]; then
            (cd -- "$repo" && "$setup")
        fi
    fi
    if [[ -n $fork ]]; then ensure_remote "$repo" jyz "$fork"; fi
)

require_programs() {
    local program missing=0
    for program; do
        if ! command -v "$program" >/dev/null; then
            printf '缺少必需命令：%s。请安装后重试。\n' "$program" >&2
            missing=1
        fi
    done
    [[ $missing = 0 ]] || exit 127
}
"""


def _run_commands(commands: Sequence[str], host: Optional[str]) -> int:
    command = ["bash", "-c", "\n".join([_SHELL, *commands])]
    if host:
        return remote.ssh_command(host, shlex.join(command))
    return subprocess.run(command, check=False).returncode


def _pull_repositories(
    paths: Mapping[Repository, Path], host: Optional[str], *,
    before: Sequence[str], after: Sequence[str], debug: bool, require_ncat: bool,
) -> int:
    programs = "git ncat" if require_ncat else "git"
    commands = [_PULL, f"require_programs {programs}", "repo_update_mode=pull"]
    commands.append("proxy_hint=" + shlex.quote(remote.GIT_PROXY_HINT))
    if debug:
        commands.append('export GIT_TRACE=1 GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh} -vvv"')
    for repo, path in paths.items():
        commands.append(f"check_pull_checkout {shell_path(path)} " + shlex.join([repo.url, repo.branch]))
    commands.extend(before)
    for repo, path in paths.items():
        commands.append(f"pull_checkout {shell_path(path)} " + shlex.join([
            repo.url, repo.branch, repo.setup, repo.fork,
            str(repo.parent_checkout) if host and repo.parent_checkout else "",
        ]))
    commands.extend(after)
    return _run_commands(commands, host)


def _origin_tip(source: Path, branch: str) -> tuple[str, str]:
    if not (source / ".git").exists():
        raise ValueError(f"本机 Git checkout 不存在：{source}。可用 --pull-from-github 在远端拉取。")

    prefix = "refs/remotes/origin/"
    if not branch:
        symbolic = subprocess.run(
            git_command(source, "symbolic-ref", "--quiet", prefix + "HEAD"),
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if symbolic.startswith(prefix) and symbolic != prefix + "HEAD":
            branch = symbolic.removeprefix(prefix)
        else:
            candidates = {prefix + "main", prefix + "master"}
            refs = git(source, "for-each-ref", "--format=%(refname)", *sorted(candidates), capture=True)
            matches = candidates.intersection(refs.splitlines())
            if len(matches) != 1:
                raise ValueError(f"无法确定 {source} 的主线分支。请检查 origin/HEAD 和远程跟踪分支。")
            branch = matches.pop().removeprefix(prefix)

    tip = subprocess.run(
        git_command(source, "rev-parse", "--verify", "--quiet", f"{prefix}{branch}^{{commit}}"),
        capture_output=True, text=True, check=False,
    )
    if tip.returncode:
        raise ValueError(f"本机缺少 {source} 的 origin/{branch}。请先运行 git fetch origin。")
    return branch, tip.stdout.strip()


# Git 将 URL 中的相对路径作为 receive-pack 的最后一个参数传入。
# 初始化与安装脚本的输出发往 stderr，stdout 专用于 Git 协议。
_RECEIVE_PACK = _SHELL + r"""
branch=$1 format=$2 origin=$3 setup=$4 fork=$5 parent_checkout=$6 strict=$7 repo=$8
if [[ $repo = /* ]]; then
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$repo"
fi
[[ $repo = /* ]] || repo="$HOME/$repo"
if [[ $strict = 1 ]]; then export GIT_LFS_SKIP_SMUDGE=1 GIT_ALLOW_PROTOCOL=; fi
if [[ $strict = 1 && -L $repo ]]; then fail "不更新符号链接指向的工作区：$repo"; fi
if [[ -n $parent_checkout ]]; then require_parent_checkout "$HOME/$parent_checkout"; fi
if [[ $strict = 1 && ( -e $repo || -L $repo ) ]]; then check_clean "$repo" >&2; fi
if ! is_checkout "$repo" 2>/dev/null; then
    parent=${repo%/*}
    mkdir -p -- "$parent"
    stage=$(mktemp -d -- "$parent/.git-push.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    checkout="$stage/checkout"
    run_git init -q --initial-branch="$branch" --object-format="$format" -- "$checkout" >&2
    run_git -C "$checkout" remote add origin "$origin"
    run_git -C "$checkout" config "branch.$branch.remote" origin
    run_git -C "$checkout" config "branch.$branch.merge" "refs/heads/$branch"
    if [[ -n $fork ]]; then ensure_remote "$checkout" jyz "$fork"; fi
    # 复用另一并发推送已经初始化的 checkout。
    if ! mv -T -- "$checkout" "$repo" 2>/dev/null && ! is_checkout "$repo" 2>/dev/null; then
        fail "远程目标已存在且不是可用的 Git 工作树：$repo"
    fi
fi
checked_out=$(git -C "$repo" symbolic-ref --quiet HEAD || :)
[[ $checked_out = "refs/heads/$branch" ]] || fail "远程工作树必须位于 $branch 分支：$repo"
first_push=
if [[ -n $setup ]] && ! git -C "$repo" rev-parse --verify --quiet HEAD >/dev/null; then
    first_push=1
fi
git -c receive.denyCurrentBranch=updateInstead -c receive.shallowUpdate=true receive-pack "$repo"
if [[ -n $first_push ]] && git -C "$repo" rev-parse --verify --quiet HEAD >/dev/null; then
    (cd -- "$repo" && "$setup") >&2
fi
"""


def _push_checkout(
    repository: Repository, source: Path, host: str, tip: tuple[str, str], *,
    debug: bool = False, extra_refspec: str = "", strict: bool = False,
    wrap_command: Optional[Callable[[list[str]], list[str]]] = None,
) -> int:
    branch, commit = tip
    object_format, shallow = git(
        source, "rev-parse", "--show-object-format", "--is-shallow-repository", capture=True,
    ).splitlines()
    arguments = [
        "bash", "-c", _RECEIVE_PACK, "repo-update",
        branch, object_format, repository.url, repository.setup, repository.fork,
        str(repository.parent_checkout or ""), str(int(strict)),
    ]
    receiver = shlex.join(wrap_command(arguments) if wrap_command else arguments)
    *transport, target, receiver = remote.ssh_arguments(host, receiver, tty=False)
    env = dict(os.environ, GIT_SSH_VARIANT="ssh")
    if strict:
        env["GIT_NO_LAZY_FETCH"] = "1"
        transport[1:1] = ["-oBatchMode=yes", "-oConnectTimeout=8", "-oServerAliveInterval=15", "-oServerAliveCountMax=3"]
    if debug:
        transport.append("-vvv")
        env["GIT_TRACE"] = "1"
    env["GIT_SSH_COMMAND"] = shlex.join(transport)
    hooks = ("--no-verify",) if strict else ()  # 不触发本机 Git LFS 上传
    options = (
        "--recurse-submodules=no", f"--receive-pack={receiver}", "--",
        f"{target}:{repository.path.as_posix()}",
    )
    refspec = f"{commit}:refs/heads/{branch}"
    pushes = [("--follow-tags", refspec)]
    if shallow == "true" and git(
        source, "for-each-ref", "--count=1", "--format=%(refname)", "refs/tags", capture=True,
    ):
        # Git 2.53.0 can drop later refs while registering shallow boundaries.
        pushes.insert(0, ("--no-follow-tags", refspec))
    if extra_refspec:
        pushes.append(("--no-follow-tags", extra_refspec))
    for tag_option, push_refspec in pushes:
        result = subprocess.run(
            git_command(source, "push", *hooks, tag_option, *options, push_refspec), env=env, check=False,
        )
        if result.returncode:
            return result.returncode
    return 0


def push_checkout(
    repository: Repository, source: Path, host: str, *,
    tip: Optional[tuple[str, str]] = None,
    debug: bool = False,
    wrap_command: Optional[Callable[[list[str]], list[str]]] = None,
) -> int:
    """Push one checkout, including through docker exec, without clobbering local edits."""
    return _push_checkout(
        repository, source, host, tip or _origin_tip(source, repository.branch),
        debug=debug, strict=True, wrap_command=wrap_command,
    )


def update_repositories(
    checkouts: Mapping[Repository, Path], host: Optional[str], *,
    pull_from_github: bool = False, debug: bool = False, require_ncat: bool = False,
    push_sources: Optional[Mapping[Repository, Path]] = None,
    before: Sequence[str] = (), after: Sequence[str] = (),
    push_refs: Optional[Callable[[Mapping[Repository, str]], Mapping[Repository, str]]] = None,
) -> int:
    """Update the selected checkouts in order, stopping on the first failure."""
    if host is None or pull_from_github:
        paths = {repo: repo.path for repo in checkouts} if host else checkouts
        return _pull_repositories(
            paths, host, before=before, after=after, debug=debug, require_ncat=require_ncat,
        )

    sources = {**checkouts, **(push_sources or {})}
    tips = {repo: _origin_tip(source, repo.branch) for repo, source in sources.items()}
    refs = push_refs({repo: tip[1] for repo, tip in tips.items()}) if push_refs else {}
    if before:
        status = _run_commands(before, host)
        if status:
            return status
    for repo, source in sources.items():
        status = _push_checkout(
            repo, source, host, tips[repo], debug=debug, extra_refspec=refs.get(repo, ""),
        )
        if status:
            return status
    return _run_commands(["repo_update_mode=push", *after], host) if after else 0
