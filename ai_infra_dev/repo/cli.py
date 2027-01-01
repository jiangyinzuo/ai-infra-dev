"""Unified `repo` subcommand: update infra, vLLM/Ascend checkouts, and sync worktrees (Python 3.9+)."""

from functools import partial
from pathlib import Path
import re
from typing import Optional

from ..common.completers import ascend_worktrees
from ..common.container_command import container_exec
from ..common.dependency import DependencyWhenExecuteOnRemote as RemoteDependency
from ..common.git_command import git
from ..common.git_repositories import (
    AI_INFRA_DEV,
    ASCEND,
    VIMRC,
    add_update_arguments,
    push_checkout,
    shell_path,
    update_host,
    update_repositories,
)
from ..common.remote import REPO_ROOT, add_host_argument, is_remote_host, is_wsl
from .vllm import update as update_dev_repos
from .worktree import sync_worktree, worktree_name


def register(subparsers):
    group = subparsers.add_parser("repo-update", help="开发 Git 仓库同步与更新")
    actions = group.add_subparsers(dest="repo_action", required=True)

    dev_env = actions.add_parser(
        "dev-env",
        help="更新 ~/ai-infra-dev 和 ~/vimrc（可选一并更新 vLLM-Ascend）",
        description=(
            "更新 ~/ai-infra-dev 和 ~/vimrc。省略 --host 时在本机从 GitHub 拉取。"
            + "指定远端时默认推送本机缓存的 origin 主线。首次初始化 vimrc 后运行 install/setup.sh。"
        ),
    )
    add_update_arguments(dev_env)
    dev_env.add_argument("--debug", action="store_true", help="启用 Git/SSH 调试日志")
    scope = dev_env.add_mutually_exclusive_group()
    scope.add_argument(
        "--with-vllm-ascend", action="store_true", help="一并更新 vLLM-Ascend 主线"
    )
    scope.add_argument(
        "--ai-infra-dev-only",
        action="store_true",
        help="仅同步 ai-infra-dev；经 SSH 推送本机已提交的 HEAD，不覆盖远端改动",
    )
    dev_env.set_defaults(handler=execute_dev_env, command_parser=dev_env)

    for name, summary in (
        ("vllm-all", "更新 vLLM/Ascend 主线、对齐 Ascend 所需的 vLLM worktree 并更新 nightly-image 分支"),
        ("vllm-ascend", "更新 vLLM-Ascend 主线"),
    ):
        target = actions.add_parser(name, help=summary, description=summary)
        add_update_arguments(target)
        target.set_defaults(
            handler=execute_dev_repo, repo_target=name, command_parser=target
        )

    worktree = RemoteDependency.REMOTE_HAS_VLLM_ASCEND.add_parser(
        actions,
        "vllm-ascend-worktree",
        summary="离线同步本地 vLLM-Ascend 工作树到远端同名目录",
        description="通过 SSH 同步工作树到远端同名目录。目标已存在时，默认拒绝覆盖。",
    )
    add_host_argument(worktree, required=True, multiple=True)
    worktree.add_argument(
        "--worktree",
        required=True,
        type=worktree_name,
        metavar="NAME",
        help="code/vllm-ascend-workspace/ 下的本地工作树目录名",
    ).completer = ascend_worktrees
    overwrite = worktree.add_mutually_exclusive_group()
    overwrite.add_argument(
        "--replace-head",
        nargs=2,
        metavar=("REMOTE_SHA", "LOCAL_SHA"),
        help="显式覆盖单台远端的已有工作树；要求两端 HEAD 匹配给定 SHA，先备份远端旧 HEAD，仅同步已提交源码",
    )
    overwrite.add_argument(
        "--force",
        action="store_true",
        help="两端 HEAD 不同时显示各自最近 5 条提交，确认后备份远端旧 HEAD 并同步本机已提交源码",
    )
    worktree.add_argument("--container", help="配合 --force 或 --replace-head，指定远端容器")
    worktree.add_argument(
        "--remote-home",
        type=Path,
        help="配合 --force 或 --replace-head，指定远端 HOME 绝对路径",
    )
    worktree.set_defaults(handler=execute_worktree, command_parser=worktree)


def execute_dev_env(args):
    return update(
        update_host(args, args.command_parser),
        ai_infra_dev_only=getattr(args, "ai_infra_dev_only", False),
        pull_from_github=args.pull_from_github,
        debug=args.debug,
        with_vllm_ascend=args.with_vllm_ascend,
    )


def _code_dir() -> Path:
    return REPO_ROOT / "code"


def execute_dev_repo(args):
    host = update_host(args, args.command_parser)
    return update_dev_repos(
        _code_dir(), args.repo_target, host, args.pull_from_github
    )


def execute_worktree(args):
    parser = args.command_parser
    if not all(map(is_remote_host, args.host)):
        parser.error("--host 必须指定远程 SSH Host")
    if args.replace_head is not None:
        if len(args.host) != 1:
            parser.error("--replace-head 只允许指定一台 --host")
        if not all(
            re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha)
            for sha in args.replace_head
        ):
            parser.error("--replace-head 需要远端和本机的完整 Git SHA")
    if not (args.force or args.replace_head) and (
        args.container is not None or args.remote_home is not None
    ):
        parser.error("--container 和 --remote-home 仅用于 --force 或 --replace-head")
    if args.container is not None and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.container
    ):
        parser.error("--container 必须为容器名称或 ID")
    if args.remote_home is not None and not args.remote_home.is_absolute():
        parser.error("--remote-home 必须为绝对路径")
    old, new = args.replace_head or (None, None)
    return sync_worktree(
        _code_dir(),
        args.worktree,
        args.host,
        args.remote_dependencies,
        remote_main=(
            args.remote_home / ASCEND.path
            if args.remote_home is not None
            else ASCEND.path
        ),
        wrap_command=(
            partial(container_exec, args.container, attach_stdin=True)
            if args.container
            else None
        ),
        tracked_only=args.replace_head is not None,
        expected_remote=old,
        replacement_commit=new,
        force=args.force,
    )


def update(
    host: Optional[str] = None,
    *,
    ai_infra_dev_only=False,
    pull_from_github=False,
    debug=False,
    with_vllm_ascend=False,
) -> int:
    """Update the selected repositories, optionally pushing only committed ai-infra-dev HEAD."""
    host = host if is_remote_host(host) else None
    if ai_infra_dev_only and host and not pull_from_github:
        commit = git(REPO_ROOT, "rev-parse", "--verify", "HEAD", capture=True)
        return push_checkout(
            AI_INFRA_DEV, REPO_ROOT, host, tip=("main", commit), debug=debug
        )
    repositories = (AI_INFRA_DEV,) if ai_infra_dev_only else (AI_INFRA_DEV, VIMRC)
    if with_vllm_ascend:
        repositories = (*repositories, ASCEND)
    home = Path.home()
    # 自动准备只更新工具仓库；保护未跟踪文件，也不动 Vim 或 Ascend 主仓。
    checkout = shell_path(home / AI_INFRA_DEV.path if not host else AI_INFRA_DEV.path)
    before = (
        [f"if [[ -e {checkout} || -L {checkout} ]]; then check_clean {checkout}; fi"]
        if ai_infra_dev_only
        else []
    )
    return update_repositories(
        {repo: home / repo.path for repo in repositories},
        host,
        pull_from_github=pull_from_github,
        debug=debug,
        require_ncat=host is not None or not is_wsl(),
        before=before,
        push_sources={
            repo: REPO_ROOT / repo.path.relative_to(AI_INFRA_DEV.path)
            for repo in repositories
            if repo.path.is_relative_to(AI_INFRA_DEV.path)
        },
    )
