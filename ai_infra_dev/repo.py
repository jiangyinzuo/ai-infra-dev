#!/usr/bin/env python3
"""Register the container development repository update command."""

from pathlib import Path
from typing import Optional

from ai_infra_dev.common.git_command import git
from ai_infra_dev.common.git_repositories import (
    AI_INFRA_DEV, ASCEND, VIMRC, add_update_arguments, push_checkout, shell_path, update_host, update_repositories,
)
from ai_infra_dev.common.remote import REPO_ROOT, is_remote_host, is_wsl


def register(subparsers):
    group = subparsers.add_parser("repo", help="开发 Git 仓库同步与更新")
    actions = group.add_subparsers(dest="repo_action", required=True)
    parser = actions.add_parser(
        "infra",
        help="更新 ~/ai-infra-dev 和 ~/vimrc（可选一并更新 vLLM-Ascend）",
        description=(
            "更新 ~/ai-infra-dev 和 ~/vimrc。省略 --host 时在本机从 GitHub 拉取。"
            + "指定远端时默认推送本机缓存的 origin 主线。首次初始化 vimrc 后运行 install/setup.sh。"
        ),
    )
    add_update_arguments(parser)
    parser.add_argument(
        "--debug", action="store_true", help="启用 Git/SSH 调试日志"
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--with-vllm-ascend", action="store_true", help="一并更新 vLLM-Ascend 主线",
    )
    scope.add_argument(
        "--ai-infra-dev-only",
        action="store_true",
        help="仅同步 ai-infra-dev；经 SSH 推送本机已提交的 HEAD，不覆盖远端改动",
    )
    parser.set_defaults(handler=execute_infra, command_parser=parser)


def execute_infra(args):
    return update(
        update_host(args, args.command_parser),
        ai_infra_dev_only=getattr(args, "ai_infra_dev_only", False),
        pull_from_github=args.pull_from_github, debug=args.debug,
        with_vllm_ascend=args.with_vllm_ascend,
    )


def update(host: Optional[str] = None, *, ai_infra_dev_only=False, pull_from_github=False,
           debug=False, with_vllm_ascend=False) -> int:
    """Update the selected repositories, optionally pushing only committed ai-infra-dev HEAD."""
    host = host if is_remote_host(host) else None
    if ai_infra_dev_only and host and not pull_from_github:
        commit = git(REPO_ROOT, "rev-parse", "--verify", "HEAD", capture=True)
        return push_checkout(AI_INFRA_DEV, REPO_ROOT, host, tip=("main", commit), debug=debug)
    repositories = (AI_INFRA_DEV,) if ai_infra_dev_only else (AI_INFRA_DEV, VIMRC)
    if with_vllm_ascend:
        repositories = (*repositories, ASCEND)
    home = Path.home()
    # 自动准备只更新工具仓库；保护未跟踪文件，也不动 Vim 或 Ascend 主仓。
    checkout = shell_path(home / AI_INFRA_DEV.path if not host else AI_INFRA_DEV.path)
    before = [f"if [[ -e {checkout} || -L {checkout} ]]; then check_clean {checkout}; fi"] if ai_infra_dev_only else []
    return update_repositories(
        {repo: home / repo.path for repo in repositories}, host,
        pull_from_github=pull_from_github, debug=debug,
        require_ncat=host is not None or not is_wsl(),
        before=before,
        push_sources={
            repo: REPO_ROOT / repo.path.relative_to(AI_INFRA_DEV.path)
            for repo in repositories if repo.path.is_relative_to(AI_INFRA_DEV.path)
        },
    )
