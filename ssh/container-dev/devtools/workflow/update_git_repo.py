#!/usr/bin/env python3
"""Register the container development repository update command."""

from pathlib import Path

from ssh_common.git_command import git
from ssh_common.git_repositories import (
    AI_INFRA_DEV, ASCEND, VIMRC, add_update_arguments, push_checkout, shell_path, update_host, update_repositories,
)
from ssh_common.remote import REPO_ROOT, is_wsl


def register(subparsers):
    group = subparsers.add_parser("git-repo", help="开发 Git 仓库")
    actions = group.add_subparsers(dest="repo_action", required=True)
    parser = actions.add_parser(
        "update",
        description=(
            "更新 ~/ai-infra-dev 和 ~/vimrc。省略 --host 时在本机从 GitHub 拉取。"
            "指定远端时默认推送本机缓存的 origin 主线。首次初始化 vimrc 后运行 install/setup.sh。"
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
    scope.add_argument("--ai-infra-dev-only", action="store_true", help="仅同步 ai-infra-dev；经 SSH 推送本机已提交的 HEAD，不覆盖远端改动")
    parser.set_defaults(handler=execute, command_parser=parser)


def execute(args):
    host = update_host(args, args.command_parser)
    only = getattr(args, "ai_infra_dev_only", False)
    if only and host and not args.pull_from_github:
        commit = git(REPO_ROOT, "rev-parse", "--verify", "HEAD", capture=True)
        return push_checkout(AI_INFRA_DEV, REPO_ROOT, host, tip=("main", commit), debug=args.debug)
    repositories = (AI_INFRA_DEV,) if only else (AI_INFRA_DEV, VIMRC)
    if args.with_vllm_ascend:
        repositories = (*repositories, ASCEND)
    home = Path.home()
    # 自动准备只更新工具仓库；保护未跟踪文件，也不动 Vim 或 Ascend 主仓。
    checkout = shell_path(home / AI_INFRA_DEV.path if not host else AI_INFRA_DEV.path)
    before = [f"if [[ -e {checkout} || -L {checkout} ]]; then check_clean {checkout}; fi"] if only else []
    return update_repositories(
        {repo: home / repo.path for repo in repositories}, host,
        pull_from_github=args.pull_from_github, debug=args.debug,
        require_ncat=host is not None or not is_wsl(),
        before=before,
        push_sources={
            repo: REPO_ROOT / repo.path.relative_to(AI_INFRA_DEV.path)
            for repo in repositories if repo.path.is_relative_to(AI_INFRA_DEV.path)
        },
    )
