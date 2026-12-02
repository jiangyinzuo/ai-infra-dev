#!/usr/bin/env python3
"""Register the container development repository update command."""

from pathlib import Path

from ssh_common.git_repositories import (
    AI_INFRA_DEV, ASCEND, VIMRC, add_update_arguments, update_host, update_repositories,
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
    parser.add_argument(
        "--with-vllm-ascend", action="store_true", help="一并更新 vLLM-Ascend 主线",
    )
    parser.set_defaults(handler=execute, command_parser=parser)


def execute(args):
    host = update_host(args, args.command_parser)
    repositories = (AI_INFRA_DEV, VIMRC, ASCEND) if args.with_vllm_ascend else (AI_INFRA_DEV, VIMRC)
    home = Path.home()
    return update_repositories(
        {repo: home / repo.path for repo in repositories}, host,
        pull_from_github=args.pull_from_github, debug=args.debug,
        require_ncat=host is not None or not is_wsl(),
        push_sources={
            repo: REPO_ROOT / repo.path.relative_to(AI_INFRA_DEV.path)
            for repo in repositories if repo.path.is_relative_to(AI_INFRA_DEV.path)
        },
    )
