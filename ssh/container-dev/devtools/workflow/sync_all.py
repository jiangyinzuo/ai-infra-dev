"""WSL 上依次更新仓库、下载、同步、解压。"""

from argparse import Namespace
from ssh_common.arguments import add_jobs_argument
from ssh_common.git_repositories import add_update_arguments
from ssh_common.remote import is_wsl, is_remote_host
from ssh_common.terminal import color
from . import binaries, update_git_repo, sync


def register(actions):
    parser = actions.add_parser("sync-all", help="WSL 一键更新仓库、下载、同步、解压")
    add_update_arguments(parser, required_host=True)
    add_jobs_argument(parser)
    parser.add_argument(
        "--prune", action="store_true", help="清理本地和远端的旧工具归档"
    )
    parser.set_defaults(handler=execute, command_parser=parser)


def execute(args):
    if not is_wsl() or not is_remote_host(args.host):
        raise ValueError("sync-all 只能在 WSL 执行，且 --host 必须指定远程服务器")
    steps = [
        (
            "更新远程仓库",
            update_git_repo.execute,
            Namespace(
                host=args.host, debug=False, pull_from_github=args.pull_from_github,
                with_vllm_ascend=False, command_parser=args.command_parser,
            ),
        ),
    ]
    machine_info_path = sync.SSH_DIR / "machine-info/machines-output.csv"
    steps += [
        (
            "下载至本地 WSL",
            binaries.execute,
            Namespace(
                host=None,
                binaries_action="download",
                jobs=args.jobs,
                lock=None,
                repos=None,
                output=None,
                prune=args.prune,
                command_parser=args.command_parser,
            ),
        ),
        (
            f"同步资源（依赖 {machine_info_path}）",
            sync.execute,
            Namespace(host=[args.host], apply=True, prune=args.prune),
        ),
        (
            "远程解压",
            binaries.execute,
            Namespace(
                host=args.host,
                binaries_action="extract",
                jobs=args.jobs,
                output=None,
                command_parser=args.command_parser,
            ),
        ),
    ]
    total = 4
    for index, (label, handler, options) in enumerate(steps, 1):
        print(color(f"[{index}/{total}] {label}", "1;35"), flush=True)
        result = handler(options) or 0
        if result:
            return result
    return 0
