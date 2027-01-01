"""WSL 上依次更新仓库并安装远端运行期二进制（bindfs、socat）。"""

from argparse import Namespace
from ai_infra_dev.common.git_repositories import add_update_arguments
from ai_infra_dev.common.remote import is_remote_host, is_wsl
from ai_infra_dev.common.terminal import color
from ..repo import cli as repo
from . import binaries


def register(actions):
    parser = actions.add_parser(
        "sync-all", help="WSL 一键更新仓库并安装远端 bindfs 与 socat"
    )
    add_update_arguments(parser, required_host=True)
    parser.set_defaults(handler=execute, command_parser=parser)


def execute(args):
    if not is_wsl() or not is_remote_host(args.host):
        raise ValueError("sync-all 只能在 WSL 执行，且 --host 必须指定远程服务器")
    steps = [
        (
            "更新远程仓库",
            repo.execute_dev_env,
            Namespace(
                host=args.host,
                debug=False,
                pull_from_github=args.pull_from_github,
                with_vllm_ascend=True,
                command_parser=args.command_parser,
            ),
        ),
        (
            "安装远端 bindfs",
            lambda opts: binaries.install(opts.host, "bindfs"),
            Namespace(host=args.host),
        ),
        (
            "安装远端 socat",
            lambda opts: binaries.install(opts.host, "socat"),
            Namespace(host=args.host),
        ),
    ]
    total = len(steps)
    for index, (label, handler, options) in enumerate(steps, 1):
        print(color(f"[{index}/{total}] {label}", "1;35"), flush=True)
        result = handler(options) or 0
        if result:
            return result
    return 0
