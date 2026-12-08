#!/usr/bin/env python3
"""开发工具：仓库、Neovim 插件、工具同步与容器管理（Python 3.9+）。"""

import argparse
import sys
from pathlib import Path

DEVTOOLS_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(DEVTOOLS_DIR.parents[1]), str(DEVTOOLS_DIR)]
from ssh_common.command_errors import run_with_errors
from containers import interface as containers
from workflow import hints
import models


class HelpOnEmptyParser(argparse.ArgumentParser):
    """Show help only when an empty command has required arguments."""

    def parse_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]
        return super().parse_args(args, namespace)

    def _requires_arguments(self):
        return any(action.required for action in self._actions) or any(
            group.required for group in self._mutually_exclusive_groups
        )

    def parse_known_args(self, args=None, namespace=None):
        if args is not None and not args and self._requires_arguments():
            self.print_help()
            self.exit()
        return super().parse_known_args(args, namespace)


def build_parser() -> argparse.ArgumentParser:
    from workflow import binaries, update_git_repo, sync_all, checkhealth, images

    parser = HelpOnEmptyParser(prog="devtools", description=__doc__)
    parser.add_argument("--no-hints", action="store_true", help="不显示后续操作提示")
    commands = parser.add_subparsers(dest="command", required=True)
    binaries.register(commands)
    update_git_repo.register(commands)
    containers.register(commands)
    sync_all.register(commands)
    models.register(commands)
    checkhealth.register(commands)
    images.register(commands)
    return parser


def main() -> int:
    args = build_parser().parse_args()

    def execute():
        result = args.handler(args) or 0
        if result == 0:
            hints.show(args)
        return result

    return run_with_errors(execute, host=getattr(args, "host", None))


if __name__ == "__main__":
    sys.exit(main())
