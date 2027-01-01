"""AI Infra 统一开发 CLI：仓库同步、容器/镜像/模型管理、vLLM 服务与实验编排。"""

import argparse
import os
import sys

from . import hints
from .common.command_errors import run_with_errors
from .host import binaries, checkhealth, images, models, sync_all
from .host.containers import cli as containers
from .ops import bmc, proxy_test
from .ops.createuser import cli as createuser
from .ops.machine_info import cli as machine_info
from .ops.npu_top import cli as npu_top
from .repo import cli as repo

_PY311_SUBCOMMANDS = (
    ("experiment", "自动选镜像并准备运行实验；跑前检查与预览用 inspect --config（需要 Python >= 3.11）"),
    ("aisbench", "在当前环境运行 AISBench 或处理测评结果（需要 Python >= 3.11）"),
    ("vllm", "NVIDIA GPU vLLM 安装与单机服务（需要 Python >= 3.11）"),
    ("vllm-ascend", "Ascend NPU vLLM-Ascend 安装与单机服务（需要 Python >= 3.11）"),
    ("vllm-dev", "vLLM 开发检查工具安装（需要 Python >= 3.11）"),
)


class HelpOnEmptyParser(argparse.ArgumentParser):
    """Show help only when an empty command has required arguments."""

    def parse_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]
        parsed, extra = self.parse_known_args(args, namespace)
        if extra:
            if getattr(parsed, "accepts_extra_args", False):
                parsed.extra_args = extra
            else:
                self.error("unrecognized arguments: " + " ".join(extra))
        return parsed

    def _requires_arguments(self):
        return any(action.required for action in self._actions) or any(
            group.required for group in self._mutually_exclusive_groups
        )

    def parse_known_args(self, args=None, namespace=None):
        if (
            "_ARGCOMPLETE" not in os.environ
            and args is not None
            and not args
            and self._requires_arguments()
        ):
            self.print_help()
            self.exit()
        return super().parse_known_args(args, namespace)


def _require_py311(args):
    raise ValueError(f"{args.command} 要求 Python >= 3.11")


def build_parser() -> argparse.ArgumentParser:
    parser = HelpOnEmptyParser(
        prog="ai-infra-dev",
        description=__doc__,
        epilog="宿主机命令兼容 Python 3.9+；experiment/aisbench/vllm* 要求 Python >= 3.11。"
        + "experiment 清单依赖 Pkl CLI (https://pkl-lang.org/)。",
    )
    parser.add_argument("--no-hints", action="store_true", help="不显示后续操作提示")
    commands = parser.add_subparsers(dest="command", required=True)
    repo.register(commands)
    binaries.register(commands)
    containers.register(commands)
    sync_all.register(commands)
    models.register(commands)
    checkhealth.register(commands)
    images.register(commands)
    proxy_test.register(commands)
    bmc.register(commands)
    npu_top.register(commands)
    machine_info.register(commands)
    createuser.register(commands)
    if sys.version_info >= (3, 11):
        from .aisbench import cli as aisbench_cli
        from .dev import cli as dev_cli
        from .experiment import cli as experiment_cli

        experiment_cli.register(commands)
        aisbench_cli.register(commands)
        dev_cli.register(commands)
    else:
        for name, help_text in _PY311_SUBCOMMANDS:
            stub = commands.add_parser(name, help=help_text)
            stub.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
            stub.set_defaults(handler=_require_py311)
    return parser


def main(argv=None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv[:2] == ["aisbench", "--"]:
        os.execvp("ais_bench", ["ais_bench", *raw_argv[2:]])
    parser = build_parser()
    if "_ARGCOMPLETE" in os.environ:
        try:
            import argcomplete
        except ImportError:
            pass
        else:
            from .common.completers import validator

            argcomplete.autocomplete(
                parser,
                always_complete_options=True,
                validator=validator,
            )
    args = parser.parse_args(raw_argv if argv is not None else None)

    def execute():
        result = args.handler(args) or 0
        if result == 0:
            hints.show(args)
        return result

    return run_with_errors(execute, host=getattr(args, "host", None))
