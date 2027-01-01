"""Register `aisbench` subcommands (Python >= 3.11)."""

from __future__ import annotations

import argparse

from . import prepare, run, summary


def register(commands) -> None:
    parser = commands.add_parser(
        "aisbench",
        help="在当前环境运行 AISBench 或处理测评结果",
        description="在当前环境运行 AISBench 或处理测评结果。run 和原生参数透传支持请求远程推理端点。",
        epilog="原生参数直接透传给当前环境的 ais_bench：aisbench -- <AISBench 参数>，例如 aisbench -- --help",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    for name, helper, help_text in (
        ("prepare", prepare, "在当前环境使用指定准备器生成 AISBench 数据"),
        ("run", run, "在当前环境启动 AISBench，测评现有推理端点并生成性能汇总"),
        ("summary", summary, "在当前环境从本地原始结果生成性能汇总"),
    ):
        action = actions.add_parser(name, help=help_text, description=help_text)
        helper.add_arguments(action)
        action.set_defaults(
            command_parser=action,
            aisbench_execute=helper.execute,
            handler=_execute,
        )


def _execute(args: argparse.Namespace) -> int:
    return args.aisbench_execute(args, args.command_parser)
