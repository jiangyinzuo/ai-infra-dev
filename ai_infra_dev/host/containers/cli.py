#!/usr/bin/env python3
"""Container command registration for the devtools CLI."""

from ai_infra_dev.common.config import REMOTE_USER

import argparse
import os
import sys
from contextlib import redirect_stdout
from .commands import create, delete, exec as container_exec_cmd, ls, recovery_and_start
from .core.remote import add_target_args
from ai_infra_dev.common.remote import add_host_argument, is_remote_host, is_wsl, run_remote_cli


def register(subparsers) -> None:
    parser = subparsers.add_parser("containers", help="容器管理")
    commands = parser.add_subparsers(dest="container_action", required=True)
    creator = commands.add_parser(
        "create",
        help="创建 root 容器，默认 bindfs 映射；容器名按配置自动计算（<user>-(no)bindfs-<镜像简写>-<hash>-v1）",
    )
    creator.add_argument(
        "--image", help="宿主机已有的镜像名、完整仓库地址或 ID。省略时交互选择"
    )
    creator.add_argument(
        "--no-bindfs",
        action="store_true",
        help="直接使用 Docker bind mount，无需 bindfs。新文件可能归宿主机 root 所有",
    )
    creator.add_argument(
        "--share", action="append", default=[], help="额外共享目录，可重复指定"
    )
    creator.add_argument("--test-home", help="以隔离目录代替真实 HOME")
    add_target_args(creator)
    creator.add_argument("--connection-host", help=argparse.SUPPRESS)
    creator.set_defaults(handler=execute, container_handler=create.execute)
    recovery = commands.add_parser("recover-and-start", help="恢复已有容器的托管 bindfs 映射并启动")
    recovery.add_argument("--name", required=True, help="已有容器的名称")
    add_host_argument(recovery)
    recovery.add_argument("--connection-host", help=argparse.SUPPRESS)
    recovery.set_defaults(handler=execute, container_handler=recovery_and_start.execute)
    remover = commands.add_parser("delete", help="删除容器或清理未引用映射")
    remover.add_argument("--name", help="容器名称；默认交互选择，无可管理容器时检查残留 bindfs 映射")
    mode = remover.add_mutually_exclusive_group()
    mode.add_argument(
        "--keep-bindfs", action="store_true", help="删除容器及匿名 volume，保留映射"
    )
    mode.add_argument(
        "--cleanup-bindfs", action="store_true",
        help="指定 --name 时删除容器并清理其未引用的托管映射；省略 --name 时仅清理未引用映射",
    )
    remover.add_argument(
        "--yes", action="store_true", help="跳过仅清理映射时的确认（--cleanup-bindfs 且省略 --name）"
    )
    add_host_argument(remover)
    remover.set_defaults(handler=execute, container_handler=delete.execute)
    listing = commands.add_parser(
        "ls", help=f"列出 {REMOTE_USER} 容器、镜像及 bindfs 映射，不作修改"
    )
    listing.add_argument(
        "--json", action="store_true", help="JSON 输出；命令日志写 stderr"
    )
    # SSH 执行远端命令时通常没有 TTY，按控制端的输出终端决定是否着色。
    listing.add_argument("--color", action=argparse.BooleanOptionalAction, help=argparse.SUPPRESS)
    add_host_argument(listing)
    listing.set_defaults(handler=execute, container_handler=ls.execute)
    executor = commands.add_parser(
        "exec",
        help="进入运行中的容器并透传当前宿主机代理（执行前打印完整 docker exec 命令）",
    )
    executor.add_argument(
        "--name",
        help=f"容器名称或 ID 前缀；省略时自动选择唯一的运行中 {REMOTE_USER} 容器或交互选择",
    )
    add_host_argument(executor)
    executor.add_argument(
        "exec_command",
        nargs=argparse.REMAINDER,
        metavar="COMMAND",
        help="容器内执行的命令，默认 bash（可选前置 --）",
    )
    executor.set_defaults(handler=execute, container_handler=container_exec_cmd.execute)


def execute(args: argparse.Namespace):
    if is_remote_host(args.host):
        options = ["containers", args.container_action]
        for key in ("name", "test_home"):
            value = getattr(args, key, None)
            if value is not None:
                options += ["--" + key.replace("_", "-"), value]
        for value in getattr(args, "share", []):
            options += ["--share", value]
        for key in (
            "no_bindfs",
            "keep_bindfs",
            "cleanup_bindfs",
            "yes",
            "json",
        ):
            if getattr(args, key, False):
                options.append("--" + key.replace("_", "-"))
        if args.container_action == "create":
            from .core.remote import dispatch_create

            if is_wsl():
                options += ["--connection-host", args.host]

            return dispatch_create(args, options[2:])
        if args.container_action == "recover-and-start":
            options += ["--connection-host", args.host]
        if args.container_action == "ls" and not args.json:
            tty = sys.stdout.isatty() if args.color is None else args.color
            options.append("--color" if tty and "NO_COLOR" not in os.environ else "--no-color")
        remote_tty = None
        if args.container_action == "exec":
            exec_command = list(getattr(args, "exec_command", ()))
            if exec_command and exec_command[0] == "--":
                exec_command = exec_command[1:]
            if exec_command:
                options += ["--", *exec_command]
            remote_tty = sys.stdin.isatty() and sys.stdout.isatty()
        with (
            redirect_stdout(sys.stderr)
            if getattr(args, "json", False)
            else redirect_stdout(sys.stdout)
        ):
            if remote_tty is None:
                return run_remote_cli(args.host, options)
            return run_remote_cli(args.host, options, tty=remote_tty)
    if is_wsl():
        raise ValueError("请通过 --host 指定服务器执行容器管理")
    return args.container_handler(args)
