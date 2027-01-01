"""Register Python 3.11+ development, experiment, and AISBench subcommands."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from ..aisbench import prepare as aisbench_prepare
from ..aisbench import run as aisbench_run
from ..aisbench import summary as aisbench_summary
from ..common.container import is_container
from ..common.container_command import container_exec
from ..common.dependency import DependencyWhenExecuteOnRemote as RemoteDependency
from ..common.remote import REPO_ROOT, checked_command, host_alias, is_wsl, ssh_command
from ..experiment import cli as experiment_cli

INSTALL_REMOTE_DEPENDENCIES = {
    "vllm": RemoteDependency.CAN_NOT_EXECUTE_ON_REMOTE,
    "vllm-ascend": RemoteDependency.REMOTE_HAS_AI_INFRA_DEV,
    "vllm-dev": (
        RemoteDependency.REMOTE_HAS_AI_INFRA_DEV
        | RemoteDependency.REMOTE_HAS_INTERNET
        | RemoteDependency.REMOTE_NEED_PIP_INSTALL_DEPENDENCIES
    ),
}


def register(commands) -> None:
    experiment = commands.add_parser(
        "experiment",
        help="自动选镜像并准备运行实验；跑前检查与预览用 inspect --config",
        description=(
            "run 负责准备并执行实验（自动按 worktree 选镜像与计算容器名）；"
            + "inspect --config 连远端只读预检并输出完整计划，inspect --evidence 离线查看归档证据。"
            + "加载 .pkl 清单需要控制端 Pkl CLI（https://pkl-lang.org/）。"
        ),
    )
    experiment_cli.add_arguments(experiment)
    experiment.set_defaults(handler=execute_experiment)

    aisbench_parser = commands.add_parser(
        "aisbench",
        help="在当前环境运行 AISBench 或处理测评结果",
        description="在当前环境运行 AISBench 或处理测评结果。run 和原生参数透传支持请求远程推理端点。",
        epilog="原生参数直接透传给当前环境的 ais_bench：aisbench -- <AISBench 参数>，例如 aisbench -- --help",
    )
    actions = aisbench_parser.add_subparsers(dest="action", required=True)
    for name, helper, help_text in (
        ("prepare", aisbench_prepare, "在当前环境使用指定准备器生成 AISBench 数据"),
        ("run", aisbench_run, "在当前环境启动 AISBench，测评现有推理端点并生成性能汇总"),
        ("summary", aisbench_summary, "在当前环境从本地原始结果生成性能汇总"),
    ):
        action = actions.add_parser(name, help=help_text, description=help_text)
        helper.add_arguments(action)
        action.set_defaults(
            command_parser=action,
            aisbench_execute=helper.execute,
            handler=execute_aisbench,
        )

    for resource, summary in (
        ("vllm", "NVIDIA GPU vLLM 安装与单机服务"),
        ("vllm-ascend", "Ascend NPU vLLM-Ascend 安装与单机服务"),
        ("vllm-dev", "vLLM 开发检查工具安装（Pyrefly/Pylint）"),
    ):
        group = commands.add_parser(
            resource,
            help=summary,
            description=(
                "开发工具：Pyrefly（Python 类型检查）、Pylint（Python 静态检查）。"
                if resource == "vllm-dev"
                else summary
            ),
        )
        actions = group.add_subparsers(dest="action", required=True)
        install_dependencies = INSTALL_REMOTE_DEPENDENCIES[resource]
        install = install_dependencies.add_parser(
            actions,
            "install",
            summary=(
                "查找已发布 CUDA wheel 并执行 uv pip install -e ."
                if resource == "vllm"
                else "安装 " + resource
            ),
            epilog=(
                "未指定 --worktree 且默认源码目录不存在时，会从指定 Git URL 克隆源码。"
                + "离线执行请指定已有源码。--compile-ops 自动复用镜像中匹配的 Catlass 与 CMake 第三方依赖缓存。"
                if resource == "vllm-ascend"
                else None
            ),
        )
        if resource != "vllm-dev":
            install.add_argument(
                "--worktree",
                metavar="PATH",
                help="已有源码工作目录，默认使用对应 workspace 的 checkout",
            )
        if install_dependencies.can_execute_on_remote:
            install.add_argument(
                "--host", type=host_alias, help="WSL 远程服务器 SSH Host 别名"
            )
            install.add_argument("--container", help="远程容器名称或 ID")
            install.add_argument(
                "--no-hints",
                action="store_true",
                default=argparse.SUPPRESS,
                help=argparse.SUPPRESS,
            )
            if resource == "vllm-ascend":
                install.add_argument(
                    "--compile-ops", action="store_true", help="编译算子（首次安装时使用）"
                )
                install.add_argument(
                    "--remove-csrc-build",
                    action="store_true",
                    help="安装前删除 csrc/build，清除跨 Python/镜像复用的构建配置",
                )
        install.set_defaults(
            resource=resource, handler=execute_dev, command_parser=install
        )

        if resource != "vllm-dev":
            serve = RemoteDependency.REMOTE_HAS_AI_INFRA_DEV.add_parser(
                actions,
                "serve",
                summary="后台启动 GPU 服务" if resource == "vllm" else "后台启动 NPU 服务",
                epilog="启动使用未缓存的远程模型时，还需访问模型源。",
            )
            serve.add_argument(
                "serve_action",
                nargs="?",
                choices=["stop", "status", "show-log"],
                help="show-log：tmux 多窗口跟随日志，每个窗口最多 2 个日志",
            )
            serve.add_argument("--host", type=host_alias)
            serve.add_argument("--container")
            serve.add_argument(
                "--model", help="本地模型目录；省略时使用配置默认模型或交互选择"
            )
            source = serve.add_mutually_exclusive_group()
            source.add_argument(
                "--config",
                type=Path,
                metavar="FILE.pkl",
                help="启动或管理服务的 Pkl 配方；runtime_dir 在配方中指定，发起端需要 Pkl CLI（https://pkl-lang.org/）",
            )
            source.add_argument(
                "--rendered-config", type=json.loads, help=argparse.SUPPRESS
            )
            serve.add_argument(
                "--devices",
                help=(
                    ("GPU index/UUID" if resource == "vllm" else "NPU 全局 ID")
                    + "，逗号分隔；auto 按配方卡数选择空闲设备。省略时使用配方 devices（卡数或 ID 列表），都省略则交互选卡。本机 P/D 按顺序先分给 P 再分给 D"
                ),
            )
            serve.add_argument(
                "--no-hints",
                action="store_true",
                default=argparse.SUPPRESS,
                help=argparse.SUPPRESS,
            )
            serve.add_argument(
                "--print-log", action="store_true", help=argparse.SUPPRESS
            )
            serve.set_defaults(
                resource=resource, handler=execute_dev, command_parser=serve
            )


def execute_experiment(args: argparse.Namespace) -> int:
    return experiment_cli.execute(args, args.command_parser)


def execute_aisbench(args: argparse.Namespace) -> int:
    return args.aisbench_execute(args, args.command_parser)


def execute_dev(args: argparse.Namespace) -> int:
    parser = args.command_parser
    validate_serve(args, parser)
    dependencies = args.remote_dependencies
    if dependencies.can_execute_on_remote:
        if is_wsl():
            return execute_remote(args, parser)
        if args.host or args.container:
            parser.error("--host 和 --container 仅用于 WSL 远程调用")
    if args.action == "serve":
        from . import serve

        return serve.execute(args)
    if args.action == "install":
        if args.resource == "vllm":
            return install_gpu(args.worktree)
        validate_container_install()
        if args.resource == "vllm-dev":
            return install_vllm_dev()
        return install_ascend(args)
    parser.error("不支持的命令组合")


def validate_serve(args, parser):
    if (
        args.action == "serve"
        and args.serve_action is None
        and args.config is None
        and args.rendered_config is None
        and not args.print_log
    ):
        parser.error("启动服务必须指定 --config FILE.pkl")


def remote_command(args):
    # 本项目容器共享宿主机 HOME；在容器内展开 HOME，且用 login shell 加载工具环境。
    command = 'exec python3 "$HOME"/ai-infra-dev'
    command += " " + shlex.join([args.resource, args.action])
    command += " --no-hints"
    if getattr(args, "compile_ops", False):
        command += " --compile-ops"
    if getattr(args, "remove_csrc_build", False):
        command += " --remove-csrc-build"
    worktree = getattr(args, "worktree", None)
    if worktree is not None:
        command += " " + shlex.quote("--worktree=" + worktree)
    if args.action == "serve":
        if args.serve_action:
            command += " " + args.serve_action
        for key in ("model", "devices"):
            if getattr(args, key):
                command += " " + shlex.join(["--" + key, getattr(args, key)])
        if args.print_log:
            command += " --print-log"
        if args.config is not None:
            from .serve_config import read_recipe

            # 保留 SSH 的交互终端用于选模型、选卡。远端只接收已求值的数据。
            recipe = read_recipe(args.config)
            command += " " + shlex.join(["--rendered-config", json.dumps(vars(recipe))])
    return command


def execute_remote(args, parser):
    if not args.host or not args.container:
        parser.error("WSL 调用必须同时指定 --host 和 --container")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.container):
        parser.error("--container 必须为容器名称或 ID")
    interactive = args.resource != "vllm-dev"
    entrypoint = remote_command(args)
    remote = shlex.join(
        container_exec(
            args.container,
            ["bash", "-lc", entrypoint],
            interactive=interactive,
            forward_proxy=args.action == "install",
        )
    )
    command = args.remote_dependencies.prepare_command(args.host, remote, checked_command)
    result = ssh_command(args.host, command, interactive=interactive)
    if (
        result == 0
        and args.action == "serve"
        and args.serve_action is None
        and not args.print_log
    ):
        from .log_view import attach

        attach(args, entrypoint + " --print-log")
    return result


def _code_dir() -> Path:
    return REPO_ROOT / "code"


def install_gpu(worktree):
    from .precompiled import find_vllm_precompiled_commit

    if worktree is None:
        project = _code_dir() / "vllm-workspace/vllm"
    else:
        project = Path(worktree).expanduser().resolve()
        if not project.is_dir():
            raise ValueError("未找到 vLLM 工作目录：" + str(project))
    environment = dict(os.environ, **find_vllm_precompiled_commit())
    command = ["uv", "pip", "install", "-e", "."]
    print("工作目录：" + str(project), flush=True)
    print(
        shlex.join(
            [
                f"{key}={environment[key]}"
                for key in (
                    "VLLM_USE_PRECOMPILED",
                    "VLLM_PRECOMPILED_WHEEL_COMMIT",
                    "VLLM_PRECOMPILED_WHEEL_VARIANT",
                )
                if key in environment
            ]
        )
        + " "
        + shlex.join(command),
        flush=True,
    )
    return subprocess.run(command, cwd=project, env=environment, check=False).returncode


def validate_container_install():
    if not is_container():
        raise ValueError(
            "禁止在宿主机编译；请在容器内执行，或从 WSL 指定 --host 和 --container"
        )
    if (
        os.environ.get("VIRTUAL_ENV")
        or os.environ.get("CONDA_PREFIX")
        or sys.prefix != sys.base_prefix
    ):
        raise ValueError("禁止在虚拟环境内构建；请使用容器自带的 pip")


def install_vllm_dev():
    requirements = Path(__file__).resolve().parent / "requirements-dev.txt"
    command = ["pip", "install", "-r", str(requirements)]
    print(shlex.join(command), flush=True)
    return subprocess.run(command, check=False).returncode


def install_ascend(args):
    project = _code_dir() / "vllm-ascend-workspace/vllm-ascend"
    if args.worktree is not None:
        project = Path(args.worktree).expanduser().resolve()
    elif not project.exists() and not project.is_symlink():
        url = (
            input(
                "vllm-ascend 仓库 URL [git@github.com:vllm-project/vllm-ascend.git]："
            ).strip()
            or "git@github.com:vllm-project/vllm-ascend.git"
        )
        branch = input("分支名 [main]：").strip() or "main"
        clone = [
            "git",
            "clone",
            "--depth=1000",
            "--branch",
            branch,
            "--",
            url,
            str(project),
        ]
        print(shlex.join(clone), flush=True)
        result = subprocess.run(clone, check=False)
        if result.returncode:
            return result.returncode
    if (
        not (project / "pyproject.toml").is_file()
        and not (project / "setup.py").is_file()
    ):
        raise ValueError("未找到 vllm-ascend 项目：" + str(project))
    if args.compile_ops:
        from .ascend_build import prepare_build_dependencies

        prepare_build_dependencies(project)
    if args.remove_csrc_build:
        # 不同镜像的 Python/ninja 路径可能不同；仅显式要求时清理共享源码的构建目录。
        cleanup = ["rm", "-rf", "--", str(project / "csrc/build")]
        print(shlex.join(cleanup), flush=True)
        subprocess.run(cleanup, check=True)
    environment = dict(
        os.environ,
        VLLM_TARGET_DEVICE="empty",
        COMPILE_CUSTOM_KERNELS="1" if args.compile_ops else "0",
    )
    command = ["pip", "install", "-v", "-e", ".", "--no-deps", "--no-build-isolation"]
    print("工作目录：" + str(project), flush=True)
    print(
        "VLLM_TARGET_DEVICE=empty COMPILE_CUSTOM_KERNELS="
        + environment["COMPILE_CUSTOM_KERNELS"]
        + " "
        + shlex.join(command),
        flush=True,
    )
    return subprocess.run(command, cwd=project, env=environment, check=False).returncode
