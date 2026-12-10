"""Command-line entry points for experiment orchestration."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from .orchestration.deadline import parse_return_at
    from .orchestration.status import add_arguments as add_status_arguments

    commands = parser.add_subparsers(dest="experiment_action", required=True)
    run = commands.add_parser(
        "run", help="幂等准备并运行实验，可在占用 NPU 前暂停",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "AISBench 原生参数\n"
            "  用 --dry-run 查看计划中的 ais_bench 命令（--mode、--work-dir、--batch-size 等）。\n"
            "  实跑命令见实验目录中 <group>/<stage>.log 的首行。\n"
            "  在测评容器手动续跑 GPQA 时沿用原命令和 AIS_BENCH_DATASETS_CACHE，\n"
            "  用 --reuse TIMESTAMP 指定原 --work-dir 下的时间戳目录。"
        ),
    )
    options = run.add_argument_group("实验编排参数")
    source = options.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, metavar="FILE.pkl", help="部署清单，需要控制端 Pkl CLI（https://pkl-lang.org/）")
    source.add_argument("--runtime-dir", type=Path, metavar="DIR", help="继续已暂停的 runtime；本机工作区须干净且提交号匹配")
    options.add_argument("--group", help="仅处理指定的部署组")
    options.add_argument("--dry-run", action="store_true", help="打印执行计划，无需连接远端")
    mode = options.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读检查容器、镜像空间和 /mnt NFS")
    mode.add_argument("--npu-not-ready", action="store_true", help="完成幂等准备后暂停；之后用打印的 --runtime-dir 命令继续")
    serving = options.add_mutually_exclusive_group()
    serving.add_argument("--serve-only", action="store_true", help="跳过测评并运行服务直到停止")
    serving.add_argument("--startup-only", action="store_true", help="记录完整启动耗时后立即回收服务")
    selection = options.add_mutually_exclusive_group()
    selection.add_argument("--step", type=int, help="从第 N 条测评开始，性能档位整档重跑（编号见 --dry-run）")
    selection.add_argument("--stage", help="只跑指定测评，如 accuracy 或 perf-c64，编号见 --dry-run")
    options.add_argument("--reuse", type=Path, metavar="RUN_DIR", help="从旧实验复用 GPQA 预测，须同时指定 --group 和 --stage")
    options.add_argument("--return-at", type=parse_return_at, metavar="TIME",
                         help="归还时间（带时区的 ISO 8601），提前 6 分钟停测以归档和回收")
    options.add_argument("--allow-low-activity-processes", action="store_true",
                         help="允许目标卡可见进程合计≤4096 MiB且NPU利用率≤3%%；缺省拒绝任何占卡进程")
    run.set_defaults(command_parser=run)
    deadline = commands.add_parser("return-time", help="查询或在线调整正在运行的实验归还时间")
    deadline.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="实验目录（可通过 status -a 查询）")
    deadline.add_argument("--at", type=parse_return_at, metavar="TIME", help="新归还时间，省略则只查询")
    deadline.set_defaults(command_parser=deadline)
    status = commands.add_parser("status", help="查看实验状态、AISBench 进度和本地服务日志路径")
    add_status_arguments(status)
    status.set_defaults(command_parser=status)
    inspect = commands.add_parser("inspect", help="一次性打印环境、准备、部署和测评的关键命令")
    inputs = inspect.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config", type=Path, metavar="FILE.pkl", help="预览 Pkl 清单，需要 Pkl CLI")
    inputs.add_argument("--evidence", type=Path, metavar="DIR", help="读取实验目录的解析清单和证据，无需 Pkl CLI")
    inspect.add_argument("--probe", action="store_true", help="配合 --config，只读采集当前主机、NPU、镜像、网络和软件信息")
    inspect.add_argument("--group", action="append", help="筛选实验组，可重复指定")
    inspect.set_defaults(command_parser=inspect)


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.experiment_action == "inspect":
        from .inspection.cli import inspect_experiment

        return inspect_experiment(args)
    if args.experiment_action == "status":
        from .orchestration.status import execute as show_status

        return show_status(args, parser)
    if args.experiment_action == "return-time":
        from .orchestration.deadline import return_time

        return_time(args.run_dir, args.at)
        return 0
    from .orchestration.run import execute as run

    return run(args, parser)
