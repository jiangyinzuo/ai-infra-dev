"""Command-line entry points for experiment orchestration."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..common.completers import ascend_worktrees, config_tree
from ..repo.worktree import worktree_name


def parse_groups(raw: str | Sequence[str] | None) -> list[str]:
    if raw is None:
        return []
    entries = [raw] if isinstance(raw, str) else list(raw)
    result: list[str] = []
    for entry in entries:
        for item in entry.split(","):
            name = item.strip()
            if not name:
                raise ValueError("--group 不能为空")
            if name not in result:
                result.append(name)
    return result


def add_deployment_arguments(parser) -> None:
    parser.add_argument("--worktree", type=worktree_name, metavar="NAME",
                        help="覆盖 Pkl 顶层及所有组的 vllm_ascend_worktree，填 code/vllm-ascend-workspace/ 下的目录名").completer = ascend_worktrees


def deployment_overrides(args: argparse.Namespace) -> dict[str, str]:
    value = getattr(args, "worktree", None)
    return {"worktree": value} if value is not None else {}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from .collector import add_arguments as add_collector_arguments
    from .orchestration.deadline import parse_return_at
    from .orchestration.status import add_arguments as add_status_arguments
    from .results_db import add_arguments as add_results_arguments

    commands = parser.add_subparsers(dest="experiment_action", required=True)
    run = commands.add_parser(
        "run",
        help="准备并运行实验（自动选镜像与容器名，可在占用 NPU 前暂停）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "镜像与容器名规则\n"
            "  省略 image_tag 时按 --worktree（或清单中的 vllm_ascend_worktree）硬约束自动选兼容 nightly（宿主机已有最少下载 > 最新）；\n"
            "  内置 P/D 清单不写死工作树，未传 --worktree 且未设 vllm_ascend_worktree 时须显式指定 image_tag。容器名按配置自动计算，不可自定义。\n"
            "\n"
            "AISBench 原生参数\n"
            "  用 experiment inspect --config FILE.pkl 查看自动选中的镜像、容器、宿主机检查结果、\n"
            "  测评编号（--step / --stage）及计划中的 ais_bench 命令。\n"
            "  实跑命令见实验目录中 <group>/<stage>.log 的首行。\n"
            "  在测评容器手动续跑 GPQA 时沿用原命令和 AIS_BENCH_DATASETS_CACHE，\n"
            "  用 --reuse TIMESTAMP 指定原 --work-dir 下的时间戳目录。"
        ),
    )
    options = run.add_argument_group("实验编排参数")
    source = options.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, metavar="FILE.pkl",
                        help="部署清单（内置入口见 ai_infra_dev/configs/experiment/manifests/，也支持自定义 .pkl；需要控制端 Pkl CLI：https://pkl-lang.org/）").completer = config_tree("ai_infra_dev/configs/experiment/manifests")
    source.add_argument("--runtime-dir", type=Path, metavar="DIR", help="继续已暂停的 runtime；本机工作区须干净且提交号匹配")
    add_deployment_arguments(options)
    options.add_argument("--group", action="append", help="仅处理指定的部署组，可重复或用逗号分隔以自由组合对比")
    options.add_argument("--npu-not-ready", action="store_true", help="完成幂等准备后暂停；之后用打印的 --runtime-dir 命令继续")
    serving = options.add_mutually_exclusive_group()
    serving.add_argument("--serve-only", action="store_true", help="跳过测评并运行服务直到停止")
    serving.add_argument("--startup-only", action="store_true", help="记录完整启动耗时后立即回收服务")
    selection = options.add_mutually_exclusive_group()
    selection.add_argument("--step", type=int, help="从第 N 条测评开始，性能档位整档重跑（编号见 experiment inspect）")
    selection.add_argument("--stage", help="只跑指定测评，如 accuracy 或 perf-c64（名称见 experiment inspect）")
    options.add_argument("--reuse", type=Path, metavar="RUN_DIR", help="从旧实验复用 GPQA 预测，须同时指定 --group 和 --stage")
    options.add_argument("--return-at", type=parse_return_at, metavar="TIME",
                         help="归还时间（带时区的 ISO 8601），提前 6 分钟停测以归档和回收")
    options.add_argument("--allow-low-activity-processes", action="store_true",
                         help="允许目标卡可见进程合计≤4096 MiB且NPU利用率≤3%%；缺省拒绝任何占卡进程")
    run.set_defaults(command_parser=run)
    deadline = commands.add_parser("return-time", help="查询或在线调整正在运行的实验归还时间")
    deadline.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="实验目录（可通过 experiment results 查询）")
    deadline.add_argument("--at", type=parse_return_at, metavar="TIME", help="新归还时间，省略则只查询")
    deadline.set_defaults(command_parser=deadline)
    attach = commands.add_parser("attach", help="重新只读跟随远端托管实验的实时日志（Ctrl-C 仅断开跟随）")
    attach.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="实验目录（可通过 experiment results 查询）")
    attach.add_argument("-n", "--lines", type=int, default=40,
                        help="重连时先显示最近 N 行历史日志（默认 40；0 表示从头完整输出）")
    attach.set_defaults(command_parser=attach)
    status = commands.add_parser("status", help="查看实验状态、AISBench 进度和本地服务日志路径")
    add_status_arguments(status)
    status.set_defaults(command_parser=status)
    collect = commands.add_parser(
        "collect",
        help="启动实时 Prometheus 指标采集与动态发现网关（仅采集运行中实验与 NPU）",
        epilog="同一个 Prometheus 状态目录使用一个常驻 collector；历史结果分析请用 experiment results。",
    )
    add_collector_arguments(collect)
    collect.set_defaults(command_parser=collect)
    results = commands.add_parser(
        "results",
        help="用本机 DuckDB 索引并查询历史实验结果（性能 / 精度 / 启动耗时 / SQL）",
        epilog="DuckDB 文件是本地实验目录的可重建派生索引；也可直接用 duckdb CLI 打开查询。",
    )
    add_results_arguments(results)
    results.set_defaults(command_parser=results)
    inspect = commands.add_parser(
        "inspect",
        help="跑前只读预检并输出实验摘要（镜像、目标容器、组配置差异、测评步骤）",
    )
    inspect.add_argument(
        "--config",
        required=True,
        type=Path,
        metavar="FILE.pkl",
        help="Pkl 部署清单（内置入口见 ai_infra_dev/configs/experiment/manifests/；连 SSH 只读预检，不可达时自动回退离线预览）",
    ).completer = config_tree("ai_infra_dev/configs/experiment/manifests")
    add_deployment_arguments(inspect)
    inspect.add_argument("--group", action="append", help="筛选实验组，可重复或用逗号分隔")
    inspect.set_defaults(command_parser=inspect)


def register(commands) -> None:
    experiment = commands.add_parser(
        "experiment",
        help="自动选镜像并准备运行实验；跑前核对摘要用 inspect --config",
        description=(
            "run 负责准备并执行实验（自动按 worktree 选镜像与计算容器名）；"
            + "inspect --config 连远端只读预检并输出精简实验摘要。"
            + "加载 .pkl 清单需要控制端 Pkl CLI（https://pkl-lang.org/）。"
        ),
    )
    add_arguments(experiment)
    experiment.set_defaults(handler=lambda args: execute(args, args.command_parser))


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.experiment_action == "inspect":
        from .inspection.cli import inspect_experiment

        return inspect_experiment(args)
    if args.experiment_action == "status":
        from .orchestration.status import execute as show_status

        return show_status(args, parser)
    if args.experiment_action == "collect":
        from .collector import execute as run_collector

        return run_collector(args, parser)
    if args.experiment_action == "results":
        from .results_db import execute as run_results

        return run_results(args, parser)
    if args.experiment_action == "return-time":
        from .orchestration.deadline import return_time

        return_time(args.run_dir, args.at)
        return 0
    if args.experiment_action == "attach":
        from .orchestration.remote_controller import attach_remote_controller

        return attach_remote_controller(args.run_dir, tail_lines=args.lines)
    from .orchestration.run import execute as run

    return run(args, parser)
