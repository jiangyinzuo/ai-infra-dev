"""Prepare experiment snapshots, supervise deployments and run optional measurements."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from ..topology import backend_roles, client_role

ROOT = Path(__file__).resolve().parents[1]


def _script(path: str, *args: str | Path, root: Path = ROOT) -> list[str]:
    return [sys.executable, "-EP", "-B", str(root / path), *map(str, args)]


def _run_source() -> dict:
    from ssh_common.remote import REPO_ROOT

    from .snapshot import NPU_SUMMARY

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True, timeout=10).strip()

    return {
        "ai_infra_dev_commit": git("rev-parse", "--verify", "HEAD"),
        "experiment_files_dirty": bool(git("status", "--porcelain", "--", "code/dev", "ssh/ssh2", "ssh/ssh_common", NPU_SUMMARY)),
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from .deadline import parse_return_at
    from .status import add_arguments as add_status_arguments

    commands = parser.add_subparsers(dest="experiment_action", required=True)
    run = commands.add_parser(
        "run",
        help="启动实验服务，可按阶段执行测评或只记录启动耗时",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "AISBench 原生参数\n"
            "  用 --dry-run 查看计划中的 ais_bench 命令（--mode、--work-dir、--batch-size 等）。\n"
            "  实跑命令见本地结果目录中 <stage>.log 的首行。\n"
            "  在 Decode 容器手动续跑 GPQA 时，沿用原 ais_bench 命令和 AIS_BENCH_DATASETS_CACHE，\n"
            "  用 --reuse TIMESTAMP 指定原 --work-dir 下的时间戳目录。"
        ),
    )
    prepare = commands.add_parser(
        "prepare", help="同步源码、固化实验目录并安装隔离 runtime",
        description="控制端需要 Pkl CLI（https://pkl-lang.org/）。"
        "准备容器、同步并冻结工作区，检查所选测评输入和模型 runtime。"
        "测评数据可用 aisbench prepare 单独生成。按需补建 Ascend 扩展，不全量编译算子，不传输模型权重。",
    )
    run_options = run.add_argument_group("实验编排参数")
    for command, options in ((run, run_options), (prepare, prepare)):
        options.add_argument("--config", type=Path, metavar="FILE.pkl",
                             help="Pkl 部署清单" if command is prepare else "仅供 --dry-run 的部署清单（需要 Pkl CLI）")
        options.add_argument("--group", help="仅处理指定的部署组")
        options.add_argument("--output", type=Path,
                             help="新建的实验准备目录" if command is prepare else "本地测评结果目录（新目录或空目录）")
        options.add_argument("--dry-run", action="store_true", help="打印执行计划，无需连接远端")
        lifecycle = options if command is prepare else options.add_mutually_exclusive_group()
        lifecycle.add_argument("--serve-only", action="store_true",
                               help="跳过测评，run 记录 startup.json 并保持服务直到停止")
        if command is run:
            lifecycle.add_argument("--startup-only", action="store_true",
                                   help="只测启动耗时，全组健康就绪后写入 startup.json 并立即回收服务")
        command.set_defaults(command_parser=command)
    run_options.add_argument("--prepared", type=Path, metavar="DIR", help="prepare 生成的就绪目录，不需要 Pkl CLI")
    selection = run_options.add_mutually_exclusive_group()
    selection.add_argument("--step", type=int, help="从第 N 条测评开始，性能档位整档重跑（编号见 --dry-run）")
    selection.add_argument("--stage", help="只跑指定测评，如 accuracy 或 perf-c64，编号见 --dry-run")
    run_options.add_argument("--reuse", type=Path, metavar="RUN_DIR",
                             help="从旧实验复用选定 GPQA 阶段的预测，须同时指定 --group 和 --stage")
    run_options.add_argument("--return-at", type=parse_return_at, metavar="TIME",
                             help="归还时间（带时区的 ISO 8601），提前 6 分钟停测以归档和回收")
    run_options.add_argument(
        "--allow-low-activity-processes", action="store_true",
        help="允许目标卡可见进程合计≤4096 MiB且NPU利用率≤3%%；缺省拒绝任何占卡进程",
    )
    deadline = commands.add_parser("return-time", help="查询或在线调整正在运行的实验归还时间")
    deadline.add_argument("--output", required=True, type=Path, metavar="RUN_DIR", help="run --output 指定的结果目录")
    deadline.add_argument("--at", type=parse_return_at, metavar="TIME",
                          help="新归还时间；省略则只查询。仅调整 run，不续租；离归还不足 6 分钟则立即开始停测")
    deadline.set_defaults(command_parser=deadline)
    status = commands.add_parser("status", help="查看实验状态、AISBench 进度和本地服务日志路径")
    add_status_arguments(status)
    status.set_defaults(command_parser=status)
    checks = prepare.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="只读检查容器、镜像、Docker 空间和 /mnt 的 NFS 挂载")
    checks.add_argument("--reuse", type=Path, metavar="RUN_DIR", help="只读校验指定组与已有 GPQA 归档是否兼容")
    prepare.add_argument("--stage", help="配合 --reuse 指定要校验的 GPQA 阶段")


def _prepare(args: argparse.Namespace, parser: argparse.ArgumentParser, manifest: Path, config: dict) -> int:
    from tempfile import mkdtemp

    import yaml
    from aisbench.plan import stages
    from ssh_common.terminal import title

    from ..deployment import ascend_worktree, core_worktree

    roles = backend_roles(config)
    if args.stage and not args.reuse:
        parser.error(f"prepare --stage {args.stage} 需要同时指定 --reuse")
    if args.serve_only:
        if args.reuse:
            parser.error("--serve-only 和 --reuse 不能同时使用")
        config["benchmark"]["tasks"] = []
    measurements = stages(config["benchmark"])
    if args.reuse is not None:
        if not args.group or not any(s.kind == "accuracy" and (not args.stage or s.id == args.stage) for s in measurements):
            parser.error("prepare --reuse 需要 --group 和精度阶段")
        if args.output is not None:
            parser.error("prepare --reuse 将只读校验结果打印到终端，请省略 --output")
        command = _script("vllm-ascend/deploy.py", manifest, "--group", args.group, "--prepare",
                          "--reuse", args.reuse.expanduser().resolve() / args.group)
        if args.stage:
            command.extend(("--stage", args.stage))
        if args.dry_run:
            command.append("--dry-run")
        return subprocess.run(command, check=False).returncode

    if args.check and args.dry_run:
        print("Ansible 只读检查计划：核对容器、镜像、Docker 存储空间和 /mnt 的 NFS 挂载")
        for role in roles:
            node = config[role]
            print(f"{role}  {node['host']}/{node['container']}  镜像 {node['image']}")
        return 0

    groups = [] if args.check else [args.group] if args.group is not None else list(config["groups"])
    if groups:
        from ..vllm_serve_config_validate import validate_vllm_serve_group

        for group in groups:
            try:
                validate_vllm_serve_group(
                    {role: config["groups"][group][role]["config"] for role in roles}, manifest, group,
                    {role: len(config[role]["devices"]) for role in roles},
                )
            except (TypeError, ValueError) as error:
                parser.error(str(error))
    # 不同组可以只改启动参数，也可以切换源码。Ascend 和 Core 的 worktree 选择都相同才复用 runtime；
    # 任一选择不同就分别准备，避免切组时用错源码。run 仍按组加载各自的配置。
    worktrees = {}
    for group in groups:
        worktree = ascend_worktree(config, group)
        if not worktree and roles != ("server",):
            parser.error(f"prepare 需要在 {group} 配置 vllm_ascend_worktree")
        worktrees.setdefault((worktree, core_worktree(config, group)), group)
    ascend_names = list(dict.fromkeys(ascend for ascend, _ in worktrees if ascend is not None))
    core_names = list(dict.fromkeys(core for _, core in worktrees if core is not None))
    if set(ascend_names).intersection(core_names):
        parser.error("不同部署组的 vllm_worktree 与 vllm_ascend_worktree 也不能使用同一目录")
    if args.dry_run:
        checks = " → 检查 AISBench 输入" if measurements else ""
        runtime = "同步 ~/ai-infra-dev → 固化脚本和源码" if ascend_names else "固化脚本和服务配置"
        action = "安装隔离 runtime" if ascend_names else "校验镜像 runtime 和权重"
        print(title(f"【prepare 计划】准备容器 → {runtime}{checks} → {action}"), flush=True)
        for group in worktrees.values():
            command = _script("vllm-ascend/deploy.py", manifest, "--group", group, "--prepare", "--dry-run")
            if status := subprocess.run(command, check=False).returncode:
                return status
        return 0

    if args.output is None:
        root = Path.home() / "ai-infra-dev-runtime-data"
        root.mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="experiment-prepare-", dir=root))
    else:
        output = args.output.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=args.check)
    from .host_prepare import prepare_hosts

    try:
        heading = "【prepare · 只读宿主机检查】" if args.check else "【prepare 1/5】准备实验容器"
        print(title(f"{heading} · {output}"), flush=True)
        prepare_hosts(config, output, check_only=args.check)
        if args.check:
            return 0

        from ..network import deployment_addresses
        from .benchmark import check_inputs
        from .snapshot import EXPERIMENT_DIR, freeze, publish
        from .source_prepare import prepare_sources

        print(title("【prepare 2/5】同步选定 worktree" if ascend_names else "【prepare 2/5】使用容器镜像内的 vLLM"), flush=True)
        source = _run_source()
        revisions, core_revisions = prepare_sources(config, ascend_names, core_names)
        for role, address in zip(roles, deployment_addresses(config), strict=True):
            config[role]["address"] = address

        frozen = output / "ai-infra-dev"
        print(title(f"【prepare 3/5】固化本地脚本和配置 · {frozen}"), flush=True)
        files = freeze(frozen, config, manifest.parent)
        preparation_id = _new_id()
        roots, digest = publish(frozen, config, preparation_id, files, revisions, core_revisions)
        snapshot = output / "deployment.yaml"
        if measurements:
            print(title("【prepare 4/5】检查 AISBench 任务与输入"), flush=True)
            config["benchmark"]["gpqa_inputs"] = check_inputs(config, frozen, roots[client_role(config)], {stage.id for stage in measurements})
        else:
            print(title("【prepare 4/5】仅部署，跳过测评输入检查"), flush=True)
        snapshot.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(title("【prepare 5/5】准备并校验模型 runtime"), flush=True)
        for (worktree, core), group in worktrees.items():
            command = _script("vllm-ascend/deploy.py", snapshot, "--group", group, "--prepare",
                              "--output", output / "prepare-logs" / group, "--script-dirs", *(roots[role] for role in roles),
                              *_revision_options(revisions.get(worktree), core_revisions.get(core)), root=frozen / EXPERIMENT_DIR)
            subprocess.run(command, check=True)
        source.update(preparation_id=preparation_id, prepared_groups=groups, revisions=revisions, core_revisions=core_revisions,
                      script_snapshot={"local": frozen.name, "remote": {role: str(path) for role, path in roots.items()},
                                       "remote_bundle_sha256": digest})
        # 就绪记录只在所选测评输入和所有部署 runtime 校验通过后发布。
        ready = output / "prepared.json"
        marker = ready.with_suffix(".tmp")
        marker.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
        marker.replace(ready)
        print(title(f"【prepare 就绪】{output}"), flush=True)
        command = [sys.executable, "-EP", "-B", str(frozen / "code/dev"), "experiment", "run", "--prepared", str(output)]
        if not measurements and len(groups) > 1:
            for group in groups:
                print(shlex.join([*command, "--group", group, "--output", str(output / f"run-{group}")]), flush=True)
        else:
            print(shlex.join([*command, "--output", str(output / "run")]), flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        retry = _prepare_retry(args, manifest)
        raise RuntimeError(f"{error}\n修复后重新 prepare（使用新目录）：\n{retry}") from error
    return 0


def _revision_options(ascend: str | None, core: str | None) -> list[str]:
    options = ["--expected-commit", ascend] if ascend is not None else []
    if core is not None:
        options += ["--expected-core-commit", core]
    return options


def _prepare_retry(args: argparse.Namespace, manifest: Path) -> str:
    command = [sys.executable, str(ROOT.parent), "experiment", "prepare", "--config", str(manifest)]
    if args.group:
        command += ["--group", args.group]
    if args.check:
        command.append("--check")
    if args.serve_only:
        command.append("--serve-only")
    return shlex.join(command)


def _new_id() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S%f") + f"-{os.getpid()}"


def _enter_snapshot(args: argparse.Namespace, prepared: Path, script_root: Path) -> None:
    if ROOT == script_root:
        return
    # An old immutable snapshot must execute the command shipped with its own controller.
    command = [sys.executable, "-EP", "-B", str(script_root.parent), script_root.name.replace("_", "-"), "run",
               "--prepared", str(prepared)]
    for key in ("group", "step", "stage", "reuse", "output", "allow_low_activity_processes", "serve_only", "startup_only"):
        if (value := getattr(args, key)) is not None and value is not False:
            option = "--" + key.replace("_", "-")
            command.append(option)
            if value is not True:
                command.append(str(value))
    if args.return_at is not None:
        command.extend(("--return-at", args.return_at.isoformat()))
    if args.dry_run:
        command.append("--dry-run")
    # Preserve the PID and signal handling of the experiment entry point.
    os.execv(sys.executable, command)


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.experiment_action == "status":
        from .status import execute as show_status

        return show_status(args, parser)

    from .deadline import ReturnDeadline, ReturnTimeReached, return_time

    if args.experiment_action == "return-time":
        return_time(args.output, args.at)
        return 0

    import yaml
    from aisbench.plan import numbered_stages, stages
    from aisbench.summary import SUMMARY_NAME, write_summary
    from ssh_common.terminal import color, title

    from ..deployment import (
        ascend_worktree,
        core_worktree,
        load_deployment,
        load_snapshot,
    )
    from ..memcache_meta_service import (
        hold_memcache_meta_service,
        managed_memcache_meta_service,
    )
    from ..remote_process import (
        CleanupError,
        hold_script,
        interrupt_on_signal,
        run_script,
        wait_for_shutdown,
    )
    from .benchmark import check_inputs
    from .run_registry import register
    from .snapshot import EXPERIMENT_DIR

    preparing = args.experiment_action == "prepare"
    prepared = None if preparing or args.prepared is None else args.prepared.expanduser().resolve()
    if not preparing and prepared is None and not args.dry_run:
        parser.error("实跑需要 --prepared DIR（先执行 prepare --output DIR）")
    if prepared is not None and args.config is not None:
        parser.error("--prepared 已包含固化清单，请勿同时指定 --config")
    source = None
    script_root = ROOT
    roots = None
    if prepared is None:
        manifest = (args.config or ROOT / "deployment-a5-128-129.pkl").expanduser().resolve()
    else:
        manifest = prepared / "deployment.yaml"
        try:
            source = json.loads((prepared / "prepared.json").read_bytes())
            script_root = prepared / "ai-infra-dev" / EXPERIMENT_DIR
            if not script_root.is_dir():
                script_root = script_root.with_name("multi_machine_pd_experiment")  # prior frozen layout
                if not script_root.is_dir():
                    raise ValueError(f"缺少固化实验模块：{prepared}")
                if args.serve_only or args.startup_only:
                    parser.error("这个旧快照尚未支持纯启动选项，请用 experiment prepare 生成新快照")
            roots = {role: Path(path) for role, path in source["script_snapshot"]["remote"].items()}
            prepared_groups = source["prepared_groups"]
            revisions = source["revisions"]
            if not all(path.is_absolute() for path in roots.values()):
                raise ValueError("远端固化目录必须是绝对路径")
            if not (script_root.parent / "__main__.py").is_file():
                raise ValueError(f"缺少固化控制入口：{script_root.parent}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"未找到有效的 prepare 就绪记录：{prepared}：{error}")
        _enter_snapshot(args, prepared, script_root)
    try:
        config = load_deployment(manifest) if prepared is None else load_snapshot(manifest)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    groups = list(config["groups"])
    roles = backend_roles(config)
    if source is not None:
        if set(roots) != set(roles):
            parser.error(f"prepare 固化的角色与清单不一致：{prepared}")
        if not isinstance(prepared_groups, list) or not prepared_groups or any(group not in groups for group in prepared_groups):
            parser.error(f"prepare 就绪记录与固化清单的部署组不一致：{prepared}")
        if not isinstance(revisions, dict) or any(
            tree not in revisions for group in prepared_groups if (tree := ascend_worktree(config, group)) is not None
        ):
            parser.error(f"prepare 就绪记录缺少工作树提交：{prepared}")
        core_revisions = source.get("core_revisions", {})
        if not isinstance(core_revisions, dict) or any(
            not core_revisions.get(core) for group in prepared_groups
            if (core := core_worktree(config, group)) is not None
        ):
            parser.error(f"prepare 就绪记录缺少 Core 工作树提交：{prepared}")
    if args.group is not None and args.group not in groups:
        parser.error(f"未知部署组：{args.group}")
    if source is not None and args.group is not None and args.group not in source["prepared_groups"]:
        parser.error(f"部署组未准备：{args.group}")
    if args.experiment_action == "prepare":
        return _prepare(args, parser, manifest, config)
    selected = [(index, group) for index, group in enumerate(groups, start=1)
                if (args.group is None or args.group == group)
                and (source is None or group in prepared_groups)]
    measurements = stages(config["benchmark"])
    serve_only = args.serve_only or args.startup_only or not measurements
    selected_stages = set()
    step = args.step if args.step is not None else 1
    stage_options = []
    if serve_only:
        if args.step is not None or args.stage or args.reuse:
            parser.error("仅部署模式不能选择 --step、--stage 或 --reuse")
        if not args.startup_only and len(selected) != 1:
            parser.error("仅部署时服务会一直运行。请用 --group 选择一个部署组")
    else:
        total = len(groups) * len(measurements)
        if not 1 <= step <= total:
            parser.error(f"--step 必须在 1 到 {total} 之间")
        if args.stage:
            stage_options += ["--stage", args.stage]
        if args.reuse:
            if not args.group or not any(s.id == args.stage and s.kind == "accuracy" and (s.gpqa_dataset or args.dry_run)
                                         for s in measurements):
                parser.error("--reuse 需要指定 --group 和可复用的 GPQA --stage")
            previous = args.reuse.expanduser().resolve() / args.group
            if not args.dry_run and not (previous / "aisbench-results.tar.gz").is_file():
                parser.error(f"未找到 GPQA 续跑归档：{previous / 'aisbench-results.tar.gz'}")
            stage_options += ["--reuse", previous]
        eligible = []
        for index, group in selected:
            ids = [s.id for s in numbered_stages(measurements, index, step, args.stage).values()]
            if ids:
                eligible.append((index, group))
                selected_stages.update(ids)
        selected = eligible
        if not selected:
            parser.error(f"找不到测评 {args.stage or step}，请用 --dry-run 查看可选测评")

    def deployment_command(group, *options):
        extra = ["--allow-low-activity-processes"] if args.allow_low_activity_processes else []
        if args.startup_only:
            extra.append("--require-fresh-start")
        if roots is not None:
            versions = _revision_options(revisions.get(ascend_worktree(config, group)), core_revisions.get(core_worktree(config, group)))
            extra += ["--script-dirs", *(roots[role] for role in roles), *versions]
        return _script("vllm-ascend/deploy.py", manifest, "--group", group, *options, *extra, root=script_root)

    def benchmark_command(group, *options):
        extra = ["--script-dir", roots[client_role(config)]] if roots is not None else []
        return _script("orchestration/benchmark.py", manifest, "run", "--group", group,
                       "--step", str(step), *stage_options, *options, *extra, root=script_root)

    if prepared is not None:
        print(title(f"【run · 使用已固化的实验目录】{prepared}"), flush=True)
        print(f"  控制脚本：{script_root}", flush=True)
        for role, path in roots.items():
            print(f"  {role} {config[role]['host']}/{config[role]['container']}：{path}", flush=True)
    if args.dry_run:
        heading = ("启动服务 → 记录 startup.json → 保持服务直到停止" if serve_only else
                   "检查测评输入 → 管理池化服务（如配置）→ 检查 NPU 并启动服务 → 执行测评 → 归档结果")
        if args.startup_only:
            heading = "启动服务 → 健康就绪 → 记录 startup.json → 回收服务"
        print(title(f"【run 计划】{heading}"), flush=True)
        if args.return_at is not None:
            print(f"  归还时间：{args.return_at.isoformat()}（提前 6 分钟停测）", flush=True)
        service = managed_memcache_meta_service(config, [group for _, group in selected], manifest.parent)
        if service is not None:
            node = config[service["role"]]
            print(
                f"  MemCache MetaService：{node['host']}/{node['container']} "
                f"配置 {service['config']} 端口 {','.join(map(str, service['ports']))}",
                flush=True,
            )
        for index, group in selected:
            print(color(f"{index}. {group}", "1;94"), flush=True)
            subprocess.run(deployment_command(group, "--dry-run"), check=True)
            if not serve_only:
                subprocess.run(benchmark_command(group, "--dry-run"), check=True)
        return 0
    if args.output is None:
        parser.error("实跑需要指定 --output")
    logs = args.output.expanduser().resolve()
    if logs == prepared or logs.is_relative_to(script_root.parents[2]):
        parser.error("--output 不得覆盖 prepare 目录或写入固化源码；请使用新的结果目录")
    if logs.exists() and (not logs.is_dir() or any(logs.iterdir())):
        parser.error(f"--output 需要空目录：{logs}")
    logs.mkdir(parents=True, exist_ok=True)
    run_id = _new_id()
    # 结果目录仍保存展开清单供独立工具读取，配置引用保持可解析。
    from copy import deepcopy

    recorded_config = deepcopy(config)
    for group in recorded_config["groups"].values():
        for role in roles:
            group[role]["config"] = str(prepared / group[role]["config"])
    if serve_only:
        recorded_config["benchmark"]["tasks"] = []
    else:
        for task in recorded_config["benchmark"]["tasks"]:
            task["config"] = str(prepared / task["config"])
    snapshot = logs / "deployment.yaml"
    snapshot.write_text(yaml.safe_dump(recorded_config, sort_keys=False), encoding="utf-8")
    (logs / "run-id").write_text(run_id + "\n", encoding="utf-8")
    (logs / "run-source.json").write_text(json.dumps({**source, "prepared_dir": str(prepared)}, indent=2) + "\n",
                                         encoding="utf-8")
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    deadline = ReturnDeadline(logs, args.return_at)
    failed = False
    try:
        try:
            register(run_id, logs)
        except OSError as error:
            print(f"无法登记 Prometheus 采集目标：{error}", file=sys.stderr, flush=True)
        deadline.check()
        if selected_stages:
            print(title("【run 1/4】检查所选 AISBench 任务与输入"), flush=True)
            gpqa_inputs = check_inputs(config, script_root.parents[2], roots[client_role(config)], selected_stages)
            frozen_inputs = config["benchmark"].get("gpqa_inputs", {})
            if gpqa_inputs != {label: path for label, path in frozen_inputs.items() if label in selected_stages}:
                raise ValueError("所选 Python 配置解析出的 GPQA 输入已变化，请重新 prepare")
        # 检查只在控制端执行，不把可变时间写入远端启动参数或冻结清单。
        # One MetaService spans selected groups so a shared pool survives vLLM restarts between groups.
        with hold_memcache_meta_service(
            config, [group for _, group in selected], roots, logs, directory=manifest.parent, check=deadline.check,
        ) as memcache_meta:
            for index, group in selected:
                deadline.check()
                group_logs = logs / group
                group_logs.mkdir()
                options = ["--output", group_logs]
                print(color(f"{index}. {group}", "1;94"), flush=True)
                active_group = logs / ".active-group"
                try:
                    active_group.symlink_to(group, target_is_directory=True)
                    # 断点续跑进入首组、或切换实验组时检查部署依赖；同组测评共用这次检查。
                    print(title(f"【run 2/4】检查 NPU 进程占用并启动或复用服务 · {group}"), flush=True)
                    with hold_script(deployment_command(group, *options), check=deadline.check) as deployment:
                        active = (deployment, memcache_meta) if memcache_meta is not None else (deployment,)
                        if serve_only:
                            print(title(f"【服务就绪】启动计时 {group_logs / 'startup.json'}"), flush=True)
                            if not args.startup_only:
                                wait_for_shutdown(active, deadline.check)
                        else:
                            print(title(f"【run 3/4】运行选定的 AISBench 测评 · {group}"), flush=True)
                            benchmark = benchmark_command(group, *options, "--run-id", run_id)
                            failed = run_script(benchmark, active=active, check=deadline.check) != 0
                except CleanupError:
                    raise
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    failed = True
                    (group_logs / "error.txt").write_text(str(error) + "\n", encoding="utf-8")
                    print(f"{group} {error}", file=sys.stderr, flush=True)
                finally:
                    active_group.unlink(missing_ok=True)
                    if not serve_only:
                        print(title(f"【run 4/4】归档本组已有测评结果 · {group}"), flush=True)
                        archive = _script(
                            "orchestration/benchmark.py", manifest, "archive", "--group", group,
                            "--run-id", run_id, "--output", group_logs, root=script_root,
                        )
                        failed |= subprocess.run(archive, check=False).returncode != 0
                deadline.check()
                if failed:
                    break
    except ReturnTimeReached as error:
        print(title(f"【run 停测】{error}"), flush=True)
        return 124
    except KeyboardInterrupt:
        return 130
    finally:
        deadline.finish()
        summary = logs / SUMMARY_NAME
        if not serve_only and write_summary(logs, summary):
            print(summary, flush=True)
    if not failed:
        print(title(f"【run 完成】{logs}"), flush=True)
    return int(failed)
