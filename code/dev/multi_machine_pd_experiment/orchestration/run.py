"""Deploy configured P/D groups and run selected AISBench stages."""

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
        help="部署 P/D 服务并运行选定的测评",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "AISBench 原生参数\n"
            "  用 --dry-run 查看计划中的 ais_bench 命令（--mode、--work-dir、--batch-size 等）。\n"
            "  实跑命令见本地 accuracy.log 或 perf-cNN.log 的首行。\n"
            "  在 Decode 容器手动续跑 GPQA 时，沿用原 ais_bench 命令和 AIS_BENCH_DATASETS_CACHE，\n"
            "  用 --reuse TIMESTAMP 指定原 --work-dir 下的时间戳目录。"
        ),
    )
    prepare = commands.add_parser(
        "prepare", help="同步源码、固化实验目录并安装隔离 runtime",
        description="控制端需要 Pkl CLI（https://pkl-lang.org/）。"
        "准备 P/D 容器、同步工作区并固化脚本和源码，检查 Decode 的 AISBench 输入，再安装隔离 runtime。"
        "测评数据可用 aisbench prepare 单独生成。按需补建 Ascend 扩展，不全量编译算子，不传输模型权重。",
    )
    run_options = run.add_argument_group("双机实验编排参数")
    for command, options in ((run, run_options), (prepare, prepare)):
        options.add_argument("--config", type=Path, metavar="FILE.pkl",
                             help="Pkl 部署清单" if command is prepare else "仅供 --dry-run 的部署清单（需要 Pkl CLI）")
        options.add_argument("--group", help="仅处理指定的部署组")
        options.add_argument("--output", type=Path,
                             help="新建的实验准备目录" if command is prepare else "本地测评结果目录（新目录或空目录）")
        options.add_argument("--dry-run", action="store_true", help="打印执行计划，无需连接远端")
        command.set_defaults(command_parser=command)
    run_options.add_argument("--prepared", type=Path, metavar="DIR", help="prepare 生成的就绪目录，不需要 Pkl CLI")
    selection = run_options.add_mutually_exclusive_group()
    selection.add_argument("--step", type=int, help="从第 N 条测评开始，性能档位整档重跑（编号见 --dry-run）")
    selection.add_argument("--stage", help="只跑指定测评，如 accuracy 或 perf-c64，编号见 --dry-run")
    run_options.add_argument("--reuse", type=Path, metavar="RUN_DIR",
                             help="从本地旧实验输出目录校验并复用 GPQA 预测（配合 --group 和 --stage accuracy）")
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
    checks.add_argument("--check", action="store_true", help="只读检查宿主机容器、镜像和 Docker 空间，不执行准备操作")
    checks.add_argument("--reuse", type=Path, metavar="RUN_DIR", help="只读校验指定组与已有 GPQA 归档是否兼容")


def _prepare(args: argparse.Namespace, parser: argparse.ArgumentParser, manifest: Path, config: dict) -> int:
    from tempfile import mkdtemp

    import yaml
    from ssh_common.terminal import title

    from ..deployment import ascend_worktree, core_worktree

    if args.reuse is not None:
        settings = config["benchmark"]
        if not args.group or not (settings.get("gpqa_dataset") and settings.get("accuracy_config")):
            parser.error("prepare --reuse 需要指定 --group 并配置 gpqa_dataset 和 accuracy_config")
        if args.output is not None:
            parser.error("prepare --reuse 将只读校验结果打印到终端，请省略 --output")
        command = _script("vllm-ascend/deploy.py", manifest, "--group", args.group, "--prepare",
                          "--reuse", args.reuse.expanduser().resolve() / args.group)
        if args.dry_run:
            command.append("--dry-run")
        return subprocess.run(command, check=False).returncode

    if args.check and args.dry_run:
        print("Ansible 只读检查计划：核对 P/D 容器、镜像与 Docker 存储空间")
        for role in ("prefill", "decode"):
            node = config[role]
            print(f"{role}  {node['host']}/{node['container']}  镜像 {node['image']}")
        return 0

    groups = [] if args.check else [args.group] if args.group is not None else list(config["groups"])
    if groups:
        from ..vllm_serve_config_validate import validate_vllm_serve_group

        for group in groups:
            roles = ("prefill", "decode")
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
        if not (worktree := ascend_worktree(config, group)):
            parser.error(f"prepare 需要在 {group} 配置 vllm_ascend_worktree")
        worktrees.setdefault((worktree, core_worktree(config, group)), group)
    ascend_names = list(dict.fromkeys(ascend for ascend, _ in worktrees))
    core_names = list(dict.fromkeys(core for _, core in worktrees if core is not None))
    if set(ascend_names).intersection(core_names):
        parser.error("不同部署组的 vllm_worktree 与 vllm_ascend_worktree 也不能使用同一目录")
    if args.dry_run:
        print(title("【prepare 计划】准备容器 → 同步 ~/ai-infra-dev → 固化脚本和源码 → 检查 AISBench 输入 → 安装隔离 runtime"), flush=True)
        for group in worktrees.values():
            command = _script("vllm-ascend/deploy.py", manifest, "--group", group, "--prepare", "--dry-run")
            if status := subprocess.run(command, check=False).returncode:
                return status
        return 0

    if args.output is None:
        root = Path.home() / "ai-infra-dev-runtime-data"
        root.mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="pd-prepare-", dir=root))
    else:
        output = args.output.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=args.check)
    from .host_prepare import prepare_hosts

    try:
        heading = "【prepare · 只读宿主机检查】" if args.check else "【prepare 1/5】准备 P/D 容器"
        print(title(f"{heading} · {output}"), flush=True)
        prepare_hosts(config, output, check_only=args.check)
        if args.check:
            return 0

        from ..network import deployment_addresses
        from .benchmark import check_inputs
        from .snapshot import PD_DIR, freeze, publish
        from .source_prepare import prepare_sources

        print(title("【prepare 2/5】同步两端 ~/ai-infra-dev 和选定 worktree"), flush=True)
        source = _run_source()
        revisions, core_revisions = prepare_sources(config, ascend_names, core_names)
        prefill_ip, decode_ip = deployment_addresses(config)
        config["prefill"]["address"], config["decode"]["address"] = prefill_ip, decode_ip

        frozen = output / "ai-infra-dev"
        print(title(f"【prepare 3/5】固化本地脚本和配置 · {frozen}"), flush=True)
        files = freeze(frozen, config, manifest.parent)
        preparation_id = _new_id()
        roots, digest = publish(frozen, config, preparation_id, files, revisions, core_revisions)
        snapshot = output / "deployment.yaml"
        snapshot.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(title("【prepare 4/5】检查 Decode 的 AISBench 任务与输入"), flush=True)
        keys = {key for key in ("perf_config", "accuracy_config") if config["benchmark"].get(key)}
        check_inputs(config, frozen, roots["decode"], keys)
        print(title("【prepare 5/5】从固化源码安装并校验两端隔离 runtime"), flush=True)
        for (worktree, core), group in worktrees.items():
            command = _script("vllm-ascend/deploy.py", snapshot, "--group", group, "--prepare",
                              "--output", output / "prepare-logs" / group, "--script-dirs", roots["prefill"], roots["decode"],
                              *_revision_options(revisions[worktree], core_revisions.get(core)), root=frozen / PD_DIR)
            subprocess.run(command, check=True)
        source.update(preparation_id=preparation_id, prepared_groups=groups, revisions=revisions, core_revisions=core_revisions,
                      script_snapshot={"local": frozen.name, "remote": {role: str(path) for role, path in roots.items()},
                                       "remote_bundle_sha256": digest})
        # AISBench 输入和两端所有选中 runtime 都通过后，才允许 run 使用该目录。
        ready = output / "prepared.json"
        marker = ready.with_suffix(".tmp")
        marker.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
        marker.replace(ready)
        print(title(f"【prepare 就绪】{output}"), flush=True)
        print(shlex.join([sys.executable, "-EP", "-B", str(frozen / "code/dev"), "multi-machine-pd-experiment", "run",
                          "--prepared", str(output), "--output", str(output / "run")]), flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        retry = _prepare_retry(args, manifest)
        raise RuntimeError(f"{error}\n修复后重新 prepare（使用新目录）：\n{retry}") from error
    return 0


def _revision_options(ascend: str, core: str | None) -> list[str]:
    options = ["--expected-commit", ascend]
    if core is not None:
        options += ["--expected-core-commit", core]
    return options


def _prepare_retry(args: argparse.Namespace, manifest: Path) -> str:
    command = [sys.executable, str(ROOT.parent), "multi-machine-pd-experiment", "prepare", "--config", str(manifest)]
    if args.group:
        command += ["--group", args.group]
    if args.check:
        command.append("--check")
    return shlex.join(command)


def _new_id() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S%f") + f"-{os.getpid()}"


def _enter_snapshot(args: argparse.Namespace, prepared: Path, script_root: Path) -> None:
    if ROOT == script_root:
        return
    command = [sys.executable, "-EP", "-B", str(script_root.parent), "multi-machine-pd-experiment", "run",
               "--prepared", str(prepared)]
    for key in ("group", "step", "stage", "reuse", "output", "allow_low_activity_processes"):
        if (value := getattr(args, key)) is not None and value is not False:
            option = "--allow-low-activity-processes" if key == "allow_low_activity_processes" else "--" + key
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
    )
    from .benchmark import check_inputs, group_steps
    from .run_registry import register
    from .snapshot import PD_DIR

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
            script_root = prepared / "ai-infra-dev" / PD_DIR
            roots = {role: Path(source["script_snapshot"]["remote"][role]) for role in ("prefill", "decode")}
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
    if source is not None:
        if not isinstance(prepared_groups, list) or not prepared_groups or any(group not in groups for group in prepared_groups):
            parser.error(f"prepare 就绪记录与固化清单的部署组不一致：{prepared}")
        if not isinstance(revisions, dict) or any(ascend_worktree(config, group) not in revisions for group in prepared_groups):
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
    steps = {group: group_steps(config, group) for group in groups}
    total = sum(map(len, steps.values()))
    step = args.step if args.step is not None else 1
    if not 1 <= step <= total:
        parser.error(f"--step 必须在 1 到 {total} 之间")
    if args.reuse and (not args.group or args.stage != "accuracy"):
        parser.error("--reuse 需要指定 --group 和 --stage accuracy")
    stage_options = ["--stage", args.stage] if args.stage else []
    if args.reuse:
        previous = args.reuse.expanduser().resolve() / args.group
        if not args.dry_run and not (previous / "aisbench-results.tar.gz").is_file():
            parser.error(f"未找到 GPQA 续跑归档：{previous / 'aisbench-results.tar.gz'}")
        stage_options += ["--reuse", previous]
    selected = [(index, group) for index, group in enumerate(groups, start=1)
                if (args.group is None or args.group == group)
                and (source is None or group in source["prepared_groups"])
                and any(n >= step and (args.stage is None or label == args.stage)
                        for n, (label, _, _) in steps[group].items())]
    if not selected:
        parser.error(f"找不到测评 {args.stage or step}，请用 --dry-run 查看可选测评")

    def deployment_command(group, *options):
        extra = ["--allow-low-activity-processes"] if args.allow_low_activity_processes else []
        if roots is not None:
            versions = _revision_options(revisions[ascend_worktree(config, group)], core_revisions.get(core_worktree(config, group)))
            extra += ["--script-dirs", roots["prefill"], roots["decode"], *versions]
        return _script("vllm-ascend/deploy.py", manifest, "--group", group, *options, *extra, root=script_root)

    def benchmark_command(group, *options):
        extra = ["--script-dir", roots["decode"]] if roots is not None else []
        return _script("orchestration/benchmark.py", manifest, "run", "--group", group,
                       "--step", str(step), *stage_options, *options, *extra, root=script_root)

    if prepared is not None:
        print(title(f"【run · 使用已固化的实验目录】{prepared}"), flush=True)
        print(f"  控制脚本：{script_root}", flush=True)
        for role, path in roots.items():
            print(f"  {role} {config[role]['host']}/{config[role]['container']}：{path}", flush=True)
    if args.dry_run:
        print(title("【run 计划】检查测评输入 → 管理池化服务（如配置）→ 检查 NPU 并启动 P/D → 执行测评 → 归档结果"), flush=True)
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
        for role in ("prefill", "decode"):
            group[role]["config"] = str(prepared / group[role]["config"])
    for key in ("perf_config", "accuracy_config"):
        if recorded_config["benchmark"].get(key):
            recorded_config["benchmark"][key] = str(prepared / recorded_config["benchmark"][key])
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
        print(title("【run 1/4】检查所选 AISBench 任务与输入"), flush=True)
        keys = {key for _, group in selected for n, (label, key, _) in steps[group].items()
                if n >= step and (args.stage is None or label == args.stage)}
        check_inputs(config, script_root.parents[2], roots["decode"], keys)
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
                        print(title(f"【run 3/4】运行选定的 AISBench 测评 · {group}"), flush=True)
                        benchmark = benchmark_command(group, *options, "--run-id", run_id)
                        active = (deployment, memcache_meta) if memcache_meta is not None else (deployment,)
                        failed = run_script(benchmark, active=active, check=deadline.check) != 0
                except CleanupError:
                    raise
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    failed = True
                    (group_logs / "error.txt").write_text(str(error) + "\n", encoding="utf-8")
                    print(f"{group} {error}", file=sys.stderr, flush=True)
                finally:
                    active_group.unlink(missing_ok=True)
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
        if write_summary(logs, summary):
            print(summary, flush=True)
    if not failed:
        print(title(f"【run 完成】{logs}"), flush=True)
    return int(failed)
