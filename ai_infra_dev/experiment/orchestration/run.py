"""Set up and execute an experiment in one runtime directory."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shlex
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ai_infra_dev.common.terminal import color, title

from ai_infra_dev.aisbench.plan import numbered_stages, stages
from ai_infra_dev.aisbench.summary import SUMMARY_NAME, write_summary

from ..cli import deployment_overrides, parse_groups
from ..deployment import ascend_worktree, core_worktree, load_deployment, load_snapshot
from ..directories import experiment_directory, new_id
from ..memcache_meta_service import (
    hold_memcache_meta_service,
    publish_memcache_configs,
)
from ..network import deployment_networks
from ..provenance import require_controller_revision
from ..records import read_object
from ..remote_process import (
    CleanupError,
    checkout_path,
    expand_home,
    hold_script,
    interrupt_on_signal,
    run_script,
    wait_for_shutdown,
)
from ..topology import backend_roles, client_role
from ..vllm_serve_config_validate import validate_vllm_serve_group
from ai_infra_dev.common.yaml_compat import safe_dump
from . import benchmark, host_prepare, remote_controller, source_prepare
from .deadline import ReturnDeadline, ReturnTimeReached
from .run_registry import register
from .systemd_source import launching_service

ROOT = Path(__file__).resolve().parents[1]
_RUN_OPTIONS = ("group", "step", "stage", "reuse", "serve_only", "startup_only", "allow_low_activity_processes")


def _script(path: str, *args: str | Path) -> list[str]:
    return [sys.executable, "-EP", "-B", str(ROOT / path), *map(str, args)]


@dataclass(frozen=True)
class _Plan:
    groups: list[tuple[int, str]]
    stage_ids: set[str]
    step: int
    stage: str | None
    reuse: Path | None
    serve_only: bool

    def benchmark_options(self) -> list[str | Path]:
        options: list[str | Path] = ["--step", str(self.step)]
        if self.stage is not None:
            options += ["--stage", self.stage]
        if self.reuse is not None:
            options += ["--reuse", self.reuse]
        return options


def _plan(args: argparse.Namespace, config: dict, source: dict) -> _Plan:
    groups = list(config["groups"])
    available = source.get("groups", groups)
    requested = parse_groups(args.group)
    missing = [group for group in requested if group not in available]
    if missing:
        label = "本次实验未准备部署组" if source else "未知部署组"
        raise ValueError(f"{label}：{', '.join(missing)}")
    selected = [(index, group) for index, group in enumerate(groups, 1)
                if group in available and (not requested or group in requested)]
    measurements = stages(config["benchmark"])
    serve_only = args.serve_only or args.startup_only or not measurements
    if serve_only:
        if args.step is not None or args.stage or args.reuse:
            raise ValueError("仅部署模式不能选择 --step、--stage 或 --reuse")
        if len(selected) != 1 and not (args.startup_only or args.npu_not_ready):
            raise ValueError("仅部署时服务会一直运行，请用 --group 选择一个部署组")
        return _Plan(selected, set(), 1, None, None, True)

    step = args.step if args.step is not None else 1
    total = len(groups) * len(measurements)
    if not 1 <= step <= total:
        raise ValueError(f"--step 必须在 1 到 {total} 之间")
    selected_steps = [(index, group, numbered_stages(measurements, index, step, args.stage))
                      for index, group in selected]
    selected = [(index, group) for index, group, steps in selected_steps if steps]
    stage_ids = {stage.id for _, _, steps in selected_steps for stage in steps.values()}
    if not selected:
        raise ValueError(f"找不到测评 {args.stage or step}，请用 experiment inspect --config 查看可选测评")
    if source and stage_ids.difference(source["stage_ids"]):
        raise ValueError("所选测评不在已准备的范围内，请按所需测评开启新实验")
    previous = None
    if args.reuse is not None:
        if len(requested) != 1 or not any(s.id == args.stage and benchmark.full_gpqa_stage(s) for s in measurements):
            raise ValueError("--reuse 需要指定 --group（仅限一个）和可复用的 GPQA --stage")
        previous = args.reuse.expanduser().resolve() / requested[0]
        if not benchmark.has_recoverable_archive(previous):
            raise ValueError(f"未找到 GPQA 续跑归档：{previous / 'aisbench-results.tar.gz'}")
    return _Plan(selected, stage_ids, step, args.stage, previous, False)


def _worktrees(config: dict, manifest: Path, plan: _Plan) -> dict[tuple[str | None, str | None], str]:
    roles = backend_roles(config)
    worktrees = {}
    for _, group in plan.groups:
        settings = config["groups"][group]
        validate_vllm_serve_group({role: settings[role]["config"] for role in roles}, manifest, group,
                                  {role: config[role]["devices"] for role in roles})
        # 只合并使用同一对 Ascend/Core 工作树的环境准备，各组仍分别校验自己的启动配置。
        worktrees.setdefault((ascend_worktree(config, group), core_worktree(config, group)), group)
    return worktrees


def _source_dirs(config: dict, run_id: str) -> dict[str, Path]:
    return {role: experiment_directory(config, Path(config[role]["home"]), run_id) / role / "sources"
            for role in backend_roles(config)}


def _deploy_command(config: dict, manifest: Path, group: str, source: dict, *options: str | Path) -> list[str]:
    command = _script("vllm-ascend/deploy.py", manifest, "--group", group, *options)
    if source_manifest := source.get("source_manifest"):
        command.extend(["--config-dir", str(Path(source_manifest).expanduser().resolve().parent)])
    if source:
        directories = _source_dirs(config, source["runtime_id"])
        command.extend(["--source-dirs", *map(str, directories.values())])
        for flag, key, name in (("--expected-commit", "revisions", ascend_worktree(config, group)),
                                ("--expected-core-commit", "core_revisions", core_worktree(config, group))):
            if name is not None:
                command.extend([flag, source[key][name]])
    return command


def _measurement_command(manifest: Path, group: str, plan: _Plan, *options: str | Path) -> list[str]:
    return _script("orchestration/benchmark.py", manifest, "run", "--group", group, *plan.benchmark_options(), *options)


def _options(args: argparse.Namespace) -> dict:
    selected: dict = {}
    for key in _RUN_OPTIONS:
        value = getattr(args, key)
        if key == "group":
            if groups := parse_groups(value):
                selected[key] = groups
            continue
        if value is not None and value is not False:
            selected[key] = value
    if args.reuse is not None:
        selected["reuse"] = str(args.reuse.expanduser().resolve())
    return selected


def _restore_options(args: argparse.Namespace, source: dict) -> None:
    for key, value in source["run_options"].items():
        if key in ("step", "stage") and (args.step is not None or args.stage is not None):
            continue
        if key in ("serve_only", "startup_only") and (args.serve_only or args.startup_only):
            continue
        if getattr(args, key) in (None, False, []):
            setattr(args, key, Path(value) if key == "reuse" else value)


def _run_command(args: argparse.Namespace, option: str, path: Path) -> list[str]:
    command = [sys.executable, "-EP", "-B", str(ROOT.parent), "experiment", "run", option, str(path)]
    for key, value in _options(args).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, list):
            for item in value:
                command.extend([flag, str(item)])
        elif value is True:
            command.append(flag)
        else:
            command.extend([flag, str(value)])
    if args.return_at is not None:
        command.extend(["--return-at", args.return_at.isoformat()])
    return command


def _setup(args: argparse.Namespace, config: dict, manifest: Path, runtime: Path, run_id: str,
           driver: str, plan: _Plan, worktrees: dict[tuple[str | None, str | None], str]) -> dict:
    ascends = list(dict.fromkeys(ascend for ascend, _ in worktrees if ascend is not None))
    cores = list(dict.fromkeys(core for _, core in worktrees if core is not None))
    if set(ascends).intersection(cores):
        raise ValueError("不同部署组的 vllm_worktree 与 vllm_ascend_worktree 不能重名")
    if plan.stage_ids:
        # AISBench 配置直接从同一提交的仓库读取，不复制进每次运行目录。
        benchmark.configure_inputs(config, manifest.parent, plan.stage_ids)
    source_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    runtime.mkdir(parents=True)
    print(title(f"【run · 实验目录】{runtime}"), flush=True)
    if selection := config.get("image_selection"):
        if selection.get("mode") == "auto":
            commit = (selection.get("source_commit") or "")[:12]
            reason = selection.get("reason") or ""
            detail = "，".join(part for part in (reason, f"base {commit}" if commit else "") if part)
            suffix = f"（{detail}）" if detail else ""
            print(f"自动选中镜像：{selection.get('tag')}{suffix}", flush=True)
    for role in backend_roles(config):
        node = config[role]
        print(f"  {role}  {node['host']}/{node['container']}  镜像 {node['image']}", flush=True)
    print(title("【run · 容器准备】"), flush=True)
    host_prepare.prepare_hosts(config, runtime)
    for role, network in zip(backend_roles(config), deployment_networks(config), strict=True):
        node = config[role]
        node["address"] = network.address
        node["env"].update(network.env)
        if interface := network.env.get("HCCL_SOCKET_IFNAME"):
            print(f"{role} {node['host']} 数据网卡 {interface}，IPv4 {network.address}", flush=True)
    print(title(f"【run · 同步源码】ai-infra-dev {driver}"), flush=True)
    revisions, core_revisions, source_dirs = source_prepare.prepare_sources(
        config, ascends, cores, driver=driver, run_id=run_id, logs=runtime,
    )
    groups = [group for _, group in plan.groups]
    publish_memcache_configs(config, groups, manifest.parent, runtime, {role: path.parent for role, path in source_dirs.items()})
    if plan.stage_ids:
        print(title("【run · AISBench 输入准备】"), flush=True)
        config["benchmark"]["gpqa_inputs"] = benchmark.check_inputs(config, runtime, plan.stage_ids, prepare=True)
        _check_reuse(config, plan)
        if plan.reuse is not None:
            _validate_reuse(config, manifest.parent, runtime, plan, revisions, core_revisions, source_dirs)
    resolved = runtime / "deployment.yaml"
    resolved.write_text(safe_dump(config, sort_keys=False), encoding="utf-8")
    source = {"ai_infra_dev_commit": driver, "source_manifest": str(manifest), "source_manifest_sha256": source_hash,
              "runtime_id": run_id, "groups": groups, "stage_ids": sorted(plan.stage_ids), "run_options": _options(args),
              "revisions": revisions, "core_revisions": core_revisions}
    if selection := config.get("image_selection"):
        source["image_selection"] = selection
    print(title("【run · 模型 runtime 准备】"), flush=True)
    evidence = {}
    for pair, group in worktrees.items():
        # 让 deploy 收到终止信号并回收两端的准备进程，再退出控制器。
        command = _deploy_command(config, resolved, group, source, "--prepare")
        if status := run_script(command, active=()):
            raise subprocess.CalledProcessError(status, command)
        evidence[pair] = read_object(runtime / "setup-logs" / group / "environment.json")
    source["environments"] = {group: evidence[ascend_worktree(config, group), core_worktree(config, group)] for group in groups}
    require_controller_revision(driver)
    marker = runtime / "runtime.json.tmp"
    marker.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    marker.replace(runtime / "runtime.json")
    return source


def _check_reuse(config: dict, plan: _Plan) -> None:
    if plan.reuse is not None and plan.stage not in config["benchmark"].get("gpqa_inputs", {}):
        raise ValueError(f"--reuse 需要完整 GPQA Diamond 精度任务：{plan.stage}")


def _validate_reuse(config: dict, config_directory: Path, runtime: Path, plan: _Plan,
                    revisions: dict[str, str], core_revisions: dict[str, str],
                    source_dirs: dict[str, Path]) -> None:
    if plan.reuse is None:
        return
    benchmark.recover_archive(plan.reuse)
    group = plan.groups[0][1]
    stage = next(stage for stage in stages(config["benchmark"]) if stage.id == plan.stage)
    if not benchmark.full_gpqa_stage(stage):
        raise ValueError(f"--reuse 需要完整 GPQA Diamond 精度任务：{stage.id}")

    roles = backend_roles(config)
    worktree = ascend_worktree(config, group)
    core = core_worktree(config, group)
    deploy = importlib.import_module("ai_infra_dev.experiment.vllm-ascend.deploy")
    services = deploy.services(
        config, group, config_directory, dry_run=True,
        source_dirs=[source_dirs[role] for role in roles],
        expected_commit=revisions.get(worktree) if worktree else None,
        expected_core_commit=core_revisions.get(core) if core else None,
    )
    by_role = {service.role: service for service in services if service.role in roles}
    scenarios = {role: by_role[role].config_file for role in roles}

    def model_path(role: str) -> str:
        command = by_role[role].command
        if command[:2] == ["bash", "-c"] and "VLLM_TINY_MODEL_DIR" in command[2]:
            return command[4]
        return command[command.index("serve") + 1]

    client = config[client_role(config)]
    tokenizer = expand_home(
        config["benchmark"].get("tokenizer_path") or client["model"], Path(client["home"]),
    )
    model = {"served": config["served_model"], "tokenizer": tokenizer}
    model.update({role: model_path(role) for role in roles})
    task_config = benchmark.task_config_path(runtime, stage.config)
    dataset = Path(config["benchmark"]["gpqa_inputs"][stage.id])
    content = benchmark.read_gpqa(config, dataset)
    questions = benchmark.gpqa_questions(content)
    reuse = benchmark.resume_predictions(
        plan.reuse, stage, task_config, scenarios, model,
        [by_role[role].commit for role in roles],
        hashlib.sha256(content).hexdigest(), questions,
        core_commits=[by_role[role].core_commit for role in roles],
    )
    print(f"GPQA 续跑兼容性检查通过：可复用 {len(reuse.predictions)}/{len(questions)} 条成功预测", flush=True)

def _execute_groups(args: argparse.Namespace, config: dict, manifest: Path, plan: _Plan, source: dict) -> int:
    logs = manifest.parent
    run_id = source["runtime_id"]
    deadline = ReturnDeadline(logs, args.return_at)
    previous_handler = signal.signal(signal.SIGTERM, interrupt_on_signal)
    failed = False
    result_code = 1
    try:
        (logs / "run-id").write_text(run_id + "\n", encoding="utf-8")
        entry = {**source, "run_invocation": _run_command(args, "--runtime-dir", logs)}
        if service := launching_service():
            entry["systemd"] = service
        (logs / "run-source.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        try:
            register(run_id, logs)
        except OSError as error:
            print(f"无法登记 Prometheus 采集目标：{error}", file=sys.stderr, flush=True)
        deadline.check()
        checkouts = {role: checkout_path(Path(config[role]["home"])) for role in backend_roles(config)}
        source_manifest = source.get("source_manifest")
        source_dir = Path(source_manifest).expanduser().resolve().parent if source_manifest else None
        config_dir = source_dir if source_dir is not None and source_dir.is_dir() else logs
        with hold_memcache_meta_service(config, [group for _, group in plan.groups], checkouts, logs,
                                        directory=config_dir, check=deadline.check) as memcache:
            background = (memcache,) if memcache is not None else ()
            for index, group in plan.groups:
                deadline.check()
                require_controller_revision(source["ai_infra_dev_commit"])
                source_prepare.check_remote_controller(config, source["ai_infra_dev_commit"])
                group_logs = logs / group
                group_logs.mkdir()
                active_group = logs / ".active-group"
                active_group.symlink_to(group, target_is_directory=True)
                print(color(f"{index}. {group}", "1;94"), flush=True)
                try:
                    # 断点续跑进入首组、或切换实验组时检查部署，同组测评共享服务。
                    check = "查询 NPU 设备映射" if config.get("skip-npu-util-check") else "检查 NPU 进程占用"
                    print(title(f"【run · 启动服务】{check} · {group}"), flush=True)
                    launch_options = ["--allow-low-activity-processes"] if args.allow_low_activity_processes else []
                    if args.startup_only:
                        launch_options.append("--require-fresh-start")
                    hold_options = {"active": background} if background else {}
                    with hold_script(_deploy_command(config, manifest, group, source, *launch_options),
                                     check=deadline.check, **hold_options) as process:
                        active = (process, *background)
                        if plan.serve_only:
                            print(title(f"【服务就绪】启动计时 {group_logs / 'startup.json'}"), flush=True)
                            if not args.startup_only:
                                wait_for_shutdown(active, deadline.check)
                        else:
                            print(title(f"【run · AISBench 测评】{group}"), flush=True)
                            command = _measurement_command(manifest, group, plan, "--run-id", run_id)
                            failed = run_script(command, active=active, check=deadline.check) != 0
                except CleanupError:
                    raise
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    failed = True
                    (group_logs / "error.txt").write_text(str(error) + "\n", encoding="utf-8")
                    print(f"{group} {error}", file=sys.stderr, flush=True)
                finally:
                    active_group.unlink()
                    if not plan.serve_only:
                        print(title(f"【run · 归档测评结果】{group}"), flush=True)
                        archive = _script("orchestration/benchmark.py", manifest, "archive", "--group", group, "--run-id", run_id)
                        failed |= subprocess.run(archive, check=False).returncode != 0
                deadline.check()
                if failed:
                    break
        result_code = int(failed)
    except ReturnTimeReached as error:
        print(title(f"【run 停测】{error}"), flush=True)
        result_code = 124
        return result_code
    except KeyboardInterrupt:
        result_code = 130
        return result_code
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        deadline.finish(exit_code=result_code)
        if not plan.serve_only and write_summary(logs, summary := logs / SUMMARY_NAME):
            print(summary, flush=True)
    if not failed:
        print(title(f"【run 完成】{logs}"), flush=True)
    return result_code


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    source = {}
    overrides = deployment_overrides(args)
    if args.runtime_dir is not None:
        if overrides:
            parser.error("--runtime-dir 沿用已准备的工作树和调度器，请用 --config 开启新实验以更改它们")
        runtime = args.runtime_dir.expanduser().resolve()
        source = read_object(runtime / "runtime.json")
        if not source or "ai_infra_dev_commit" not in source:
            parser.error(f"{runtime} 缺少本版 run 生成的 runtime.json")
        _restore_options(args, source)
        manifest = runtime / "deployment.yaml"
        config = load_snapshot(manifest)
        run_id = source["runtime_id"]
    else:
        manifest = args.config.expanduser().resolve()
        try:
            config = load_deployment(manifest, **overrides)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        run_id = new_id()
        runtime = experiment_directory(config, Path.home(), run_id).resolve()
    try:
        plan = _plan(args, config, source)
        worktrees = {} if source else _worktrees(config, manifest, plan)
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    driver = require_controller_revision(source.get("ai_infra_dev_commit"))
    if source:
        if (runtime / "return-time.json").exists() or (runtime / remote_controller.REMOTE_CONTROLLER_FILE).exists():
            raise ValueError(f"{runtime} 已开始执行，请用 --config 开启新运行。可用 --step 重跑测评或用 --reuse 复用 GPQA 预测。")
        source_prepare.check_remote_controller(config, driver)
        if plan.stage_ids:
            gpqa = benchmark.check_inputs(config, runtime, plan.stage_ids)
            expected = {key: path for key, path in config["benchmark"].get("gpqa_inputs", {}).items() if key in plan.stage_ids}
            if gpqa != expected:
                raise ValueError("所选 GPQA 数据路径与实验记录不同，请启动新实验")
            _check_reuse(config, plan)
            if plan.reuse is not None:
                original = source.get("source_manifest")
                source_dir = Path(original).expanduser().resolve().parent if original else None
                config_directory = source_dir if source_dir is not None and source_dir.is_dir() else runtime
                _validate_reuse(
                    config, config_directory, runtime, plan, source.get("revisions", {}),
                    source.get("core_revisions", {}), _source_dirs(config, run_id),
                )
    else:
        previous_handler = signal.signal(signal.SIGTERM, interrupt_on_signal)
        try:
            source = _setup(args, config, manifest, runtime, run_id, driver, plan, worktrees)
        except KeyboardInterrupt:
            return 130
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
        manifest = runtime / "deployment.yaml"
    if args.npu_not_ready:
        print(title(f"【环境就绪，等待 NPU】{runtime}"), flush=True)
        print(shlex.join(_run_command(args, "--runtime-dir", runtime)), flush=True)
        return 0
    if not remote_controller.is_remote_controller_process():
        peers, scope, reason = remote_controller.probe_remote_controller(config)
        if peers is not None and scope is not None:
            record = remote_controller.launch_remote_controller(
                runtime, config, source, plan.reuse, args.return_at, peers, scope=scope,
            )
            return remote_controller.follow_remote_controller(runtime, record)
        print(f"远端托管未启用（{reason}），回退本地执行", flush=True)
    print(title(f"【run · 实验目录】{runtime}（ai-infra-dev {driver}）"), flush=True)
    return _execute_groups(args, config, manifest, plan, source)
