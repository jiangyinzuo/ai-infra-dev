"""Resolve run directories, stages and log locations for experiment status."""

import json
import re
import shlex
from dataclasses import dataclass, replace
from pathlib import Path

from aisbench.perf.progress import native_options
from aisbench.plan import option_value, perf_stage_parts, stage_kind, stages, tasks

from ..topology import client_role
from .results import native_accuracy


@dataclass(frozen=True)
class RunSource:
    unit: str | None
    directory: Path | None
    decode: tuple[str, str] | None = None
    group: str | None = None
    stage: str | None = None
    mode: str | None = None
    concurrency: int | None = None
    exit_code: int | None = None
    archive: Path | None = None
    group_dir: Path | None = None
    pressure: bool = False
    startup_failed: bool = False
    stage_log: Path | None = None
    expected: int | None = None
    generic_accuracy: bool = False
    result: dict | None = None


def argument(argv: list[str], option: str) -> str | None:
    for index, value in enumerate(argv):
        if value == option:
            return argv[index + 1] if index + 1 < len(argv) else None
        if value.startswith(option + "="):
            return value.split("=", 1)[1]
    return None


def experiment_directory(text: str) -> str | None:
    entries = re.findall(r"Current exp folder: (.+)$", text, re.MULTILINE)
    return entries[-1].strip() if entries else None


def read_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{path} 应为 JSON 对象")
    return value


def accuracy_input(directory: Path, stage: str) -> Path:
    return directory / ("gpqa-input.json" if stage == "accuracy" else f"{stage}-input.json")


def gpqa_result(result: dict) -> bool:
    return "accuracy_percent" in result or "expected_questions" in result


def _deployment(directory):
    import yaml

    path = directory / "deployment.yaml"
    if path.is_file():
        try:
            return yaml.safe_load(path.read_bytes()) or {}
        except yaml.YAMLError as error:
            raise ValueError(f"{path}: {error}") from error
    return {}


def _log_location(log):
    # Only the invocation and the experiment-directory marker locate the native run.
    with log.open(encoding="utf-8", errors="replace") as stream:
        first = stream.readline()
        argv = shlex.split(first) if "ais_bench" in first else []
        directory = experiment_directory(first) or next(
            (location for line in stream if (location := experiment_directory(line))), None
        )
    return argv, Path(directory) if directory else None


def _decode(group_dir, config):
    role = client_role(config)
    node = config.get(role)
    if not node:
        launch = group_dir / "launch.json"
        if launch.is_file():
            from ..launch_record import launch_services

            services = launch_services(group_dir)
            node = services.get("server") or services.get(role)
    if not node or not (node.get("host") and node.get("container")):
        raise ValueError(f"{group_dir} 缺少测评节点的 host/container")
    return node["host"], node["container"]


def _group_source(directory, config, unit, mode, stage):
    exits_path = directory / "benchmark-exits.json"
    try:
        exits = json.loads(exits_path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        exits = {}
    benchmark = config.get("benchmark", {})
    if benchmark.get("tasks") == []:
        return RunSource(unit, None, group=directory.name, mode="serve", group_dir=directory)
    plan = {s.id: s for s in stages(benchmark)} if "tasks" in benchmark else {}
    saved = read_object(directory / "benchmark-results.json")
    if not stage:
        try:
            current = (directory / ".active-stage").read_text().strip()
        except FileNotFoundError:
            current = None
        if current and stage_kind(current) and mode in {"auto", stage_kind(current)}:
            stage = current
    logs = [log for log in directory.glob("*.log") if stage_kind(log.stem)
            and mode in {"auto", stage_kind(log.stem)} and (stage is None or stage == log.stem)]
    # bindfs 的日志时间戳可能相同，此时按已有退出记录的执行顺序区分已完成档位。
    completion_order = {label: index for index, label in enumerate(exits)}
    log = max(logs, key=lambda p: (p.stem not in exits, p.stat().st_mtime_ns, completion_order.get(p.stem, -1)),
              default=None)
    if log:
        stage = log.stem
    elif not stage:
        stage = next((s for s in reversed(exits) if stage_kind(s) and mode in {"auto", stage_kind(s)}), None)
        if not stage:
            stage = next((s for s in reversed(saved) if stage_kind(s) and mode in {"auto", stage_kind(s)}), None)
        if not stage and mode in {"auto", "accuracy"}:
            inputs = sorted(directory.glob("accuracy-*-input.json"))
            if inputs:
                stage = inputs[-1].name.removesuffix("-input.json")
            elif accuracy_input(directory, "accuracy").is_file():
                stage = "accuracy"
    if stage and plan and stage not in plan:
        return None
    selected = plan.get(stage)
    kinds = {task["kind"] for task in tasks(benchmark)}
    if stage:
        stage_mode = stage_kind(stage)
    elif len(kinds) == 1:
        stage_mode = next(iter(kinds))
    elif mode in {"perf", "accuracy"}:
        stage_mode = mode
    else:
        stage_mode = next((s.kind for s in plan.values()), "perf")
    if selected is None and not stage and stage_mode == "accuracy":
        selected = next((s for s in plan.values() if s.kind == "accuracy"), None)
    archive = directory / "aisbench-results.tar.gz"
    archive = archive if archive.is_file() else None
    argv, native = _log_location(log) if log else ([], None)
    invocation = argv or (selected.args if selected else ())
    batch_size = option_value(invocation, "--batch-size")
    load = perf_stage_parts(stage) if stage else None
    concurrency = int(batch_size) if batch_size else (load[1] if load else None)
    result = saved.get(stage, {})
    expected = result.get("expected") or (selected.num_prompts if selected else None) or option_value(invocation, "--num-prompts")
    generic = False
    if stage_mode == "accuracy":
        input_path = accuracy_input(directory, stage) if stage else None
        metadata = read_object(input_path) if input_path else {}
        expected = metadata.get("expected") or result.get("expected_questions") or expected
        known_gpqa = (bool(selected and selected.gpqa_dataset) or gpqa_result(result)
                      or (input_path is not None and input_path.is_file())
                      or (not plan and stage in {None, "accuracy"} and "scores" not in result))
        if not known_gpqa and archive and stage and "scores" not in result:
            known_gpqa, native_result = native_accuracy(archive, stage=stage, group=directory.name)
            result = native_result or result
            if known_gpqa and expected is None:
                expected = result.get("expected")
        generic = not known_gpqa
    decode = _decode(directory, config) if native and not archive and not generic else None
    if stage_mode == "accuracy" and archive:
        native = archive
    return RunSource(unit, native, decode, directory.name, stage, stage_mode, concurrency,
                     exits.get(stage), archive, directory,
                     option_value(invocation, "--mode", "-m") == "pressure", stage_log=log,
                     expected=int(expected) if expected else None, generic_accuracy=generic, result=result)


def _group_marker(directory):
    return (any((directory / name).is_file() for name in ("launch.json", "startup.json", ".active-stage",
                                                          "benchmark-exits.json", "aisbench-results.tar.gz"))
            or any(stage_kind(log.stem) for log in directory.glob("*.log")))


def experiment_sources(directory: Path, *, unit=None, mode="auto", group=None, stage=None, active=False) -> list[RunSource]:
    if group and (Path(group).name != group or group in {".", ".."}):
        return []
    if (directory / "deployment.yaml").is_file():
        config = _deployment(directory)
        names = [group] if group else config.get("groups", {})
        if names:
            groups = [directory / name for name in names if (directory / name).is_dir()]
        else:
            groups = [p for p in directory.iterdir() if p.is_dir() and _group_marker(p)]
        if not groups and _group_marker(directory):
            groups = [directory]
        elif not groups and len(names) == 1:
            groups = [directory / next(iter(names))]
    elif _group_marker(directory) or ((directory.parent / "deployment.yaml").is_file()
                                      and directory.name in _deployment(directory.parent).get("groups", {})):
        config = _deployment(directory.parent)
        groups = [directory]
    else:
        config = {}
        groups = [p.parent for p in directory.glob("*/launch.json") if not group or p.parent.name == group]
    if active and len(groups) > 1:
        groups = [p for p in groups if not (p / "aisbench-results.tar.gz").exists()]
    return [source for p in sorted(groups) if (source := _group_source(p, config, unit, mode, stage))]


def native_source(path: Path, unit=None, *, group=None, stage=None, argv=()) -> RunSource:
    options = native_options(path)
    native_mode = option_value(argv, "--mode", "-m") or options.get("mode")
    load = perf_stage_parts(stage) if stage else None
    concurrency = options.get("batch_size") or option_value(argv, "--batch-size") or (load[1] if load else None)
    if stage:
        mode = stage_kind(stage)
    elif native_mode in {"perf", "pressure", "perf_viz"} or (path / "performances").is_dir():
        mode = "perf"
    elif native_mode or (path / "predictions").is_dir() or (path / "results").is_dir():
        mode = "accuracy"
    elif (path / "status_tmp").is_dir():
        mode = "perf"
    else:
        mode = None
    expected = option_value(argv, "--num-prompts") or options.get("num_prompts")
    is_gpqa, result = native_accuracy(path) if mode == "accuracy" and path.is_dir() else (False, {})
    expected = expected or (result.get("expected") if is_gpqa else None)
    return RunSource(unit, path, group=group, stage=stage, mode=mode,
                     concurrency=int(concurrency) if concurrency else None, pressure=native_mode == "pressure",
                     expected=int(expected) if expected else None, generic_accuracy=mode == "accuracy" and not is_gpqa,
                     result=result)


def standalone_sources(directory: Path, *, unit=None, group=None, mode="auto", stage=None) -> list[RunSource]:
    def choices(parent):
        return [p for p in parent.iterdir() if p.is_dir() and stage_kind(p.name)
                and mode in {"auto", stage_kind(p.name)} and (stage is None or p.name == stage)]

    if not directory.is_dir():
        return []
    results = []
    is_group = bool(choices(directory))
    root = directory.parent if is_group else directory
    plan = {s.id: s for s in stages(read_object(root / "benchmark-plan.json"))}
    candidates = [directory] if is_group else ([directory / group] if group else directory.iterdir())
    for parent in candidates:
        if not parent.is_dir() or not (available := choices(parent)):
            continue
        selected = max(available, key=lambda p: p.stat().st_mtime_ns)
        run = max((p for p in selected.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime_ns, default=None)
        result = read_object(parent / "benchmark-results.json").get(selected.name, {})
        if run:
            source = native_source(run, unit, group=parent.name, stage=selected.name)
        else:
            source = RunSource(unit, None, group=parent.name, stage=selected.name, mode=stage_kind(selected.name))
        config = plan.get(selected.name)
        expected = result.get("expected") or (config.num_prompts if config else None) or source.expected
        generic = source.generic_accuracy
        if source.mode == "accuracy":
            input_path = accuracy_input(parent, selected.name)
            metadata = read_object(input_path)
            expected = metadata.get("expected") or result.get("expected_questions") or expected
            if (config and config.gpqa_dataset) or gpqa_result(result) or input_path.is_file():
                generic = False
            elif "scores" in result or not run:
                generic = True
        load = perf_stage_parts(selected.name)
        results.append(replace(source, expected=expected, result=result or source.result, generic_accuracy=generic,
                               concurrency=source.concurrency or (load[1] if load else None),
                               pressure=source.pressure or bool(config and option_value(config.args, "--mode", "-m") == "pressure"),
                               group_dir=parent if not run else None))
    return results
