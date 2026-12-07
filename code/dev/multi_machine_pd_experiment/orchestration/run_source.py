"""Resolve run directories, stages and log locations for experiment status."""

import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from aisbench.perf.progress import native_options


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


def _stage_mode(stage):
    return "accuracy" if stage == "accuracy" else "perf"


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
    node = config.get("decode")
    if not node:
        launch = group_dir / "launch.json"
        entries = json.loads(launch.read_bytes()) if launch.is_file() else []
        node = entries[1] if len(entries) >= 2 else {}
    if not (node.get("host") and node.get("container")):
        raise ValueError(f"{group_dir} 缺少 decode 节点的 host/container")
    return node["host"], node["container"]


def _group_source(directory, config, unit, mode, stage):
    exits_path = directory / "benchmark-exits.json"
    try:
        exits = json.loads(exits_path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        exits = {}
    logs = [log for log in directory.glob("*.log") if log.stem == "accuracy" or re.fullmatch(r"perf-c\d+", log.stem)]
    if stage:
        logs = [log for log in logs if log.stem == stage]
    if mode != "auto" and any(_stage_mode(log.stem) == mode for log in logs):
        logs = [log for log in logs if _stage_mode(log.stem) == mode]
    # bindfs 的日志时间戳可能相同，此时按已有退出记录的执行顺序区分已完成档位。
    completion_order = {label: index for index, label in enumerate(exits)}
    log = max(logs, key=lambda p: (p.stem not in exits, p.stat().st_mtime_ns, completion_order.get(p.stem, -1)),
              default=None)
    if log:
        stage = log.stem
    benchmark = config.get("benchmark", {})
    if stage:
        stage_mode = _stage_mode(stage)
    elif benchmark.get("accuracy_config") and not benchmark.get("perf_config"):
        stage_mode = "accuracy"
    elif benchmark.get("perf_config") and not benchmark.get("accuracy_config"):
        stage_mode = "perf"
    else:
        stage_mode = "perf" if mode == "auto" else mode
    archive = directory / "aisbench-results.tar.gz"
    archive = archive if archive.is_file() else None
    argv, native = _log_location(log) if log else ([], None)
    batch_size = argument(argv, "--batch-size")
    concurrency = int(batch_size) if batch_size else None
    decode = _decode(directory, config) if native and not archive else None
    if stage_mode == "accuracy" and archive:
        native = archive
    return RunSource(unit, native, decode, directory.name, stage, stage_mode, concurrency,
                     exits.get(stage), archive, directory, argument(argv, "--mode") == "pressure", stage_log=log)


def _group_marker(directory):
    return ((directory / "launch.json").is_file() or (directory / "accuracy.log").is_file()
            or any(directory.glob("perf-c*.log")) or (directory / "benchmark-exits.json").is_file())


def pd_sources(directory: Path, *, unit=None, mode="auto", group=None, stage=None, active=False) -> list[RunSource]:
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
    return [_group_source(p, config, unit, mode, stage) for p in sorted(groups)]


def native_source(path: Path, unit=None, *, group=None, stage=None, argv=()) -> RunSource:
    options = native_options(path) if not argv and (path / "configs").is_dir() else {}
    native_mode = argument(argv, "--mode") or options.get("mode")
    concurrency = argument(argv, "--batch-size") or options.get("batch_size")
    if native_mode in {"perf", "pressure", "perf_viz"} or (path / "performances").is_dir():
        mode = "perf"
    elif stage or native_mode:
        mode = _stage_mode(stage) if stage else "accuracy"
    elif (path / "status_tmp").is_dir() and not (path / "predictions").is_dir():
        mode = "perf"
    else:
        mode = None
    return RunSource(unit, path, group=group, stage=stage, mode=mode,
                     concurrency=int(concurrency) if concurrency else None, pressure=native_mode == "pressure")


def standalone_sources(directory: Path, *, unit=None, group=None, mode="auto") -> list[RunSource]:
    def stages(parent):
        return [p for p in parent.iterdir() if p.is_dir() and (p.name == "accuracy" or re.fullmatch(r"perf-c\d+", p.name))
                and mode in {"auto", _stage_mode(p.name)}]

    if not directory.is_dir():
        return []
    results = []
    candidates = [directory] if stages(directory) else ([directory / group] if group else directory.iterdir())
    for parent in candidates:
        if not parent.is_dir() or not (choices := stages(parent)):
            continue
        stage = max(choices, key=lambda p: p.stat().st_mtime_ns)
        runs = [p for p in stage.iterdir() if p.is_dir()]
        run = max(runs, key=lambda p: p.stat().st_mtime_ns, default=None)
        if run:
            results.append(native_source(run, unit, group=parent.name, stage=stage.name))
        else:
            results.append(RunSource(unit, None, group=parent.name, stage=stage.name,
                                     mode=_stage_mode(stage.name), group_dir=parent))
    return results
