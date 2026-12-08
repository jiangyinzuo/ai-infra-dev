"""Report deployment logs and AISBench status for P/D experiments."""

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from aisbench.gpqa import progress as accuracy
from aisbench.perf import progress as perf

from .run_source import RunSource, native_source, pd_sources, standalone_sources


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", nargs="?", help="实验输出目录，也支持 AISBench 运行目录、GPQA 预测 JSONL、tar 归档和 -")
    parser.add_argument("--mode", choices=("auto", "accuracy", "perf"), default="auto", help="默认自动识别 GPQA 精度或性能测评")
    parser.add_argument("--unit", help="查询指定 systemd 服务最后一次运行，默认列出所有正在运行的组")
    parser.add_argument("--system", action="store_true", help="查询系统服务，默认查询 systemd 用户服务")
    parser.add_argument("-a", "--all", action="store_true", help="列出本地执行过的 P/D 实验及结果目录")
    accuracy.add_arguments(parser)


def _performance(source: RunSource) -> dict:
    directory = source.directory
    if source.archive and source.stage:
        data = perf.archived_snapshot(source.archive, source.group, source.stage, directory.name if directory else None)
    elif source.decode:
        from ..remote_process import in_container

        # Run the same dependency-free reader beside the files; transfer only counts.
        command = in_container(*source.decode, "python3", "-I", "-c", Path(perf.__file__).read_text(),
                               str(directory), "pressure" if source.pressure else "perf")
        data = json.loads(subprocess.check_output(command, timeout=30))
    elif directory:
        data = perf.snapshot(directory, pressure=source.pressure)
    else:
        data = {**dict.fromkeys(perf.COUNTS), "tasks": [], "observed_at": None, "concurrency": None,
                "status": "waiting" if source.stage else "starting"}
        if source.startup_failed:
            data["status"] = "failed"
    if source.exit_code is not None:
        data["status"] = "failed" if source.exit_code else perf.terminal_status(data)
    if source.concurrency is not None:
        data["concurrency"] = source.concurrency
    path = source.archive or directory or source.group_dir
    return {"mode": "perf", "source": str(path) if path else None, "unit": source.unit,
            "group": source.group, "stage": source.stage, **data}


def _remote_accuracy(decode: tuple[str, str], directory: str):
    from ..remote_process import in_container

    command = in_container(*decode, "tar", "--ignore-failed-read", "-C", directory,
                           "--exclude=*.db*", "-cf", "-", "--", "predictions")
    with tempfile.TemporaryFile() as output:
        subprocess.run(command, stdout=output, timeout=30, check=True)
        output.seek(0)
        with tarfile.open(fileobj=output, mode="r|") as archive:
            try:
                return accuracy.archive_snapshot(archive, directory)
            except accuracy.NoPredictions:
                # The first prediction may still be in flight.
                return {}, None


def _accuracy(args: argparse.Namespace, source: RunSource) -> dict:
    directory = str(source.directory) if source.directory is not None else None
    if directory is None:
        rows, observed_at = {}, args.at
    elif source.decode is not None:
        rows, write_time = _remote_accuracy(source.decode, directory)
        observed_at = args.at or write_time
    else:
        rows, observed_at = accuracy.snapshot(directory, args.at)
    report = {"source": directory, "unit": source.unit, **accuracy.report(args, rows, observed_at)}
    if source.unit or source.group:
        report["group"] = source.group
    return report


def _inputs(args):
    if args.source is None:
        from .systemd_source import discover

        return discover(args.unit, system=args.system, mode=args.mode)
    path = Path(args.source).expanduser()
    if path.is_dir():
        if groups := pd_sources(path, mode=args.mode):
            return groups
        native = native_source(path)
        if not native.mode and not (path / "predictions").is_dir() and (standalone := standalone_sources(path, mode=args.mode)):
            return standalone
        return [native]
    if args.source != "-" and not path.is_file():
        raise ValueError(f"AISBench 结果路径不存在：{path}")
    return [RunSource(None, path, mode="accuracy")]


def _log_paths(source: RunSource) -> dict[str, str | list[str]]:
    paths: dict[str, str | list[str]] = {}
    if source.stage_log is not None:
        paths["aisbench"] = [str(source.stage_log.absolute())]
    if source.group_dir is not None:
        for role in ("prefill", "decode", "proxy"):
            path = source.group_dir / f"{role}.log"
            if path.is_file():
                paths[role] = str(path.absolute())
    elif source.directory is not None:
        logs = source.directory / "logs"
        files = sorted(str(path.absolute()) for path in logs.rglob("*")
                       if path.suffix in {".out", ".log"} and path.is_file())
        if files:
            paths["aisbench"] = files
    return paths


def _history(mode: str) -> list[dict]:
    import sys

    import yaml

    from ..deployment import load_snapshot
    from .deadline import controller_state
    from .run_registry import historical_runs, registered_runs, state_dir

    reports = []
    for output in historical_runs() | registered_runs(state_dir()):
        try:
            run_id = (output / "run-id").read_text().strip()
            config = load_snapshot(output / "deployment.yaml")
            status = controller_state(output)
            prefill_host, decode_host = (config[role]["host"] for role in ("prefill", "decode"))
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
            print(f"{output}: {error}", file=sys.stderr)
            continue
        benchmark = config.get("benchmark", {})
        if mode != "auto" and not benchmark.get(f"{mode}_config"):
            continue
        reports.append({
            "run_id": run_id,
            "output": str(output),
            "status": status,
            "prefill_host": prefill_host,
            "decode_host": decode_host,
            "groups": [name for name in config.get("groups", {}) if (output / name).is_dir()],
        })
    return sorted(reports, key=lambda report: (report["run_id"], report["output"]), reverse=True)


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.all:
        if args.source is not None or args.unit or args.system or args.total != 198 or any(
            getattr(args, key) is not None for key in ("start", "at", "previous", "previous_at", "target_correct")
        ):
            parser.error("--all 仅支持与 --mode 一起使用")
        print(json.dumps(_history(args.mode), ensure_ascii=False, indent=2))
        return 0
    if args.source is not None and (args.unit or args.system):
        parser.error("有显式输入时无需指定 --unit 或 --system")
    accuracy.validate(args, parser)
    automatic = args.source is None and args.unit is None
    if automatic and args.previous:
        parser.error("--previous 只比较同一次运行，请指定 --unit 或预测文件、目录或归档")
    errors = (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError)
    reports = []
    failed = False
    try:
        for source in _inputs(args):
            try:
                if args.mode == "perf" and source.mode is None:
                    if automatic:
                        continue
                    raise ValueError(f"{source.directory} 中没有 AISBench 性能状态、汇总或实验元数据")
                if source.mode and args.mode not in ("auto", source.mode):
                    if automatic:
                        continue
                    raise ValueError(f"测评模式为 {source.mode}，与 --mode {args.mode} 不匹配")
                report = _performance(source) if source.mode == "perf" else _accuracy(args, source)
            except accuracy.NoPredictions:
                if automatic:
                    continue
                raise
            except errors as error:
                if not automatic:
                    raise
                failed = True
                report = {"unit": source.unit, "group": source.group, "error": str(error)}
            if paths := _log_paths(source):
                report["log_paths"] = paths
            reports.append(report)
    except errors as error:
        parser.error(str(error))
    print(json.dumps(reports if automatic or len(reports) != 1 else reports[0], ensure_ascii=False, indent=2))
    return int(failed)
