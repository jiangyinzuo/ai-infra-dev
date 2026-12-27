"""Report deployment lifecycle and AISBench status for experiments."""

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from aisbench.gpqa import progress as accuracy
from aisbench.perf import progress as perf
from aisbench.plan import stage_kind, tasks

from ..records import launch_services, read_object, service_log_path
from ..topology import backend_roles
from .run_source import (
    RunSource,
    experiment_sources,
    native_source,
    service_only,
    standalone_sources,
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", nargs="?", help="实验输出目录，也支持 AISBench 运行目录、GPQA 预测 JSONL、tar 归档和 -")
    parser.add_argument("--mode", choices=("auto", "accuracy", "perf", "serve"), default="auto", help="按测评类型或纯启动筛选")
    parser.add_argument("--stage", help="查询指定测评阶段，如 perf-short-c08 或 accuracy-gpqa")
    parser.add_argument("--unit", help="查询该 systemd 用户服务最近一次登记的实验；默认列出所有正在运行的实验组")
    parser.add_argument("--system", action="store_true", help="仅查询登记在 systemd 系统服务下的实验")
    parser.add_argument("-a", "--all", action="store_true", help="列出本地实验及各组已保存的测评结果")
    accuracy.add_arguments(parser)
    parser.set_defaults(total=None)


def _performance(source: RunSource) -> dict:
    directory = source.directory
    reuse = source.reused_run
    if source.archive and source.stage:
        run = reuse if source.managed_stage else (directory.name if directory and directory != source.archive else None)
        data = perf.archived_snapshot(source.archive, source.group, source.stage, run)
    elif source.decode:
        from ..remote_process import in_container

        command = in_container(*source.decode, "python3", "-I", "-c", Path(perf.__file__).read_text(),
                               str(directory / reuse if reuse else directory), "pressure" if source.pressure else "perf",
                               "1" if source.managed_stage and not reuse else "0")
        data = json.loads(subprocess.check_output(command, timeout=30))
    elif directory:
        data = perf.snapshot(directory / reuse if reuse else directory, pressure=source.pressure,
                             known=source.stage is not None, managed=source.managed_stage and not reuse)
    else:
        data = {**dict.fromkeys(perf.COUNTS), "tasks": [], "observed_at": None, "concurrency": None,
                "status": "waiting" if source.stage else "starting"}
        if source.startup_failed:
            data["status"] = "failed"
    if source.exit_code is not None:
        data["status"] = "failed" if source.exit_code else perf.terminal_status(data)
    native_expected = data.pop("expected", None)
    expected = source.expected or native_expected
    if expected is not None and not source.pressure and len(data["tasks"]) <= 1:
        if data["status"] == "finished" and data["successful"] != expected:
            data["status"] = "incomplete"
        data["total"] = expected
    if data["concurrency"] is None:
        data["concurrency"] = source.concurrency
    path = source.archive or directory or source.group_dir
    return {"mode": "perf", "source": str(path) if path else None, "unit": source.unit,
            "group": source.group, "stage": source.stage, **data}


def _remote_accuracy(decode: tuple[str, str], directory: str, reuse: str | None = None):
    from ..remote_process import in_container

    script = """\
import sys
import tarfile
from pathlib import Path

root = Path(sys.argv[1])
reuse = sys.argv[2]
base = root / reuse if reuse else root
direct = base / 'predictions'
if direct.is_dir():
    predictions = [direct]
else:
    candidates = sorted((path for path in base.glob('*/predictions') if path.is_dir()), reverse=True)
    predictions = candidates[:1]
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as archive:
    for path in predictions:
        for pattern in ('*/GPQA_diamond.jsonl', '*/GPQA_diamond_failed.jsonl', '*/tmp/tmp_*.jsonl'):
            for file in path.glob(pattern):
                try:
                    archive.add(file, arcname=str(file.relative_to(path.parent)), recursive=False)
                except FileNotFoundError:
                    pass  # AISBench can consolidate a temporary shard during collection.
"""
    command = in_container(*decode, "python3", "-c", script, directory, reuse or "")
    with tempfile.TemporaryFile() as output:
        subprocess.run(command, stdout=output, timeout=30, check=True)
        output.seek(0)
        with tarfile.open(fileobj=output, mode="r|") as archive:
            try:
                return accuracy.archive_snapshot(archive, directory)
            except accuracy.NoPredictions:
                # The stage root can exist before AISBench creates its native timestamp.
                return {}, None


def _remote_generic_accuracy(decode: tuple[str, str], directory: str, reuse: str | None = None) -> dict:
    from ..remote_process import in_container

    script = """\
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
reuse = sys.argv[2]
base = root / reuse if reuse else root
candidates = [base] if (base / 'predictions').is_dir() or (base / 'results').is_dir() else sorted(
    (p for p in base.iterdir() if p.is_dir() and ((p / 'predictions').is_dir() or (p / 'results').is_dir())),
    reverse=True,
)[:1]
datasets = {}
scores = {}
latest_mtime = None

def note_time(path):
    global latest_mtime
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return
    if latest_mtime is None or mtime > latest_mtime:
        latest_mtime = mtime

for run in candidates:
    pred_root = run / 'predictions'
    if pred_root.is_dir():
        for model_dir in sorted(p for p in pred_root.iterdir() if p.is_dir()):
            rows_by_ds = {}
            files = (
                list(model_dir.glob('*.jsonl'))
                + list(model_dir.glob('tmp/tmp_*.jsonl'))
            )
            for file in files:
                note_time(file)
                failed_file = file.name.endswith('_failed.jsonl')
                fallback_ds = file.stem.removesuffix('_failed') if file.parent == model_dir else None
                try:
                    lines = file.read_text(encoding='utf-8', errors='replace').splitlines()
                except OSError:
                    continue
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    ds = row.get('data_abbr') or fallback_ds
                    idx = row.get('id')
                    success = False if failed_file and 'success' not in row else row.get('success')
                    if not isinstance(ds, str) or not ds or type(idx) is not int or type(success) is not bool:
                        continue
                    bucket = rows_by_ds.setdefault(ds, {})
                    prev = bucket.get(idx)
                    if prev is None or (success and not prev):
                        bucket[idx] = success
            for ds, bucket in rows_by_ds.items():
                succ = sum(1 for ok in bucket.values() if ok)
                datasets[ds] = {
                    'completed': len(bucket),
                    'successful': succ,
                    'failed': len(bucket) - succ,
                }
    res_root = run / 'results'
    if res_root.is_dir():
        for res_file in sorted(res_root.glob('*/*.json')):
            note_time(res_file)
            ds = res_file.stem
            key = f'{res_file.parent.name}/{ds}'
            try:
                data = json.loads(res_file.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and not data.get('error'):
                metrics = {k: v for k, v in data.items() if k != 'details' and type(v) in (int, float)}
                if metrics:
                    scores[key] = metrics
                    datasets.setdefault(ds, {})['scores'] = metrics

observed_at = datetime.fromtimestamp(latest_mtime, tz=timezone.utc).isoformat() if latest_mtime else None
print(json.dumps({'datasets': datasets, 'scores': scores, 'observed_at': observed_at}))
"""
    command = in_container(*decode, "python3", "-c", script, directory, reuse or "")
    return json.loads(subprocess.check_output(command, timeout=30))


def _accuracy(args: argparse.Namespace, source: RunSource) -> dict:
    directory = str(source.directory) if source.directory is not None else None
    if source.generic_accuracy:
        result = dict(source.result or {})
        live = _remote_generic_accuracy(source.decode, directory, source.reused_run) if directory and source.decode else {}
        if live.get("scores") and not result.get("scores"):
            result["scores"] = live["scores"]
        if live.get("datasets"):
            result["datasets"] = live["datasets"]
        if live.get("observed_at"):
            result["observed_at"] = live["observed_at"]
        if source.expected is not None and "total" not in result:
            result["total"] = source.expected
        has_live_rows = any(item.get("completed", 0) > 0 for item in (result.get("datasets") or {}).values())
        status = ("failed" if source.exit_code or source.startup_failed else "finished" if result.get("complete")
                  else "incomplete" if source.exit_code == 0 or source.archive or result.get("scored")
                  else "running" if result.get("scores") or has_live_rows else "waiting")
        path = directory or (str(source.group_dir) if source.group_dir else None)
        return {**result, "mode": "accuracy", "source": path, "unit": source.unit, "group": source.group,
                "stage": source.stage, "status": status}
    if directory is None:
        rows, observed_at = {}, args.at
    elif source.decode is not None:
        rows, write_time = _remote_accuracy(source.decode, directory, source.reused_run)
        observed_at = args.at or write_time
    else:
        try:
            rows, observed_at = accuracy.snapshot(directory, args.at, stage=source.stage if source.archive else None)
        except accuracy.NoPredictions:
            if not (source.stage or (source.directory and source.directory.is_dir())):
                raise
            rows, observed_at = {}, args.at
    report = {"source": directory, "unit": source.unit, **accuracy.report(args, rows, observed_at, stage=source.stage)}
    if source.stage and source.stage != "accuracy":
        report.update(mode="accuracy", stage=source.stage)
    if source.stage or source.mode == "accuracy":
        if source.exit_code or source.startup_failed:
            report["status"] = "failed"
        elif (source.result or {}).get("complete") or (report["successful"] == args.total and not report["failed"]):
            report["status"] = "finished"
        elif source.exit_code == 0 or source.archive:
            report["status"] = "incomplete" if rows else "completed_without_results"
        else:
            report["status"] = "running" if rows else "waiting"
    if source.unit or source.group:
        report["group"] = source.group
    return report


def _serve(source):
    from .deadline import controller_state

    directory = source.group_dir
    record = read_object(directory / "startup.json")
    state = controller_state(directory.parent)
    if source.paused:
        state = "paused"
    pending = {"running": "starting", "paused": "not_started"}.get(state, "unknown")
    startup = "failed" if source.startup_failed or (directory / "error.txt").is_file() else pending
    return {"mode": "serve", "unit": source.unit, "group": source.group, "source": str(directory),
            "status": state, "startup_status": record.get("status", startup), "elapsed_seconds": record.get("elapsed_seconds")}


def _sync_remote_if_needed(path: Path, probed: dict[Path, str] | None = None) -> None:
    from .remote_controller import (
        TERMINAL_STATES,
        is_remote_controller_process,
        load_remote_controller,
        remote_controller_state,
        sync_remote_artifacts,
    )

    if is_remote_controller_process():
        return
    root = path if load_remote_controller(path) is not None else (
        path.parent if load_remote_controller(path.parent) is not None else None
    )
    if root is None or (root / ".remote-synced").is_file():
        return
    record = load_remote_controller(root)
    if record is None:
        return
    state, _ = remote_controller_state(record)
    if probed is not None:
        probed[root.resolve()] = state
    terminal = state in TERMINAL_STATES
    if sync_remote_artifacts(root, include_logs=terminal) and terminal:
        (root / ".remote-synced").write_text(state + "\n", encoding="utf-8")


def _remote_controller_info(source: RunSource, probed: dict[Path, str] | None = None) -> dict | None:
    from .remote_controller import (
        is_remote_controller_process,
        load_remote_controller,
        remote_controller_state,
    )

    if is_remote_controller_process() or source.group_dir is None:
        return None
    root = source.group_dir.parent
    record = load_remote_controller(root)
    if record is None:
        return None
    if (root / ".remote-synced").is_file():
        state = (root / ".remote-synced").read_text(encoding="utf-8").strip() or "finished"
    elif probed is not None and root.resolve() in probed:
        state = probed[root.resolve()]
    else:
        state, _ = remote_controller_state(record)
    return {"host": record.host, "unit": record.unit, "state": state, "remote_dir": record.remote_dir}


def _inputs(args, probed: dict[Path, str] | None = None):
    if args.source is None:
        from .run_registry import discover

        return discover(args.unit, system=args.system, mode=args.mode, stage=args.stage)
    path = Path(args.source).expanduser()
    if path.is_dir():
        _sync_remote_if_needed(path, probed)
        if groups := experiment_sources(path, mode=args.mode, stage=args.stage):
            return groups
        if stage_kind(path.name) and args.stage in {None, path.name} and (
            sources := standalone_sources(path.parent, mode=args.mode, stage=path.name)
        ):
            return sources
        native = native_source(path)
        if not native.mode and not (path / "predictions").is_dir() and (
            standalone := standalone_sources(path, mode=args.mode, stage=args.stage)
        ):
            return standalone
        if args.stage:
            if args.stage != path.parent.name:
                raise ValueError(f"{path} 中没有测评阶段 {args.stage}")
            return [native_source(path, stage=args.stage)]
        return [native]
    if args.source != "-" and not path.is_file():
        raise ValueError(f"AISBench 结果路径不存在：{path}")
    if args.stage and path.name.endswith((".tar", ".tgz", ".tar.gz")):
        if path.name == "aisbench-results.tar.gz" and (groups := experiment_sources(path.parent, stage=args.stage)):
            return groups
        return [RunSource(None, path, stage=args.stage, mode=stage_kind(args.stage), archive=path)]
    return [RunSource(None, path, stage=args.stage, mode="accuracy")]


def _log_paths(source: RunSource) -> dict[str, str | list[str]]:
    paths: dict[str, str | list[str]] = {}
    if source.stage_log is not None:
        paths["aisbench"] = [str(source.stage_log.absolute())]
    if source.group_dir is not None:
        group = source.group_dir
        if (startup := group / "startup.json").is_file():
            paths["startup"] = str(startup.absolute())
        if (log := group.parent / "host-prepare.log").is_file():
            paths["host_prepare"] = str(log.absolute())
        if (log := group.parent / "memcache-meta.log").is_file():
            paths["memcache_meta"] = str(log.absolute())
        setup = group.parent / "setup-logs" / group.name
        services = launch_services(group) if (group / "launch.json").is_file() else {}
        for role in ("server", "prefill", "decode", "proxy"):
            entry = services.get(role, {})
            logs = {
                role: service_log_path(group, role, entry),
                f"{role}_prepare": service_log_path(setup, role, entry, "-prepare.log"),
                f"{role}_container_prepare": group.parent / f"{role}-container-prepare.log",
                f"{role}_source_prepare": group.parent / f"{role}-source-prepare.log",
                f"{role}_source_freeze": group.parent / f"{role}-source-freeze.log",
                f"{role}_preflight": service_log_path(group, role, entry, "-preflight.log"),
                f"{role}_devices": group / f"{role}-devices.log",
            }
            paths.update({key: str(path.absolute()) for key, path in logs.items() if path.is_file()})
    elif source.directory is not None:
        logs = source.directory / "logs"
        files = sorted(str(path.absolute()) for path in logs.rglob("*")
                       if path.suffix in {".out", ".log"} and path.is_file())
        if files:
            paths["aisbench"] = files
    return paths


def _history(mode: str) -> list[dict]:
    import sys

    from ..deployment import load_snapshot
    from ..yaml_compat import YAMLError
    from .deadline import controller_state
    from .history_results import group_results, summary_rows
    from .run_registry import historical_runs, registered_runs, state_dir

    reports = []
    for output in historical_runs() | registered_runs(state_dir()):
        try:
            _sync_remote_if_needed(output)
            run_id = (output / "run-id").read_text().strip()
            config = load_snapshot(output / "deployment.yaml")
            status = controller_state(output)
            hosts = {f"{role}_host": config[role]["host"] for role in backend_roles(config) if role in config}
        except (OSError, ValueError, TypeError, KeyError, YAMLError) as error:
            print(f"{output}: {error}", file=sys.stderr)
            continue
        benchmark = config.get("benchmark", {})
        modes = {"serve"} if service_only(output, benchmark) else {task["kind"] for task in tasks(benchmark)}
        if mode != "auto" and mode not in modes:
            continue
        groups = [name for name in config.get("groups", {}) if (output / name).is_dir()]
        summaries = {}
        if mode != "accuracy" and modes != {"serve"}:
            try:
                summaries = summary_rows(output)
            except (OSError, ValueError, KeyError) as error:
                print(f"{output}: {error}", file=sys.stderr)
        reports.append({
            "run_id": run_id,
            "output": str(output),
            "status": status,
            **hosts,
            "groups": groups,
            "results_by_group": {
                name: group_results(output / name, mode, benchmark, summaries.get(name, {})) if modes != {"serve"} else {}
                for name in groups
            },
        })
        paths = {name: str(output / name / "startup.json") for name in groups if (output / name / "startup.json").is_file()}
        if paths:
            reports[-1]["startup_by_group"] = paths
    return sorted(reports, key=lambda report: (report["run_id"], report["output"]), reverse=True)


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.all:
        if args.source is not None or args.unit or args.system or args.stage or args.total is not None or any(
            getattr(args, key) is not None for key in ("start", "at", "previous", "previous_at", "target_correct")
        ):
            parser.error("--all 仅支持与 --mode 一起使用")
        print(json.dumps(_history(args.mode), ensure_ascii=False, indent=2))
        return 0
    if args.source is not None and (args.unit or args.system):
        parser.error("有显式输入时无需指定 --unit 或 --system")
    if args.stage and (not stage_kind(args.stage) or args.mode not in {"auto", stage_kind(args.stage)}):
        parser.error(f"无效的测评阶段或与 --mode 不匹配：{args.stage}")
    automatic = args.source is None and args.unit is None
    if automatic and args.previous:
        parser.error("--previous 只比较同一次运行，请指定 --unit 或预测文件、目录或归档")
    errors = (OSError, TypeError, ValueError, subprocess.SubprocessError, tarfile.TarError)
    reports = []
    failed = False
    probed: dict[Path, str] = {}
    try:
        for source in _inputs(args, probed):
            try:
                if args.stage and source.stage != args.stage:
                    if automatic:
                        continue
                    raise ValueError(f"没有测评阶段 {args.stage}")
                if args.mode == "perf" and source.mode is None:
                    if automatic:
                        continue
                    raise ValueError(f"{source.directory} 中没有 AISBench 性能状态、汇总或实验元数据")
                if source.mode and args.mode not in ("auto", source.mode):
                    if automatic:
                        continue
                    raise ValueError(f"测评模式为 {source.mode}，与 --mode {args.mode} 不匹配")
                default_total = source.expected if source.mode == "accuracy" and source.expected else 198
                options = argparse.Namespace(**{**vars(args), "total": default_total if args.total is None else args.total})
                accuracy.validate(options, parser)
                if source.mode == "serve":
                    report = _serve(source)
                elif source.mode == "perf":
                    report = _performance(source)
                else:
                    report = _accuracy(options, source)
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
            if remote_info := _remote_controller_info(source, probed):
                report["remote_controller"] = remote_info
            reports.append(report)
    except errors as error:
        parser.error(str(error))
    print(json.dumps(reports if automatic or len(reports) != 1 else reports[0], ensure_ascii=False, indent=2))
    return int(failed)
