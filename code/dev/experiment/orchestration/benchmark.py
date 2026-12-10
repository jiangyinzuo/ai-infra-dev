"""构造并执行使用原生任务配置的 AISBench 命令。"""

import argparse
import base64
import hashlib
import json
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aisbench.plan import Stage, numbered_stages, option_value, stages
from aisbench.run import build_command
from experiment.deployment import load_deployment, load_snapshot
from experiment.directories import run_directory, runtime_root
from experiment.records import launch_services
from experiment.network import service_network
from experiment.orchestration.results import (
    Accuracy,
    gpqa_questions,
    read_artifacts,
    resume_predictions,
)
from experiment.remote_process import (
    CLEANUP_FAILED,
    CleanupError,
    checkout_path,
    close_process,
    container_home,
    expand_home,
    in_container,
    interrupt_on_signal,
    launch,
    synced_path,
)
from experiment.topology import backend_roles, client_role, endpoint_port


def _run(
    host: str,
    container: str,
    command: list[str],
    log: Path,
    *,
    checkout: Path,
    config_file: Path,
    environment: dict[str, str],
) -> int:
    """执行一档测评，收到中断时回收容器内的进程。"""
    log.write_text(shlex.join(command) + "\n", encoding="utf-8")
    process = launch(
        host, container, command, log, checkout=checkout, environment=environment, config_file=config_file,
        label=f"run · AISBench {log.stem}",
    )
    try:
        return process.wait()
    finally:
        close_process(process, "AISBench", log)


def _commands(config, directory: Path, checkout: Path, home: Path, results_dir: Path, steps, address: str, *,
              source_root: Path | None = None):
    settings = config["benchmark"]
    client = config[client_role(config)]
    tokenizer = settings.get("tokenizer_path") or client["model"]
    for step, stage in steps.items():
        config_file = (directory / stage.config).resolve()
        yield step, stage, config_file, build_command(
            stage, synced_path(config_file, checkout, source_root=source_root), address=address, port=endpoint_port(config),
            model_name=config["served_model"], tokenizer_path=expand_home(tokenizer, home), work_dir=results_dir / stage.id,
        )


def _archive(decode, results: Path, group_dir: Path, logs: Path) -> int:
    command = in_container(decode["host"], decode["container"], "tar", "-C", str(results), "-czf", "-", "--", str(group_dir))
    with tempfile.NamedTemporaryFile(prefix="aisbench-results-", dir=logs, delete=False) as archive:
        partial = Path(archive.name)
        try:
            copy = subprocess.run(command, stdout=archive, timeout=240, check=False)
            if copy.returncode:
                print(f"AISBench archive incomplete. Originals: {results / group_dir}", file=sys.stderr)
                return 1
            partial.replace(logs / "aisbench-results.tar.gz")
        finally:
            partial.unlink(missing_ok=True)
    return 0


def _archive_and_check(config, group_dir: Path, logs: Path) -> int:
    attempted = {stage.id: stage for stage in stages(config["benchmark"])
                 if not _has_options(stage, "--search", "-s") and (logs / f"{stage.id}.log").is_file()}
    if not attempted:
        return 0
    client = config[client_role(config)]
    home = container_home(client)
    results = runtime_root(config, home) / "results"
    if _archive(client, results, group_dir, logs):
        return 1
    attempted = {label: stage for label, stage in attempted.items() if _expects_results(stage)}
    if not attempted:
        return 0
    gpqa, performance, native_scores = read_artifacts(logs / "aisbench-results.tar.gz", attempted)
    report = {}
    for label, stage in attempted.items():
        if stage.kind == "perf":
            count = stage.num_prompts
            native = performance.get(label, {})
            total, success, failed = (native.get(key, {}).get("total") for key in
                                      ("Total Requests", "Success Requests", "Failed Requests"))
            complete = (type(total) is int and total > 0 and total == success and failed == 0
                        and (count is None or count == total))
            report[label] = {"expected": count, "successful": success, "failed": failed,
                             "complete": complete}
        elif stage.gpqa_dataset:
            expected = json.loads((logs / stage.input_file).read_bytes())["expected"]
            report[label] = (gpqa.get(label) or Accuracy("")).report(
                expected, require_details=_has_options(stage, "--dump-eval-details"),
            )
        else:
            report[label] = native_scores[label]
    (logs / "benchmark-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for label, result in report.items():
        if not result["complete"]:
            print(f"{label} 测评产物未达到完成条件，详情见 {logs / 'benchmark-results.json'}", file=sys.stderr)
            if attempted[label].gpqa_dataset and result["successful"]:
                options = shlex.join(["--group", group_dir.name, "--stage", label, "--reuse", str(logs.parent)])
                print(f"可从已保存的 GPQA 预测续跑：{options}", file=sys.stderr)
    return int(any(not result["complete"] for result in report.values()))


def dataset_cache(config: dict, home: Path) -> Path:
    settings = config["benchmark"]
    if path := settings.get("dataset_cache"):
        return Path(expand_home(path, home))
    return runtime_root(config, home) / "aisbench-inputs"


def benchmark_environment(config: dict, home: Path, address: str) -> dict[str, str]:
    no_proxy = f"127.0.0.1,localhost,{address}"
    return {
        "NO_PROXY": no_proxy, "no_proxy": no_proxy, "ASCEND_RT_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "AIS_BENCH_DATASETS_CACHE": str(dataset_cache(config, home)),
    }


def read_gpqa(config: dict, dataset: Path) -> bytes:
    client = config[client_role(config)]
    command = in_container(client["host"], client["container"], "cat", "--", str(dataset))
    return subprocess.check_output(command, stdin=subprocess.DEVNULL, timeout=20)


def _mode(stage: Stage) -> str:
    return option_value(stage.args, "--mode", "-m") or "all"


def _has_options(stage: Stage, *flags: str) -> bool:
    for arg in stage.args:
        option = arg.partition("=")[0]
        if option in flags or any(len(flag) == 2 and arg.startswith(flag) for flag in flags):
            return True
    return False


def _expects_results(stage: Stage) -> bool:
    return (_mode(stage) in {"all", "eval", "perf", "perf_viz", "pressure"}
            and not _has_options(stage, "--dry-run"))


def full_gpqa_stage(stage: Stage) -> bool:
    """Return whether the invocation can use the full GPQA checkpoint format."""
    return (stage.kind == "accuracy" and _mode(stage) == "all"
            and not _has_options(stage, "--num-prompts", "--datasets", "--models", "--dataset-abbr",
                                 "--merge-ds", "--request-count", "--reuse", "-r", "--dry-run", "--search", "-s",
                                 "--custom-dataset-path", "--custom-dataset-meta-path", "--custom-dataset-data-type",
                                 "--custom-dataset-infer-method"))


_NATIVE_DATASETS = r'''
def gpqa_type(dataset):
    kind = dataset.get("type")
    if isinstance(kind, type):
        kind = f"{kind.__module__}.{kind.__name__}"
    if isinstance(kind, str):
        module, _, name = kind.rpartition(".")
        if module in {"ais_bench.benchmark.datasets", "ais_bench.benchmark.datasets.gpqa"}:
            return name

def dataset_paths(config, cache):
    datasets = config.get("datasets")
    if not datasets:
        raise ValueError("AISBench 配置缺少 datasets")
    for dataset in datasets:
        if not dataset.get("path"):
            continue  # 生成型数据集不一定有本地文件。
        path = cache / Path(dataset["path"]).expanduser()
        kind = gpqa_type(dataset)
        is_gpqa = kind in {"GPQADataset", "GPQASimpleEvalDataset"}
        filename = dataset.get("name") if is_gpqa else dataset.get("file_name")
        if filename:
            path /= filename
        readable = (path.is_file() and os.access(path, os.R_OK) and path.stat().st_size > 0
                    or not is_gpqa and path.is_dir() and os.access(path, os.R_OK | os.X_OK))
        yield dataset, kind, path, readable
'''

_CHECK_INPUTS = r'''
import base64
import json
import os
import shutil
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

executable = shutil.which("ais_bench")
if executable is None:
    sys.exit("D 容器的 PATH 中未找到 ais_bench")
print(f"  AISBench：{executable}", flush=True)

from mmengine.config import Config
''' + _NATIVE_DATASETS + r'''

def full_diamond(dataset, cfg):
    reader = dataset.get("reader_cfg") or {}
    return (dataset.get("abbr") == "GPQA_diamond" and dataset.get("n", 1) == 1
            and reader.get("test_range") is None and reader.get("test_split", "test") == "test"
            and len(cfg.get("models", ())) == 1 and not cfg.get("model_dataset_combinations"))

tokenizer = None
if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
    from aisbench.prepare import prepare_missing

    tokenizer = Path(sys.argv[3])


def inspect(config_file, eligible, cache):
    cfg = Config.fromfile(str(config_file), format_python_code=False)
    diamond_path = None
    for dataset, kind, path, readable in dataset_paths(cfg, cache):
        if not readable:
            if tokenizer is None or not cfg.get("prepare_from_tokenizer"):
                sys.exit(f"AISBench 数据路径不存在、不可读或为空：{path}")
            if prepare_missing(config_file, tokenizer, path):
                print(f"    已生成 AISBench 数据：{path}", flush=True)
        print(f"    数据路径可读：{path}", flush=True)
        if eligible and len(cfg["datasets"]) == 1 and kind == "GPQADataset" and full_diamond(dataset, cfg):
            diamond_path = str(path.absolute())
    return diamond_path

cache = Path(os.environ["AIS_BENCH_DATASETS_CACHE"])
upload = len(sys.argv) == 1
files = json.load(sys.stdin) if upload else json.loads(sys.argv[1])
found = {}
with (tempfile.TemporaryDirectory(prefix="aisbench-inspect-") if upload else nullcontext()) as directory:
    for index, (source, (eligible, content)) in enumerate(files.items()):
        print(f"  检查任务配置：{source}", flush=True)
        config_file = Path(source)
        if upload:
            config_file = Path(directory) / str(index) / config_file.name
            config_file.parent.mkdir()
            config_file.write_bytes(base64.b64decode(content))
        if path := inspect(config_file, eligible, cache):
            found[source] = path
print("\0" + json.dumps(found))
'''


def _inspect_inputs(config: dict, selected: dict[Stage, Path], home: Path, *, upload: bool,
                    prepare_root: Path | None = None) -> dict[str, str]:
    if not selected:
        return {}
    role = client_role(config)
    node = config[role]
    cache = dataset_cache(config, home)
    candidates = {stage.id: path for stage, path in selected.items() if full_gpqa_stage(stage)}
    eligible = set(candidates.values())
    command = ["env", "ASCEND_RT_VISIBLE_DEVICES=", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
               f"AIS_BENCH_DATASETS_CACHE={cache}", "python3", "-B", "-c", _CHECK_INPUTS]
    print(f"{role} {node['host']}/{node['container']} · 数据缓存：{cache}", flush=True)
    try:
        files = {str(path): (path in eligible, base64.b64encode(path.read_bytes()).decode() if upload else None)
                 for path in dict.fromkeys(selected.values())}
        payload = json.dumps(files)
        if not upload:
            command.append(payload)
        if prepare_root is not None:
            tokenizer = config["benchmark"].get("tokenizer_path") or node["model"]
            command.extend((str(prepare_root / "code/dev"), expand_home(tokenizer, home)))
        transport = in_container(node["host"], node["container"], "bash", "-lc", shlex.join(command),
                                 attach_stdin=upload)
        stdin = {"input": payload} if upload else {"stdin": subprocess.DEVNULL}
        process = subprocess.run(transport, stdout=subprocess.PIPE, text=True,
                                 timeout=600 if prepare_root is not None else 60, **stdin)
        checks, separator, metadata = process.stdout.rpartition("\0")
        print(checks if separator else process.stdout, end="", flush=True)
        process.check_returncode()
        found = json.loads(metadata)
        resolved = {stage_id: found[str(path)] for stage_id, path in candidates.items() if str(path) in found}
        if not upload:
            for dataset in dict.fromkeys(resolved.values()):
                count = len(gpqa_questions(read_gpqa(config, Path(dataset))))
                print(f"  GPQA：{dataset}（{count} 题）", flush=True)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        detail = str(error) if not isinstance(error, subprocess.SubprocessError) else type(error).__name__
        raise RuntimeError(f"{node['host']}/{node['container']} 的 AISBench 输入预检失败：{detail}") from error
    return resolved


def check_inputs(config: dict, local_snapshot: Path, client_snapshot: Path, stage_ids: set[str], *,
                 prepare: bool = False) -> dict[str, str]:
    """在测评容器检查冻结任务的数据路径，按需生成允许自动准备的输入。"""
    if not stage_ids:
        return {}
    selected = {
        stage: client_snapshot / (local_snapshot.parent / stage.config).resolve().relative_to(local_snapshot)
        for stage in stages(config["benchmark"]) if stage.id in stage_ids
    }
    return _inspect_inputs(config, selected, container_home(config[client_role(config)]), upload=False,
                           prepare_root=client_snapshot if prepare else None)


def discover_gpqa_inputs(config: dict, directory: Path, selected: list[Stage], home: Path) -> dict[str, str]:
    """在测评容器临时加载本机任务文件，用于 prepare --reuse。"""
    return _inspect_inputs(config, {stage: (directory / stage.config).resolve() for stage in selected}, home, upload=True)


def _prepare_accuracy(config, stage, home, config_file, logs, command, reuse):
    client = config[client_role(config)]
    host, container = client["host"], client["container"]
    content = read_gpqa(config, dataset_cache(config, home) / stage.gpqa_dataset)
    questions = gpqa_questions(content)
    model = {"served": config["served_model"], "tokenizer": option_value(command, "--path")}
    roles = backend_roles(config)
    launch_entries = launch_services(logs)
    for role in roles:
        launch_command = launch_entries[role]["command"]
        model[role] = launch_command[launch_command.index("serve") + 1]
    metadata = {"expected": len(questions), "dataset_sha256": hashlib.sha256(content).hexdigest(), "model": model,
                "aisbench_args": stage.args}
    if reuse is not None:
        previous = resume_predictions(
            reuse, stage, config_file, {role: logs / f"{role}.yaml" for role in roles}, model,
            [launch_entries[role]["commit"] for role in roles], metadata["dataset_sha256"], questions,
            core_commits=[launch_entries[role].get("core_commit") for role in roles],
        )
        # Only successful predictions are copied. AISBench owns cache reuse and evaluation.
        work_dir = Path(command[command.index("--work-dir") + 1])
        target = work_dir / "reused" / "predictions" / previous.model / "GPQA_diamond.jsonl"
        script = """\
import shutil
import sys
from pathlib import Path

path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=False)
with path.open('xb') as file:
    shutil.copyfileobj(sys.stdin.buffer, file)
"""
        remote = in_container(host, container, "python3", "-c", script, str(target), attach_stdin=True)
        archived = logs / ".stage-metadata" / f"{stage.id}.reused.jsonl"
        archived.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=archived.parent) as directory:
            partial = Path(directory) / archived.name
            with partial.open("w+b") as predictions:
                for row in previous.predictions.values():
                    predictions.write((json.dumps(row) + "\n").encode())
                predictions.seek(0)
                subprocess.run(remote, stdin=predictions, check=True, timeout=30)
            partial.replace(archived)
        metadata["reused_predictions_path"] = str(target)
        metadata["reused"] = len(previous.predictions)
        metadata["reused_from"] = str(reuse)
    (logs / stage.input_file).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _inject_resume(command: list[str], stage: Stage, *, evaluate: bool = False) -> None:
    if evaluate:
        for index in range(len(stage.args), 0, -1):
            argument = command[index]
            key, equals, _ = argument.partition("=")
            if key in {"--mode", "-m"}:
                if equals:
                    command[index] = key + "=eval"
                else:
                    command[index + 1] = "eval"
                break
            if argument.startswith("-m"):
                command[index] = "-meval"
                break
        else:
            command[1:1] = ["--mode", "eval"]
    command[-1:-1] = ["--reuse", "reused"]


def _write_stage_metadata(output: Path, work_dir: Path, group: str, stage: Stage, command: list[str],
                          environment: dict[str, str] | None = None, config_file: Path | None = None,
                          *, host: str | None = None, container: str | None = None) -> None:
    """Persist the selected invocation and native config identity beside its work directory."""
    payload = {"version": 1, "group": group, "stage": stage.id, "work_dir": str(work_dir),
               "args": command[1:-1], "command": command, "environment": environment or {},
               "config_file": str(config_file) if config_file is not None else None,
               "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest()
               if config_file is not None else None}
    if host is not None and container is not None:
        payload.update(host=host, container=container)
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    local_dir = output / ".stage-metadata"
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / f"{stage.id}.json"
    temporary = local_path.with_suffix(".json.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(local_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Pkl 部署清单或 prepare 生成的 deployment.yaml")
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run", help="执行一组性能和精度测评")
    run.add_argument("--group", required=True)
    run.add_argument("--step", type=int, default=1, help="从全局 AISBench 步骤编号开始")
    run.add_argument("--run-id")
    run.add_argument("--stage", help="只运行指定测评")
    run.add_argument("--reuse", type=Path, help="包含先前 GPQA 归档的部署组目录")
    run.add_argument("--config-dir", type=Path, help="部署清单中相对配置路径的基准目录")
    run.add_argument("--script-dir", type=Path, help=argparse.SUPPRESS)
    run.add_argument("--dry-run", action="store_true")
    archive = modes.add_parser("archive", help="归档一组测评的原始结果")
    archive.add_argument("--group", required=True)
    archive.add_argument("--run-id", required=True)
    args = parser.parse_args()
    config = load_snapshot(args.config) if args.config.suffix == ".yaml" else load_deployment(args.config)
    role = client_role(config)
    node = config[role]
    dry_run = args.mode == "run" and args.dry_run
    if not (args.run_id or dry_run):
        parser.error("run 需要 --run-id")
    if args.group not in config["groups"]:
        parser.error(f"未知部署组：{args.group}")
    run_id = args.run_id or "dry-run"
    logs = run_directory(config, run_id) / args.group
    group_dir = Path(run_id) / args.group
    if args.mode == "archive":
        return _archive_and_check(config, group_dir, logs)
    home = container_home(node, dry_run=dry_run)
    results = runtime_root(config, home) / "results"
    directory = args.config_dir or args.config.resolve().parent
    checkout = args.script_dir or checkout_path(home)
    group_index = list(config["groups"]).index(args.group) + 1
    steps = numbered_stages(stages(config["benchmark"]), group_index, args.step, args.stage)
    if not steps:
        parser.error("没有匹配的测评")
    if args.reuse is not None:
        stage = next(iter(steps.values()))
        if _has_options(stage, "--reuse", "-r"):
            parser.error("实验 --reuse 不能与 AISBench 原生 --reuse 同时使用")
        if args.stage is None or not full_gpqa_stage(stage) or (not dry_run and not stage.gpqa_dataset):
            parser.error("--reuse 需要用 --stage 选择完整 GPQA Diamond 精度任务")
    results_dir = results / group_dir
    address = service_network(config, role, preview=dry_run).address
    commands = _commands(config, directory, checkout, home, results_dir, steps, address)
    if args.dry_run:
        for step, stage, _, command in commands:
            if args.reuse is not None:
                _inject_resume(command, stage)
            print(f"  Step {step} [{stage.id}]  {shlex.join(command)}")
        return 0
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    logs.mkdir(parents=True, exist_ok=True)
    environment = benchmark_environment(config, home, address)
    status = {}
    active = logs / ".active-stage"
    pending = logs / ".active-stage.tmp"
    for step, stage, config_file, command in commands:
        label = stage.id
        if stage.gpqa_dataset:
            metadata = _prepare_accuracy(config, stage, home, config_file, logs, command, args.reuse)
            if args.reuse is not None:
                _inject_resume(command, stage, evaluate=metadata["reused"] == metadata["expected"])
                print(f"GPQA 复用 {metadata['reused']}/{metadata['expected']} 条成功预测", flush=True)
        _write_stage_metadata(logs, Path(command[command.index("--work-dir") + 1]), args.group, stage, command,
                              environment, config_file, host=node["host"], container=node["container"])
        print(f"Step {step} {args.group}/{label} started", flush=True)
        try:
            pending.write_text(label + "\n", encoding="utf-8")
            pending.replace(active)
            status[label] = _run(
                node["host"], node["container"], command, logs / f"{label}.log",
                checkout=checkout, config_file=config_file, environment=environment,
            )
        except (KeyboardInterrupt, OSError, RuntimeError, subprocess.SubprocessError):
            print(f"测评中断，可用 --step {step} 续跑", file=sys.stderr, flush=True)
            raise
        finally:
            active.unlink(missing_ok=True)
            pending.unlink(missing_ok=True)
        (logs / "benchmark-exits.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(f"Step {step} {args.group}/{label} exit={status[label]}", flush=True)
        if status[label]:
            print(f"测评失败，可用 --step {step} 续跑", file=sys.stderr, flush=True)
            return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except CleanupError as error:
        print(error, file=sys.stderr)
        sys.exit(CLEANUP_FAILED)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError, tarfile.TarError, yaml.YAMLError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
