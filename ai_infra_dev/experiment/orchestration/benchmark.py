"""构造并执行使用原生任务配置的 AISBench 命令。"""

import argparse
import hashlib
import json
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ai_infra_dev.aisbench.config_files import config_files
from ai_infra_dev.aisbench.plan import Stage, numbered_stages, option_value, stages
from ai_infra_dev.aisbench.run import build_command
from ai_infra_dev.experiment.deployment import load_deployment, load_snapshot
from ai_infra_dev.experiment.directories import experiment_directory, runtime_root
from ai_infra_dev.experiment.network import service_network
from ai_infra_dev.experiment.orchestration.results import (
    Accuracy,
    gpqa_questions,
    native_config_digest,
    read_artifacts,
    resume_predictions,
)
from ai_infra_dev.experiment.records import launch_services
from ai_infra_dev.experiment.remote_process import (
    CLEANUP_FAILED,
    REPO_ROOT,
    CleanupError,
    checkout_path,
    close_process,
    container_home,
    expand_home,
    in_container,
    interrupt_on_signal,
    launch,
    on_host,
    synced_path,
)
from ai_infra_dev.experiment.topology import backend_roles, client_role, endpoint_port
from ai_infra_dev.experiment.yaml_compat import YAMLError


def _reset_prefix_cache(config: dict) -> None:
    """Clear local HBM prefix cache on the prefill/server role while preserving external KV pools."""
    role = "server" if "server" in config else "prefill"
    node = config[role]
    address = service_network(config, role).address
    url = f"http://{address}:{node['port']}/reset_prefix_cache?reset_running_requests=false&reset_external=false"
    command = in_container(
        node["host"], node["container"], "curl", "--noproxy", "*", "-fsS", "-X", "POST", "--max-time", "30", url,
    )
    print(f"重置 {role} 本地 HBM 前缀缓存（保留外部 KV 池）：{url}", flush=True)
    subprocess.run(command, stdin=subprocess.DEVNULL, check=True, timeout=45)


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


def task_config_path(directory: Path, value: str) -> Path:
    """Resolve a native AISBench config reference on the controller."""
    if value.startswith("repo:"):
        relative = Path(value.removeprefix("repo:"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"无效的 repo AISBench 路径：{value}")
        return (REPO_ROOT / relative).resolve()
    return (directory / Path(value).expanduser()).resolve()


def _remote_task(directory: Path, value: str, home: Path) -> Path:
    local = task_config_path(directory, value)
    return synced_path(local, checkout_path(home), source_root=REPO_ROOT.resolve())

def _commands(config, directory: Path, home: Path, run_id: str, results_dir: Path, steps, address: str):
    settings = config["benchmark"]
    client = config[client_role(config)]
    tokenizer = settings.get("tokenizer_path") or client["model"]
    for step, stage in steps.items():
        config_file = task_config_path(directory, stage.config)
        remote_config = _remote_task(directory, stage.config, home)
        yield step, stage, config_file, build_command(
            stage, remote_config, address=address, port=endpoint_port(config),
            model_name=config["served_model"], tokenizer_path=expand_home(tokenizer, home), work_dir=results_dir / stage.id,
        )


def _archive_command(command: list[str], logs: Path, label: Path) -> int:
    with tempfile.NamedTemporaryFile(prefix="aisbench-results-", dir=logs, delete=False) as archive:
        partial = Path(archive.name)
        try:
            copy = subprocess.run(command, stdout=archive, timeout=240, check=False)
            if copy.returncode:
                print(f"AISBench archive incomplete. Originals: {label}", file=sys.stderr)
                return 1
            partial.replace(logs / "aisbench-results.tar.gz")
        finally:
            partial.unlink(missing_ok=True)
    return 0


def _archive(decode, results: Path, group_dir: Path, logs: Path) -> int:
    archive_path = Path(results.name) / group_dir
    command = in_container(decode["host"], decode["container"], "tar", "-C", str(results.parent), "-czf", "-", "--", str(archive_path))
    return _archive_command(command, logs, results / group_dir)


def has_recoverable_archive(previous: Path) -> bool:
    """Return True when a prior group either has its archive locally or can recover it from remote."""
    if (previous / "aisbench-results.tar.gz").is_file():
        return True
    root = previous.parent
    return (root / "deployment.yaml").is_file() and (root / "run-id").is_file() and (
        previous.is_dir() or (root / "remote-controller.json").is_file()
    )


def recover_archive(previous: Path) -> Path:
    """Ensure ``previous/aisbench-results.tar.gz`` exists locally, recovering from remote if interrupted."""
    target = previous / "aisbench-results.tar.gz"
    if target.is_file():
        return target
    root = previous.parent
    manifest = root / "deployment.yaml"
    run_id_file = root / "run-id"
    if not (manifest.is_file() and run_id_file.is_file()):
        raise ValueError(f"未找到 GPQA 续跑归档：{target}")
    if (root / "remote-controller.json").is_file():
        from ai_infra_dev.experiment.orchestration.remote_controller import sync_remote_artifacts

        sync_remote_artifacts(root, include_logs=True)
        if target.is_file():
            return target
    old_config = load_snapshot(manifest)
    old_run_id = run_id_file.read_text(encoding="utf-8").strip()
    old_client = old_config[client_role(old_config)]
    home = Path(old_client["home"]) if old_client.get("home") else container_home(old_client)
    results = experiment_directory(old_config, home, old_run_id) / "results"
    previous.mkdir(parents=True, exist_ok=True)
    group_dir = Path(previous.name)
    archive_path = Path(results.name) / group_dir
    if _archive(old_client, results, group_dir, previous) != 0:
        # Container may be stopped or deleted after a host reboot; fall back to host $HOME directly.
        host_cmd = on_host(old_client["host"], "tar", "-C", str(results.parent), "-czf", "-", "--", str(archive_path))
        if _archive_command(host_cmd, previous, results / group_dir) != 0:
            raise ValueError(f"无法从远端补拉 GPQA 续跑归档：{results / group_dir}")
    print(f"已从远端补拉 GPQA 归档：{target}", flush=True)
    return target


def _archive_and_check(config, group_dir: Path, logs: Path, run_id: str) -> int:
    attempted = {stage.id: stage for stage in stages(config["benchmark"])
                 if not _has_options(stage, "--search", "-s", "--dry-run") and (logs / f"{stage.id}.log").is_file()}
    if not attempted:
        return 0
    client = config[client_role(config)]
    home = container_home(client)
    results = experiment_directory(config, home, run_id) / "results"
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

def dataset_source_dir(config: dict, home: Path) -> Path:
    """Shared source files stay outside experiment-specific generated inputs."""
    settings = config["benchmark"]
    path = settings.get("dataset_source_dir") or "/mnt/share/datasets/gpqa_diamond"
    return Path(expand_home(path, home))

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


def configure_inputs(config: dict, manifest_dir: Path, stage_ids: set[str]) -> None:
    """Require task configs to come from the commit-matched controller repository."""
    settings = config["benchmark"]
    selected = [stage for stage in stages(settings) if stage.id in stage_ids]
    root = REPO_ROOT.resolve()
    references = {}

    def normalize(value: str, *, native: bool) -> str:
        key = ("config" if native else "preparer", value)
        if key in references:
            return references[key]
        path = task_config_path(manifest_dir, value)
        if not path.is_relative_to(root):
            raise ValueError(f"AISBench 配置和准备器必须位于当前 ai-infra-dev 仓库：{path}")
        if not path.is_file():
            raise FileNotFoundError(f"AISBench 配置或准备器不存在：{path}")
        files = config_files(path) if native else (path,)
        for source in files:
            if not source.resolve().is_relative_to(root):
                raise ValueError(f"AISBench 配置引用了仓库外的文件：{source}")
        references[key] = f"repo:{path.relative_to(root).as_posix()}"
        return references[key]

    for stage in selected:
        normalize(stage.config, native=True)
        if stage.preparer:
            normalize(stage.preparer, native=False)
    for task in settings.get("tasks", []):
        for key in ("config", "preparer"):
            value = task.get(key)
            ref = (key, value)
            if value and ref in references:
                task[key] = references[ref]

_CHECK_INPUTS = r'''
import json
import os
import shutil
import sys
from pathlib import Path

from mmengine.config import Config

if shutil.which("ais_bench") is None:
    sys.exit("测评容器的 PATH 中未找到 ais_bench")

files, tokenizer = json.loads(sys.argv[1]), sys.argv[3] if len(sys.argv) > 3 else None
source_root = Path(sys.argv[4]).resolve() if len(sys.argv) > 4 else None
if tokenizer is not None:
    sys.path.insert(0, sys.argv[2])
    from ai_infra_dev.aisbench.prepare import load_preparer, prepare_missing, show_preparation

cache = Path(os.environ["AIS_BENCH_DATASETS_CACHE"])
found = {}
for source, metadata in files.items():
    print(f"  检查任务配置：{source}", flush=True)
    cfg = Config.fromfile(source, format_python_code=False)
    datasets = cfg.get("datasets")
    if not datasets:
        sys.exit(f"AISBench 配置缺少 datasets：{source}")
    preparer = None
    for dataset in datasets:
        if not dataset.get("path"):
            continue  # Generated datasets may have no local path.
        kind = dataset.get("type")
        if isinstance(kind, type):
            kind = f"{kind.__module__}.{kind.__name__}"
        module, _, name = kind.rpartition(".") if isinstance(kind, str) else ("", "", "")
        is_gpqa = (module in {"ais_bench.benchmark.datasets", "ais_bench.benchmark.datasets.gpqa"}
                   and name in {"GPQADataset", "GPQASimpleEvalDataset"})
        path = cache / Path(dataset["path"]).expanduser()
        filename = dataset.get("name" if is_gpqa else "file_name")
        if filename:
            path /= filename
        readable = (path.is_file() and os.access(path, os.R_OK) and path.stat().st_size > 0
                    or not is_gpqa and path.is_dir() and os.access(path, os.R_OK | os.X_OK))
        if not readable and tokenizer is not None and metadata["preparer"]:
            preparer_path = Path(metadata["preparer"])
            preparer = preparer or load_preparer(preparer_path)
            if preparer.input_kind == "tokenizer":
                preparation_source = Path(tokenizer)
            elif preparer.input_kind == "file":
                relative = metadata.get("source")
                if not relative:
                    sys.exit(f"{source} 使用文件型准备器，但 AISBench 任务未声明 source：{preparer_path}")
                relative_path = Path(relative)
                if relative_path.is_absolute() or ".." in relative_path.parts:
                    sys.exit(f"AISBench source 必须是 dataset_source_dir 下的相对路径：{relative}")
                if source_root is None:
                    sys.exit("缺少 AISBench 源数据目录配置 dataset_source_dir")
                preparation_source = (source_root / relative_path).resolve()
                if not preparation_source.is_relative_to(source_root):
                    sys.exit(f"AISBench source 必须位于 dataset_source_dir 内：{relative}")
                if not preparation_source.is_file() or not os.access(preparation_source, os.R_OK):
                    sys.exit(f"可复用的 AISBench 原始数据不存在或不可读：{preparation_source}。请检查 Decode 容器是否能读取该源文件")
            else:
                sys.exit(f"不支持的 AISBench 准备器输入类型：{preparer.input_kind}")
            show_preparation(preparer_path, preparer, preparation_source, path, "按需准备")
            if prepare_missing(preparer, preparation_source, path):
                print(f"    已生成 AISBench 数据：{path}", flush=True)
            readable = True
        if not readable:
            sys.exit(f"AISBench 数据路径不存在、不可读或为空：{path}")
        print(f"    数据路径可读：{path}", flush=True)
        reader = dataset.get("reader_cfg") or {}
        if (metadata["eligible"] and len(datasets) == 1 and is_gpqa and name == "GPQADataset"
                and dataset.get("abbr") == "GPQA_diamond" and dataset.get("n", 1) == 1
                and reader.get("test_range") is None and reader.get("test_split", "test") == "test"
                and len(cfg.get("models", ())) == 1 and not cfg.get("model_dataset_combinations")):
            found[source] = str(path.absolute())
print("\0" + json.dumps(found))
'''


def check_inputs(config: dict, directory: Path, stage_ids: set[str], *, prepare: bool = False) -> dict[str, str]:
    """Validate selected AISBench configs and prepare missing declared datasets."""
    settings = config["benchmark"]
    selected = [stage for stage in stages(settings) if stage.id in stage_ids]
    if not selected:
        return {}
    role = client_role(config)
    node = config[role]
    home = container_home(node)
    cache = dataset_cache(config, home)
    files = {}
    candidates = {}
    directory = directory.resolve()
    for stage in selected:
        path = str(_remote_task(directory, stage.config, home))
        eligible = full_gpqa_stage(stage)
        preparer = str(_remote_task(directory, stage.preparer, home)) if stage.preparer and prepare else None
        item = files.setdefault(path, {"eligible": False, "preparer": preparer})
        if item["preparer"] != preparer and preparer:
            if item["preparer"] is not None:
                raise ValueError(f"一个 AISBench 配置不能使用不同准备器：{path}")
            item["preparer"] = preparer
        item["eligible"] |= eligible
        if stage.source:
            if item.get("source") not in (None, stage.source):
                raise ValueError(f"一个 AISBench 配置不能使用不同的源数据：{path}")
            item["source"] = stage.source
        if eligible:
            candidates[stage.id] = path
    environment = benchmark_environment(config, home, "localhost")
    command = ["env", *(f"{key}={value}" for key, value in environment.items()),
               "python3", "-B", "-c", _CHECK_INPUTS, json.dumps(files)]
    if prepare:
        tokenizer = settings.get("tokenizer_path") or node["model"]
        command.extend((
            str(checkout_path(home)),
            expand_home(tokenizer, home),
            str(dataset_source_dir(config, home)),
        ))
    print(f"{role} {node['host']}/{node['container']} · 数据缓存：{cache}", flush=True)
    try:
        transport = in_container(node["host"], node["container"], "bash", "-lc", shlex.join(command))
        process = subprocess.run(
            transport, check=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
            timeout=600 if prepare else 60,
        )
        checks, separator, metadata = process.stdout.rpartition("\0")
        print(checks if separator else process.stdout, end="", flush=True)
        process.check_returncode()
        found = json.loads(metadata)
        resolved = {stage: found[path] for stage, path in candidates.items() if path in found}
        for dataset in dict.fromkeys(resolved.values()):
            count = len(gpqa_questions(read_gpqa(config, Path(dataset))))
            print(f"  GPQA：{dataset}（{count} 题）", flush=True)
        return resolved
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"{node['host']}/{node['container']} 的 AISBench 输入预检失败：{error}") from error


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
                "native_config_sha256": native_config_digest(config_file),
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
        if previous.dropped_premature_ids:
            metadata["reused_dropped_premature_ids"] = previous.dropped_premature_ids
            print(
                f"警告：{reuse} 存在 {len(previous.dropped_premature_ids)} 条未达 max_out_len（{previous.max_out_len}）"
                f"即截断思考的预测，已自动剔除并重跑（题号：{previous.dropped_premature_ids}；"
                "详见 https://github.com/jiangyinzuo/ai-infra-dev/issues/20）",
                file=sys.stderr,
                flush=True,
            )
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
               "config_file": (stage.config if stage.config.startswith("repo:") else str(config_file))
               if config_file is not None else None,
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
    parser.add_argument("config", type=Path, help="Pkl 部署清单或 runtime 中的 deployment.yaml")
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run", help="执行一组性能和精度测评")
    run.add_argument("--group", required=True)
    run.add_argument("--step", type=int, default=1, help="从全局 AISBench 步骤编号开始")
    run.add_argument("--run-id")
    run.add_argument("--stage", help="只运行指定测评")
    run.add_argument("--reuse", type=Path, help="包含先前 GPQA 归档的部署组目录")
    run.add_argument("--config-dir", type=Path, help="部署清单中相对配置路径的基准目录")
    run.add_argument("--dry-run", action="store_true")
    archive = modes.add_parser("archive", help="归档一组测评的原始结果")
    archive.add_argument("--group", required=True)
    archive.add_argument("--run-id", required=True)
    args = parser.parse_args()
    snapshot = args.config.suffix == ".yaml"
    config = load_snapshot(args.config) if snapshot else load_deployment(args.config)
    role = client_role(config)
    node = config[role]
    dry_run = args.mode == "run" and args.dry_run
    if not (args.run_id or dry_run):
        parser.error("run 需要 --run-id")
    if args.group not in config["groups"]:
        parser.error(f"未知部署组：{args.group}")
    run_id = args.run_id or "dry-run"
    directory = args.config.resolve().parent
    logs = directory / args.group
    group_dir = Path(args.group)
    if args.mode == "archive":
        return _archive_and_check(config, group_dir, logs, run_id)
    home = container_home(node, dry_run=dry_run)
    results = experiment_directory(config, home, run_id) / "results"
    checkout = checkout_path(home)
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
    commands = _commands(config, args.config_dir or directory, home, run_id, results_dir, steps, address)
    if args.dry_run:
        for step, stage, _, command in commands:
            if args.reuse is not None:
                _inject_resume(command, stage)
            suffix = "  [reset_prefix_cache]" if stage.reset_prefix_cache else ""
            print(f"  Step {step} [{stage.id}]  {shlex.join(command)}{suffix}")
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
            if stage.reset_prefix_cache:
                _reset_prefix_cache(config)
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
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError, tarfile.TarError, YAMLError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
