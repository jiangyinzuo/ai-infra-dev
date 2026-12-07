"""构造并执行使用原生任务配置的 AISBench 命令。"""

import argparse
import hashlib
import json
import shlex
import signal
import subprocess
import sys
import tempfile
import tarfile
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aisbench.run import build_command
from multi_machine_pd_experiment.deployment import load_deployment, load_snapshot
from multi_machine_pd_experiment.network import service_address
from multi_machine_pd_experiment.orchestration.results import (
    Accuracy,
    gpqa_questions,
    read_artifacts,
    resume_predictions,
)
from multi_machine_pd_experiment.remote_process import (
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
    )
    try:
        return process.wait()
    finally:
        close_process(process, "AISBench", log)


def group_steps(config, group: str) -> dict[int, tuple[str, str, int | None]]:
    settings = config["benchmark"]
    stages = [(f"perf-c{n:02}", "perf_config", n) for n in settings.get("perf_concurrency", [])]
    if settings.get("accuracy_config"):
        stages.append(("accuracy", "accuracy_config", None))
    first = list(config["groups"]).index(group) * len(stages) + 1
    return dict(enumerate(stages, start=first))


def _commands(config, directory: Path, checkout: Path, home: Path, results_dir: Path, steps, address: str):
    settings = config["benchmark"]
    decode = config["decode"]
    tokenizer = settings.get("tokenizer_path") or decode["model"]
    for step, (label, key, concurrency) in steps.items():
        config_file = (directory / settings[key]).resolve()
        yield step, label, config_file, build_command(
            synced_path(config_file, checkout), address=address, port=config["proxy"]["port"],
            model_name=config["served_model"], tokenizer_path=expand_home(tokenizer, home),
            work_dir=results_dir / label, concurrency=concurrency,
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


def _archive_and_check(config, results: Path, group_dir: Path, logs: Path) -> int:
    steps = group_steps(config, group_dir.name).values()
    attempted = [(label, count) for label, _, count in steps if (logs / f"{label}.log").is_file()]
    if not attempted:
        return 0
    if _archive(config["decode"], results, group_dir, logs):
        return 1
    accuracy, performance = read_artifacts(logs / "aisbench-results.tar.gz")
    report = {}
    for label, count in attempted:
        if count is not None:
            native = performance.get(label, {})
            total, success, failed = (native.get(key, {}).get("total") for key in
                                      ("Total Requests", "Success Requests", "Failed Requests"))
            report[label] = {"expected": count, "successful": success, "failed": failed,
                             "complete": total == success == count and failed == 0}
        elif config["benchmark"].get("gpqa_dataset"):
            expected = json.loads((logs / "gpqa-input.json").read_bytes())["expected"]
            report[label] = (accuracy or Accuracy("")).report(expected)
    (logs / "benchmark-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for label, result in report.items():
        if not result["complete"]:
            print(f"{label} 测评产物未达到完成条件，详情见 {logs / 'benchmark-results.json'}", file=sys.stderr)
            if label == "accuracy" and result["successful"]:
                options = shlex.join(["--group", group_dir.name, "--stage", label, "--reuse", str(logs.parent)])
                print(f"可从已保存的 GPQA 预测续跑：{options}", file=sys.stderr)
    return int(any(not result["complete"] for result in report.values()))


def gpqa_cache(config: dict, home: Path) -> Path:
    settings = config["benchmark"]
    if path := settings.get("dataset_cache"):
        return Path(expand_home(path, home))
    return Path(expand_home(config["runtime_dir"], home)) / "aisbench-inputs"


def read_gpqa(config: dict, cache: Path) -> bytes:
    decode = config["decode"]
    dataset = cache / config["benchmark"]["gpqa_dataset"]
    command = in_container(decode["host"], decode["container"], "cat", "--", str(dataset))
    return subprocess.check_output(command, stdin=subprocess.DEVNULL, timeout=20)


_CHECK_INPUTS = '''\
import os
import shutil
import sys
from pathlib import Path

executable = shutil.which("ais_bench")
if executable is None:
    sys.exit("D 容器的 PATH 中未找到 ais_bench")
print(f"  AISBench：{executable}", flush=True)

from mmengine.config import Config

cache = Path(os.environ["AIS_BENCH_DATASETS_CACHE"])
for config_file in sys.argv[1:]:
    print(f"  检查任务配置：{config_file}", flush=True)
    datasets = Config.fromfile(config_file, format_python_code=False).get("datasets")
    if not datasets:
        sys.exit(f"{config_file} 未配置 datasets")
    for dataset in datasets:
        if not dataset.get("path"):
            continue  # 生成型数据集不一定有本地文件。
        path = cache / dataset["path"]
        if filename := dataset.get("file_name"):
            path /= filename
        if not (path.is_dir() and os.access(path, os.R_OK | os.X_OK)
                or path.is_file() and os.access(path, os.R_OK) and path.stat().st_size):
            sys.exit(f"AISBench 数据路径不存在、不可读或为空：{path}")
        print(f"    数据路径可读：{path}", flush=True)
'''


def check_inputs(config: dict, local_snapshot: Path, decode_snapshot: Path, keys: set[str]) -> None:
    """在 Decode 容器加载冻结的测评配置并只读检查数据路径。"""
    decode, settings = config["decode"], config["benchmark"]
    home = container_home(decode)
    cache = gpqa_cache(config, home)
    files = [decode_snapshot / (local_snapshot.parent / settings[key]).resolve().relative_to(local_snapshot)
             for key in sorted(keys)]
    command = ["env", "ASCEND_RT_VISIBLE_DEVICES=", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
               f"AIS_BENCH_DATASETS_CACHE={cache}", "python3", "-B", "-c", _CHECK_INPUTS, *map(str, files)]
    print(f"decode {decode['host']}/{decode['container']} · 数据缓存：{cache}", flush=True)
    try:
        subprocess.run(in_container(decode["host"], decode["container"], "bash", "-lc", shlex.join(command)),
                       stdin=subprocess.DEVNULL, check=True, timeout=60)
        if "accuracy_config" in keys and (dataset := settings.get("gpqa_dataset")):
            count = len(gpqa_questions(read_gpqa(config, cache)))
            print(f"  GPQA：{cache / dataset}（{count} 题）", flush=True)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        # CalledProcessError 的 argv 含内嵌检查脚本；具体远端错误已实时显示。
        detail = str(error) if not isinstance(error, subprocess.SubprocessError) else type(error).__name__
        raise RuntimeError(f"{decode['host']}/{decode['container']} 的 AISBench 输入预检失败：{detail}") from error


def _prepare_accuracy(config, environment, config_file, logs, command, reuse):
    decode = config["decode"]
    host, container = decode["host"], decode["container"]
    content = read_gpqa(config, Path(environment["AIS_BENCH_DATASETS_CACHE"]))
    questions = gpqa_questions(content)
    model = {"served": config["served_model"], "tokenizer": command[command.index("--path") + 1]}
    roles = ("prefill", "decode")
    launch_entries = json.loads((logs / "launch.json").read_bytes())[:2]
    for role, entry in zip(roles, launch_entries):
        launch_command = entry["command"]
        model[role] = launch_command[launch_command.index("serve") + 1]
    metadata = {"expected": len(questions), "dataset_sha256": hashlib.sha256(content).hexdigest(), "model": model}
    if reuse is not None:
        previous = resume_predictions(
            reuse, config_file, {role: logs / f"{role}.yaml" for role in roles}, model,
            [entry["commit"] for entry in launch_entries], metadata["dataset_sha256"], questions,
            core_commits=[entry.get("core_commit") for entry in launch_entries],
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
        with tempfile.TemporaryFile() as predictions:
            for row in previous.predictions.values():
                predictions.write((json.dumps(row) + "\n").encode())
            predictions.seek(0)
            subprocess.run(remote, stdin=predictions, check=True, timeout=30)
        metadata["reused"] = len(previous.predictions)
        metadata["reused_from"] = str(reuse)
    (logs / "gpqa-input.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Pkl 部署清单或 prepare 生成的 deployment.yaml")
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run", help="执行一组性能和精度测评")
    run.add_argument("--group", required=True)
    run.add_argument("--step", type=int, default=1, help="从全局 AISBench 步骤编号开始")
    run.add_argument("--run-id")
    run.add_argument("--output", type=Path, help="本地测评日志目录")
    run.add_argument("--stage", help="只运行指定测评")
    run.add_argument("--reuse", type=Path, help="包含先前 GPQA 归档的部署组目录")
    run.add_argument("--config-dir", type=Path, help="部署清单中相对配置路径的基准目录")
    run.add_argument("--script-dir", type=Path, help=argparse.SUPPRESS)
    run.add_argument("--dry-run", action="store_true")
    archive = modes.add_parser("archive", help="归档一组测评的原始结果")
    archive.add_argument("--group", required=True)
    archive.add_argument("--run-id", required=True)
    archive.add_argument("--output", type=Path, required=True, help="本组的本地测评日志目录")
    args = parser.parse_args()
    config = load_snapshot(args.config) if args.config.suffix == ".yaml" else load_deployment(args.config)
    decode = config["decode"]
    settings = config["benchmark"]
    group_dir = Path(args.run_id or "dry-run") / args.group
    if args.mode == "run" and not args.dry_run and not (args.run_id and args.output):
        parser.error("run requires --run-id and --output")
    dry_run = args.mode == "run" and args.dry_run
    if args.mode == "archive" and not any(args.output.glob("perf-c*.log")) and not (args.output / "accuracy.log").is_file():
        return 0
    home = container_home(decode, dry_run=dry_run)
    runtime_root = Path(expand_home(config["runtime_dir"], home))
    results = runtime_root / "results"
    if args.mode == "archive":
        return _archive_and_check(config, results, group_dir, args.output)
    directory = args.config_dir or args.config.resolve().parent
    checkout = args.script_dir or checkout_path(home)
    steps = {step: stage for step, stage in group_steps(config, args.group).items()
             if step >= args.step and (args.stage is None or stage[0] == args.stage)}
    if not steps:
        parser.error("没有匹配的测评")
    dataset = settings.get("gpqa_dataset")
    if args.reuse is not None and (args.stage != "accuracy" or not dataset):
        parser.error("--reuse 需要选择 accuracy 并在清单中配置 gpqa_dataset")
    results_dir = results / group_dir
    address = service_address(config, "decode", preview=dry_run)
    commands = _commands(config, directory, checkout, home, results_dir, steps, address)
    if args.dry_run:
        for step, label, _, command in commands:
            if args.reuse is not None:
                command[-1:-1] = ["--reuse", "reused"]
            print(f"  Step {step} [{label}]  {shlex.join(command)}")
        return 0
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    args.output.mkdir(parents=True, exist_ok=True)
    no_proxy = f"127.0.0.1,localhost,{address}"
    environment = {
        "NO_PROXY": no_proxy, "no_proxy": no_proxy, "ASCEND_RT_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "AIS_BENCH_DATASETS_CACHE": str(gpqa_cache(config, home)),
    }
    status = {}
    for step, label, config_file, command in commands:
        if label == "accuracy" and dataset:
            metadata = _prepare_accuracy(config, environment, config_file, args.output, command, args.reuse)
            if args.reuse is not None:
                command[-1:-1] = ["--reuse", "reused"]
                print(f"GPQA 复用 {metadata['reused']}/{metadata['expected']} 条成功预测", flush=True)
                if metadata["reused"] == metadata["expected"]:
                    command[command.index("--mode") + 1] = "eval"
        print(f"Step {step} {args.group}/{label} started", flush=True)
        try:
            status[label] = _run(
                decode["host"], decode["container"], command, args.output / f"{label}.log",
                checkout=checkout, config_file=config_file, environment=environment,
            )
        except (KeyboardInterrupt, OSError, RuntimeError, subprocess.SubprocessError):
            print(f"测评中断，可用 --step {step} 续跑", file=sys.stderr, flush=True)
            raise
        (args.output / "benchmark-exits.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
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
