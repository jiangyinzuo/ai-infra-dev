"""Read AISBench GPQA Diamond predictions and report progress as JSON."""

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from .systemd_source import RunSource

_DATASET = "GPQA_diamond"
# 与 AISBench 的 GPQA_Simple_Eval_postprocess 一致，取最后一个匹配。
_ANSWER = re.compile(r"(?i)ANSWER\s*:\s*\$?([A-D])\$?")


class _NoPredictions(ValueError):
    """The run has not produced any GPQA prediction files."""


def _read_predictions(stream: Iterable[bytes], source: str, outcomes: dict[str, bool | None]) -> None:
    failure_file = Path(source).name == f"{_DATASET}_failed.jsonl"
    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            if not line.endswith(b"\n"):
                # 实时读取时，生产者可能还没写完最后一条记录。
                break
            raise ValueError(f"{source} 第 {line_number} 行 JSON 无效") from error
        if not isinstance(row, dict):
            raise ValueError(f"{source} 第 {line_number} 行应为预测对象")
        if row.get("data_abbr", _DATASET) != _DATASET:
            continue
        question = row.get("id")
        success = row.get("success", False if failure_file else None)
        if type(question) not in (int, str) or type(success) is not bool:
            raise ValueError(f"{source} 第 {line_number} 行缺少有效的 id 或 success")
        question = str(question)
        if not success:
            outcomes.setdefault(question, None)
            continue
        if outcomes.get(question) is not None:
            continue
        prediction, gold = row.get("prediction"), row.get("gold")
        if not isinstance(prediction, str) or gold not in ("A", "B", "C", "D"):
            raise ValueError(f"{source} 第 {line_number} 行缺少有效的 prediction 或 gold")
        answers = _ANSWER.findall(prediction)
        outcomes[question] = bool(answers and answers[-1] == gold)


def _model_directory(path: Path) -> Path | None:
    if path.parent.name == "tmp" and path.name.startswith("tmp_") and path.suffix == ".jsonl":
        model = path.parent.parent
        return model if model.parent.name == "predictions" else None
    if path.name in (f"{_DATASET}.jsonl", f"{_DATASET}_failed.jsonl"):
        return path.parent
    return None


def _single_model(files_by_model, source):
    if not files_by_model:
        raise _NoPredictions(f"{source} 中没有 GPQA 预测文件")
    if len(files_by_model) > 1:
        raise ValueError(f"{source} 中有多个预测目录，请指定一个模型的目录或单个文件")
    return next(iter(files_by_model.values()))


def _prediction_files(directory: Path) -> list[Path]:
    by_model: dict[Path, list[Path]] = {}
    for path in directory.rglob("*.jsonl"):
        if (model := _model_directory(path)) is not None:
            by_model.setdefault(model, []).append(path)
    return sorted(_single_model(by_model, directory), key=lambda path: (path.parent.name == "tmp", path))


def _archive_snapshot(archive: tarfile.TarFile, source: str) -> tuple[dict[str, bool | None], datetime]:
    by_model = {}
    for member in archive:
        path = Path(member.name)
        if not member.isfile() or (model := _model_directory(path)) is None:
            continue
        stream = archive.extractfile(member)
        assert stream is not None
        outcomes: dict[str, bool | None] = {}
        with stream:
            _read_predictions(stream, str(path), outcomes)
        by_model.setdefault(model, []).append((path, member.mtime, outcomes))
    files = _single_model(by_model, source)
    merged: dict[str, bool | None] = {}
    for _, _, rows in sorted(files, key=lambda entry: (entry[0].parent.name == "tmp", entry[0])):
        for question, grade in rows.items():
            if merged.get(question) is None:
                merged[question] = grade
    return merged, datetime.fromtimestamp(max(mtime for _, mtime, _ in files), timezone.utc)


def _remote_snapshot(source: "RunSource") -> tuple[dict[str, bool | None], datetime]:
    from multi_machine_pd_experiment.remote_process import in_container

    assert source.decode is not None
    assert source.directory is not None
    command = in_container(*source.decode, "tar", "--ignore-failed-read", "-C", str(source.directory),
                           "--exclude=*.db*", "-cf", "-", "--", "predictions")
    with tempfile.TemporaryFile() as output:
        subprocess.run(command, stdout=output, timeout=30, check=True)
        output.seek(0)
        with tarfile.open(fileobj=output, mode="r|") as archive:
            return _archive_snapshot(archive, str(source.directory))


def _snapshot_lines(stream: BinaryIO, remaining: int) -> Iterator[bytes]:
    # Read only the bytes reflected in the snapshot's mtime.
    while remaining and (line := stream.readline(remaining)):
        remaining -= len(line)
        yield line


def _snapshot(source: str, observed_at: datetime | None) -> tuple[dict[str, bool | None], datetime | None]:
    outcomes: dict[str, bool | None] = {}
    if source == "-":
        _read_predictions(sys.stdin.buffer, "stdin", outcomes)
        return outcomes, observed_at
    path = Path(source).expanduser()
    if path.name.endswith((".tar", ".tar.gz", ".tgz")) and path.is_file():
        with tarfile.open(path, "r|*") as archive:
            outcomes, write_time = _archive_snapshot(archive, str(path))
        return outcomes, observed_at or write_time
    files = _prediction_files(path) if path.is_dir() else [path]
    latest_write = 0.0
    for file in files:
        with file.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            _read_predictions(_snapshot_lines(stream, stat.st_size), str(file), outcomes)
            latest_write = max(latest_write, stat.st_mtime)
    return outcomes, observed_at or datetime.fromtimestamp(latest_write, timezone.utc)


def _timestamp(value: str) -> datetime:
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("请输入带时区的 ISO 8601 时间") from error
    if stamp.tzinfo is None:
        raise argparse.ArgumentTypeError("请输入带时区的 ISO 8601 时间")
    return stamp.astimezone(timezone.utc)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", nargs="?",
                        help="预测 JSONL、单次运行目录、tar 归档或 -；默认以 JSON 数组显示所有正在运行的 GPQA 组")
    parser.add_argument("--unit", help="查询指定 systemd 服务最后一次运行的结果，支持已结束的服务")
    parser.add_argument("--system", action="store_true", help="自动定位系统服务，默认查询 systemd 用户服务")
    parser.add_argument("--total", type=int, default=198, help="题目总数，默认 198")
    parser.add_argument("--target-correct", type=int, help="要达到的已落盘正确题数")
    parser.add_argument("--start", type=_timestamp, help="开始推理的时间（带时区的 ISO 8601）")
    parser.add_argument("--at", type=_timestamp, help="当前快照时间，默认取预测文件最近修改时间")
    parser.add_argument("--previous", help="同一次运行的较早快照（文件、目录或归档），用于收窄达标耗时区间")
    parser.add_argument("--previous-at", type=_timestamp, help="较早快照的原始时间，用于复制文件后校正时间")


def _report(args: argparse.Namespace, source: "RunSource | None" = None) -> dict:
    input_path, unit = args.source, None
    if source is None:
        rows, observed_at = _snapshot(args.source, args.at)
    else:
        unit = source.unit
        input_path = str(source.directory) if source.directory is not None else None
        if input_path is None:
            rows, observed_at = {}, args.at
        elif source.decode is None:
            rows, observed_at = _snapshot(input_path, args.at)
        else:
            try:
                rows, write_time = _remote_snapshot(source)
            except _NoPredictions:
                # AISBench 已启动，但首条回答可能仍在生成。
                rows, write_time = {}, None
            observed_at = args.at or write_time
    if len(rows) > args.total:
        raise ValueError("预测题数超过 --total，请核对输入")
    if args.start and observed_at and observed_at < args.start:
        raise ValueError("快照时间早于开始时间，请核对时区或指定 --at")
    lower_bound = upper_bound = None
    if args.previous:
        earlier, previous_at = _snapshot(args.previous, args.previous_at)
        if observed_at is None:
            raise ValueError("当前快照暂无时间，请用 --at 指定")
        if not args.start <= previous_at < observed_at:
            raise ValueError("较早快照的时间须介于开始和当前快照之间")
        if any(question not in rows or (grade is not None and rows[question] != grade)
               for question, grade in earlier.items()):
            raise ValueError("较早快照的预测与当前快照不一致")
        previous_elapsed = (previous_at - args.start).total_seconds()
        if sum(grade is True for grade in earlier.values()) < args.target_correct:
            lower_bound = previous_elapsed
        else:
            upper_bound = previous_elapsed

    correct = sum(grade is True for grade in rows.values())
    failed = sum(grade is None for grade in rows.values())
    successful = len(rows) - failed
    elapsed = (observed_at - args.start).total_seconds() if observed_at and args.start else None
    result = {
        "source": input_path, "unit": unit,
        "total": args.total, "completed": len(rows), "successful": successful, "failed": failed,
        "correct": correct, "accuracy_percent": round(100 * correct / successful, 2) if successful else None,
        "observed_at": observed_at.isoformat() if observed_at else None, "elapsed_seconds": elapsed,
    }
    if source is not None:
        result["group"] = source.group
    if args.target_correct is not None:
        reached = correct >= args.target_correct
        result["target"] = {
            "correct": args.target_correct, "reached": reached,
            "lower_bound_seconds": lower_bound if reached else elapsed,
            "upper_bound_seconds": (elapsed if upper_bound is None else upper_bound) if reached else None,
        }
    return result


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.source is not None and (args.unit or args.system):
        parser.error("有显式输入时无需指定 --unit 或 --system")
    if args.total < 1 or (args.target_correct is not None and not 1 <= args.target_correct <= args.total):
        parser.error("题目总数须为正数，正确题数目标须介于 1 和题目总数之间")
    if args.previous and (args.previous == "-" or args.start is None or args.target_correct is None):
        parser.error("--previous 需要文件或目录，并须指定 --start 和 --target-correct")
    if args.previous_at and not args.previous:
        parser.error("--previous-at 需要 --previous")
    automatic = args.source is None and args.unit is None
    if automatic and args.previous:
        parser.error("--previous 只比较同一次运行，请指定 --unit 或预测文件、目录或归档")

    errors = (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError)
    failed = False
    try:
        if args.source is not None:
            result = _report(args)
        else:
            from aisbench.gpqa.systemd_source import discover

            sources = discover(args.unit, system=args.system)
            if automatic:
                result = []
                for source in sources:
                    try:
                        report = _report(args, source)
                    except _NoPredictions:
                        # 独立 AISBench 进程未必在跑 GPQA；有预测后才纳入。
                        continue
                    except errors as error:
                        failed = True
                        report = {"unit": source.unit, "group": source.group, "error": str(error)}
                    result.append(report)
            else:
                result = _report(args, sources[0])
    except errors as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    if args.source is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(execute(args, parser))
