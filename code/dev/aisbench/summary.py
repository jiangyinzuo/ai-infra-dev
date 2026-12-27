"""Export native AISBench performance summaries as one CSV."""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .perf.progress import config_options, native_options, native_request_total
from .plan import perf_stage_parts, stages

SUMMARY_NAME = "aisbench-performance-summary.csv"
_ARCHIVE_NAME = "aisbench-results.tar.gz"
_SUMMARY_COLUMNS = {
    "Benchmark Duration": "benchmark_duration_ms",
    "Total Requests": "total_requests",
    "Failed Requests": "failed_requests",
    "Success Requests": "successful_requests",
    "Concurrency": "mean_concurrency",
    "Max Concurrency": "max_concurrency",
    "Request Throughput": "request_throughput_req_s",
    "Total Input Tokens": "total_input_tokens",
    "Total Generated Tokens": "total_output_tokens",
    "Input Token Throughput": "input_throughput_tok_s",
    "Output Token Throughput": "output_throughput_tok_s",
    "Total Token Throughput": "total_throughput_tok_s",
}
_DISTRIBUTIONS = {
    "E2EL": ("e2el", "ms"), "TTFT": ("ttft", "ms"), "TPOT": ("tpot", "ms"),
    "ITL": ("itl", "ms"), "InputTokens": ("input_tokens", ""),
    "OutputTokens": ("output_tokens", ""),
    "OutputTokenThroughput": ("request_output_throughput", "tok_s"),
    "PrefillTokenThroughput": ("request_prefill_throughput", "tok_s"),
}
_STATS = {"Average": "mean", "Min": "min", "Max": "max", "Median": "median",
          "P75": "p75", "P90": "p90", "P99": "p99", "N": "n"}
_COLUMNS = ["group", "task", "concurrency", "stage", *_SUMMARY_COLUMNS.values(), *(
    "_".join(filter(None, (metric, stat, unit if stat != "n" else "")))
    for metric, unit in _DISTRIBUTIONS.values() for stat in _STATS.values()
)]
Row = dict[str, str | int | None]


def _metrics(common: str, percentiles: str) -> dict[str, str]:
    values = json.loads(common)
    result = {
        column: str(values[name]["total"]).split()[0]
        for name, column in _SUMMARY_COLUMNS.items() if name in values and "total" in values[name]
    }
    for row in csv.DictReader(io.StringIO(percentiles)):
        name = row["Performance Parameters"]
        if row["Stage"] != "total" or name not in _DISTRIBUTIONS:
            continue
        metric, unit = _DISTRIBUTIONS[name]
        for key, stat in _STATS.items():
            if value := row.get(key, "").strip():
                column = "_".join(filter(None, (metric, stat, unit if stat != "n" else "")))
                result[column] = value.split()[0]
    return result


def _merged_row(group: str, stage: str, load: tuple[str, int | None], files: dict[Path, str], batches: dict) -> Row:
    pairs = [path for path in files if path.suffix == ".json" and path.with_suffix(".csv") in files]
    if len(pairs) > 1:
        raise ValueError(f"{group}/{stage} 有多份 AISBench 汇总，请指定单次运行的目录")
    task, concurrency = load
    if pairs:
        values = {batches.get(pairs[0].parents[2])}
    else:
        values = set(batches.values())
    if len(values) == 1 and (batch := next(iter(values))) is not None:
        concurrency = batch
    row: Row = {"group": group, "task": task, "concurrency": concurrency, "stage": stage}
    if pairs:
        path = pairs[0]
        row.update(_metrics(files[path], files[path.with_suffix(".csv")]))
    return row


def _from_archive(path: Path) -> list[Row]:
    stage_files: dict[tuple[str, str], dict[Path, str]] = {}
    configs: dict[tuple[str, str], dict[Path, tuple[str, int | None]]] = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            relative = Path(member.name)
            parts = relative.parts
            if len(parts) < 3 or not perf_stage_parts(parts[2]):
                continue
            key = parts[1], parts[2]
            files = stage_files.setdefault(key, {})
            if not member.isfile():
                continue
            if len(parts) == 6 and parts[4] == "configs" and relative.suffix == ".py":
                run = relative.parents[1]
                runs = configs.setdefault(key, {})
                if relative.name > runs.get(run, ("", None))[0]:
                    with archive.extractfile(member) as file:
                        if options := config_options(file.read()):
                            runs[run] = relative.name, options.get("batch_size")
            elif len(parts) == 7 and parts[4] == "performances" and relative.suffix in {".json", ".csv"}:
                with archive.extractfile(member) as file:
                    files[relative] = file.read().decode("utf-8-sig")
    return [_merged_row(group, stage, perf_stage_parts(stage), files,
                        {run: batch for run, (_, batch) in configs.get((group, stage), {}).items()})
            for (group, stage), files in stage_files.items()]


def archive_rows(path: Path) -> list[Row]:
    """Read performance summary rows from one group's aisbench-results.tar.gz archive."""
    return _from_archive(path)


def _native_files(stage: Path) -> dict[Path, str]:
    return {path: path.read_text(encoding="utf-8-sig")
            for suffix in ("csv", "json") for path in stage.glob(f"*/performances/*/*.{suffix}")}


def stage_row(group: str, stage: Path) -> Row | None:
    """Return one summary row for a completed live performance stage, or None if not finalized yet."""
    if not (load := perf_stage_parts(stage.name)) or not stage.is_dir():
        return None
    files = _native_files(stage)
    if not any(path.suffix == ".json" and path.with_suffix(".csv") in files for path in files):
        return None
    batches = {run: native_options(run).get("batch_size") for run in stage.iterdir() if run.is_dir()}
    return _merged_row(group, stage.name, load, files, batches)


def _recover(stage: Path, expected: int | None) -> tuple[dict[Path, str], dict[Path, int | None]]:
    # 截止时只完成部分请求的档位不能和完整档位比较。
    for run in sorted(stage.iterdir()):
        configs = sorted(run.glob("configs/*.py"))
        details = list(run.glob("performances/*/*_details.jsonl"))
        if not details:
            details = list(run.glob("performances/*/tmp/*.jsonl"))
        if not configs or not details:
            continue
        options = native_options(run)
        count = expected if expected is not None else native_request_total(run, options)
        if type(count) is not int or count <= 0 or options.get("mode") == "pressure":
            continue
        requests = {}
        for path in details:
            temporary = path.parent.name == "tmp"
            model = path.parent.parent.name if temporary else path.parent.name
            dataset = None if temporary else path.stem.removesuffix("_details")
            with path.open(encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        if line.endswith("\n"):
                            raise
                        continue
                    key = model, row.get("data_abbr") or dataset
                    requests.setdefault(key, set()).add(row["id"])
        if len(requests) != 1 or len(next(iter(requests.values()))) != count:
            continue
        # perf_viz 会写入复用目录，在副本上生成指标。
        with tempfile.TemporaryDirectory(prefix="aisbench-summary-") as directory:
            copy = Path(directory) / run.name
            shutil.copytree(run, copy)
            subprocess.run([
                "ais_bench", "--mode", "perf_viz", "--work-dir", directory,
                "--reuse", run.name, str(copy / "configs" / configs[-1].name),
            ], check=True)
            files = _native_files(Path(directory))
            if not any(path.suffix == ".json" and path.with_suffix(".csv") in files for path in files):
                raise ValueError(f"AISBench 没有为 {run} 生成性能汇总")
            return files, {copy: options.get("batch_size")}
    return {}, {}


def _from_group(group: Path, *, recover: bool) -> list[Row]:
    archive = group / _ARCHIVE_NAME
    if archive.is_file():
        return _from_archive(archive)
    report_path = group / "benchmark-results.json"
    report = json.loads(report_path.read_bytes()) if recover and report_path.is_file() else {}
    plan_path = group.parent / "benchmark-plan.json"
    planned_requests = {}
    if recover and plan_path.is_file():
        planned_requests = {stage.id: stage.num_prompts for stage in stages(json.loads(plan_path.read_bytes()))
                            if stage.kind == "perf"}
    rows = []
    for stage in sorted(group.iterdir()):
        if not (load := perf_stage_parts(stage.name)) or not stage.is_dir():
            continue
        files = _native_files(stage)
        batches = {run: native_options(run).get("batch_size") for run in stage.iterdir() if run.is_dir()}
        if recover and not any(path.suffix == ".json" and path.with_suffix(".csv") in files for path in files):
            expected = report.get(stage.name, {}).get("expected")
            if expected is None:
                expected = planned_requests.get(stage.name)
            recovered_files, recovered_batches = _recover(stage, expected)
            if recovered_files:
                files, batches = recovered_files, recovered_batches
        rows.append(_merged_row(group.name, stage.name, load, files, batches))
    return rows


def write_summary(source: Path, output: Path, *, recover: bool = False) -> bool:
    """Write one row per attempted performance stage, including incomplete stages."""
    if source.is_file():
        rows = _from_archive(source)
    elif (source / _ARCHIVE_NAME).is_file() or any(
        perf_stage_parts(path.name) and path.is_dir() for path in source.glob("perf*")
    ):
        rows = _from_group(source, recover=recover)
    else:
        rows = [row for group in sorted(source.iterdir()) if group.is_dir()
                for row in _from_group(group, recover=recover)]
    if not rows:
        return False
    rows.sort(key=lambda row: (row["group"], row["task"], row["concurrency"] or 0, row["stage"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=output.parent,
                                     prefix=f".{output.name}.", delete=False) as temp:
        temporary = Path(temp.name)
        try:
            writer = csv.DictWriter(temp, _COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            temp.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return True


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", type=Path, help="原始结果目录、部署组目录或 aisbench-results.tar.gz")
    parser.add_argument("--output", type=Path, help=f"CSV 路径，默认在结果目录下写入 {SUMMARY_NAME}")
    parser.add_argument("--recover", action="store_true",
                        help="对可信的未压缩结果目录，用 AISBench perf_viz 恢复已有完整采样的指标")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    source = args.source.expanduser().resolve(strict=True)
    output_dir = source.parent if source.is_file() else source
    output = args.output or output_dir / SUMMARY_NAME
    if source == output.resolve():
        parser.error("CSV 路径不能和输入归档相同")
    if not write_summary(source, output, recover=args.recover):
        parser.error(f"{source} 没有 AISBench 性能档位")
    print(output)
    return 0
