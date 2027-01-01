"""Run an explicit DatasetPreparer implementation without modifying AISBench configs."""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Literal


class DatasetPreparer(ABC):
    """Implement the operation that turns one declared input into a dataset file.

    Set ``input_kind`` to ``"tokenizer"`` only when the source is a local tokenizer
    directory that the experiment manifest can supply. Use ``"file"`` for a
    reusable source file declared by the task under ``dataset_source_dir``.
    """

    input_kind: Literal["tokenizer", "file"] = "file"

    @abstractmethod
    def prepare(self, source: Path, output: Path) -> None:
        """Write a complete dataset to output using source as the input."""


def load_preparer(path: Path) -> DatasetPreparer:
    path = path.expanduser().resolve()
    package_root = next((parent for parent in path.parents
                         if parent.name == "aisbench" and (parent / "prepare.py").is_file()), None)
    if package_root is not None:
        sys.path.insert(0, str(package_root.parents[1]))
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("_aisbench_dataset_preparer", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"需要 Python DatasetPreparer 实现文件，收到 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    preparer = getattr(module, "preparer", None)
    if not isinstance(preparer, DatasetPreparer):
        raise TypeError(f"{path} 必须导出实现 DatasetPreparer 的实例 preparer")
    return preparer


def show_preparation(path: Path, preparer: DatasetPreparer, source: Path, output: Path, action: str) -> None:
    print(f"【AISBench 数据准备 · {action}】{path}", flush=True)
    print(json.dumps({
        "preparer": type(preparer).__name__,
        "input_kind": preparer.input_kind,
        "source": str(source),
        "output": str(output),
    }, ensure_ascii=False, indent=2), flush=True)


def _generate(preparer: DatasetPreparer, source: Path, output: Path) -> None:
    """Publish output atomically, preserving any prior complete dataset on failure."""
    with tempfile.TemporaryDirectory(prefix=".aisbench-prepare-", dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        preparer.prepare(source, temporary)
        if not temporary.is_file() or not temporary.stat().st_size:
            raise ValueError(f"{type(preparer).__name__} 未生成有效的数据文件：{output}")
        with temporary.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        temporary.replace(output)
    print(f"SHA-256 {digest}  {output}", flush=True)


@contextmanager
def _lock_output(output: Path):
    import fcntl

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(f".{output.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def prepare_missing(preparer: DatasetPreparer, source: Path, output: Path) -> bool:
    """Generate a missing or empty input under a per-output interprocess lock."""
    output = output.resolve()
    with _lock_output(output):
        if output.exists():
            if not output.is_file() or not os.access(output, os.R_OK):
                raise ValueError(f"AISBench 数据路径不可读或不是文件：{output}")
            if output.stat().st_size:
                return False
        _generate(preparer, source, output)
    return True


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preparer", required=True, type=Path, help="导出 DatasetPreparer 实例 preparer 的 Python 文件")
    parser.add_argument("--source", "--model", required=True, type=Path, help="准备器的输入文件或本地 tokenizer 目录")
    parser.add_argument("--output", required=True, type=Path, help="准备后的数据文件路径")
    parser.add_argument("--dry-run", action="store_true", help="只显示准备器、输入和输出，不执行或写文件")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        preparer = load_preparer(args.preparer)
    except (OSError, ImportError, TypeError, ValueError) as error:
        parser.error(str(error))
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    show_preparation(args.preparer, preparer, source, output, "仅预览" if args.dry_run else "生成")
    if args.dry_run:
        return 0
    if preparer.input_kind == "tokenizer" and not source.is_dir():
        parser.error(f"tokenizer 输入目录不存在：{source}")
    if preparer.input_kind == "file" and not source.is_file():
        parser.error(f"数据输入文件不存在：{source}")
    with _lock_output(output):
        _generate(preparer, source, output)
    return 0
