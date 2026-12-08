"""从 AISBench 配置动态加载 prepare() 并准备该任务的数据集。"""

import argparse
import hashlib
import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType


def _load_config(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_aisbench_prepare", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"需要 Python 配置文件，收到 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _preparer(path: Path):
    prepare = getattr(_load_config(path), "prepare", None)
    if not callable(prepare):
        raise ValueError(f"{path} 未定义 prepare()")
    return prepare


def prepare_missing(config: Path, source: Path, output: Path) -> bool:
    """Generate a missing or empty input once, publishing only a complete file."""
    import fcntl

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_file = output.with_name(f".{output.name}.lock")
    with lock_file.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            if not output.is_file() or not os.access(output, os.R_OK):
                raise ValueError(f"AISBench 数据路径不可读或不是文件：{output}")
            if output.stat().st_size:
                return False
        with tempfile.TemporaryDirectory(prefix=".aisbench-prepare-", dir=output.parent) as directory:
            temporary = Path(directory) / output.name
            _preparer(config)(source, temporary)
            if not temporary.is_file() or not temporary.stat().st_size:
                raise ValueError(f"{config} 未生成有效的 AISBench 数据：{output}")
            temporary.replace(output)
    return True


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path, help="定义 prepare() 的 AISBench Python 配置")
    parser.add_argument("--source", "--model", type=Path, required=True, help="原始数据文件或生成数据所用的本地 tokenizer 目录")
    parser.add_argument("--output", type=Path, required=True, help="准备好的数据文件路径")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        prepare = _preparer(args.config)
    except (OSError, ImportError, ValueError) as error:
        parser.error(str(error))
    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    prepare(args.source.expanduser(), output)
    with output.open("rb") as file:
        print(hashlib.file_digest(file, "sha256").hexdigest(), output)
    return 0
