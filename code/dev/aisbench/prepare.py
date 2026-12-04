"""从 AISBench 配置动态加载 prepare() 并准备该任务的数据集。"""

import argparse
import hashlib
import importlib.util
import sys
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


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path, help="定义 prepare() 的 AISBench Python 配置")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="传给配置内 prepare() 的参数")


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        config = _load_config(args.config)
    except (OSError, ImportError, ValueError) as error:
        parser.error(str(error))
    prepare = getattr(config, "prepare", None)
    if not callable(prepare):
        parser.error(f"{args.config} 未定义 prepare()")
    task_parser = argparse.ArgumentParser(prog=f"{parser.prog} {args.config}", description=config.__doc__)
    task_parser.add_argument("--output", type=Path, required=True, help="准备好的数据文件路径")
    output = prepare(task_parser, args.arguments)
    with output.open("rb") as file:
        print(hashlib.file_digest(file, "sha256").hexdigest(), output)
    return 0
