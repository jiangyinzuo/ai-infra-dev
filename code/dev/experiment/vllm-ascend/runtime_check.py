"""Check a pinned Ascend runtime before starting model workers."""

import argparse
import ctypes
import subprocess
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path


def _check_revision(checkout: Path, expected: str) -> None:
    actual = subprocess.check_output(
        ["git", "-c", f"safe.directory={checkout}", "-C", str(checkout), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual != expected:
        raise ValueError(f"{checkout}: HEAD {actual} 与预期提交 {expected} 不一致")
    print(f"工作树提交校验通过 {checkout} {actual}", flush=True)


def _check_import(name: str, checkout: Path) -> Path:
    spec = find_spec(name)
    origin = Path(spec.origin).resolve() if spec and spec.origin else None
    if origin is None or not origin.is_relative_to(checkout):
        raise ValueError(f"{name} 实际来源 {origin}，预期位于 {checkout}。请重新安装该 runtime")
    print(f"{name}: {origin}", flush=True)
    return origin.parent


def _check_image_core() -> None:
    spec = find_spec("vllm")
    try:
        package = distribution("vllm")
    except PackageNotFoundError as error:
        raise ValueError("容器内未安装 vLLM Core；请更换镜像或显式配置 vllm_worktree") from error
    if spec is None or not spec.origin:
        raise ValueError("无法定位容器内的 vLLM Core；请核对镜像或显式配置 vllm_worktree")
    if sys.prefix != sys.base_prefix and Path(package.locate_file("")).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("runtime 内已有独立安装的 vLLM Core，不能复用容器包；请重新 prepare")
    print(f"vllm: {Path(spec.origin).resolve()}（容器内安装，版本 {package.version}）", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worktree", type=Path)
    parser.add_argument("commit")
    parser.add_argument("core")
    parser.add_argument("core_commit")
    parser.add_argument("symbols", nargs="*")
    args = parser.parse_args()
    checkout = args.worktree.resolve()
    _check_revision(checkout, args.commit)
    if args.core:
        core = Path(args.core).resolve()
        _check_import("vllm", core)
        _check_revision(core, args.core_commit)
    else:
        _check_image_core()
    package = _check_import("vllm_ascend", checkout)
    if args.symbols:
        print(f"检查原生算子 {', '.join(args.symbols)}", flush=True)
        library_path = package / "_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
        if not library_path.is_file():
            raise FileNotFoundError(f"缺少当前工作树的原生算子库 {library_path}；"
                                    "请用 native_artifacts_dir 提供匹配的预制产物，或在冻结目录准备原生库")
        import_module("torch_npu")
        import_module("vllm_ascend.utils").bootstrap_custom_op_env()
        extension = import_module("vllm_ascend.vllm_ascend_C")
        if not Path(extension.__file__).resolve().is_relative_to(package):
            raise ValueError(f"vllm_ascend_C 实际来源 {extension.__file__}，预期位于 {package}")
        library = ctypes.CDLL(str(library_path))
        for symbol in args.symbols:
            if not hasattr(library, symbol):
                raise ValueError(f"{library_path} 缺少 {symbol}；已有算子产物不兼容，请更换匹配产物后重新 prepare")
        print(f"{extension.__file__}\n{library_path}: 已核验 {', '.join(args.symbols)}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
