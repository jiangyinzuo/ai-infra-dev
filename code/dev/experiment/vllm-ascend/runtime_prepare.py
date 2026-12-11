"""Validate a model and prepare an editable runtime inside an existing image container."""

import json
import os
import shutil
import subprocess
import sys
import sysconfig
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

COMMAND_RECORD = 'VLLM_ASCEND_PREPARE_COMMAND '
_OPP = Path("_cann_ops_custom")
_OPAPI = _OPP / "vendors/custom_transformer/op_api/lib/libcust_opapi.so"
_TORCH_BINDING_FILES = {
    "csrc/torch_binding.cpp",
    "csrc/torch_binding_meta.cpp",
    "csrc/aclnn_torch_adapter/op_api_common.h",
    "csrc/mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h",
    "csrc/mla_preprocess/mla_preprocess_torch_adpt.h",
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={repo}", "-C", str(repo), *args], text=True,
    ).strip()


def _vendor_sources(repo: Path, revision: str) -> dict[str, str]:
    entries = _git(repo, "ls-tree", "-rz", revision, "--", "csrc", ".gitmodules")
    sources = {}
    for entry in entries.rstrip("\0").split("\0") if entries else ():
        blob, name = entry.split("\t", 1)
        # ACLNN 的 csrc 构建不编译 Python/Torch 绑定；这些文件由顶层 CMake 重建。
        if name not in _TORCH_BINDING_FILES:
            sources[name] = blob
    return sources


def _reuse_image_vendor(checkout: Path, revision: str, package: Path) -> None:
    spec = find_spec("vllm_ascend")
    if spec is None or not spec.origin:
        raise ValueError("找不到镜像 vLLM-Ascend；请用 native_artifacts_dir 提供匹配产物")
    image_package = Path(spec.origin).resolve().parent
    image_checkout = image_package.parent
    if not (image_checkout / ".git").exists() or not (image_package / _OPAPI).is_file():
        raise ValueError("镜像没有可核对源码的 ACLNN 产物；请用 native_artifacts_dir 提供匹配产物")
    image_commit = _git(image_checkout, "rev-parse", "HEAD")
    sources = _vendor_sources(image_checkout, image_commit)
    if (not sources or sources != _vendor_sources(checkout, revision)
            or _git(image_checkout, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=none",
                    "--", "csrc", ".gitmodules")):
        raise ValueError(f"镜像 {image_commit} 的 ACLNN 构建源码与 {revision} 不一致或有修改；"
                         "请用 native_artifacts_dir 提供匹配产物，不自动全量编译")
    for path, entry in sources.items():
        mode, _, sha = entry.split()
        if mode != "160000":
            continue
        submodule = image_checkout / path
        if not (submodule / ".git").exists() or _git(submodule, "rev-parse", "HEAD") != sha:
            raise ValueError(f"镜像算子依赖 {path} 未检出匹配提交 {sha}；请用 native_artifacts_dir 提供匹配产物")
    source = image_package / _OPP
    if source.is_symlink() or not (image_package / _OPAPI).resolve().is_relative_to(source):
        raise ValueError(f"镜像算子包不完整：{source}；请用 native_artifacts_dir 提供匹配产物")
    target = package / _OPP
    if target.is_symlink() or (target.is_dir() and any(path.name != ".gitkeep" for path in target.iterdir())):
        raise ValueError(f"冻结目录已有不完整的算子包 {target}；请用 native_artifacts_dir 提供完整产物，避免混用")

    def skip_links(directory, names):
        links = (Path(directory) / name for name in names)
        return [p.name for p in links if p.is_symlink()
                and (os.path.isabs(os.readlink(p)) or not p.resolve().is_relative_to(source) or not p.is_file())]

    print(f"ACLNN 源码一致，复制镜像产物 {image_commit}：{source} → {target}", flush=True)
    shutil.copytree(source, target, dirs_exist_ok=True, ignore=skip_links, symlinks=True)


def _run_build(argv: list[str], cwd: Path) -> None:
    subprocess.run(argv, cwd=cwd, check=True)
    print(COMMAND_RECORD + json.dumps({'argv': argv, 'cwd': str(cwd)}), flush=True)


def _build_extension(python: str, checkout: Path) -> None:
    torch_npu = find_spec("torch_npu")
    if torch_npu is None or not torch_npu.origin:
        raise ValueError("容器缺少 torch_npu，无法构建 Ascend 扩展")
    soc, cann = os.environ.get("SOC_VERSION"), os.environ.get("ASCEND_HOME_PATH")
    if not soc or not cann:
        raise ValueError("构建 Ascend 扩展需要镜像设置 SOC_VERSION 和 ASCEND_HOME_PATH")
    pybind = subprocess.check_output([python, "-m", "pybind11", "--cmakedir"], text=True).strip()
    build = checkout / "build/pd-native-extension"
    print(f"在冻结 worktree 构建 vllm_ascend_C：{checkout}（SOC_VERSION={soc}）", flush=True)
    configure = [
        "cmake", "-S", str(checkout), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_INSTALL_PREFIX={checkout / 'vllm_ascend'}", f"-DPYTHON_EXECUTABLE={python}",
        f"-DPYTHON_INCLUDE_PATH={sysconfig.get_path('include')}", f"-DCMAKE_PREFIX_PATH={pybind}",
        f"-DTORCH_NPU_PATH={Path(torch_npu.origin).resolve().parent}", f"-DASCEND_HOME_PATH={cann}",
        f"-DSOC_VERSION={soc}", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
    ]
    if (batch_memcpy := os.environ.get("VLLM_ASCEND_ENABLE_BATCH_MEMCPY")) is not None:
        configure.append(f"-DVLLM_ASCEND_ENABLE_BATCH_MEMCPY={batch_memcpy}")
    _run_build(["nice", "-n", "10", *configure], checkout)
    _run_build(["nice", "-n", "10", "cmake", "--build", str(build), "--target", "vllm_ascend_C",
                "--parallel", os.environ.get("MAX_JOBS") or "32"], checkout)
    _run_build(["cmake", "--install", str(build)], checkout)


def _check_model(model: Path, *, tiny: bool = False) -> None:
    print(f"检查模型目录 {model}", flush=True)
    with (model / "config.json").open("rb"):
        pass
    print("模型 config.json 可读", flush=True)
    if tiny:
        return
    for name in ("quant_model_weights.safetensors.index.json", "model.safetensors.index.json"):
        index = model / name
        try:
            with index.open("rb") as file:
                shards = set(json.load(file)["weight_map"].values())
        except FileNotFoundError:
            print(f"未找到权重索引 {index.name}", flush=True)
            continue
        for name in shards:
            with (model / name).open("rb") as file:
                if not os.fstat(file.fileno()).st_size:
                    raise ValueError(f"模型分片为空：{model / name}")
        print(f"{index.name} 引用的 {len(shards)} 个权重分片均可读且非空", flush=True)


def _prepare(model: Path, python: str, check: str, worktree: str, revision: str,
             core: str, core_commit: str, *symbols: str, frozen: bool = False, tiny: bool = False) -> None:
    runtime = Path(python).parent.parent
    projects = [worktree, core] if core else [worktree]
    probe = [python, "-c", check, worktree, revision, core, core_commit, *symbols]
    _check_model(model, tiny=tiny)
    try:
        runtime.mkdir(parents=True)
    except FileExistsError:
        print(f"校验现有 runtime {runtime}", flush=True)
        subprocess.run(probe, check=True)
        return
    try:
        project = Path(worktree)
        package = project / "vllm_ascend"
        if symbols:
            missing_api = not (package / _OPAPI).is_file()
            missing_ext = not any((package / f"vllm_ascend_C{suffix}").is_file() for suffix in EXTENSION_SUFFIXES)
            if (missing_api or missing_ext) and not frozen:
                missing = package / _OPAPI if missing_api else package / "vllm_ascend_C*.so"
                raise FileNotFoundError(f"工作树缺少原生产物：{missing}；"
                                        "请使用 experiment run 在独立部署工作树准备产物")
            if missing_api:
                _reuse_image_vendor(project, revision, package)
        print(f"创建 runtime {runtime}", flush=True)
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(runtime)], check=True)
        if symbols and (missing_api or missing_ext):
            _build_extension(python, project)
        # setuptools-scm 会过滤 GIT_*。用安装子进程专用的 XDG 配置，不修改用户 Git 配置。
        with TemporaryDirectory(prefix="pd-runtime-git-") as directory:
            git_config = Path(directory) / "git/config"
            git_config.parent.mkdir()
            for checkout in projects:
                subprocess.run(["git", "config", "--file", str(git_config), "--add", "safe.directory",
                                str(Path(checkout).resolve())], check=True)
            env = dict(os.environ, XDG_CONFIG_HOME=directory, PIP_NO_INDEX="1",
                       VLLM_TARGET_DEVICE="empty", COMPILE_CUSTOM_KERNELS="0")
            print("离线安装 vLLM Core 和 vLLM-Ascend" if core else "只离线安装 vLLM-Ascend，复用容器内的 vLLM Core", flush=True)
            editable = [arg for project in projects for arg in ("-e", project)]
            subprocess.run([python, "-m", "pip", "install", "--no-deps", "--no-build-isolation", *editable],
                           env=env, check=True)
        subprocess.run(probe, check=True)
    except BaseException:
        print(f"移除本次创建失败的 runtime {runtime}", flush=True)
        shutil.rmtree(runtime)
        raise


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        model_only = args[0] == "--model-only"
        frozen = args[0] == "--frozen"
        if model_only or frozen:
            args = args[1:]
        tiny = args[0] == "--tiny-model"
        if tiny:
            args = args[1:]
        model = Path(args[0])
        if model_only:
            _check_model(model, tiny=tiny)
        else:
            _prepare(model, *args[1:], frozen=frozen, tiny=tiny)
    except subprocess.CalledProcessError as error:
        sys.exit(f"runtime 准备失败（退出码 {error.returncode}）。如需重建现有环境，请先检查或移走其目录。")
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
