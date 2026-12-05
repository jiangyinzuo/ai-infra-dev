"""Prepare one editable runtime inside an existing image container."""

import json
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path


def _check_model(model: Path) -> None:
    print(f"检查模型目录 {model}", flush=True)
    with (model / "config.json").open("rb"):
        pass
    print("模型 config.json 可读", flush=True)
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


def _prepare(model: Path, python: str, check: str, worktree: str, revision: str, *symbols: str) -> None:
    runtime = Path(python).parent.parent
    checkout = Path(worktree)
    pin_file = checkout / ".github/vllm-main-verified.commit"
    pin = pin_file.read_text(encoding="utf-8").strip()
    pinned = checkout.with_name(f"vllm-{pin}")
    core = str(pinned if pinned.is_dir() else checkout.with_name("vllm"))
    probe = [python, "-c", check, worktree, revision, *symbols]
    _check_model(model)
    try:
        runtime.mkdir(parents=True)
    except FileExistsError:
        print(f"校验现有 runtime {runtime}", flush=True)
        subprocess.run(probe, check=True)
        return
    try:
        print(f"创建 runtime {runtime}", flush=True)
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(runtime)], check=True)
        # setuptools-scm 会过滤 GIT_*。用安装子进程专用的 XDG 配置，不修改用户 Git 配置。
        with TemporaryDirectory(prefix="pd-runtime-git-") as directory:
            git_config = Path(directory) / "git/config"
            git_config.parent.mkdir()
            for checkout in (worktree, core):
                subprocess.run(["git", "config", "--file", str(git_config), "--add", "safe.directory",
                                str(Path(checkout).resolve())], check=True)
            env = dict(os.environ, XDG_CONFIG_HOME=directory, PIP_NO_INDEX="1",
                       VLLM_TARGET_DEVICE="empty", COMPILE_CUSTOM_KERNELS="0")
            print("离线安装 vLLM Core 和 vLLM-Ascend", flush=True)
            subprocess.run([python, "-m", "pip", "install", "--no-deps", "--no-build-isolation",
                            "-e", worktree, "-e", core], env=env, check=True)
        subprocess.run(probe, check=True)
    except BaseException:
        print(f"移除本次创建失败的 runtime {runtime}", flush=True)
        shutil.rmtree(runtime)
        raise


if __name__ == "__main__":
    try:
        _prepare(Path(sys.argv[1]), *sys.argv[2:])
    except subprocess.CalledProcessError as error:
        sys.exit(f"runtime 准备失败（退出码 {error.returncode}）。如需重建现有环境，请先检查或移走其目录。")
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
