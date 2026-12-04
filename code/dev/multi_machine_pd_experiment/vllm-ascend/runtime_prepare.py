"""Prepare one editable runtime inside an existing image container."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _check_model(model: Path) -> None:
    with (model / "config.json").open("rb"):
        pass
    for name in ("quant_model_weights.safetensors.index.json", "model.safetensors.index.json"):
        index = model / name
        try:
            with index.open("rb") as file:
                shards = set(json.load(file)["weight_map"].values())
        except FileNotFoundError:
            continue
        for name in shards:
            with (model / name).open("rb") as file:
                if not os.fstat(file.fileno()).st_size:
                    raise ValueError(f"模型分片为空：{model / name}")


def _prepare(model: Path, python: str, check: str, worktree: str, revision: str, *symbols: str) -> None:
    runtime = Path(python).parent.parent
    core = str(Path(worktree).with_name("vllm"))
    probe = [python, "-c", check, worktree, revision, *symbols]
    _check_model(model)
    try:
        runtime.mkdir(parents=True)
    except FileExistsError:
        print(f"校验现有 runtime {runtime}", flush=True)
        subprocess.run(probe, check=True)
        return
    try:
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(runtime)], check=True)
        # 容器以 root 运行，源码可能属于宿主机用户。仅对本次安装信任两个指定路径。
        env = dict(os.environ, PIP_NO_INDEX="1", VLLM_TARGET_DEVICE="empty", COMPILE_CUSTOM_KERNELS="0",
                   GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="safe.directory", GIT_CONFIG_VALUE_0=worktree,
                   GIT_CONFIG_KEY_1="safe.directory", GIT_CONFIG_VALUE_1=core)
        subprocess.run([python, "-m", "pip", "install", "--no-deps", "--no-build-isolation",
                        "-e", worktree, "-e", core], env=env, check=True)
        subprocess.run(probe, check=True)
    except BaseException:
        shutil.rmtree(runtime)
        raise


if __name__ == "__main__":
    try:
        _prepare(Path(sys.argv[1]), *sys.argv[2:])
    except subprocess.CalledProcessError as error:
        sys.exit(f"runtime 准备失败（退出码 {error.returncode}）。如需重建现有环境，请先检查或移走其目录。")
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
