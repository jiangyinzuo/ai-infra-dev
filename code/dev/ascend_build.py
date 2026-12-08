"""Prepare the pinned Catlass headers for a vLLM-Ascend kernel build."""

import os
import subprocess
from importlib.util import find_spec
from pathlib import Path

_CATLASS = "csrc/third_party/catlass"
_IMAGE_CHECKOUT = Path("/vllm-workspace/vllm-ascend")


def _image_checkouts():
    yield _IMAGE_CHECKOUT
    spec = find_spec("vllm_ascend")
    if spec is not None and spec.origin:
        installed = Path(spec.origin).resolve().parents[1]
        if installed != _IMAGE_CHECKOUT:
            yield installed


def prepare_catlass(project: Path) -> None:
    target = project / _CATLASS
    if (target / "include").is_dir() or not (project / ".gitmodules").is_file() or not (project / ".git").exists():
        return
    git = ["git", "-c", f"safe.directory={project}", "-C", str(project)]
    entry = subprocess.check_output([*git, "ls-files", "--stage", "--", _CATLASS], text=True).split()
    if len(entry) != 4 or entry[0] != "160000" or entry[2] != "0":
        return
    pin = entry[1]
    key = f"submodule.{_CATLASS}"
    config = [*git, "config", "--file", ".gitmodules", "--get"]
    build_pin = subprocess.run([*config, key + ".commit"], capture_output=True, text=True, check=False)
    if build_pin.returncode == 0 and build_pin.stdout.strip() != pin:
        print(f"Catlass 构建指定的提交与 gitlink {pin} 不同，交由工作树的构建脚本处理", flush=True)
        return
    # 只在本次 Git 调用中把上游 URL 指向镜像副本；子模块仍记录原始 origin。
    local_env = dict(os.environ, GIT_ALLOW_PROTOCOL="file", GIT_NO_LAZY_FETCH="1")
    for checkout in _image_checkouts():
        source = checkout / _CATLASS
        if source == target or not (source / ".git").exists():
            continue
        lookup = ["git", "-c", f"safe.directory={source}", "-C", str(source), "cat-file", "-e", f"{pin}:include"]
        if subprocess.run(lookup, env=local_env, stderr=subprocess.DEVNULL, check=False).returncode:
            continue
        subprocess.run([*git, "submodule", "init", "--", _CATLASS], env=local_env, check=True)
        url = subprocess.check_output([*git, "config", "--get", key + ".url"], text=True).strip()
        print(f"从镜像离线初始化 Catlass {pin}：{source} → {target}", flush=True)
        subprocess.run(
            [*git, "-c", f"url.{source.as_uri()}.insteadOf={url}", "submodule", "update", "--checkout", "--", _CATLASS],
            env=local_env, check=True,
        )
        if not (target / "include").is_dir():
            raise ValueError(f"Catlass 检出后仍缺少 {target / 'include'}，请检查该子模块的工作区")
        return
    print(f"镜像中未找到可复用的 Catlass {pin}，交由工作树的构建脚本获取", flush=True)
