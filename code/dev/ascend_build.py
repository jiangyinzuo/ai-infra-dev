"""Prepare native vLLM-Ascend build inputs from the container image."""

import fcntl
import os
import shutil
import subprocess
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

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


def _fill_missing(source: Path, target: Path, staging: Path) -> None:
    # Installed/archive caches are mutable during CMake builds. Never link back to the image.
    if source.name == ".git" or source.is_symlink() or target.is_symlink():
        return
    if source.is_dir():
        if target.is_dir() and any(target.iterdir()):
            for child in source.iterdir():
                _fill_missing(child, target / child.name, staging)
        elif not target.exists() or target.is_dir():
            # Stage an entire missing (or empty after a failed configure) directory at once.
            pending = staging / "entry"
            shutil.copytree(source, pending, ignore=_omit_git_and_links)
            pending.rename(target)
    elif source.is_file() and not target.exists():
        pending = staging / "entry"
        shutil.copy2(source, pending)
        pending.rename(target)


def _omit_git_and_links(directory: str, names: list[str]) -> list[str]:
    return [name for name in names if name == ".git" or (Path(directory) / name).is_symlink()]


def prepare_build_dependencies(project: Path) -> None:
    prepare_catlass(project)
    rules = Path("csrc/cmake/third_party")
    cache = Path("csrc/third_party")
    if not (project / rules).is_dir() or not (project / ".git").exists():
        return
    target = project / cache
    if target.is_symlink():
        return  # An explicitly provided cache is managed by the caller.
    for image in _image_checkouts():
        source = image / cache
        if source.resolve() == target.resolve() or not source.is_dir() or not (image / rules).is_dir():
            continue
        # Compare the actual dependency declarations and patches, including local edits.
        diff = subprocess.run(["git", "diff", "--no-index", "--quiet", "--", str(project / rules), str(image / rules)], check=False)
        if diff.returncode == 1:
            print(f"镜像 {image} 的 CMake 第三方依赖声明或补丁与工作树不同，跳过该缓存", flush=True)
            continue
        diff.check_returncode()
        tracked = subprocess.check_output(["git", "-c", f"safe.directory={project}", "-C", str(project),
                                           "ls-files", "-z", "--", str(cache)])
        # Source-controlled directories and gitlinks (including Catlass) have their own revisions.
        owned = {Path(os.fsdecode(path)).relative_to(cache).parts[0] for path in tracked.split(b"\0") if path}
        target.mkdir(parents=True, exist_ok=True)
        fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with TemporaryDirectory(prefix=".deps-", dir=target) as stage:
                for entry in sorted(source.iterdir()):
                    if entry.name.startswith(".") or entry.name in owned or (entry / ".git").exists():
                        continue
                    print(f"复用镜像构建依赖：{entry} → {target / entry.name}（仅补缺失文件）", flush=True)
                    _fill_missing(entry, target / entry.name, Path(stage))
        finally:
            os.close(fd)
        return
    print("没有匹配的镜像 third_party 缓存，使用工作树的原生依赖获取流程", flush=True)
