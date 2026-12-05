"""Freeze only selected source revisions and their existing native artifacts."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path("code/vllm-ascend-workspace")


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={repo}", "-C", str(repo), *args], text=True,
    ).strip()


def _clone(source: Path, target: Path, commit: str) -> None:
    target.mkdir()
    _git(target, "init", "-q")
    # Fetch objects rather than copying a linked checkout's .git pointer or sharing its object store.
    config = {**os.environ, "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory",
              "GIT_CONFIG_VALUE_0": str(source.resolve()), "GIT_LFS_SKIP_SMUDGE": "1",
              "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "file"}
    subprocess.run(
        ["git", "-C", str(target), "fetch", "--update-shallow", str(source.resolve()), commit],
        env=config, stdin=subprocess.DEVNULL, check=True,
    )
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", "--detach", commit],
                   env=config, stdin=subprocess.DEVNULL, check=True)


def _copy_native(source: Path, target: Path) -> None:
    if source.is_symlink():
        return
    ops = source / "_cann_ops_custom"
    if not ops.is_symlink() and ops.is_dir():
        def skip_links(directory, names):
            # 实体化包内文件链接，不复制外部引用或目录链接。
            links = (Path(directory) / name for name in names)
            return [link.name for link in links if link.is_symlink() and not _package_file(link, source)]

        shutil.copytree(ops, target / ops.name, dirs_exist_ok=True, ignore=skip_links)
        print(f"  复用 {ops.name}：{source} → {target}", flush=True)
    for library in sorted(source.glob("*.so")):
        if _package_file(library, source):
            shutil.copy2(library, target / library.name)
            print(f"  复用 {library.name}：{source} → {target}", flush=True)


def _package_file(path: Path, package: Path) -> bool:
    resolved = path.resolve()
    return resolved.is_relative_to(package.resolve()) and resolved.is_file()


def freeze_sources(home_checkout: Path, frozen: Path, revisions: dict) -> None:
    src = home_checkout / WORKSPACE
    dst = frozen / WORKSPACE
    dst.mkdir(parents=True)
    for name, (commit, pin) in revisions.items():
        ascend = src / name
        if _git(ascend, "rev-parse", "HEAD") != commit:
            raise ValueError(f"{ascend} 的 HEAD 在同步后发生变化，重新 prepare")
        _clone(ascend, dst / name, commit)
        # 只继承已经在当前提交的工作树中备好的产物，不搜索镜像、其他工作树或临时缓存。
        _copy_native(ascend / "vllm_ascend", dst / name / "vllm_ascend")
        print(f"固化 vLLM-Ascend：{dst / name} ({commit})", flush=True)
        pinned = dst / f"vllm-{pin}"
        if not pinned.exists():
            candidates = (src / pinned.name, src / "vllm")
            core = next((path for path in candidates if (path / ".git").exists()
                         and _git(path, "rev-parse", "HEAD") == pin), None)
            if core is None:
                raise ValueError(f"找不到 vLLM Core 固定提交 {pin}，检查 {candidates[0]} 和 {candidates[1]}")
            _clone(core, pinned, pin)
            _copy_native(core / "vllm", pinned / "vllm")
            print(f"固化 vLLM Core：{pinned} ({pin})", flush=True)


if __name__ == "__main__":
    try:
        freeze_sources(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
