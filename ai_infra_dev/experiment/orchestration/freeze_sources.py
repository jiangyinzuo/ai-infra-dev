"""Freeze selected revisions as detached deployment worktrees and copy native artifacts."""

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


def _add_deploy_worktree(source: Path, target: Path, commit: str) -> None:
    if target.exists():
        if _git(target, "rev-parse", "HEAD") != commit:
            raise ValueError(f"已存在的部署工作树 {target} 不在预期提交 {commit}，拒绝覆盖")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    subprocess.run(
        ["git", "-c", f"safe.directory={source}", "-C", str(source), "-c", "core.hooksPath=/dev/null",
         "-c", "submodule.recurse=false", "-c", "worktree.useRelativePaths=false",
         "worktree", "add", "--quiet", "--detach", "--", str(target), commit],
        env=env, stdin=subprocess.DEVNULL, check=True,
    )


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


def freeze_sources(home_checkout: Path, frozen: Path, revisions: dict[str, str],
                   core_revisions: dict[str, str], native_dir: str = "") -> None:
    src = home_checkout / WORKSPACE
    dst = frozen / WORKSPACE
    dst.mkdir(parents=True, exist_ok=True)
    for name, commit in revisions.items():
        ascend = src / name
        if _git(ascend, "rev-parse", "HEAD") != commit:
            raise ValueError(f"{ascend} 的 HEAD 在同步后发生变化，重新 prepare")
        _add_deploy_worktree(ascend, dst / name, commit)
        package = ascend / "vllm_ascend"
        if native_dir:
            # 用户显式提供当前平台已验证的产物，按完整提交分目录；不与其他来源混用。
            package = Path(native_dir) / commit / "vllm_ascend"
            api = package / "_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
            if (package.is_symlink() or (package / "_cann_ops_custom").is_symlink() or not _package_file(api, package)
                    or not any(_package_file(ext, package) for ext in package.glob("vllm_ascend_C*.so"))):
                raise FileNotFoundError(f"预制产物目录不完整：{package}，需要 libcust_opapi.so 和 vllm_ascend_C*.so")
        _copy_native(package, dst / name / "vllm_ascend")
        print(f"固化 vLLM-Ascend：{dst / name} ({commit})", flush=True)
    for name, commit in core_revisions.items():
        candidates = (src / name, src / f"vllm-{commit}")
        core = next((path for path in candidates if (path / ".git").exists()
                     and _git(path, "rev-parse", "HEAD") == commit), None)
        if core is None:
            raise ValueError(f"找不到 vLLM Core 固定提交 {commit}，检查 {candidates[0]} 和 {candidates[1]}")
        pinned = dst / name
        _add_deploy_worktree(core, pinned, commit)
        _copy_native(core / "vllm", pinned / "vllm")
        print(f"固化 vLLM Core：{pinned} ({commit})", flush=True)


if __name__ == "__main__":
    try:
        freeze_sources(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]), json.loads(sys.argv[4]), *sys.argv[5:])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
