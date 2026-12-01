"""Select versioned tool archives and prune superseded build inputs."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess

_VERSION = r"([0-9]+(?:\.[0-9]+)+)([a-z]*)"
_ARCHIVES = {
    "bindfs": re.compile(rf"bindfs-{_VERSION}\.tar\.gz"),
    "delta": re.compile(rf"delta-{_VERSION}-aarch64-unknown-linux-gnu\.tar\.gz"),
    "fd": re.compile(rf"fd-v?{_VERSION}-aarch64-unknown-linux-musl\.tar\.gz"),
    "fzf": re.compile(rf"fzf-{_VERSION}-linux_arm64\.tar\.gz"),
    "node": re.compile(rf"node-v{_VERSION}-linux-arm64\.tar\.xz"),
    "ripgrep": re.compile(rf"ripgrep-{_VERSION}-aarch64-unknown-linux-musl\.tar\.gz"),
    "tmux": re.compile(rf"tmux-{_VERSION}-linux-arm64\.tar\.gz"),
}
_FZF_SUPPORT = re.compile(rf"fzf-{_VERSION}-support")
_FZF_SCRIPTS = ("fzf-preview.sh", "fzf-tmux")


def _regular_file(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def select_archives(directory: Path) -> tuple[list[str], list[str]]:
    """Return one archive per tool and the remaining versions in the cache."""
    latest = {}
    older = []
    if directory.is_dir():
        for path in directory.iterdir():
            tool = path.name.split("-", 1)[0]
            pattern = _ARCHIVES.get(tool)
            match = pattern.fullmatch(path.name) if pattern else None
            if match and _regular_file(path):
                version = (tuple(map(int, match[1].split("."))), match[2], path.name)
                previous = latest.get(tool)
                if previous is not None and previous >= version:
                    older.append(path.name)
                else:
                    if previous is not None:
                        older.append(previous[2])
                    latest[tool] = version
    return sorted(version[2] for version in latest.values()), sorted(older)


def fzf_support(archive: str) -> str:
    return archive.removesuffix("-linux_arm64.tar.gz") + "-support"


def _tracked_paths(directory: Path) -> set[Path]:
    result = subprocess.run(
        ["git", "-C", str(directory), "ls-files", "-z", "--", "."],
        capture_output=True,
        env={**os.environ, "LC_ALL": "C"},
        check=False,
    )
    if result.returncode and b"not a git repository" in result.stderr:
        return set()
    result.check_returncode()
    return {directory / name for name in os.fsdecode(result.stdout).split("\0") if name}


def _prune(directory: Path, active: dict[str, str], apply: bool) -> None:
    support = fzf_support(active["fzf"]) if "fzf" in active else None
    if apply:
        required = [directory / name for name in active.values()]
        if support:
            support_path = directory / support
            if support_path.is_symlink():
                raise ValueError(f"invalid fzf support directory: {support_path}")
            required.extend(support_path / name for name in _FZF_SCRIPTS)
        for path in required:
            if not _regular_file(path):
                raise ValueError(f"missing replacement for prune: {path}")

    files = set()
    support_dirs = []
    for path in directory.iterdir():
        if support and path.name != support and _FZF_SUPPORT.fullmatch(path.name):
            if not path.is_symlink() and path.is_dir():
                support_dirs.append(path)
                files.update(
                    path / name for name in _FZF_SCRIPTS if _regular_file(path / name)
                )
            continue
        name = (
            path.name.removesuffix(".sha256")
            if path.name.startswith("bindfs-")
            else path.name
        )
        tool = name.split("-", 1)[0]
        if tool in active and name != active[tool] and _ARCHIVES[tool].fullmatch(name):
            if _regular_file(path):
                files.add(path)

    if files:
        files.difference_update(_tracked_paths(directory))
    empty_support_dirs = [
        path for path in support_dirs if all(child in files for child in path.iterdir())
    ]
    action = "prune" if apply else "would prune"
    for path in sorted(files):
        if apply:
            path.unlink(missing_ok=True)
        print(f"{action} {path}", flush=True)
    for path in sorted(empty_support_dirs):
        if apply:
            path.rmdir()
        print(f"{action} {path}/", flush=True)


def prune_archives(directory: Path, archives: list[str], *, apply: bool) -> None:
    active = {}
    for name in archives:
        tool = name.split("-", 1)[0]
        pattern = _ARCHIVES.get(tool)
        if pattern and pattern.fullmatch(name):
            if tool in active:
                raise ValueError(f"multiple replacements for {tool}")
            active[tool] = name
    if not active:
        return
    if not apply:
        if directory.is_dir():
            _prune(directory, active, apply=False)
        return
    # 验证替代归档与删除必须串行，避免两个清理进程各自删掉对方保留的版本。
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _prune(directory, active, apply=True)
    finally:
        os.close(fd)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("platform")
    parser.add_argument("archives", nargs="+")
    args = parser.parse_args()
    if args.platform != Path(args.platform).name or args.platform in {"", ".", ".."}:
        parser.error("expected a platform directory name")
    directory = Path(__file__).resolve().parents[1] / args.platform
    try:
        prune_archives(directory, args.archives, apply=args.apply)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    _main()
