"""Custom argcomplete completers for the unified CLI (Python 3.9+, zero third-party imports)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Callable, Iterable

from .config import HOST_GROUPS, devtools_data_root
from .remote import REPO_ROOT
from .ssh_config import read_ssh_hosts


class PreFiltered(str):
    """Completion already filtered by its completer (e.g. relative config tree lookup)."""


def validator(completion: str, prefix: str) -> bool:
    return isinstance(completion, PreFiltered) or completion.startswith(prefix)


def _target_root() -> Path:
    raw = os.environ.get("_AI_INFRA_DEV_COMPLETE_ROOT")
    if raw:
        return Path(raw).expanduser()
    return REPO_ROOT


def ssh_hosts(*, include_localhost: bool = False) -> Callable[..., list[str]]:
    def _complete(prefix: str, **_kwargs) -> list[str]:
        hosts = sorted(
            read_ssh_hosts(
                Path.home() / ".ssh/config", fields=(), missing_ok=True
            )
        )
        if include_localhost and "localhost" not in hosts:
            hosts.append("localhost")
        return [host for host in hosts if host.startswith(prefix)]

    return _complete


def host_groups(prefix: str, **_kwargs) -> list[str]:
    return [group for group in HOST_GROUPS if group.startswith(prefix)]


def ascend_worktrees(prefix: str, **_kwargs) -> list[str]:
    workspace = (_target_root() / "code/vllm-ascend-workspace").resolve()
    main_repo = workspace / "vllm-ascend"
    if not main_repo.is_dir():
        return []
    result = subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "list", "--porcelain", "-z"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    marker = f"worktree {workspace}/"
    matches: list[str] = []
    for entry in result.stdout.decode("utf-8", "ignore").split("\0"):
        if not entry.startswith(marker):
            continue
        name = entry[len(marker) :]
        if name.startswith(prefix) and "/" not in name and (workspace / name / ".git").is_file():
            matches.append(name)
    return matches


def config_tree(subdir: str) -> Callable[..., list[str]]:
    def _complete(prefix: str, **_kwargs) -> list[str]:
        raw_root = os.environ.get("_AI_INFRA_DEV_COMPLETE_ROOT")
        base = Path(subdir) if raw_root == "." else _target_root() / subdir
        matches: list[str] = []
        if base.is_dir() and not prefix.startswith(("/", "./", "../", "~/")):
            prefix_text = str(base)
            for file in sorted(base.rglob("*.pkl")):
                if not file.is_file():
                    continue
                full = str(file)
                rel = file.relative_to(base).as_posix()
                if (
                    not prefix
                    or (prefix.startswith(prefix_text) and full.startswith(prefix))
                    or rel.startswith(prefix)
                    or file.name.startswith(prefix)
                ):
                    matches.append(PreFiltered(full))
            if matches and (
                not prefix or prefix == prefix_text or prefix.startswith(prefix_text + "/")
            ):
                return matches
        # Also include local .pkl files and subdirectories matching prefix.
        seen = set(matches)
        for candidate in _local_paths(prefix, suffix=".pkl"):
            if candidate not in seen:
                matches.append(PreFiltered(candidate))
                seen.add(candidate)
        return matches

    return _complete


def _local_paths(prefix: str, *, suffix: str = "") -> Iterable[str]:
    if "/" in prefix:
        head, tail = prefix.rsplit("/", 1)
        directory = Path(head or "/").expanduser()
        lead = head + "/"
    else:
        directory = Path(".")
        tail = prefix
        lead = ""
    if not directory.is_dir():
        return []
    results: list[str] = []
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for entry in entries:
        if not entry.name.startswith(tail):
            continue
        if entry.is_dir() or (not suffix or entry.name.endswith(suffix)):
            results.append(lead + entry.name)
    return results


def image_archives(prefix: str, **_kwargs) -> list[str]:
    directory = devtools_data_root() / "containers"
    if not directory.is_dir():
        return []
    prefixes = ("vllm-ascend", "nightly-", "qwen")
    matches: list[str] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        name = entry.name
        if not (
            name.startswith(prefixes)
            or (name.startswith("v") and len(name) > 1 and name[1].isdigit())
        ):
            continue
        full = str(entry)
        if name.startswith(prefix) or full.startswith(prefix):
            matches.append(PreFiltered(full))
    return matches
