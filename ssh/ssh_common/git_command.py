"""Build, log and run local Git commands for the development CLI."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Literal, Optional, overload


def git_command(repo: Optional[Path], *args: str) -> list[str]:
    command = ["git"]
    if repo is not None:
        command.extend(("-C", str(repo)))
    args_start = len(command)
    command.extend(args)
    display = command
    if os.environ.get("AI_INFRA_GIT_VERBOSE") != "1":
        for index, arg in enumerate(args, start=args_start):
            if arg == "--":
                break
            if arg.startswith("--receive-pack="):
                if display is command:
                    # 摘要只改日志，Git 仍收到完整的远端命令。
                    display = command.copy()
                display[index] = "--receive-pack=<内联脚本已省略>"
    prefix = "" if display is command else "[Git 摘要] "
    print(prefix + shlex.join(display), file=sys.stderr, flush=True)
    return command


@overload
def git(repo: Optional[Path], *args: str, capture: Literal[True]) -> str: ...


@overload
def git(repo: Optional[Path], *args: str, capture: Literal[False] = False) -> None: ...


def git(repo: Optional[Path], *args: str, capture: bool = False) -> Optional[str]:
    result = subprocess.run(
        git_command(repo, *args),
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.rstrip("\n") if capture else None
