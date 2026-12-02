"""Build, log and run local Git commands for the development CLI."""

from pathlib import Path
import shlex
import subprocess
import sys
from typing import Literal, Optional, overload


def git_command(repo: Optional[Path], *args: str) -> list[str]:
    command = ["git"]
    if repo is not None:
        command.extend(("-C", str(repo)))
    command.extend(args)
    print(shlex.join(command), file=sys.stderr, flush=True)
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
