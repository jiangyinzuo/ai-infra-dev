"""通过 ssh2 执行远程仓库代码；普通操作要求两端 HEAD 一致。"""

import argparse
import os
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Optional

from .config import REMOTE_REPO_DIR, REMOTE_USER

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
_REMOTE_REPO = PurePosixPath(REMOTE_REPO_DIR.removeprefix("~/"))
GIT_PROXY_HINT = "若上方有 Ncat 或 HTTP CONNECT 代理报错，请尝试更换DEVTOOLS_HTTP_PROXY，端口有时候是8080，有时候是8888。域名有时候是proxysg.huawei.com，有时候是proxyjp.huawei.com"


def resolve_repo_path(directory: Path, value: str, *, label: str = "路径") -> Path:
    """Resolve a ``repo:<relpath>`` reference or a path relative to ``directory``."""
    if value.startswith("repo:"):
        relative = Path(value.removeprefix("repo:"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"无效的 repo {label}：{value}")
        return (REPO_ROOT / relative).resolve()
    return (directory / Path(value).expanduser()).resolve()


def local_commit() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def devtools_command(*args: str, host: Optional[str] = None) -> list[str]:
    command = ["python3", str(REPO_ROOT), *args]
    return [*command, "--host", host] if host else command


def update_command(host: str) -> str:
    return shlex.join(devtools_command("repo-update", "dev-env", host=host))


def checked_command(host: str, command: str) -> str:
    expected = local_commit()
    if not re.fullmatch(r"[0-9a-f]{40,64}", expected):
        raise ValueError("无法识别本地 Git commit")
    hint = "请先将所需提交同步到本机的 origin 主线，再执行下方命令。\n" + update_command(host)
    color_warning = "1" if sys.stderr.isatty() and "NO_COLOR" not in os.environ else "0"
    # Check and execute in one SSH session; preserve stdin for interactive commands.
    return (
        'repo="$HOME/ai-infra-dev"; '
        + 'actual=$(git -C "$repo" rev-parse HEAD 2>/dev/null) || actual=missing; '
        + f'if [ "$actual" != {shlex.quote(expected)} ]; then '
        + "warning_start=; warning_end=; "
        + f'if {{ [ -t 2 ] || [ {color_warning} = 1 ]; }} && [ "${{NO_COLOR+x}}" != x ]; then '
        + "warning_start=$(printf '\\033[33m'); warning_end=$(printf '\\033[0m'); fi; "
        + 'printf "%s" "$warning_start" >&2; '
        + f'printf "远程仓库 commit 不一致：local=%s remote=%s\\n" {shlex.quote(expected)} "$actual" >&2; '
        + f'printf "%s\\n" {shlex.quote(hint)} >&2; printf "%s" "$warning_end" >&2; exit 2; fi; '
        + command
    )


def ssh_arguments(host: str, command: str, *, tty=None, scripts_dir=None) -> list:
    host_alias(host)
    options = [] if tty is None else (["-t"] if tty else ["-T"])
    return [
        str((SCRIPTS_DIR if scripts_dir is None else scripts_dir) / "ssh2"),
        *options,
        f"{REMOTE_USER}@{host}",
        command,
    ]


def ssh_command(host: str, command: str, *, interactive: bool = False) -> int:
    return subprocess.run(
        ssh_arguments(host, command, tty=True if interactive else None), check=False
    ).returncode


def host_alias(value: str) -> str:
    """校验 SSH Host 别名；登录用户由共享配置决定，不接受 user@host。"""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError("--host 仅接受 SSH Host 别名，用户固定为 " + REMOTE_USER)
    return value


def add_host_argument(
    parser: argparse.ArgumentParser, *, required: bool = False, multiple: bool = False
) -> None:
    """统一主机参数；multiple=True 时重复 --host 收集多个目标。"""
    help_text = f"SSH Host 别名，用户固定为 {REMOTE_USER}"
    help_text += (
        "；必填" if required else "；省略或 localhost 表示本地，受命令运行环境限制"
    )
    if multiple:
        help_text += "；可重复指定"
    action = parser.add_argument(
        "--host",
        type=host_alias,
        metavar="HOST",
        required=required,
        action="append" if multiple else "store",
        help=help_text,
    )
    from .completers import ssh_hosts

    action.completer = ssh_hosts(include_localhost=not required)


def is_wsl():
    return "microsoft" in platform.release().lower()


def is_remote_host(host):
    """Classify an optional CLI target; omitted hosts and localhost run locally."""
    return bool(host) and host != "localhost"


def run_remote_cli(host, args=(), *, tty=None):
    """Run explicit CLI arguments remotely without printing follow-up hints."""
    if tty is None:
        return run_remote(host, ".", ["--no-hints", *args])
    return run_remote(host, ".", ["--no-hints", *args], tty=tty)


def devtools_ssh_arguments(host, script, args=(), *, tty=None):
    """Build one revision-checked SSH invocation, quoting arguments at the remote shell boundary."""
    host_alias(host)
    path = PurePosixPath(script)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("远程脚本必须位于仓库根目录下")
    interpreter = "bash" if path.suffix == ".sh" else "python3"
    repo_path = _REMOTE_REPO / path
    command = f'{interpreter} "$HOME"/{shlex.join([str(repo_path), *args])}'
    return ssh_arguments(host, checked_command(host, command), tty=tty)


def run_remote(host, script, args=(), *, tty=None):
    transport = devtools_ssh_arguments(host, script, args, tty=tty)
    print(f"run repository script on {REMOTE_USER}@{host}: {_REMOTE_REPO / script}", flush=True)
    return subprocess.run(transport, check=False).returncode
