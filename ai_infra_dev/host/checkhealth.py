"""Quick read-only development environment summary; no network or deep scans."""

import os
from pathlib import Path
import shutil
import subprocess

from ai_infra_dev.common.remote import add_host_argument, is_remote_host, is_wsl, run_remote_cli


def register(subparsers):
    parser = subparsers.add_parser("checkhealth", help="快速检查服务器开发环境")
    add_host_argument(parser)
    parser.set_defaults(handler=execute)


def command(argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=3)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def repository(path):
    head = command(["git", "-C", str(path), "rev-parse", "--short", "HEAD"])
    if head is None:
        return "不可用", False
    status = command(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"]
    )
    if status is None:
        return head + " 状态查询失败/超时", False
    return head + (" 有已跟踪改动" if status else " 干净（不检查未跟踪文件）"), True


def _proxy_helper(home: Path) -> tuple[str, bool]:
    if shutil.which("ncat"):
        return "ncat 可用", True
    socat = home / ".ssh/socat"
    if socat.is_file() and os.access(socat, os.X_OK):
        return f"{socat} 可执行", True
    return "缺少 ncat 和 ~/.ssh/socat", False


def local_report(home):
    rows = []
    for name in ("ai-infra-dev", "vimrc"):
        text, ok = repository(home / name)
        rows.append((name, text, ok))
    bindfs = shutil.which("bindfs") or str(home / ".local/bin/bindfs")
    version = command([bindfs, "--version"])
    rows.append(
        (
            "bindfs",
            version.splitlines()[0] if version else "缺失或不可运行",
            bool(version),
        )
    )
    text, ok = _proxy_helper(home)
    rows.append(("proxy", text, ok))
    return rows


def execute(args):
    if is_remote_host(args.host):
        return run_remote_cli(args.host, ["checkhealth"])
    if is_wsl():
        raise ValueError("WSL 请通过 --host 指定服务器")
    rows = local_report(Path.home())
    for name, text, ok in rows:
        print(f"{'OK' if ok else 'WARN'} {name}: {text}")
    return 0 if all(ok for _, _, ok in rows) else 1
