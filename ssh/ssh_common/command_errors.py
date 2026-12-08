"""Translate devtools operation failures into their terminal diagnostics and exit status."""

import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Callable, Optional


def run_with_errors(operation: Callable[[], int], *, host: Optional[str] = None) -> int:
    try:
        return operation()
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        EOFError,
        subprocess.SubprocessError,
        tarfile.TarError,
    ) as exc:
        if isinstance(exc, subprocess.TimeoutExpired):
            print(
                f"error: 远程操作超时（主机 {host}，{exc.timeout} 秒）。"
                + "模型扫描可用 --root 缩小范围，或用 --timeout 增加等待时间。",
                file=sys.stderr,
            )
            return 1
        if isinstance(exc, subprocess.CalledProcessError):
            if exc.stderr:
                print(exc.stderr.rstrip(), file=sys.stderr)
            else:
                command = exc.cmd
                program = (
                    Path(command[0]).name
                    if isinstance(command, (list, tuple))
                    else "子进程"
                )
                print(
                    f"error: {program} 执行失败（退出码 {exc.returncode}）",
                    file=sys.stderr,
                )
            return exc.returncode if exc.returncode >= 0 else 128 - exc.returncode
        print("error: " + str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已取消", file=sys.stderr)
        return 130
