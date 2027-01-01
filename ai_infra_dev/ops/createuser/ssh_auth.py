"""SSH 公钥安装共用的密码认证和客户端适配。"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
from typing import Optional


@contextmanager
def ssh_environment(executable: str):
    """ssh-copy-id 固定调用 ssh，通过临时 PATH 转发到指定程序。"""
    resolved = shutil.which(str(Path(executable).expanduser()))
    if resolved is None:
        raise ValueError(f"找不到 SSH 程序：{executable}")
    with tempfile.TemporaryDirectory(prefix="createuser-ssh-") as directory:
        wrapper = Path(directory) / "ssh"
        wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(resolved)} "$@"\n')
        wrapper.chmod(0o700)
        yield {
            **os.environ,
            "PATH": directory + os.pathsep + os.environ.get("PATH", ""),
        }


@contextmanager
def authentication_command(command: list[str], password: Optional[str]):
    """预览和执行共用命令构造；密码只通过继承的文件描述符传递。"""
    if password is None:
        yield command, ()
        return
    descriptor = os.memfd_create("ssh-password", os.MFD_CLOEXEC)
    try:
        os.write(descriptor, (password + "\n").encode())
        os.lseek(descriptor, 0, os.SEEK_SET)
        yield ["sshpass", "-d", str(descriptor), *command], (descriptor,)
    finally:
        os.close(descriptor)


def copy_key(
    command: list[str],
    password: Optional[str],
    environment: dict[str, str],
    timeout: float,
) -> int:
    if password is not None and shutil.which("sshpass") is None:
        raise ValueError("配置了 Password，但找不到 sshpass；请先安装 sshpass")
    with authentication_command(command, password) as (arguments, descriptors):
        return subprocess.run(
            arguments,
            pass_fds=descriptors,
            env=environment,
            timeout=timeout,
            check=False,
        ).returncode
