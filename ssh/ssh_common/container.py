"""识别容器环境并生成容器管理命令。"""

from pathlib import Path
import re
import shlex
import socket
from typing import Optional

from .config import DEVTOOLS_DIR, REMOTE_USER


def is_container() -> bool:
    if socket.gethostname().endswith("-container") or any(
        Path(path).exists()
        for path in ("/.dockerenv", "/run/.containerenv", "/run/systemd/container")
    ):
        return True
    for path in ("/proc/self/cgroup", "/proc/1/cgroup"):
        if re.search(
            r"(?:docker|kubepods|libpod|lxc)(?:[/:.-]|$)", Path(path).read_text()
        ):
            return True
    return False


def managed(name: str) -> bool:
    return name.lstrip("/").startswith(REMOTE_USER + "-")


def container_delete_command(
    name: str, *, host: Optional[str] = None, remove_bindfs: bool = False
) -> str:
    options = ["containers", "delete"]
    if host:
        # 远端报错显示在控制端，命令不能引用远端 checkout 的绝对路径。
        prefix = 'python3 "$HOME/ai-infra-dev/ssh/container-dev/devtools/cli.py"'
        options += ["--host", host]
    else:
        prefix = shlex.join(["python3", str(DEVTOOLS_DIR / "cli.py")])
    options += ["--name", name, "--remove-bindfs" if remove_bindfs else "--keep-bindfs"]
    return prefix + " " + shlex.join(options)


def container_rebuild_hint(name: str, *, host: Optional[str] = None) -> str:
    if not managed(name):
        return ""
    return (
        "\n若确认要重建，请先备份容器可写层和匿名卷，再手动删除（保留 bindfs 映射）：\n"
        + container_delete_command(name, host=host)
    )
