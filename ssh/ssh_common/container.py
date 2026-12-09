"""识别容器环境并生成容器管理命令。"""

from pathlib import Path
import re
import shlex
import socket
from typing import Optional

from .config import REMOTE_CONTAINER_DEV_DIR, REMOTE_USER
from .remote import devtools_command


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
    name: str, *, host: Optional[str] = None, cleanup_bindfs: bool = False
) -> str:
    options = ["containers", "delete"]
    if host:
        # 远端报错显示在控制端，使用控制端的 HOME 展开入口路径。
        prefix = f'python3 "$HOME/{REMOTE_CONTAINER_DEV_DIR.removeprefix("~/")}"'
        options += ["--host", host]
    else:
        prefix = shlex.join(devtools_command())
    options += ["--name", name, "--cleanup-bindfs" if cleanup_bindfs else "--keep-bindfs"]
    return prefix + " " + shlex.join(options)


def container_rebuild_hint(name: str, *, host: Optional[str] = None) -> str:
    if not managed(name):
        return ""
    return (
        "\n若确认要重建，请先备份容器可写层和匿名卷，再手动删除（保留 bindfs 映射）：\n"
        + container_delete_command(name, host=host)
    )
