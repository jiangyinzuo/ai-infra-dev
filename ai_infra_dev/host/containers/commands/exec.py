"""Enter a running container while forwarding the current host session proxy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import shlex
import subprocess
import sys
from typing import Mapping, Optional, Sequence

from ai_infra_dev.common.config import (
    NO_PROXY_ENV_KEYS,
    REMOTE_USER,
    SESSION_PROXY_ENV_KEYS,
    USER_IN_CONTAINER,
)
from ai_infra_dev.common.container import is_container, managed


@dataclass(frozen=True)
class ContainerSummary:
    container_id: str
    name: str
    state: str


def list_containers() -> list[ContainerSummary]:
    result = subprocess.run(
        [
            "docker",
            "ps",
            "-a",
            "--no-trunc",
            "--format",
            "{{.ID}}\t{{.Names}}\t{{.State}}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rows: list[ContainerSummary] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        container_id, name, state = parts
        rows.append(
            ContainerSummary(
                container_id=container_id.strip(),
                name=name.strip().lstrip("/"),
                state=state.strip(),
            )
        )
    return rows


def select_container(
    rows: Sequence[ContainerSummary], name: Optional[str]
) -> Optional[ContainerSummary]:
    if name is not None:
        exact = [row for row in rows if row.name == name]
        if len(exact) == 1:
            selected = exact[0]
        else:
            matches = [row for row in rows if row.container_id.startswith(name)]
            if not matches:
                raise ValueError(f"未找到容器：{name}")
            if len(matches) > 1:
                candidates = ", ".join(row.name for row in matches)
                raise ValueError(f"容器 ID 前缀 {name} 匹配到多个容器：{candidates}")
            selected = matches[0]
        if selected.state != "running":
            raise ValueError(
                f"容器 {selected.name} 当前状态为 {selected.state}，未在运行；"
                + f"可先运行 containers recover-and-start --name {selected.name}"
            )
        return selected

    managed_rows = [row for row in rows if managed(row.name)]
    running = [row for row in managed_rows if row.state == "running"]
    if not running:
        if managed_rows:
            stopped = ", ".join(f"{row.name} [{row.state}]" for row in managed_rows)
            raise ValueError(
                f"没有正在运行的 {REMOTE_USER} 容器（已有非运行容器：{stopped}）；"
                + "可先运行 containers recover-and-start --name <NAME>"
            )
        raise ValueError(
            f"没有正在运行的 {REMOTE_USER} 容器；可先运行 containers ls 或 containers create"
        )
    if len(running) == 1:
        return running[0]

    for index, row in enumerate(running, 1):
        print(f"{index}）{row.name} [{row.state}]", file=sys.stderr)
    while True:
        answer = input("选择要进入的容器编号（q 取消）：").strip()
        if answer.lower() == "q":
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(running):
            return running[int(answer) - 1]


def proxy_env_args(environ: Mapping[str, str]) -> list[str]:
    """Forward host session proxy vars by name and clear unset proxy vars."""
    args: list[str] = []
    for key in SESSION_PROXY_ENV_KEYS:
        args += ["-e", key if key in environ else f"{key}="]
    for key in NO_PROXY_ENV_KEYS:
        if key in environ:
            args += ["-e", key]
    if "SSH_HOSTNAME_ALIAS" in environ:
        args += ["-e", "SSH_HOSTNAME_ALIAS"]
    return args


def normalize_command(command: Sequence[str]) -> list[str]:
    items = list(command)
    if items and items[0] == "--":
        items = items[1:]
    return items or ["bash"]


def build_exec_command(
    container: str,
    command: Sequence[str],
    *,
    environ: Mapping[str, str],
    interactive: bool,
) -> list[str]:
    flags = ["--user", USER_IN_CONTAINER, *proxy_env_args(environ)]
    if interactive:
        flags.append("-it")
    return ["docker", "exec", *flags, container, *normalize_command(command)]


def execute(args: argparse.Namespace) -> int:
    if is_container():
        raise ValueError(
            "不能在容器内执行 containers exec，请在服务器宿主机或从 WSL 指定 --host 执行"
        )
    selected = select_container(list_containers(), args.name)
    if selected is None:
        return 0
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    command = build_exec_command(
        selected.name,
        getattr(args, "exec_command", ()),
        environ=os.environ,
        interactive=interactive,
    )
    print(shlex.join(command), file=sys.stderr, flush=True)
    return subprocess.run(command, check=False).returncode
