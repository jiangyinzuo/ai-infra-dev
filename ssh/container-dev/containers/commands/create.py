#!/usr/bin/env python3
"""Rootful Docker with optional bindfs ownership mapping (Python 3.9+)."""

import argparse
import json
from contextlib import nullcontext
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
from typing import Dict, Iterable, Optional

from ai_infra_dev.common.config import CONTAINER_ENV_KEYS, HOST_ENV_DEFAULTS, REMOTE_USER
from ai_infra_dev.common.container import (
    CONTAINER_SPEC_VERSION,
    container_delete_command,
    container_labels,
    container_name,
    container_rebuild_hint,
)
from ..core.mappings import MappingStore
from ai_infra_dev.common.npu_devices import discover_devices
from ..core.process import run
from ai_infra_dev.common.remote import devtools_command
from ai_infra_dev.common.terminal import green, yellow
from ..core.host import require_host
from ..core.remote import detect_local_platform
from ai_infra_dev.common.images import select_image


def _image_id(reference: str) -> str:
    return json.loads(
        run(
            "docker", "image", "inspect", reference, capture_output=True, text=True
        ).stdout
    )[0]["Id"]


def verify_identity(name: str, home: str) -> None:
    script = "import os,pwd,json; print(json.dumps([os.getuid(),os.getgid(),os.environ.get('HOME'),pwd.getpwuid(0).pw_dir,os.getcwd()]))"
    actual = json.loads(
        run(
            "docker",
            "exec",
            name,
            "python3",
            "-c",
            script,
            capture_output=True,
            text=True,
        ).stdout
    )
    if actual != [0, 0, home, home, home]:
        raise ValueError(f"容器身份/HOME 校验失败：{actual!r}")


def create_on_host(
    *,
    image: Optional[str] = None,
    no_bindfs: bool = False,
    share: Iterable[str] = (),
    test_home: Optional[str] = None,
    npu_platform: Optional[str] = None,
    connection_host: Optional[str] = None,
) -> str:
    """Create and start a container on its Docker host with a deterministic name."""
    npu_platform = npu_platform or detect_local_platform()
    require_host()
    if os.getuid() == 0:
        raise ValueError("Run as the owning ordinary user, not sudo")
    if not image:
        image = select_image()
    resolved_test_home = (
        str(Path(test_home).expanduser().resolve()) if test_home else None
    )
    resolved_share = [str(Path(p).expanduser().resolve()) for p in share]
    name = container_name(
        image,
        bindfs=not no_bindfs,
        home=resolved_test_home,
        share=resolved_share,
        version=CONTAINER_SPEC_VERSION,
    )
    labels = container_labels(
        image,
        bindfs=not no_bindfs,
        home=resolved_test_home,
        share=resolved_share,
        version=CONTAINER_SPEC_VERSION,
    )
    existing_names = run(
        "docker",
        "container",
        "ls",
        "-a",
        "--format",
        "{{.Names}}",
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]+", name):
        raise ValueError("Invalid container name")
    bindfs = None if no_bindfs else shutil.which("bindfs")
    if name in existing_names:
        message = f"容器 {name} 已存在"
        if not no_bindfs and not bindfs:
            message += "，且宿主机缺少 bindfs"
        raise ValueError(message + container_rebuild_hint(name, host=connection_host))
    if not no_bindfs and not bindfs:
        if connection_host:
            command = shlex.join(devtools_command("binaries", "install-bindfs", host=connection_host))
            raise ValueError(f"宿主机缺少 bindfs。请先同步：\n{command}")
        raise ValueError("宿主机缺少 bindfs。可从控制端运行 binaries install-bindfs，或使用 --no-bindfs 直接挂载")
    home = str(Path.home())
    sources = [Path(resolved_test_home or home).resolve(), *(Path(p) for p in resolved_share)]
    for source in sources:
        if not source.is_dir() or not os.access(source, os.W_OK):
            raise ValueError(
                "Source must be an existing writable directory: " + str(source)
            )
    # 自动共享目录通常属于管理员；容器 root/挂载 sudo 负责访问，不要求用户可写目录根。
    # 不共享 /tmp：bindfs 删除仍打开的文件会留下 .fuse_hidden*，
    # 导致 Triton TemporaryDirectory 清理报 ENOTEMPTY（issue #11）；保留容器原生临时目录。
    sources += [
        Path(path)
        for path in ("/data", "/data1", "/data2", "/data3", "/mnt")
        if Path(path).is_dir() and Path(path) not in sources
    ]
    if bindfs is not None:
        run("sudo", "-n", "true")
    store = MappingStore()
    # Hold the registry lock until Docker records its reference to each mapping.
    with store.locked() if bindfs is not None else nullcontext():
        _create_container(
            name=name, image=image, home=home, sources=sources, bindfs=bindfs,
            store=store, npu_platform=npu_platform, connection_host=connection_host,
            labels=labels,
        )
    return name


def docker_command(
    name: str, home: str, labels: Optional[Dict[str, str]] = None
) -> list[str]:
    command = [
        "docker",
        "create",
        "--name",
        name,
        "--user",
        "0:0",
        "--userns=host",
        "--network=host",
        # Engram 和本地 DP 进程需要通过宿主机 /dev/shm 共享内存。
        "--ipc=host",
        "--hostname",
        socket.gethostname() + "-container",
        "--privileged",
        "--security-opt",
        "label=disable",
        "--workdir",
        home,
        "--env",
        "HOME=" + home,
        "--env",
        "USER=root",
        "--env",
        "LOGNAME=root",
        # 正确显示vllm日志
        "--env",
        "LESSCHARSET=utf-8",
        "--env",
        "NODE_TLS_REJECT_UNAUTHORIZED="
        + os.environ.get(
            "NODE_TLS_REJECT_UNAUTHORIZED",
            HOST_ENV_DEFAULTS["NODE_TLS_REJECT_UNAUTHORIZED"],
        ),
    ]
    for key, value in sorted((labels or {}).items()):
        command += ["--label", f"{key}={value}"]
    # Docker inherits values from this process; logs contain names, not secrets.
    for key in CONTAINER_ENV_KEYS:
        if key not in HOST_ENV_DEFAULTS and key in os.environ:
            command += ["--env", key]
    return command


def runtime_mounts(home: str, npu_platform: Optional[str] = None) -> list[str]:
    options: list[str] = []
    devices = (
        discover_devices(include_communication=True)
        if npu_platform == "a5"
        else discover_devices()
    )
    if not devices:
        raise ValueError("没有发现可挂载的昇腾 NPU 设备")
    for device in devices:
        options += ["--device", device["path"]]
    paths = [
        "/usr/local/Ascend/driver",
        "/usr/local/dcmi",
        "/usr/local/bin/npu-smi",
        "/etc/ascend_install.info",
        "/etc/hccn.conf",
    ]
    if npu_platform == "a5":
        paths += [
            "/usr/local/Ascend/firmware",
            "/usr/local/sbin",
            "/etc/hixlep",
            "/etc/hccl_rootinfo.json",
            "/usr/bin/urma_admin",
            "/lib/route.conf",
        ]
    for path in paths:
        if Path(path).exists():
            options += ["--volume", path + ":" + path + ":ro"]
    # Python tools remain container-private, not shared with host Python.
    for part in ["bin", "lib"]:
        options += [
            "--mount",
            "type=volume,dst=" + home + "/.local/" + part + ",volume-nocopy",
        ]
    return options


def initialize_home(name: str, home: str) -> None:
    script = """import pathlib
import sys

path = pathlib.Path('/etc/passwd')
rows = [line.split(':') for line in path.read_text().splitlines()]
for row in rows:
    if row[0] == 'root':
        row[5] = sys.argv[1]
path.write_text(''.join(':'.join(row) + '\\n' for row in rows))
"""
    run("docker", "exec", name, "python3", "-c", script, home)
    # bindfs 实测中 import torch 成功，但运行库创建 ~/ascend/log 报 EPERM；
    # 预建后警告消失。仅处理日志目录，不修复 NPU 权限，原始失败原因尚未确认。
    run("docker", "exec", name, "mkdir", "-p", home + "/ascend/log")


def print_instructions(
    name: str, home: str, connection_host: Optional[str] = None
) -> None:
    print(green(f"容器 {name} 已启动，用户 root，HOME={home}"), flush=True)
    print(shlex.join(["docker", "exec", "-it", name, "bash"]))
    if connection_host:
        from ai_infra_dev.common.remote import host_alias

        host_alias(connection_host)
        print(yellow("从 WSL 直接进入容器："))
        print(
            shlex.join(
                [
                    "ssh2",
                    "-t",
                    f"{REMOTE_USER}@{connection_host}",
                    shlex.join(["docker", "exec", "-it", name, "bash"]),
                ]
            )
        )
    print(yellow("删除容器（保留映射以便复用）："))
    print(container_delete_command(name))
    print(yellow("删除容器及未被其他容器引用的映射："))
    print(container_delete_command(name, cleanup_bindfs=True))


def _create_container(
    *,
    name: str,
    image: str,
    home: str,
    sources: list[Path],
    bindfs: Optional[str],
    store: MappingStore,
    npu_platform: str,
    connection_host: Optional[str],
    labels: Optional[Dict[str, str]] = None,
) -> None:
    created = False
    image_id = _image_id(image)
    mounts = runtime_mounts(home, npu_platform)
    try:
        print(
            green(f"创建容器 {name}，镜像 {image} ({image_id})"), flush=True
        )
        if bindfs is not None:
            print(
                f"容器 root → 宿主机 UID/GID {os.getuid()}:{os.getgid()}；HOME={home}",
                flush=True,
            )
        else:
            print(
                yellow(
                    "直接挂载（无 bindfs）：容器新文件可能归宿主机 root 所有，普通用户可能无法修改。"
                ),
                flush=True,
            )
        command = docker_command(name, home, labels=labels)
        for index, source in enumerate(sources):
            destination = home if index == 0 else str(source)
            # 直接共享 /mnt 及显式指定的子目录，使容器看到宿主机的 NFS 文件系统。
            # 通过Bindfs挂载/mnt，会导致权重加载非常慢，见 Github issue #19
            if bindfs is not None and (index == 0 or not source.is_relative_to("/mnt")):
                target = store.acquire(source, bindfs)
            else:
                target = source
                print(yellow(f"直接挂载：{source} → 容器 {destination}"), flush=True)
            command += ["--volume", "{}:{}".format(target, destination)]
        command += mounts
        run(*command, "--entrypoint", "/bin/bash", "-it", image_id)
        created = True
        run("docker", "start", name)
        initialize_home(name, home)
        verify_identity(name, home)
        print_instructions(name, home, connection_host)
    except BaseException:
        print(yellow("创建失败或中断，正在清理本次创建的资源。"), flush=True)
        if created:
            run("docker", "rm", "-f", "-v", name)
        if bindfs is not None:
            print(yellow("bindfs 映射已保留，可在下次创建时复用。"))
        raise


def execute(args: argparse.Namespace) -> None:
    args.created_container = create_on_host(
        image=args.image, no_bindfs=args.no_bindfs, share=args.share,
        test_home=args.test_home, npu_platform=args.npu_platform, connection_host=args.connection_host,
    )
