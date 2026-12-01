#!/usr/bin/env python3
"""Rootful Docker with optional bindfs ownership mapping (Python 3.9+)."""

import argparse
from dataclasses import dataclass
import json
from contextlib import nullcontext
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
from typing import Optional

from ..core.remote import ROOT
from ssh_common.config import CONTAINER_ENV_KEYS, HOST_ENV_DEFAULTS, REMOTE_USER
from ..core.mappings import MappingStore
from ssh_common.npu_devices import discover_devices
from ..core.process import run
from ssh_common.terminal import green, yellow
from ..core.host import require_host
from ssh_common.images import image_list_command


PIP_MIRROR_ENV = (
    "PIP_INDEX_URL=https://mirrors.tools.huawei.com/pypi/simple",
    "PIP_EXTRA_INDEX_URL=",
    "PIP_TRUSTED_HOST=mirrors.tools.huawei.com",
)


@dataclass(frozen=True)
class Image:
    id: str
    openeuler: bool

    @classmethod
    def inspect(cls, reference: str):
        data = json.loads(
            run(
                "docker", "image", "inspect", reference, capture_output=True, text=True
            ).stdout
        )[0]
        tags = data.get("RepoTags") or []
        names = [reference] if reference in tags else tags
        return cls(data["Id"], any("openeuler" in tag.lower() for tag in names))


def initialize_image(name: str, image: Image, *, use_internal_mirrors: bool) -> None:
    if not image.openeuler:
        return
    if use_internal_mirrors:
        repo = ROOT.parent / "openeuler24.03-lts-aarch64/openEuler.repo"
        run(
            "docker",
            "exec",
            "-i",
            name,
            "sh",
            "-c",
            "mkdir -p /etc/yum.repos.d && cat > /etc/yum.repos.d/openEuler.repo",
            input=repo.read_text(),
            text=True,
        )
    run(
        "docker",
        "exec",
        name,
        "yum",
        "--disablerepo=debuginfo,source,update-source",
        "install",
        "-y",
        "nmap-ncat",
    )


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


def select_image() -> str:
    rows = sorted(
        run(
            *image_list_command(),
            "--format",
            "{{.CreatedAt}}\t{{.Repository}}:{{.Tag}}",
            capture_output=True,
            text=True,
        ).stdout.splitlines(),
        reverse=True,
    )
    images = [row.split("\t", 1)[1] for row in rows if "\t" in row]
    if not images:
        raise ValueError("没有可用的 vllm-ascend 镜像")
    for index, item in enumerate(images, 1):
        print(f"{index}) {item}")
    while True:
        choice = input(green("选择镜像编号 [1，最新]: ")) or "1"
        if choice.isdigit() and 1 <= int(choice) <= len(images):
            return images[int(choice) - 1]
        print(green("请输入有效编号"))


def next_container_name(names: list[str], mapped: bool = True) -> str:
    """生成下一个容器名；mapped=True 使用 bindfs 前缀，否则使用直接挂载前缀。"""
    prefix = f"{REMOTE_USER}-bindfs-dev" if mapped else f"{REMOTE_USER}-dev"
    numbers = [
        int(match.group(1))
        for name in names
        if (match := re.fullmatch(re.escape(prefix) + r"([0-9]{1,9})", name))
    ]
    return f"{prefix}{max(numbers, default=0) + 1}"


def select_container_name(names: list[str], mapped: bool = True) -> str:
    default = next_container_name(names, mapped)
    return input(green(f"容器名 [{default}]: ")) or default


def _confirm(prompt: str) -> bool:
    try:
        return input(green(prompt + "[y/N] ")).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def prepare(
    args: argparse.Namespace,
) -> tuple[argparse.Namespace, str, list[Path], Optional[str]]:
    require_host()
    if os.getuid() == 0:
        raise ValueError("Run as the owning ordinary user, not sudo")
    if not args.image:
        args.image = select_image()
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
    if not args.name:
        args.name = select_container_name(existing_names, not args.no_bindfs)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]+", args.name):
        raise ValueError("Invalid container name")
    bindfs = None if args.no_bindfs else shutil.which("bindfs")
    if not args.no_bindfs and not bindfs:
        raise ValueError("宿主机缺少 bindfs。使用 --no-bindfs 可直接挂载目录")
    home = str(Path.home())
    sources = [Path(args.test_home or home).resolve()] + [
        Path(p).resolve() for p in args.share
    ]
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
    if args.name in existing_names:
        raise ValueError("Container name already exists")
    if bindfs is not None:
        run("sudo", "-n", "true")
    args.no_download_package = args.no_download_package or not _confirm(
        "是否下载yum/pip等安装包？"
    )
    args.use_internal_mirrors = False
    if not args.no_download_package:
        print(*PIP_MIRROR_ENV, sep="\n")
        print("openEuler 镜像的内网 yum 源使用仓库中的 openEuler.repo")
        args.use_internal_mirrors = _confirm("是否使用内网镜像源（pip、yum）？")
    return args, home, sources, bindfs


def docker_command(name: str, home: str, *, use_internal_mirrors: bool) -> list[str]:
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
        "--env",
        "NODE_TLS_REJECT_UNAUTHORIZED="
        + os.environ.get(
            "NODE_TLS_REJECT_UNAUTHORIZED",
            HOST_ENV_DEFAULTS["NODE_TLS_REJECT_UNAUTHORIZED"],
        ),
    ]
    if use_internal_mirrors:
        for assignment in PIP_MIRROR_ENV:
            command += ["--env", assignment]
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
        from ssh_common.remote import host_alias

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
    print(
        shlex.join(
            [
                "python3",
                str(ROOT.parent / "cli.py"),
                "containers",
                "delete",
                "--name",
                name,
                "--keep-bindfs",
            ]
        )
    )
    print(yellow("删除容器及未被其他容器引用的映射："))
    print(
        shlex.join(
            [
                "python3",
                str(ROOT.parent / "cli.py"),
                "containers",
                "delete",
                "--name",
                name,
                "--remove-bindfs",
            ]
        )
    )


def create_container(
    args: argparse.Namespace, home: str, sources: list[Path], bindfs: Optional[str]
) -> None:
    store = MappingStore()
    # Serialize registry operations through container creation so deletion cannot
    # unmount an acquired mapping before Docker records its reference.
    with store.locked() if bindfs is not None else nullcontext():
        _create_container(args, home, sources, bindfs, store)


def _create_container(
    args: argparse.Namespace,
    home: str,
    sources: list[Path],
    bindfs: Optional[str],
    store: MappingStore,
) -> None:
    created = False
    image = Image.inspect(args.image)
    mounts = runtime_mounts(home, getattr(args, "npu_platform", None))
    try:
        print(
            green(f"创建容器 {args.name}，镜像 {args.image} ({image.id})"), flush=True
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
        command = docker_command(
            args.name, home, use_internal_mirrors=args.use_internal_mirrors
        )
        for index, source in enumerate(sources):
            destination = home if index == 0 else str(source)
            if bindfs is not None:
                target = store.acquire(source, bindfs)
            else:
                target = source
                print(yellow(f"直接挂载：{source} → 容器 {destination}"), flush=True)
            command += ["--volume", "{}:{}".format(target, destination)]
        command += mounts
        run(*command, "--entrypoint", "/bin/bash", "-it", image.id)
        created = True
        run("docker", "start", args.name)
        initialize_home(args.name, home)
        if not args.no_download_package:
            initialize_image(
                args.name, image, use_internal_mirrors=args.use_internal_mirrors
            )
        verify_identity(args.name, home)
        print_instructions(args.name, home, getattr(args, "connection_host", None))
    except BaseException:
        print(yellow("创建失败或中断，正在清理本次创建的资源。"), flush=True)
        if created:
            run("docker", "rm", "-f", "-v", args.name)
        if bindfs is not None:
            print(yellow("bindfs 映射已保留，可在下次创建时复用。"))
        raise


def execute(args: argparse.Namespace) -> None:
    create_container(*prepare(args))
