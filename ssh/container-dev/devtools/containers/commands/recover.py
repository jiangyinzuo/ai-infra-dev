"""Restore the managed bindfs mounts of an existing container."""

import argparse
import os
from pathlib import Path
import shutil
import tempfile

from ..core.mappings import MappingStore, mount_identities, referencing_containers
from ..core.process import containers, managed, run


def _container_mounts_match(container_id: str, mounts: dict, host_mounts: dict) -> bool:
    mountinfo = run(
        "docker",
        "exec",
        container_id,
        "cat",
        "/proc/self/mountinfo",
        capture_output=True,
        text=True,
    ).stdout
    actual = mount_identities(mountinfo)
    return all(
        str(target) in host_mounts
        and actual.get(destination) == host_mounts[str(target)]
        for target, (_, destinations) in mounts.items()
        for destination in destinations
    )


def execute(args: argparse.Namespace) -> None:
    if os.getuid() == 0:
        raise ValueError("请以创建容器的普通用户运行，不要 sudo")
    if not managed(args.name):
        raise ValueError("未找到指定的托管容器：" + args.name)

    store = MappingStore()
    with store.locked():
        _recover(args.name, store)


def _recover(name: str, store: MappingStore) -> None:
    snapshot = containers()
    selected = next((c for c in snapshot if c["Name"].lstrip("/") == name), None)
    if selected is None:
        raise ValueError("未找到指定的托管容器：" + name)
    container_id = selected["Id"]
    status = selected["State"]["Status"]
    if status not in ("created", "exited", "running"):
        raise ValueError(f"容器 {name} 当前状态为 {status}，无法恢复映射")

    mounts = {}
    for mount in selected["Mounts"]:
        if mount["Type"] != "bind":
            continue
        target = Path(mount["Source"])
        if target not in mounts:
            source = store.source_for(target)
            if source is None:
                continue
            mounts[target] = (source, [])
        mounts[target][1].append(mount["Destination"])
    if not mounts:
        raise ValueError(f"容器 {name} 没有托管 bindfs 映射")

    host_mounts = mount_identities()
    missing = {}
    for target, (source, _) in mounts.items():
        if str(target) in host_mounts:
            store.validate_mount(target, source)
            continue
        if target.exists() and not target.is_dir():
            raise ValueError("bindfs 挂载点不是目录：" + str(target))
        for other in referencing_containers(target, snapshot):
            if other["Id"] != container_id and other["State"]["Status"] in (
                "running",
                "paused",
                "restarting",
            ):
                raise ValueError(
                    f"请先停止引用同一映射的容器 {other['Name'].lstrip('/')}"
                )
        missing[target] = source

    if (
        status == "running"
        and not missing
        and _container_mounts_match(container_id, mounts, host_mounts)
    ):
        print(f"容器 {name} 已使用正确的 bindfs 映射")
        return
    if selected.get("HostConfig", {}).get("AutoRemove"):
        raise ValueError(f"容器 {name} 启用了自动删除，无法保留容器进行恢复")

    bindfs = ""
    if missing:
        bindfs = shutil.which("bindfs") or ""
        if not bindfs:
            raise ValueError("宿主机缺少 bindfs")
        run("sudo", "-v")
    if status == "running":
        run("docker", "stop", container_id)

    for target, source in missing.items():
        if target.is_dir() and any(target.iterdir()):
            backup = Path(tempfile.mkdtemp(prefix="recovery.", dir=store.root)) / "view"
            target.rename(backup)
            print(f"已备份 {target} 到 {backup}", flush=True)
        store.acquire(source, bindfs)
        store.validate_mount(target, source)

    run("docker", "start", container_id)
    if not _container_mounts_match(container_id, mounts, mount_identities()):
        raise ValueError(f"容器 {name} 已启动，但未使用恢复后的全部 bindfs 映射")
    print(f"容器 {name} 已恢复 bindfs 映射并启动")
