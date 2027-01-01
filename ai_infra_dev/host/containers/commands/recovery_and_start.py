"""Restore managed bindfs mounts and start an existing container."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import tempfile
from typing import Optional

from ai_infra_dev.common.container import container_rebuild_hint, managed
from ..core.mappings import MappingStore, is_legacy_mapping, mount_identities, referencing_containers
from ..core.runtime import containers, run


class ContainerRebuildRequired(ValueError):
    """The current container configuration cannot be recovered as-is."""


class BindfsRequired(ContainerRebuildRequired):
    """Recovery can proceed once the bindfs executable is installed."""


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
    try:
        recover_and_start(args.name)
    except ContainerRebuildRequired as error:
        raise ValueError(str(error) + container_rebuild_hint(args.name, host=args.connection_host)) from error


def recover_and_start(
    name: str, *, expected_stopped_id: Optional[str] = None, check_only: bool = False
) -> None:
    """With an expected ID, allow prepare to start only the inspected container."""
    if os.getuid() == 0:
        raise ValueError("请以创建容器的普通用户运行，不要 sudo")
    if not managed(name):
        raise ValueError("未找到指定的托管容器：" + name)

    store = MappingStore()
    with nullcontext() if check_only else store.locked():
        _recover(name, store, expected_stopped_id=expected_stopped_id, check_only=check_only)


def _recover(name: str, store: MappingStore, *, expected_stopped_id: Optional[str], check_only: bool) -> None:
    snapshot = containers()
    selected = next((c for c in snapshot if c["Name"].lstrip("/") == name), None)
    if selected is None:
        raise ValueError("未找到指定的托管容器：" + name)
    container_id = selected["Id"]
    status = selected["State"]["Status"]
    if expected_stopped_id is not None:
        if container_id != expected_stopped_id:
            raise ValueError(f"容器 {name} 已被替换，请重新运行 prepare")
        if status == "running":
            print(f"容器 {name} 已运行，跳过启动", flush=True)
            return
    if status == "dead":
        raise ContainerRebuildRequired(f"容器 {name} 当前为 dead，不能恢复启动")
    if status not in ("created", "exited", "running"):
        raise ValueError(f"容器 {name} 当前状态为 {status}，无法恢复映射")

    mounts = {}
    direct_sources = set()
    for mount in selected["Mounts"]:
        if mount["Type"] != "bind":
            continue
        target = Path(mount["Source"])
        if target not in mounts:
            source = store.source_for(target)
            if source is None:
                if is_legacy_mapping(target):
                    raise ContainerRebuildRequired(f"容器 {name} 使用旧版 bindfs 映射，无法自动恢复：{target}")
                direct_sources.add(target)
                continue
            mounts[target] = (source, [])
        mounts[target][1].append(mount["Destination"])

    host_mounts = mount_identities() if mounts else {}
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

    if status == "running" and not missing:
        if not mounts or _container_mounts_match(container_id, mounts, host_mounts):
            message = "已使用正确的 bindfs 映射" if mounts else "已运行"
            print(f"容器 {name} {message}", flush=True)
            return
    if selected.get("HostConfig", {}).get("AutoRemove"):
        raise ContainerRebuildRequired(f"容器 {name} 启用了自动删除，无法保留容器进行恢复")
    for path in sorted(direct_sources):
        if not path.exists():
            raise ValueError(f"容器 {name} 的直挂载源不存在：{path}")
    if direct_sources:
        print(f"已检查容器 {name} 的 {len(direct_sources)} 个直挂载源", flush=True)

    bindfs = ""
    if missing:
        bindfs = shutil.which("bindfs") or ""
        if not bindfs:
            raise BindfsRequired("宿主机缺少 bindfs，无法恢复挂载；可先安装 bindfs")
    if check_only:
        for target, source in missing.items():
            print(f"计划恢复 bindfs 映射 {source} -> {target}", flush=True)
        print(f"计划启动容器 {name}", flush=True)
        return

    if missing:
        if expected_stopped_id is None:
            run("sudo", "-v")
        else:
            run("sudo", "-n", "true")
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
    state = run(
        "docker", "container", "inspect", "--format", "{{.State.Status}}", container_id,
        capture_output=True, text=True,
    ).stdout.strip()
    if state != "running":
        raise ValueError(f"容器 {name} 启动后状态为 {state}")
    if mounts and not _container_mounts_match(container_id, mounts, mount_identities()):
        raise ValueError(f"容器 {name} 已启动，但未使用恢复后的全部 bindfs 映射")
    message = "已恢复 bindfs 映射并启动" if mounts else "已启动"
    print(f"容器 {name} {message}", flush=True)
