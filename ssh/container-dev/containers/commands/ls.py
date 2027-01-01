"""Read-only inventory; listing never creates registry directories or locks."""

from ai_infra_dev.common.config import REMOTE_USER
from ai_infra_dev.common.container import managed
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
from ai_infra_dev.common.terminal import color, run, title

from ..core.mappings import MappingStore, mount_table
from ..core.process import containers
from ..core.residuals import scan
from ..core.presentation import print_mappings


def _image_tags(image_ids: set[str]) -> dict[str, list[str]]:
    if not image_ids:
        return {}
    # 镜像已被清理时，Docker 仍会输出同批次中查到的其他镜像。
    result = run(
        "docker", "image", "inspect", "--format", '{"id":{{json .Id}},"tags":{{json .RepoTags}}}',
        *sorted(image_ids), stdout=subprocess.PIPE, text=True, check=False,
    )
    tags = {}
    for line in result.stdout.splitlines():
        if line:
            image = json.loads(line)
            tags[image["id"]] = image["tags"] or []
    return tags


NFS_TYPES = ("nfs", "nfs4")


def _print_host_filesystem(origin: Path, table: dict, nfs_mounts: dict, tty=None) -> None:
    try:
        path = origin.resolve(strict=True)
    except (OSError, RuntimeError):
        print(" | 宿主机文件系统未知（源路径不可访问）")
        return
    for parent in (path, *path.parents):
        if str(parent) in table:
            fstype, device = table[str(parent)]
            if fstype in NFS_TYPES:
                fstype = color(fstype, "31", tty=tty)
            print(f" | 宿主机 {fstype} ({device})")
            break
    else:
        print(" | 宿主机文件系统未知")
    for target, (fstype, device) in nfs_mounts.items():
        if path in target.parents:
            print(f"      宿主机子挂载 {target}: {color(fstype, '31', tty=tty)} ({device})")


def _print_bind_mounts(mounts: list, views: dict, table: dict, nfs_mounts: dict, tty=None) -> None:
    for mount in sorted(mounts, key=lambda item: item["Destination"]):
        if mount["Type"] != "bind":
            continue
        source = Path(mount["Source"])
        destination = mount["Destination"]
        # 挂载 view 的子目录也经过 bindfs；挂载 / 等上级目录只展示实际的 Docker 挂载。
        for path in (source, *source.parents):
            mapping = views.get(path)
            if mapping is not None:
                origin = Path(mapping["source"]) / source.relative_to(path)
                kind = "待核实的旧映射" if mapping["kind"] == "unverified-legacy" else "bindfs"
                print(f"    {kind}: {origin} -> {source} -> {destination}", end="")
                break
        else:
            origin = source
            print(f"    直接挂载: {source} -> {destination}", end="")
        _print_host_filesystem(origin, table, nfs_mounts, tty)


def execute(args: argparse.Namespace) -> None:
    # JSON stdout is exclusively machine-readable; actual commands remain visible.
    with redirect_stdout(sys.stderr):
        snapshot = containers()
        table = mount_table()
        mappings = scan(MappingStore(), snapshot, table)
        owned = [container for container in snapshot if managed(container["Name"])]
        tags_by_id = _image_tags({c["Image"] for c in owned if c.get("Image")})
    rows = []
    if not args.json:
        views = {Path(m["target"]): m for m in mappings}
        nfs_mounts = {Path(p): fs for p, fs in sorted(table.items()) if fs[0] in NFS_TYPES}
        print(title(f"{REMOTE_USER} 容器："))
        if not owned:
            print("  无")
    for container in owned:
        name = container["Name"].lstrip("/")
        image_id = container.get("Image", "")
        reference = container.get("Config", {}).get("Image", "")
        tags = tags_by_id.get(image_id, ())
        image = reference if reference in tags else min(tags, default=image_id or reference)
        status = container["State"]["Status"]
        if args.json:
            rows.append(dict(
                name=name,
                status=status,
                image=image,
                mappings=[m["target"] for m in mappings if name in m["containers"]],
            ))
        else:
            print(f"  {name} [{status}] {image}")
            _print_bind_mounts(container.get("Mounts", []), views, table, nfs_mounts, args.color)
    if args.json:
        print(
            json.dumps(
                dict(containers=rows, mappings=mappings), ensure_ascii=False, indent=2
            )
        )
        return
    print_mappings(mappings)
