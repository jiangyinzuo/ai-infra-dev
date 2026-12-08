"""Read-only inventory; listing never creates registry directories or locks."""

from ssh_common.config import REMOTE_USER
from ssh_common.container import managed
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
from ssh_common.terminal import run, title

from ..core.mappings import MappingStore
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


def _print_bind_mounts(mounts: list, views: dict) -> None:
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
                print(f"    {kind}: {origin} -> {source} -> {destination}")
                break
        else:
            print(f"    直接挂载: {source} -> {destination}")


def execute(args: argparse.Namespace) -> None:
    # JSON stdout is exclusively machine-readable; actual commands remain visible.
    with redirect_stdout(sys.stderr):
        snapshot = containers()
        mappings = scan(MappingStore(), snapshot)
        owned = [container for container in snapshot if managed(container["Name"])]
        tags_by_id = _image_tags({c["Image"] for c in owned if c.get("Image")})
    rows = []
    if not args.json:
        views = {Path(m["target"]): m for m in mappings}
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
            _print_bind_mounts(container.get("Mounts", []), views)
    if args.json:
        print(
            json.dumps(
                dict(containers=rows, mappings=mappings), ensure_ascii=False, indent=2
            )
        )
        return
    print_mappings(mappings)
