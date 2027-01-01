"""Persistent bindfs mappings shared by container commands."""

from ai_infra_dev.common.config import REMOTE_USER
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Optional
from .bindfs_limits import NOFILE
from .runtime import containers, run


def _mapping_record(source: Path) -> dict:
    return {
        "source": str(source),
        "uid": os.getuid(),
        "gid": os.getgid(),
        "policy": "ignore-chown-v1",
    }


def _mapping_key(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:24]


class MappingStore:
    def __init__(self):
        self.root = Path("/var/tmp") / (REMOTE_USER + "-bindfs-" + str(os.getuid()))

    @contextmanager
    def locked(self):
        self.root.mkdir(mode=0o700, exist_ok=True)
        if self.root.is_symlink() or self.root.stat().st_uid != os.getuid():
            raise ValueError("Invalid mapping registry owner: " + str(self.root))
        with (self.root / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield self

    def acquire(self, source: Path, bindfs: str) -> Path:
        source = source.resolve()
        if source == self.root or source in self.root.parents:
            raise ValueError("源目录不能包含映射注册目录：" + str(source))
        record = _mapping_record(source)
        directory = self.root / _mapping_key(record)
        directory.mkdir(exist_ok=True)
        metadata = directory / "mapping.json"
        target = directory / "view"
        if metadata.exists():
            if json.loads(metadata.read_text()) != record:
                raise ValueError("Mapping metadata mismatch: " + str(directory))
        else:
            if target.exists():
                raise ValueError("Unmanaged mapping target: " + str(target))
            metadata.write_text(json.dumps(record, indent=2) + "\n")
        target.mkdir(exist_ok=True)
        if target.is_mount():
            self.validate_mount(target, source)
            repair_bindfs_limit(target, source)
            print("reuse bindfs: {} -> {}".format(source, target), flush=True)
            return target
        if any(target.iterdir()):
            raise ValueError("Unmounted mapping directory is not empty: " + str(target))
        # 编译项目会读写大量文件：启动 bindfs 前将 open-files 软/硬限制设为 524288。
        run(
            "sudo",
            "-n",
            "prlimit",
            "--nofile={}:{}".format(NOFILE, NOFILE),
            "--",
            bindfs,
            "--map={}/0:@{}/@0".format(record["uid"], record["gid"]),
            "--create-for-user=" + str(record["uid"]),
            "--create-for-group=" + str(record["gid"]),
            "--chown-ignore",
            "--chgrp-ignore",
            "-o",
            "allow_other,nosuid,nodev",
            str(source),
            str(target),
        )
        return target

    def source_for(self, target: Path) -> Optional[Path]:
        if self.root not in target.parents:
            return None
        metadata = target.parent / "mapping.json"
        if (
            target.parent.parent != self.root
            or target.name != "view"
            or target.is_symlink()
            or target.parent.is_symlink()
            or metadata.is_symlink()
            or not metadata.is_file()
        ):
            raise ValueError("无法识别托管 bindfs 映射：" + str(target))
        record = json.loads(metadata.read_text())
        source = Path(record["source"])
        if (
            record != _mapping_record(source)
            or target.parent.name != _mapping_key(record)
            or source.resolve() != source
            or source == self.root
            or source in self.root.parents
            or not source.is_dir()
        ):
            raise ValueError("bindfs 映射记录或源目录无效：" + str(metadata))
        return source

    def validate_mount(self, target: Path, source: Path) -> None:
        info = json.loads(
            run(
                "findmnt",
                "-J",
                "-M",
                str(target),
                "-o",
                "SOURCE,FSTYPE",
                capture_output=True,
                text=True,
            ).stdout
        )
        mounts = info.get("filesystems", [])

        if len(mounts) != 1 or not is_bindfs_mount(
            target,
            source,
            (mounts[0]["fstype"], mounts[0]["source"]),
            bindfs_processes() if mounts[0]["fstype"] == "fuse" else {},
        ):
            raise ValueError("Unexpected mount at " + str(target))

    def remove_unused(self, sources: list, remaining: list) -> None:
        for target in dict.fromkeys(map(Path, sources)):
            # Only mappings created by this registry; never delete host source directories.
            if target.parent.parent != self.root or target.name != "view":
                continue
            metadata = target.parent / "mapping.json"
            if not metadata.is_file():
                raise ValueError("Missing mapping metadata: " + str(target))
            record = json.loads(metadata.read_text())
            if record["uid"] != os.getuid() or record["gid"] != os.getgid():
                raise ValueError("Mapping ownership mismatch: " + str(target))
            if referencing_containers(target, remaining):
                print("keep bindfs (referenced by another container): " + str(target))
                continue
            mounted = target.is_mount()
            if mounted:
                self.validate_mount(target, Path(record["source"]))
            # The caller's snapshot may predate a newly created container.
            if referencing_containers(target, containers()):
                print("keep bindfs (referenced by another container): " + str(target))
                continue
            remove_mapping_entry(target, mounted, managed=True)


def referencing_containers(target: Path, snapshot: list) -> list:
    """Include bind references to the mapping, its ancestors, and descendants."""
    return [
        container
        for container in snapshot
        if any(
            mount.get("Type") == "bind" and paths_overlap(target, Path(mount["Source"]))
            for mount in container.get("Mounts", [])
        )
    ]


def paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def is_legacy_mapping(target: Path) -> bool:
    return (
        target.parent.parent == Path("/var/tmp")
        and target.parent.name.startswith("root-mapped-")
        and target.name.isdigit()
    )


def is_bindfs_mount(target: Path, source: Path, mount: tuple, processes: dict) -> bool:
    """Generic FUSE mounts need a matching, owned bindfs process as evidence."""
    fstype, mounted_source = mount
    return mounted_source == str(source) and (
        fstype == "fuse.bindfs"
        or (fstype == "fuse" and processes.get(str(target)) == str(source))
    )


def remove_mapping_entry(target: Path, mounted: bool, managed: bool) -> None:
    """Remove an already verified entry without recursively deleting any contents."""
    if mounted:
        run("sudo", "-n", "umount", str(target))
    if target.exists():
        run("rmdir", str(target))
    if managed:
        run("rm", "--", str(target.parent / "mapping.json"))
    if not any(target.parent.iterdir()):
        run("rmdir", str(target.parent))


def mount_identities(mountinfo: Optional[str] = None) -> dict:
    def decode(value):
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)

    if mountinfo is None:
        mountinfo = Path("/proc/self/mountinfo").read_text()
    result = {}
    for line in mountinfo.splitlines():
        left, right = line.split(" - ", 1)
        device, _, target = left.split()[2:5]
        fstype, source = right.split()[:2]
        result[decode(target)] = (device, fstype, decode(source))
    return result


def mount_table() -> dict:
    return {
        target: (fstype, source)
        for target, (_, fstype, source) in mount_identities().items()
    }


def repair_bindfs_limit(target: Path, source: Path) -> None:
    run(
        "sudo",
        "-n",
        "python3",
        str(Path(__file__).with_name("bindfs_limits.py")),
        str(target),
        str(source),
        str(os.getuid()),
        str(os.getgid()),
    )


from .bindfs_processes import scan_bindfs


def bindfs_processes() -> dict:
    return {
        process["target"]: process["source"]
        for process in scan_bindfs(os.getuid(), os.getgid())
    }
