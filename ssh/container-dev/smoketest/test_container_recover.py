import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cli import build_parser
from containers.commands import recovery_and_start
from containers.core import mappings
from ssh_common.config import REMOTE_USER


def mount_line(device, destination, fstype, source):
    return f"32 31 {device} / {destination} rw - {fstype} {source} rw\n"


@pytest.fixture
def host(tmp_path, monkeypatch):
    class Host:
        def __init__(self):
            monkeypatch.setattr(recovery_and_start, "os", SimpleNamespace(getuid=lambda: 1001))
            self.store = mappings.MappingStore()
            self.store.root = tmp_path / "registry"
            self.store.root.mkdir()
            self.sources = [tmp_path / "home", tmp_path / "data"]
            self.mounts = {}
            self.attached = {}
            self.actions = []
            self.fail_mount = None
            monkeypatch.setattr(mappings, "run", self.run)
            monkeypatch.setattr(recovery_and_start, "run", self.run)
            monkeypatch.setattr(recovery_and_start, "MappingStore", lambda: self.store)
            monkeypatch.setattr(recovery_and_start.shutil, "which", lambda _: "/usr/bin/bindfs")
            monkeypatch.setattr(
                recovery_and_start,
                "mount_identities",
                lambda text=None: (
                    self.mounts if text is None else mappings.mount_identities(text)
                ),
            )
            monkeypatch.setattr("containers.interface.is_wsl", lambda: False)
            monkeypatch.setattr(recovery_and_start, "containers", lambda: self.containers)

            views = []
            for source in self.sources:
                source.mkdir()
                views.append(self.store.acquire(source, "/usr/bin/bindfs"))
            self.views = views
            self.container = {
                "Id": "existing-container-id",
                "Name": f"/{REMOTE_USER}-bindfs-test",
                "State": {"Status": "running"},
                "Mounts": [
                    {"Type": "bind", "Source": str(view), "Destination": destination}
                    for view, destination in zip(views, ("/home/dev", "/mnt"))
                ],
            }
            self.containers = [self.container]
            self.mounts.clear()
            self.actions.clear()
            (self.views[0] / ".bash_history").write_text("container-only\n")
            (self.sources[0] / ".bash_history").write_text("host-only\n")

        def run(self, *command, **kwargs):
            if command[:3] == ("sudo", "-n", "prlimit"):
                source, target = command[-2:]
                self.actions.append(("mount", source))
                if source == self.fail_mount:
                    raise subprocess.CalledProcessError(1, command)
                assert list(Path(target).iterdir()) == []
                self.mounts[target] = (
                    f"0:{len(self.mounts) + 42}",
                    "fuse.bindfs",
                    source,
                )
            elif command[0] == "findmnt":
                _, fstype, source = self.mounts[command[3]]
                return subprocess.CompletedProcess(
                    command,
                    0,
                    json.dumps({"filesystems": [{"fstype": fstype, "source": source}]}),
                )
            elif command[:2] == ("docker", "exec"):
                return subprocess.CompletedProcess(
                    command,
                    0,
                    "".join(
                        mount_line(device, destination, fstype, source)
                        for destination, (
                            device,
                            fstype,
                            source,
                        ) in self.attached.items()
                    ),
                )
            elif command[:2] == ("docker", "start"):
                assert command[2] == self.container["Id"]
                assert self.container["State"]["Status"] != "running"
                self.actions.append(("start",))
                self.container["State"]["Status"] = "running"
                self.attached = {
                    m["Destination"]: self.mounts[m["Source"]]
                    for m in self.container["Mounts"]
                    if m["Source"] in self.mounts
                }
            elif command[:3] == ("docker", "container", "inspect"):
                assert command[-1] == self.container["Id"]
                return subprocess.CompletedProcess(command, 0, self.container["State"]["Status"] + "\n")
            elif command[:2] == ("docker", "stop"):
                assert command[2] == self.container["Id"]
                self.actions.append(("stop",))
                self.container["State"]["Status"] = "exited"
            else:
                assert command in (("sudo", "-v"), ("sudo", "-n", "true"))
            return subprocess.CompletedProcess(command, 0)

        def recover(self):
            args = build_parser().parse_args(
                ["containers", "recover-and-start", "--name", self.container["Name"].lstrip("/")]
            )
            args.handler(args)

    return Host()


def test_recovery_preserves_stranded_files_and_only_restarts_once(host):
    host.recover()
    assert host.actions == [
        ("stop",),
        ("mount", str(host.sources[0])),
        ("mount", str(host.sources[1])),
        ("start",),
    ]
    (backup,) = host.store.root.glob("recovery.*/view/.bash_history")
    assert backup.read_text() == "container-only\n"
    assert (host.sources[0] / ".bash_history").read_text() == "host-only\n"

    host.actions.clear()
    host.recover()
    assert host.actions == []


def test_recovery_resumes_after_mount_failure(host):
    host.fail_mount = str(host.sources[1])
    with pytest.raises(subprocess.CalledProcessError):
        host.recover()
    assert host.container["State"]["Status"] == "exited"

    host.fail_mount = None
    host.actions.clear()
    host.recover()
    assert host.actions == [("mount", str(host.sources[1])), ("start",)]
    (backup,) = host.store.root.glob("recovery.*/view/.bash_history")
    assert backup.read_text() == "container-only\n"


def test_recovery_reattaches_existing_mounts_in_stale_namespace(host):
    host.recover()
    current = host.attached["/home/dev"]
    host.attached["/home/dev"] = ("0:99", *current[1:])
    host.actions.clear()

    host.recover()
    assert host.actions == [("stop",), ("start",)]
    assert host.attached["/home/dev"] == current


def test_recovery_leaves_running_shared_container_alone(host):
    host.containers.append(
        {
            "Id": "other",
            "Name": "/other-container",
            "State": {"Status": "running"},
            "Mounts": host.container["Mounts"][:1],
        }
    )
    with pytest.raises(ValueError, match="请先停止引用同一映射的容器 other-container"):
        host.recover()
    assert host.actions == []
    assert (host.views[0] / ".bash_history").read_text() == "container-only\n"


def test_stopped_container_preview_does_not_mount_or_start(host):
    host.container["State"]["Status"] = "exited"
    name = host.container["Name"].lstrip("/")
    container_id = host.container["Id"]
    recovery_and_start.recover_and_start(name, expected_stopped_id=container_id, check_only=True)
    assert host.actions == []
    assert not (host.store.root / "lock").exists()
    recovery_and_start.recover_and_start(name, expected_stopped_id=container_id)
    assert host.actions == [("mount", str(source)) for source in host.sources] + [("start",)]
    host.actions.clear()
    recovery_and_start.recover_and_start(name, expected_stopped_id=container_id)
    assert host.actions == []


@pytest.mark.parametrize("source_exists", [True, False])
def test_recover_and_start_handles_direct_mounts(host, source_exists):
    host.container["State"]["Status"] = "created"
    source = host.sources[0] if source_exists else host.sources[0] / "missing"
    host.container["Mounts"] = [{"Type": "bind", "Source": str(source), "Destination": "/home/dev"}]
    if source_exists:
        host.recover()
        assert host.actions == [("start",)]
        host.recover()
        assert host.actions == [("start",)]
    else:
        with pytest.raises(ValueError, match="直挂载源不存在"):
            host.recover()
        assert host.actions == []


def test_prepare_recovery_keeps_existing_running_container(host):
    name = host.container["Name"].lstrip("/")
    recovery_and_start.recover_and_start(name, expected_stopped_id=host.container["Id"])
    assert host.actions == []


def test_prepare_recovery_rejects_a_replacement_container(host):
    host.container["State"]["Status"] = "exited"
    name = host.container["Name"].lstrip("/")
    with pytest.raises(ValueError, match="容器 .* 已被替换"):
        recovery_and_start.recover_and_start(name, expected_stopped_id="replaced-container-id")
    assert host.actions == []


def test_recovery_explains_how_to_replace_a_container_when_bindfs_is_missing(host, monkeypatch):
    monkeypatch.setattr(recovery_and_start.shutil, "which", lambda _: None)
    host.container["State"]["Status"] = "exited"
    with pytest.raises(ValueError, match="宿主机缺少 bindfs") as error:
        host.recover()
    name = host.container["Name"].lstrip("/")
    assert f"containers delete --name {name} --keep-bindfs" in str(error.value)
    assert host.actions == []


def test_recovery_does_not_treat_legacy_bindfs_as_a_direct_mount(host):
    host.container["State"]["Status"] = "exited"
    host.container["Mounts"][0]["Source"] = "/var/tmp/root-mapped-smoke/1"
    with pytest.raises(ValueError, match="使用旧版 bindfs 映射") as error:
        host.recover()
    assert "containers delete --name" in str(error.value)
    assert host.actions == []
