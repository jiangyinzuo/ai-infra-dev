import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devtools.__main__ import build_parser, main
from containers import interface
from containers.commands import ls
from containers.core import mappings, process, residuals


def test_ls_json_filters_display_but_checks_all_references(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path / "registry"
    directory = root / "key"
    directory.mkdir(parents=True)
    target = directory / "view"
    target.mkdir()
    source = tmp_path / "deleted-source"
    metadata = directory / "mapping.json"
    metadata.write_text(
        json.dumps(
            {
                "source": str(source),
                "uid": os.getuid(),
                "gid": os.getgid(),
            }
        )
    )
    original = metadata.read_bytes()
    own = {
        "Id": "own-id",
        "Name": "/jiangyinzuo-bindfs-dev1",
        "Config": {"Image": "vllm-ascend:test"},
        "State": {"Status": "running", "Running": True},
        "Mounts": [
            {"Type": "bind", "Source": str(target), "Destination": "/home/user"}
        ],
    }
    foreign = {
        "Id": "foreign-id",
        "Name": "/someone-else",
        "Config": {"Image": "other:image"},
        "State": {"Status": "exited", "Running": False},
        "Mounts": [{"Type": "bind", "Source": str(target), "Destination": "/data"}],
    }
    monkeypatch.setattr(ls, "containers", lambda: [foreign, own])
    monkeypatch.setattr(ls, "MappingStore", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(ls, "mount_table", lambda: {})
    monkeypatch.setattr(residuals, "bindfs_processes", lambda: {})

    def forbidden(*args, **kwargs):
        pytest.fail("ls must not create, mount, remove, or prompt")

    for module in (process, mappings):
        monkeypatch.setattr(module, "run", forbidden)
    monkeypatch.setattr(residuals, "cleanup", forbidden)
    monkeypatch.setattr("builtins.input", forbidden)
    ls.execute(build_parser().parse_args(["containers", "ls", "--json"]))

    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"containers", "mappings"}
    assert len(result["containers"]) == 1
    container = result["containers"][0]
    assert set(container) == {"name", "status", "image", "mappings"}
    assert container["name"] == "jiangyinzuo-bindfs-dev1"
    assert container["status"] == "running"
    assert container["image"] == "vllm-ascend:test"
    assert container["mappings"]
    assert result["mappings"] == [
        {
            "target": str(target),
            "source": str(source),
            "kind": "managed",
            "mounted": False,
            "source_exists": False,
            "containers": ["jiangyinzuo-bindfs-dev1", "someone-else"],
            "cleanup_allowed": False,
        }
    ]
    assert metadata.read_bytes() == original
    assert target.is_dir()
    assert not source.exists()


def test_ls_json_empty_registry_is_read_only(tmp_path, monkeypatch, capsys):
    root = tmp_path / "absent-registry"
    monkeypatch.setattr(ls, "containers", lambda: [])
    monkeypatch.setattr(ls, "MappingStore", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(ls, "mount_table", lambda: {})
    monkeypatch.setattr(residuals, "bindfs_processes", lambda: {})

    def forbidden(*args, **kwargs):
        pytest.fail("empty ls must not initialize or modify the registry")

    for module in (process, mappings):
        monkeypatch.setattr(module, "run", forbidden)
    monkeypatch.setattr(residuals, "cleanup", forbidden)
    monkeypatch.setattr("builtins.input", forbidden)
    ls.execute(build_parser().parse_args(["containers", "ls", "--json"]))

    assert json.loads(capsys.readouterr().out) == {"containers": [], "mappings": []}
    assert not root.exists()


@pytest.mark.parametrize("options", [[], ["--json"]])
def test_ls_displays_tags_for_the_actual_image(options, monkeypatch, capsys):
    tagged, missing = ("sha256:" + digit * 64 for digit in ("a", "b"))
    ascend = "registry.example/vllm-ascend:nightly"
    alias = "vllm-ascend:test"
    images = {
        "jiangyinzuo-dev1": (tagged, tagged, ascend),
        "jiangyinzuo-dev2": (tagged, alias, alias),
        "jiangyinzuo-dev3": (missing, alias, missing),
    }
    snapshot = [
        {"Name": "/" + name, "Image": image_id, "Config": {"Image": reference},
         "State": {"Status": "exited"}}
        for name, (image_id, reference, _) in images.items()
    ]

    def docker(command, **_):
        if command == ["docker", "ps", "-aq"]:
            return subprocess.CompletedProcess(command, 0, "a\nb\nc\n")
        if command == ["docker", "inspect", "a", "b", "c"]:
            return subprocess.CompletedProcess(command, 0, json.dumps(snapshot))
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(
                command, 1, json.dumps({"id": tagged, "tags": [alias, ascend]}) + "\n"
            )
        pytest.fail(f"unexpected command {command}")

    monkeypatch.setattr(subprocess, "run", docker)
    monkeypatch.setattr(interface, "is_wsl", lambda: False)
    monkeypatch.setattr(ls, "scan", lambda *_: [])
    monkeypatch.setattr(sys, "argv", ["devtools", "--no-hints", "containers", "ls", *options])

    assert main() == 0
    output = capsys.readouterr().out
    expected = {name: image for name, (_, _, image) in images.items()}
    if options:
        assert {row["name"]: row["image"] for row in json.loads(output)["containers"]} == expected
    else:
        for name, image in expected.items():
            assert f"  {name} [exited] {image}" in output.splitlines()


def test_ls_shows_mount_paths_for_each_container(monkeypatch, capsys):
    view = "/var/tmp/registry/key/view"
    mappings = [{"source": "/mnt", "target": view, "kind": "managed", "mounted": True,
                 "source_exists": True, "containers": ["jiangyinzuo-old", "jiangyinzuo-new"],
                 "cleanup_allowed": False}]
    old = {"Name": "/jiangyinzuo-old", "State": {"Status": "exited"}, "Mounts": [
        {"Type": "bind", "Source": view, "Destination": "/mnt"},
        {"Type": "bind", "Source": view + "/models", "Destination": "/weights"},
    ]}
    new = {"Name": "/jiangyinzuo-new", "State": {"Status": "running"}, "Mounts": [
        {"Type": "bind", "Source": "/mnt", "Destination": "/mnt"},
        {"Type": "bind", "Source": "/", "Destination": "/host"},
        {"Type": "volume", "Source": "/var/lib/docker/volumes/v", "Destination": "/scratch"},
    ]}
    monkeypatch.setattr(ls, "containers", lambda: [old, new])
    monkeypatch.setattr(ls, "scan", lambda *_: mappings)
    ls.execute(build_parser().parse_args(["containers", "ls"]))
    old_text, new_text = capsys.readouterr().out.split("  jiangyinzuo-new [running]")
    assert f"bindfs: /mnt -> {view} -> /mnt" in old_text
    assert f"bindfs: /mnt/models -> {view}/models -> /weights" in old_text
    mounts = new_text.split("bindfs 映射")[0]
    assert "直接挂载: /mnt -> /mnt" in mounts
    assert "直接挂载: / -> /host" in mounts
    assert view not in mounts and "/scratch" not in mounts


def test_host_filesystems_follow_bindfs_origins_and_nested_nfs(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    weights = data / "weights"
    weights.mkdir()
    shard = weights / "shard"
    shard.touch()
    link = tmp_path / "model"
    link.symlink_to(shard)
    view = tmp_path / "registry/view"
    nfs = ("nfs4", "server:/export")
    table = {"/": ("ext4", "/dev/root"), str(data): ("xfs", "/dev/nvme1n1p1"),
             str(weights): nfs, str(view): ("fuse.bindfs", str(data))}
    views = {view: {"source": str(data), "kind": "managed"}}
    mounts = [
        {"Type": "bind", "Source": str(view), "Destination": "/data"},
        {"Type": "bind", "Source": str(link), "Destination": "/model"},
        {"Type": "bind", "Source": str(data / "removed"), "Destination": "/old"},
    ]
    ls._print_bind_mounts(mounts, views, table, {weights: nfs})
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        f"    bindfs: {data} -> {view} -> /data | 宿主机 xfs (/dev/nvme1n1p1)",
        f"      宿主机子挂载 {weights}: nfs4 (server:/export)",
        f"    直接挂载: {link} -> /model | 宿主机 nfs4 (server:/export)",
        f"    直接挂载: {data}/removed -> /old | 宿主机文件系统未知（源路径不可访问）",
    ]


@pytest.mark.parametrize("fstype", ["nfs", "nfs4"])
@pytest.mark.parametrize("tty,no_color", [(True, False), (False, False), (True, True)])
def test_remote_ls_colors_only_nfs_types(tmp_path, monkeypatch, capsys, fstype, tty, no_color):
    share = tmp_path / "weights"
    share.mkdir()
    mounts = [{"Type": "bind", "Source": str(p), "Destination": dest}
              for p, dest in [(tmp_path, "/mnt"), (share, "/weights")]]
    monkeypatch.setattr(ls, "containers", lambda: [
        {"Name": "/jiangyinzuo-dev", "State": {"Status": "running"}, "Mounts": mounts},
    ])
    monkeypatch.setattr(ls, "scan", lambda *_: [])
    monkeypatch.setattr(ls, "mount_table", lambda: {"/": ("ext4", "/dev/root"), str(share): (fstype, "server:/weights")})
    parser = build_parser()

    def remote_cli(host, options):
        monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
        monkeypatch.delenv("NO_COLOR", raising=False)  # SSH need not forward this variable.
        ls.execute(parser.parse_args(options))

    monkeypatch.setattr(interface, "run_remote_cli", remote_cli)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: tty)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    interface.execute(parser.parse_args(["containers", "ls", "--host", "xiaoqiaoling-a3-25"]))
    output = capsys.readouterr().out
    expected = f"\033[31m{fstype}\033[0m" if tty and not no_color else fstype
    assert f"宿主机 {expected} (server:/weights)" in output
    assert f"宿主机子挂载 {share}: {expected} (server:/weights)" in output
    assert "宿主机 ext4 (/dev/root)" in output
