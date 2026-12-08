import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devtools.__main__ import build_parser
from containers.commands import create


def test_identity_mismatch_rejected(monkeypatch):
    monkeypatch.setattr(
        create,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, 0, json.dumps([0, 0, "/root", "/root", "/root"])
        ),
    )
    with pytest.raises(ValueError, match="校验失败"):
        create.verify_identity("container", "/home/user")


def test_no_devices_refused_before_mount_or_create(monkeypatch, tmp_path):
    monkeypatch.setattr(create, "_image_id", lambda ref: "sha256:fixed")
    monkeypatch.setattr(create, "discover_devices", lambda: [])
    monkeypatch.setattr(
        create, "run", lambda *a, **kw: pytest.fail("must not create resources")
    )
    with pytest.raises(ValueError, match="没有发现"):
        create._create_container(
            name="name", image="image", home=str(tmp_path), sources=[tmp_path],
            bindfs="/bin/bindfs", store=None, npu_platform="a3", connection_host=None,
        )


@pytest.mark.parametrize("mapped", [True, False])
def test_create_mounts_mnt_and_its_shares_directly(monkeypatch, tmp_path, mapped):
    from unittest.mock import Mock

    sources = [tmp_path, Path("/mnt"), Path("/mnt/weight"), Path("/mnt-backup")]
    store = Mock()
    store.acquire.side_effect = lambda path, _: Path("/views") / path.name
    commands = []
    monkeypatch.setattr(create, "_image_id", lambda _: "image-id")
    monkeypatch.setattr(create, "runtime_mounts", lambda *_: [])
    monkeypatch.setattr(create, "run", lambda *args, **kwargs: commands.append(args))
    monkeypatch.setattr(create, "verify_identity", lambda *_: None)
    create._create_container(name="box", image="test", home=str(tmp_path), sources=sources,
                             bindfs="/bin/bindfs" if mapped else None, store=store, npu_platform="a3", connection_host=None)

    command, = (args for args in commands if args[:2] == ("docker", "create"))
    volumes = [value for flag, value in zip(command, command[1:]) if flag == "--volume"]
    home_source = Path("/views") / tmp_path.name if mapped else tmp_path
    backup_source = "/views/mnt-backup" if mapped else "/mnt-backup"
    assert volumes == [f"{home_source}:{tmp_path}", "/mnt:/mnt", "/mnt/weight:/mnt/weight",
                       f"{backup_source}:/mnt-backup"]
    assert [call.args[0] for call in store.acquire.call_args_list] == ([tmp_path, sources[-1]] if mapped else [])


def test_create_refuses_unknown_platform_before_creating_resources(monkeypatch):
    from containers import interface

    monkeypatch.setattr(interface, "is_wsl", lambda: False)

    def unknown_platform():
        raise ValueError("无法识别本地 NPU 平台")

    monkeypatch.setattr(create, "detect_local_platform", unknown_platform)
    monkeypatch.setattr(create, "run", lambda *a, **kw: pytest.fail("must not create resources"))
    args = build_parser().parse_args(["containers", "create", "--name", "box", "--image", "image"])
    with pytest.raises(ValueError, match="无法识别本地 NPU 平台"):
        interface.execute(args)
