import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
    from argparse import Namespace

    monkeypatch.setattr(create, "_image_id", lambda ref: "sha256:fixed")
    monkeypatch.setattr(create, "discover_devices", lambda: [])
    monkeypatch.setattr(
        create, "run", lambda *a, **kw: pytest.fail("must not create resources")
    )
    with pytest.raises(ValueError, match="没有发现"):
        create._create_container(
            Namespace(image="image", name="name"),
            str(tmp_path),
            [tmp_path],
            "/bin/bindfs",
            None,
        )


@pytest.mark.parametrize("mapped", [True, False])
def test_create_mounts_mnt_and_its_shares_directly(monkeypatch, tmp_path, mapped):
    from argparse import Namespace
    from unittest.mock import Mock

    sources = [tmp_path, Path("/mnt"), Path("/mnt/weight"), Path("/mnt-backup")]
    store = Mock()
    store.acquire.side_effect = lambda path, _: Path("/views") / path.name
    commands = []
    monkeypatch.setattr(create, "_image_id", lambda _: "image-id")
    monkeypatch.setattr(create, "runtime_mounts", lambda *_: [])
    monkeypatch.setattr(create, "run", lambda *args, **kwargs: commands.append(args))
    monkeypatch.setattr(create, "verify_identity", lambda *_: None)
    create._create_container(Namespace(image="test", name="box"), str(tmp_path), sources,
                             "/bin/bindfs" if mapped else None, store)

    command, = (args for args in commands if args[:2] == ("docker", "create"))
    volumes = [value for flag, value in zip(command, command[1:]) if flag == "--volume"]
    home_source = Path("/views") / tmp_path.name if mapped else tmp_path
    backup_source = "/views/mnt-backup" if mapped else "/mnt-backup"
    assert volumes == [f"{home_source}:{tmp_path}", "/mnt:/mnt", "/mnt/weight:/mnt/weight",
                       f"{backup_source}:/mnt-backup"]
    assert [call.args[0] for call in store.acquire.call_args_list] == ([tmp_path, sources[-1]] if mapped else [])


def test_create_local_platform_validation_precedes_handler(monkeypatch):
    from cli import build_parser
    from containers import interface
    from containers.core import remote

    monkeypatch.setattr(interface, "is_wsl", lambda: False)
    monkeypatch.setattr(remote, "is_wsl", lambda: False)
    monkeypatch.setattr(remote, "detect_local_platform", lambda: "a3")
    args = build_parser().parse_args(["containers", "create"])
    seen = []
    args.container_handler = lambda options: seen.append(options.npu_platform)
    interface.execute(args)
    assert seen == ["a3"]
    monkeypatch.setattr(
        remote,
        "detect_local_platform",
        lambda: pytest.fail("explicit platform should skip probe"),
    )
    args.npu_platform = "a3"
    interface.execute(args)
    assert seen == ["a3", "a3"]
