from argparse import Namespace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1] / "devtools"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from containers.commands import delete as module
from containers.core import residuals


@pytest.fixture
def store(monkeypatch, tmp_path):
    registry = module.MappingStore()
    registry.root = tmp_path / "registry"
    monkeypatch.setattr(module, "MappingStore", lambda: registry)
    monkeypatch.setattr(module, "os", SimpleNamespace(getuid=lambda: 1000))
    return registry


def test_interactive_delete_keeps_mapping_and_targets_selected_id(
    monkeypatch, store
):
    own = {
        "Id": "own-id",
        "Name": "/jiangyinzuo-bindfs-dev1",
        "State": {"Status": "running", "Running": True},
        "Mounts": [],
    }
    foreign = dict(own, Id="other-id", Name="/someone-else")
    monkeypatch.setattr(module, "containers", lambda: [foreign, own])
    monkeypatch.setattr(
        store, "remove_unused", lambda *a: pytest.fail("default must retain mappings")
    )
    answers = iter(["1", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    calls = []
    monkeypatch.setattr(
        module,
        "run",
        lambda *a, **kw: calls.append(a) or subprocess.CompletedProcess(a, 0),
    )
    module.execute(
        Namespace(
            name=None,
            keep_bindfs=False,
            cleanup_bindfs=False,
            yes=False,
        )
    )
    assert calls == [("docker", "stop", "own-id"), ("docker", "rm", "-v", "own-id")]


@pytest.mark.parametrize(("answer", "foreign"), [("y", False), ("", False), ("y", True)])
def test_no_managed_container_offers_only_unreferenced_mappings(store, tmp_path, monkeypatch, answer, foreign):
    source = tmp_path / "host-data"
    source.mkdir()
    (source / "keep").touch()
    for name in ("free", "shared"):
        entry = store.root / name
        (entry / "view").mkdir(parents=True)
        (entry / "mapping.json").write_text(json.dumps({"source": str(source), "uid": os.getuid(), "gid": os.getgid()}))
    snapshot = [{"Name": "/other-user", "State": {"Status": "exited"},
                 "Mounts": [{"Type": "bind", "Source": str(store.root / "shared/view")}]}] if foreign else []
    monkeypatch.setattr(module, "containers", lambda: snapshot)
    monkeypatch.setattr(residuals, "containers", lambda: snapshot)
    monkeypatch.setattr(residuals, "mount_table", dict)
    monkeypatch.setattr(residuals, "bindfs_processes", dict)
    monkeypatch.setattr(module, "run", lambda *args: pytest.fail(f"unexpected Docker operation: {args}"))
    monkeypatch.setattr("builtins.input", lambda _: answer)
    module.execute(Namespace(name=None, keep_bindfs=False, cleanup_bindfs=False, yes=False))
    assert (store.root / "free").exists() == (answer != "y")
    assert (store.root / "shared").exists() == (foreign or answer != "y")
    assert (source / "keep").exists()


@pytest.mark.parametrize("mode", ["cancel", "keep", "missing-name"])
def test_cancel_keep_and_missing_name_do_not_offer_global_cleanup(store, monkeypatch, mode):
    choices = [{"Name": "/jiangyinzuo-test", "State": {"Status": "running"}}] if mode == "cancel" else []
    monkeypatch.setattr(module, "containers", lambda: choices)
    monkeypatch.setattr(module, "scan", lambda *_: pytest.fail("unexpected mapping cleanup"))
    monkeypatch.setattr("builtins.input", lambda _: "q")
    args = Namespace(name="missing" if mode == "missing-name" else None, keep_bindfs=mode == "keep",
                     cleanup_bindfs=mode == "missing-name", yes=False)
    if args.name:
        with pytest.raises(ValueError, match="未找到指定"):
            module.execute(args)
    else:
        module.execute(args)


def test_explicit_cleanup_skips_container_selection(store, monkeypatch):
    snapshot = [{"Name": "/jiangyinzuo-running", "State": {"Status": "running"}}]
    monkeypatch.setattr(module, "containers", lambda: snapshot)
    rows = [{"target": "/free", "cleanup_allowed": True}, {"target": "/shared", "cleanup_allowed": False}]
    monkeypatch.setattr(module, "scan", lambda store, containers: rows)
    monkeypatch.setattr(module, "print_mappings", lambda rows: None)
    cleaned = []
    monkeypatch.setattr(module, "cleanup", lambda store, unused: cleaned.extend(unused))
    monkeypatch.setattr(module, "run", lambda *args: pytest.fail(f"unexpected Docker operation: {args}"))
    module.execute(Namespace(name=None, keep_bindfs=False, cleanup_bindfs=True, yes=True))
    assert cleaned == [rows[0]]


def test_yes_with_named_container_is_rejected():
    with pytest.raises(ValueError, match="--yes"):
        module.execute(Namespace(name="jiangyinzuo-test", keep_bindfs=False, cleanup_bindfs=True, yes=True))
