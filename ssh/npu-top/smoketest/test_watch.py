import importlib.util
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


@pytest.fixture
def watcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root.parent))
    monkeypatch.syspath_prepend(str(root.parents[1]))
    spec = importlib.util.spec_from_file_location("npu_watch_test", root / "watch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("reset", ["threshold", "timeout", "missing-chip", "gap"])
def test_both_hosts_must_remain_below_until_notification(watcher, monkeypatch, capsys, reset):
    clock = iter([0, 10, 40, 50, 60, 70] if reset == "gap" else range(0, 70, 10))
    slept = []
    monkeypatch.setattr(watcher, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=slept.append))
    samples = {host: iter(range(7)) for host in ("a", "b")}

    def sample(host, _):
        step = next(samples[host])
        if reset == "timeout" and step == 2 and host == "b":
            raise subprocess.TimeoutExpired("npu-smi", 15)
        layout = {(0, 0)} if reset == "missing-chip" and step >= 2 and host == "b" else {(0, 0), (0, 1)}
        peak = 3 if reset == "threshold" and step == 2 and host == "b" else 2
        return layout, 1, peak

    monkeypatch.setattr(watcher, "_sample", sample)
    watcher.watch(["a", "b"], 3, 20, 10, 1)
    assert len(slept) == (6 if reset in {"threshold", "timeout"} else 5)
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("NPU_LOW_UTILIZATION:") for line in lines) == 1
    assert "a, b 全部 NPU 低于 3%" in lines[-1]


@pytest.mark.parametrize(("usage", "expected_cards", "message"), [
    ("NA", 2, "缺失值"), ("1", 3, "数量不符"), ("101", 2, "超出范围"),
])
def test_incomplete_or_invalid_sample_never_counts(watcher, monkeypatch, usage, expected_cards, message):
    table = "\n".join((
        "| NPU ID | Name | Health | NPU Util(%) |",
        "| 0 | Ascend950DT | OK | - |",
        "|   |    | NA | 0 0 / 0 5000 / 98304 |",
        "| 1 | Ascend950DT | OK | - |",
        f"|   |    | NA | {usage} 0 / 0 5000 / 98304 |",
    ))
    monkeypatch.setattr(watcher.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=table))
    with pytest.raises(ValueError, match=message):
        watcher._sample("a", expected_cards)


def test_critical_card_without_metrics_does_not_count(watcher, monkeypatch):
    table = """| NPU Name | Health | AICore(%) |
| 0 Ascend910 | OK | - |
| 0 | 0000:01:00.0 | 0 0 / 1024 0 / 32768 |
| 1 Ascend910 | Critical | - |
"""
    monkeypatch.setattr(watcher.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=table))
    with pytest.raises(ValueError, match="缺失值"):
        watcher._sample("a", None)
