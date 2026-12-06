import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "npu_summary_test", Path(__file__).resolve().parents[1] / "npu_smi_summary.py",
)
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


def test_a5_checks_only_selected_devices_and_rejects_zero_utilization_with_worker():
    table = "\n".join((
        "| NPU ID | Name | Health | NPU Util(%) |",
        "| 0 | Ascend950DT | OK | - |",
        "|   | NA | 0 | 0 | 0 / 0 90000 / 98304 |",
        "| 1 | Ascend950DT | OK | - |",
        "|   | NA | 0 | 0 | 0 / 0 5000 / 98304 |",
        "| NPU ID | Process id | Process name |",
        "| 0 | 46428 | Worker |",
    ))

    def query(*args):
        assert not args  # A5 does not support -m.
        return table

    assert "Runtime=1 NPU=1" in SUMMARY.require_idle_devices(query, [1])[0]
    with pytest.raises(RuntimeError, match="Runtime=0.*Processes=1"):
        SUMMARY.require_idle_devices(query, [0])
    with pytest.raises(RuntimeError, match="Runtime=2.*未报告"):
        SUMMARY.require_idle_devices(query, [2])


@pytest.mark.parametrize(("sibling", "health", "process_table", "message"), [
    (True, "OK", "| NPU Chip | Process id | Process name |", None),
    (False, "OK", "| NPU Chip | Process id | Process name |", "缺少利用率"),
    (True, "Alarm", "| No running processes found in NPU 8 |", "Health=Alarm"),
    (True, "OK", "", "ChipProcesses=N/A"),
    (True, "OK", "| No running processes found in NPU 8 |", None),
])
def test_a3_mapping_requires_healthy_and_fully_reported_siblings(sibling, health, process_table, message):
    mapping = "NPU ID  Chip ID  Chip Logic ID\n8 0 2\n8 1 3"
    table = "\n".join((
        "| NPU Name | Health | AICore(%) |", f"| 8 Ascend | {health} | - |",
        "| 0 | 0000:01:00.0 | 0 0 / 1024 0 / 32768 |",
        "| 1 | 0000:01:00.1 | 0 0 / 1024 0 / 32768 |" if sibling else "", process_table,
    ))

    def query(*args):
        return mapping if args == ("-m",) else table

    if message:
        with pytest.raises(RuntimeError, match=message):
            SUMMARY.require_idle_devices(query, [2])
    else:
        assert "Runtime=2 NPU=8 Chip=0" in SUMMARY.require_idle_devices(query, [2])[0]


def test_missing_metrics_without_critical_health_are_still_invalid():
    table = """| NPU Name | Health | AICore(%) |
| 0 Ascend910 | OK | - |
| 0 | 0000:01:00.0 | - |
"""
    with pytest.raises(ValueError, match="无法解析利用率和内存"):
        SUMMARY.parse_report(table)


def test_ranking_reports_critical_cards_outside_top_ten():
    def success(idle_cards, critical_cards):
        return {"rc": 0, "stdout": json.dumps({
            "idle_cards": idle_cards,
            "critical_cards": critical_cards,
            "total_cards": len(idle_cards) + len(critical_cards),
        })}

    results = {f"idle-{i}": success([0], []) for i in range(10)}
    results.update({"critical-a": success([], [3]), "critical-b": success([], [3])})
    lines = SUMMARY.rank_hosts(results)
    assert "10. idle-9 IdleCards=1/1 NPU=[0]" in lines
    for host in ("critical-a", "critical-b"):
        assert [line for line in lines if host in line] == [f"{host} NPU=3 Health=Critical"]
