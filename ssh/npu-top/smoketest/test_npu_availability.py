import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "npu_summary_test", Path(__file__).resolve().parents[1] / "npu_smi_summary.py",
)
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


@pytest.mark.parametrize("health", ["OK", "Warning", "Critical"])
@pytest.mark.parametrize("metrics", ["37 0 / 0 5000 / 98304", "-"])
def test_a5_checks_selected_processes_independently_of_health_and_utilization(health, metrics):
    table = "\n".join((
        "| NPU ID | Name | Health | NPU Util(%) |",
        "| 0 | Ascend950DT | OK | - |",
        "|   | NA | 0 | 0 | 0 / 0 90000 / 98304 |",
        f"| 1 | Ascend950DT | {health} | - |",
        f"|   |   | NA | {metrics} |",
        "| NPU ID | Process id | Process name |",
        "| 0 | 46428 | Worker |",
    ))

    def query(*args):
        assert not args  # A5 does not support -m.
        return table

    assert SUMMARY.require_unoccupied_devices(query, [1]) == [f"Runtime=1 NPU=1 Processes=0 Health={health}"]
    with pytest.raises(RuntimeError, match="Runtime=0.*已占用.*PID=46428"):
        SUMMARY.require_unoccupied_devices(query, [0])
    with pytest.raises(RuntimeError, match="Runtime=2.*未报告"):
        SUMMARY.require_unoccupied_devices(query, [2])


@pytest.mark.parametrize(("process_table", "message"), [
    ("| NPU Chip | Process id | Process name |", None),
    ("| No running processes found in NPU 8 |", None),
    ("| No running processes found in NPU 9 |", "缺少进程信息"),
    ("| NPU Chip | Process id | Process name |\n| 8 1 | 1932 | Worker |", "PID=1932"),
    ("| NPU Chip | Process id | Process name |\n| 8 1 | 1932 |", "进程信息不完整"),
])
def test_a3_checks_sibling_processes_even_without_utilization_rows(process_table, message):
    mapping = "NPU ID  Chip ID  Chip Logic ID\n8 0 2\n8 1 3"
    table = "\n".join(("| NPU Name | Health | AICore(%) |", "| 8 Ascend | Warning | - |", process_table))

    def query(*args):
        return mapping if args == ("-m",) else table

    if message:
        with pytest.raises(RuntimeError, match=message):
            SUMMARY.require_unoccupied_devices(query, [2])
    else:
        assert "Runtime=2 NPU=8 Chip=0" in SUMMARY.require_unoccupied_devices(query, [2])[0]


@pytest.mark.parametrize("record", [
    "",
    "| No running processes found in NPU 9 |",
    "| NPU ID | Process id | Process name |\n| 2 | N/A | Worker |",
])
def test_a5_requires_known_process_visibility(record):
    table = "| NPU ID | Name | Health | NPU Util(%) |\n| 2 | Ascend950DT | Critical |\n" + record
    with pytest.raises(RuntimeError, match="进程信息"):
        SUMMARY.require_unoccupied_devices(lambda: table, [2])


def test_a5_accepts_explicit_no_process_record_without_usage_rows():
    table = "\n".join((
        "| NPU ID | Name | Health | NPU Util(%) |",
        "| 2 | Ascend950DT | Critical |",
        "| No running processes found in NPU 2 |",
    ))
    assert SUMMARY.require_unoccupied_devices(lambda: table, [2]) == [
        "Runtime=2 NPU=2 Processes=0 Health=Critical",
    ]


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
