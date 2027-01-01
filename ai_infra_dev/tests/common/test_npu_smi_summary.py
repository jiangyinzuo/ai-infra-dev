"""Tests for ai_infra_dev.common.npu_smi_summary."""

import json

import pytest

from ai_infra_dev.common import npu_smi_summary as SUMMARY


@pytest.mark.parametrize("health", ["OK", "Warning", "Critical"])
@pytest.mark.parametrize("metrics", ["37 0 / 0 5000 / 98304", "-"])
def test_a5_checks_selected_processes_independently_of_health_and_utilization(
    health, metrics
):
    table = "\n".join(
        (
            "| NPU ID | Name | Health | NPU Util(%) |",
            "| 0 | Ascend950DT | OK | - |",
            "|   | NA | 0 | 0 | 0 / 0 90000 / 98304 |",
            f"| 1 | Ascend950DT | {health} | - |",
            f"|   |   | NA | {metrics} |",
            "| NPU ID | Process id | Process name |",
            "| 0 | 46428 | Worker |",
        )
    )

    def query(*args):
        assert not args  # A5 does not support -m.
        return table

    assert SUMMARY.require_unoccupied_devices(query, [1]) == [
        f"Runtime=1 NPU=1 Processes=0 Health={health}"
    ]
    with pytest.raises(RuntimeError, match="Runtime=0.*已占用.*PID=46428"):
        SUMMARY.require_unoccupied_devices(query, [0])
    with pytest.raises(RuntimeError, match="Runtime=2.*未报告"):
        SUMMARY.require_unoccupied_devices(query, [2])


def test_allows_only_small_low_utilization_processes_when_explicitly_enabled():
    table = "\n".join(
        (
            "| NPU ID | Name | Health | NPU Util(%) |",
            "| 0 | Ascend950PR | OK | - |",
            "|   | NA | 0 | 0 | 0 / 0 8009 / 86016 |",
            "| NPU ID | Process id | Process name | Process memory(MB) | Process id in container |",
            "| 0 | 818428 | MindIE-MotorL | 337 | NA |",
            "| 0 | 1336744 | VLLMWorker_TP | 2904 | NA |",
        )
    )
    with pytest.raises(RuntimeError, match="已占用"):
        SUMMARY.require_unoccupied_devices(lambda *args: table, [0])
    result = SUMMARY.require_unoccupied_devices(
        lambda *args: table, [0], allow_low_activity_processes=True
    )
    assert "Processes=2 ProcessMemory=3241MiB NPUUtil<=3%" in result[0]

    active = table.replace("|   | NA | 0 | 0 |", "|   | NA | 0 | 4 |")
    with pytest.raises(RuntimeError, match="利用率超过允许值"):
        SUMMARY.require_unoccupied_devices(
            lambda *args: active, [0], allow_low_activity_processes=True
        )
    oversized = table.replace(
        "| 0 | 1336744 | VLLMWorker_TP | 2904 | NA |",
        "| 0 | 1336744 | VLLMWorker_TP | 4097 | NA |",
    )
    with pytest.raises(RuntimeError, match="进程显存.*超过允许值"):
        SUMMARY.require_unoccupied_devices(
            lambda *args: oversized, [0], allow_low_activity_processes=True
        )


@pytest.mark.parametrize(
    ("process_table", "message"),
    [
        ("| NPU Chip | Process id | Process name |", None),
        ("| No running processes found in NPU 8 |", None),
        ("| No running processes found in NPU 9 |", "缺少进程信息"),
        ("| NPU Chip | Process id | Process name |\n| 8 1 | 1932 | Worker |", "PID=1932"),
        ("| NPU Chip | Process id | Process name |\n| 8 1 | 1932 |", "进程信息不完整"),
    ],
)
def test_a3_checks_sibling_processes_even_without_utilization_rows(
    process_table, message
):
    mapping = "NPU ID  Chip ID  Chip Logic ID\n8 0 2\n8 1 3"
    table = "\n".join(
        ("| NPU Name | Health | AICore(%) |", "| 8 Ascend | Warning | - |", process_table)
    )

    def query(*args):
        return mapping if args == ("-m",) else table

    if message:
        with pytest.raises(RuntimeError, match=message):
            SUMMARY.require_unoccupied_devices(query, [2])
    else:
        assert "Runtime=2 NPU=8 Chip=0" in SUMMARY.require_unoccupied_devices(query, [2])[0]


@pytest.mark.parametrize(
    "record",
    [
        "",
        "| No running processes found in NPU 9 |",
        "| NPU ID | Process id | Process name |\n| 2 | N/A | Worker |",
    ],
)
def test_a5_requires_known_process_visibility(record):
    table = (
        "| NPU ID | Name | Health | NPU Util(%) |\n| 2 | Ascend950DT | Critical |\n"
        + record
    )
    with pytest.raises(RuntimeError, match="进程信息"):
        SUMMARY.require_unoccupied_devices(lambda: table, [2])


def test_a5_accepts_explicit_no_process_record_without_usage_rows():
    table = "\n".join(
        (
            "| NPU ID | Name | Health | NPU Util(%) |",
            "| 2 | Ascend950DT | Critical |",
            "| No running processes found in NPU 2 |",
        )
    )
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
        return {
            "rc": 0,
            "stdout": json.dumps(
                {
                    "idle_cards": idle_cards,
                    "critical_cards": critical_cards,
                    "total_cards": len(idle_cards) + len(critical_cards),
                }
            ),
        }

    results = {f"idle-{i}": success([0], []) for i in range(10)}
    results.update({"critical-a": success([], [3]), "critical-b": success([], [3])})
    lines = SUMMARY.rank_hosts(results)
    assert "10. idle-9 IdleCards=1/1 NPU=[0]" in lines
    for host in ("critical-a", "critical-b"):
        assert [line for line in lines if host in line] == [
            f"{host} NPU=3 Health=Critical"
        ]


def test_format_row_displays_process_names_without_counts():
    device_table = "\n".join(
        (
            "| NPU ID | Name | Health | NPU Util(%) |",
            "| 0 | Ascend950PR | OK | - |",
            "|   | NA | 0 | 0 | 0 / 0 8009 / 86016 |",
            "| 1 | Ascend950PR | OK | - |",
            "|   | NA | 0 | 12 | 0 / 0 41306 / 98304 |",
            "| 2 | Ascend950PR | OK | - |",
            "|   | NA | 0 | 0 | 0 / 0 0 / 98304 |",
            "| NPU ID | Process id | Process name | Process memory(MB) | Process id in container |",
            "| 0 | 818428 | MindIE-MotorL | 337 | NA |",
            "| 0 | 1336744 | VLLMWorker_TP | 2904 | NA |",
            "| 0 | 1336745 | MindIE-MotorL | 120 | NA |",
            "| 1 | 830761 | VLLMWorker_TP | 37760 | NA |",
        )
    )
    rows, _ = SUMMARY.parse_report(device_table)
    assert [SUMMARY.format_row(row) for row in rows] == [
        "NPU=0 NPUUtil=0% Memory=0 / 0 MB HBM=8009 / 86016 MB Processes=MindIE-MotorL,VLLMWorker_TP",
        "NPU=1 NPUUtil=12% Memory=0 / 0 MB HBM=41306 / 98304 MB Processes=VLLMWorker_TP",
        "NPU=2 NPUUtil=0% Memory=0 / 0 MB HBM=0 / 98304 MB Processes=-",
    ]
    assert [row["processes"] for row in rows] == [3, 1, 0]

    no_process_table = "\n".join(
        (
            "| NPU Name | Health | AICore(%) |",
            "| 8 Ascend910 | OK | - |",
            "| 0 | 0000:01:00.0 | 0 0 / 1024 0 / 32768 |",
        )
    )
    chip_rows, _ = SUMMARY.parse_report(no_process_table)
    assert SUMMARY.format_row(chip_rows[0]) == (
        "NPU=8 Chip=0 AICore=0% Memory=0 / 1024 MB HBM=0 / 32768 MB ChipProcesses=N/A"
    )
