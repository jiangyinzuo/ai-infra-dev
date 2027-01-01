"""Tests for npu-top CLI, watch mode, and container process attribution."""

from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ai_infra_dev.ops.npu_top import npu_process_containers, watch as watcher

REPO_ROOT = Path(__file__).resolve().parents[3]


def run_query(hosts_file, *args):
    if shutil.which("ansible-playbook") is None:
        pytest.skip("ansible-playbook is required")
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT),
            "npu-top",
            "query",
            "-i",
            str(hosts_file),
            "--limit",
            "smoke-*",
            *args,
        ],
        cwd=hosts_file.parent,
        text=True,
        capture_output=True,
        timeout=30,
    )


def fake_npu_smi(hosts_file, output):
    path = hosts_file.parent / "npu-smi"
    path.write_text(f"#!/bin/sh\ncat <<'EOF'\n{output}EOF\n", encoding="utf-8")
    path.chmod(0o755)
    return f"npu_smi_bin={path}"


@pytest.fixture
def hosts_file(tmp_path):
    path = tmp_path / "hosts.ini"
    path.write_text(
        "[npu_servers]\nsmoke-local ansible_connection=local\n", encoding="utf-8"
    )
    return path


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (("npu-top", "--help"), ("query", "watch")),
        (("npu-top", "query", "--help"), ("--group", "--containers", "ansible-playbook")),
        (("npu-top", "watch", "--help"), ("--host", "--below", "--minutes", "--cards-per-host")),
    ],
)
def test_cli_help(tmp_path, args, expected):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0
    for text in expected:
        assert text in result.stdout


@pytest.mark.parametrize(
    ("args", "code", "expected"),
    [
        (("npu-top", "query", "-i", "hosts.ini", "--group", "hidevlab"), 1, "--inventory"),
        (("npu-top", "watch", "--host", "a", "--below", "3", "--minutes", "1", "--limit", "a"), 2, "--limit"),
        (("npu-top", "watch", "--host", "a", "--host", "a", "--below", "3", "--minutes", "1"), 1, "--host 不能重复"),
    ],
)
def test_cli_rejects_conflicting_and_extra_watch_args(tmp_path, args, code, expected):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == code
    assert expected in result.stderr


def test_success_output(hosts_file):
    with hosts_file.open("a", encoding="utf-8") as inventory:
        inventory.write("excluded-local ansible_connection=local\n")
    command = fake_npu_smi(
        hosts_file,
        """\
| NPU Name | Health | AICore(%) |
| 0 Ascend | OK | - |
| 0 | 0000:01:00.0 | 0 0 / 1024 0 / 32768 |
| 9 Ascend910 | OK | - |
| 0 | 0000:04:00.0 | 0 0 / 1024 0 / 32768 |
| 1 | 0000:04:00.1 | 0 0 / 1024 0 / 32768 |
| NPU Chip | Process id | Process name |
| 9 1 | 12345 | Worker |
""",
    )
    result = run_query(hosts_file, "-e", command)
    assert result.returncode == 0
    assert "NPU=0 Chip=0 AICore=0% Memory=0 / 1024 MB HBM=0 / 32768 MB ChipProcesses=-" in result.stdout
    assert "NPU=9 Chip=1 AICore=0% Memory=0 / 1024 MB HBM=0 / 32768 MB ChipProcesses=Worker" in result.stdout
    assert "空闲卡最多的服务器 TOP10（无可见进程）" in result.stdout
    assert "smoke-local IdleCards=1/2 NPU=[0]" in result.stdout
    assert "excluded-local" not in result.stdout
    for marker in ("TASK [", "PLAY [", "PLAY RECAP", "ok:", "skipping:"):
        assert marker not in result.stdout
    assert "Health=Critical" not in result.stdout


def test_critical_cards_preserve_metrics_ranking_and_container_output(hosts_file):
    command = fake_npu_smi(
        hosts_file,
        """\
| NPU Name | Health | AICore(%) |
| 4 Ascend910 | cRiTiCaL | - |
| 0 | 0000:01:00.0 | 0 0 / 1024 0 / 32768 |
| 1 | 0000:01:00.1 | 0 0 / 1024 0 / 32768 |
| 5 Ascend910 | Critical |
| 0 | 0000:03:00.0 | - |
| 8 Ascend910 | OK | - |
| 0 | 0000:02:00.0 | 37 0 / 1024 0 / 32768 |
| NPU Chip | Process id | Process name |
""",
    )
    result = run_query(hosts_file, "-e", command, "--containers")
    assert result.returncode == 0
    assert "NPU=4 Chip=0 AICore=0%" in result.stdout
    assert "NPU=4 Chip=1 AICore=0%" in result.stdout
    assert "NPU=8 Chip=0 AICore=37%" in result.stdout
    assert "smoke-local IdleCards=3/3 NPU=[4,5,8]" in result.stdout
    assert result.stdout.count("smoke-local NPU=4 Health=Critical") == 1
    assert [line for line in result.stdout.splitlines() if "NPU=5" in line] == [
        "smoke-local NPU=5 Health=Critical",
    ]
    assert "npu-smi 未报告可见进程" in result.stdout
    assert "FAILED!" not in result.stdout


@pytest.mark.parametrize(
    ("process_record", "ranking"),
    [
        ("", "IdleCards=0/1 NPU=[-]"),
        ("| No running processes found in NPU 2 |\n", "IdleCards=1/1 NPU=[2]"),
    ],
)
def test_query_succeeds_with_only_a_device_health_record(
    hosts_file, process_record, ranking
):
    command = fake_npu_smi(
        hosts_file,
        """\
| NPU ID | Name | Health | NPU Util(%) |
| 2 | Ascend950DT | CRITICAL |
|   |             | NA | - |
"""
        + process_record,
    )
    result = run_query(hosts_file, "-e", command)
    assert result.returncode == 0
    assert f"smoke-local {ranking}" in result.stdout
    assert "smoke-local NPU=2 Health=Critical" in result.stdout
    assert "NPUUtil=" not in result.stdout
    assert "FAILED!" not in result.stdout


def test_command_failure(hosts_file):
    result = run_query(hosts_file, "-e", "npu_smi_bin=/bin/false")
    assert result.returncode == 2
    assert "FAILED!" in result.stdout
    assert "TOP10" in result.stdout
    assert "查询失败或未获得有效汇总：smoke-local" in result.stdout
    assert "PLAY RECAP" not in result.stdout


def test_unreachable(hosts_file):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        hosts_file.write_text(
            "[npu_servers]\n"
            + f"smoke-unreachable ansible_host=127.0.0.1 ansible_port={port} "
            + "ansible_connection=ssh "
            + 'ansible_ssh_common_args="-o ConnectTimeout=1 -o ConnectionAttempts=1"\n',
            encoding="utf-8",
        )
        result = run_query(hosts_file)
    assert result.returncode == 2
    assert "UNREACHABLE!" in result.stdout
    assert "TOP10" in result.stdout
    assert "查询失败或未获得有效汇总：smoke-unreachable" in result.stdout
    assert "PLAY RECAP" not in result.stdout


@pytest.mark.parametrize("reset", ["threshold", "timeout", "missing-chip", "gap"])
def test_both_hosts_must_remain_below_until_notification(monkeypatch, capsys, reset):
    clock = iter([0, 10, 40, 50, 60, 70] if reset == "gap" else range(0, 70, 10))
    slept = []
    monkeypatch.setattr(
        watcher, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=slept.append)
    )
    samples = {host: iter(range(7)) for host in ("a", "b")}

    def sample(host, _):
        step = next(samples[host])
        if reset == "timeout" and step == 2 and host == "b":
            raise subprocess.TimeoutExpired("npu-smi", 15)
        layout = (
            {(0, 0)}
            if reset == "missing-chip" and step >= 2 and host == "b"
            else {(0, 0), (0, 1)}
        )
        peak = 3 if reset == "threshold" and step == 2 and host == "b" else 2
        return layout, 1, peak

    monkeypatch.setattr(watcher, "_sample", sample)
    watcher.watch(["a", "b"], 3, 20, 10, 1)
    assert len(slept) == (6 if reset in {"threshold", "timeout"} else 5)
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("NPU_LOW_UTILIZATION:") for line in lines) == 1
    assert "a, b 全部 NPU 低于 3%" in lines[-1]


@pytest.mark.parametrize(
    ("usage", "expected_cards", "message"),
    [("NA", 2, "缺失值"), ("1", 3, "数量不符"), ("101", 2, "超出范围")],
)
def test_incomplete_or_invalid_sample_never_counts(
    monkeypatch, usage, expected_cards, message
):
    table = "\n".join(
        (
            "| NPU ID | Name | Health | NPU Util(%) |",
            "| 0 | Ascend950DT | OK | - |",
            "|   |    | NA | 0 0 / 0 5000 / 98304 |",
            "| 1 | Ascend950DT | OK | - |",
            f"|   |    | NA | {usage} 0 / 0 5000 / 98304 |",
        )
    )
    monkeypatch.setattr(
        watcher.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=table)
    )
    with pytest.raises(ValueError, match=message):
        watcher._sample("a", expected_cards)


def test_critical_card_without_metrics_does_not_count(monkeypatch):
    table = """| NPU Name | Health | AICore(%) |
| 0 Ascend910 | OK | - |
| 0 | 0000:01:00.0 | 0 0 / 1024 0 / 32768 |
| 1 Ascend910 | Critical | - |
"""
    monkeypatch.setattr(
        watcher.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=table)
    )
    with pytest.raises(ValueError, match="缺失值"):
        watcher._sample("a", None)


def test_device_process_uses_host_pid_and_queries_owner_once():
    text = """| NPU ID | Process id | Process name | Process memory(MB) | Process id in container |
| 0 | 123 | worker | 4096 | 7 |
| 1 | 123 | worker | 2048 | 7 |
"""
    with patch.object(
        npu_process_containers, "process_owner", return_value="model [abc]"
    ) as owner:
        lines = npu_process_containers.container_lines(text)
    owner.assert_called_once_with(123)
    assert "0 / — / 123 / worker / model [abc] / 4096" in lines
    assert "1 / — / 123 / worker / model [abc] / 2048" in lines


def test_chip_process_and_owner_error_states():
    rows = npu_process_containers.parse_processes(
        """| NPU Chip | Process id | Process name | Process memory(MB) |
| 2 1 | 456 | inference | 8192 |
"""
    )
    assert rows == [
        {"npu": 2, "chip": 1, "pid": 456, "name": "inference", "memory": "8192"}
    ]
    with patch.object(Path, "read_text", side_effect=FileNotFoundError):
        assert npu_process_containers.process_owner(123) == "进程已退出"
    with patch.object(Path, "read_text", side_effect=PermissionError):
        assert npu_process_containers.process_owner(123) == "权限不足（/proc）"
    with patch.object(
        Path, "read_text", return_value="0::/user.slice/session.scope\n"
    ):
        assert npu_process_containers.process_owner(123) == "未识别（无容器 ID）"
