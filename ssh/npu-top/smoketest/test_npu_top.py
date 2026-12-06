"""无需真实 NPU 的端到端冒烟测试。

运行：uv run --with pytest pytest -q smoketest/
"""

from pathlib import Path
import socket
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def run(hosts_file, *args):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT),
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
    print(result.stdout, end="")
    print(result.stderr, end="")
    return result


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
        (("--help",), ("query", "watch")),
        (("query", "--help"), ("--group", "--containers", "ansible-playbook")),
        (("watch", "--help"), ("--host", "--below", "--minutes", "--cards-per-host")),
    ],
)
def test_cli_help(tmp_path, args, expected):
    result = subprocess.run(
        [sys.executable, str(ROOT), *args], cwd=tmp_path,
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0
    for text in expected:
        assert text in result.stdout


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((), "{query,watch}"),
        (("query", "-i", "hosts.ini", "--group", "hidevlab"), "--inventory"),
        (("watch", "--host", "a", "--below", "3", "--minutes", "1", "--limit", "a"), "--limit"),
        (("watch", "--host", "a", "--host", "a", "--below", "3", "--minutes", "1"), "--host 不能重复"),
    ],
)
def test_cli_rejects_missing_command_and_watch_extras(tmp_path, args, expected):
    result = subprocess.run(
        [sys.executable, str(ROOT), *args], cwd=tmp_path,
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2
    assert expected in result.stderr


def test_success_output(hosts_file):
    with hosts_file.open("a", encoding="utf-8") as inventory:
        inventory.write("excluded-local ansible_connection=local\n")
    command = fake_npu_smi(hosts_file, """\
| NPU Name | Health | AICore(%) |
| 0 Ascend | OK | - |
| 0 | 0000:01:00.0 | 0 0 / 1024 0 / 32768 |
| 9 Ascend910 | OK | - |
| 0 | 0000:04:00.0 | 0 0 / 1024 0 / 32768 |
| 1 | 0000:04:00.1 | 0 0 / 1024 0 / 32768 |
| NPU Chip | Process id | Process name |
| 9 1 | 12345 | Worker |
""")
    result = run(hosts_file, "-e", command)
    assert result.returncode == 0
    assert "NPU=0 Chip=0 AICore=0%" in result.stdout
    assert "空闲卡最多的服务器 TOP10（无可见进程）" in result.stdout
    assert "smoke-local IdleCards=1/2 NPU=[0]" in result.stdout
    assert "excluded-local" not in result.stdout
    for marker in ("TASK [", "PLAY [", "PLAY RECAP", "ok:", "skipping:"):
        assert marker not in result.stdout
    assert "Health=Critical" not in result.stdout


def test_critical_cards_preserve_metrics_ranking_and_container_output(hosts_file):
    command = fake_npu_smi(hosts_file, """\
| NPU Name | Health | AICore(%) |
| 4 Ascend910 | cRiTiCaL | - |
| 0 | 0000:01:00.0 | 0 0 / 1024 0 / 32768 |
| 1 | 0000:01:00.1 | 0 0 / 1024 0 / 32768 |
| 5 Ascend910 | Critical |
| 0 | 0000:03:00.0 | - |
| 8 Ascend910 | OK | - |
| 0 | 0000:02:00.0 | 37 0 / 1024 0 / 32768 |
| NPU Chip | Process id | Process name |
""")
    result = run(hosts_file, "-e", command, "--containers")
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


@pytest.mark.parametrize(("process_record", "ranking"), [
    ("", "IdleCards=0/1 NPU=[-]"),
    ("| No running processes found in NPU 2 |\n", "IdleCards=1/1 NPU=[2]"),
])
def test_query_succeeds_with_only_a_device_health_record(hosts_file, process_record, ranking):
    command = fake_npu_smi(hosts_file, """\
| NPU ID | Name | Health | NPU Util(%) |
| 2 | Ascend950DT | CRITICAL |
|   |             | NA | - |
""" + process_record)
    result = run(hosts_file, "-e", command)
    assert result.returncode == 0
    assert f"smoke-local {ranking}" in result.stdout
    assert "smoke-local NPU=2 Health=Critical" in result.stdout
    assert "NPUUtil=" not in result.stdout
    assert "FAILED!" not in result.stdout


def test_command_failure(hosts_file):
    result = run(hosts_file, "-e", "npu_smi_bin=/bin/false")
    assert result.returncode == 2
    assert "FAILED!" in result.stdout
    assert "TOP10" in result.stdout
    assert "查询失败或未获得有效汇总：smoke-local" in result.stdout
    assert "PLAY RECAP" not in result.stdout


def test_unreachable(hosts_file):
    # 保持绑定但不监听，避免其他进程占用端口并意外连上真实 SSH。
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        hosts_file.write_text(
            "[npu_servers]\n"
            f"smoke-unreachable ansible_host=127.0.0.1 ansible_port={port} "
            "ansible_connection=ssh "
            'ansible_ssh_common_args="-o ConnectTimeout=1 -o ConnectionAttempts=1"\n',
            encoding="utf-8",
        )
        result = run(hosts_file)
    assert result.returncode == 2
    assert "UNREACHABLE!" in result.stdout
    assert "TOP10" in result.stdout
    assert "查询失败或未获得有效汇总：smoke-unreachable" in result.stdout
    assert "PLAY RECAP" not in result.stdout
