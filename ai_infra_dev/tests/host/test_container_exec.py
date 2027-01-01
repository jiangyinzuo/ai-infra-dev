import io
import shlex
import subprocess

import pytest

from ai_infra_dev import hints
from ai_infra_dev.cli import build_parser
from ai_infra_dev.common.config import SESSION_PROXY_ENV_KEYS
from ai_infra_dev.host.containers import cli as interface
from ai_infra_dev.host.containers.commands import exec as container_exec
from ai_infra_dev.host.containers.commands.exec import ContainerSummary


def test_build_exec_command_mirrors_plain_ssh_host_proxy():
    environ = {
        "http_proxy": "http://secret:pass@proxy.huawei.com:8080",
        "https_proxy": "http://secret:pass@proxy.huawei.com:8080",
        "HTTP_PROXY": "http://secret:pass@proxy.huawei.com:8080",
        "HTTPS_PROXY": "http://secret:pass@proxy.huawei.com:8080",
        "no_proxy": "127.0.0.1,localhost",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    command = container_exec.build_exec_command(
        "jiangyinzuo-bindfs-demo",
        [],
        environ=environ,
        interactive=True,
    )
    assert command == [
        "docker",
        "exec",
        "--user",
        "root",
        "-e",
        "DEVTOOLS_HTTP_PROXY=",
        "-e",
        "http_proxy",
        "-e",
        "https_proxy",
        "-e",
        "all_proxy=",
        "-e",
        "HTTP_PROXY",
        "-e",
        "HTTPS_PROXY",
        "-e",
        "ALL_PROXY=",
        "-e",
        "no_proxy",
        "-e",
        "NO_PROXY",
        "-it",
        "jiangyinzuo-bindfs-demo",
        "bash",
    ]
    assert "secret" not in shlex.join(command)


def test_build_exec_command_forwards_ssh2_session_proxy_and_custom_command():
    environ = {
        **{
            key: "http://secret:pass@proxysg.huawei.com:8080"
            for key in SESSION_PROXY_ENV_KEYS
        },
        "SSH_HOSTNAME_ALIAS": "xiaoqiaoling-a3-24",
    }
    command = container_exec.build_exec_command(
        "jiangyinzuo-bindfs-demo",
        ["--", "pip", "install", "ty"],
        environ=environ,
        interactive=False,
    )
    assert command == [
        "docker",
        "exec",
        "--user",
        "root",
        "-e",
        "DEVTOOLS_HTTP_PROXY",
        "-e",
        "http_proxy",
        "-e",
        "https_proxy",
        "-e",
        "all_proxy",
        "-e",
        "HTTP_PROXY",
        "-e",
        "HTTPS_PROXY",
        "-e",
        "ALL_PROXY",
        "-e",
        "SSH_HOSTNAME_ALIAS",
        "jiangyinzuo-bindfs-demo",
        "pip",
        "install",
        "ty",
    ]
    assert "secret" not in shlex.join(command)


def test_select_container_auto_picks_unique_running_managed_container():
    rows = [
        ContainerSummary("111111111111", "other-user-box", "running"),
        ContainerSummary("222222222222", "jiangyinzuo-stopped", "exited"),
        ContainerSummary("333333333333", "jiangyinzuo-running", "running"),
    ]
    selected = container_exec.select_container(rows, None)
    assert selected == rows[2]


def test_select_container_matches_name_and_id_prefix_and_rejects_stopped():
    rows = [
        ContainerSummary("d2194a91395cabcdef", "jiangyinzuo-bindfs-a3", "running"),
        ContainerSummary("d21999999999abcdef", "jiangyinzuo-bindfs-stopped", "exited"),
    ]
    assert container_exec.select_container(rows, "jiangyinzuo-bindfs-a3") == rows[0]
    assert container_exec.select_container(rows, "d2194a91395c") == rows[0]
    with pytest.raises(ValueError, match="匹配到多个容器"):
        container_exec.select_container(rows, "d219")
    with pytest.raises(ValueError, match="未在运行"):
        container_exec.select_container(rows, "jiangyinzuo-bindfs-stopped")
    with pytest.raises(ValueError, match="未找到容器"):
        container_exec.select_container(rows, "missing")


def test_select_container_interactive_choice_among_multiple_running(monkeypatch):
    rows = [
        ContainerSummary("aaaaaaaaaaaa", "jiangyinzuo-one", "running"),
        ContainerSummary("bbbbbbbbbbbb", "jiangyinzuo-two", "running"),
    ]
    monkeypatch.setattr("builtins.input", lambda _: "2")
    assert container_exec.select_container(rows, None) == rows[1]

    monkeypatch.setattr("builtins.input", lambda _: "q")
    assert container_exec.select_container(rows, None) is None


def test_execute_prints_docker_exec_command_before_running(monkeypatch, capsys):
    events = []
    monkeypatch.setattr(container_exec, "is_container", lambda: False)
    monkeypatch.setattr(
        container_exec,
        "list_containers",
        lambda: [ContainerSummary("d2194a91395c", "jiangyinzuo-dev1", "running")],
    )
    monkeypatch.setattr(
        container_exec.os,
        "environ",
        {"http_proxy": "http://proxy.huawei.com:8080"},
    )

    class FakeTTY(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(container_exec.sys, "stdin", FakeTTY())
    monkeypatch.setattr(container_exec.sys, "stdout", FakeTTY())

    def fake_run(command, check=False):
        assert check is False
        events.append(("run", command, capsys.readouterr().err))
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(container_exec.subprocess, "run", fake_run)
    args = build_parser().parse_args(["containers", "exec", "--name", "d2194a91395c"])
    assert container_exec.execute(args) == 7
    assert len(events) == 1
    _, ran_command, printed_before_run = events[0]
    assert printed_before_run.strip() == shlex.join(ran_command)
    assert ran_command[-3:] == ["-it", "jiangyinzuo-dev1", "bash"]


def test_execute_rejects_running_inside_container(monkeypatch):
    monkeypatch.setattr(container_exec, "is_container", lambda: True)
    args = build_parser().parse_args(["containers", "exec"])
    with pytest.raises(ValueError, match="容器内"):
        container_exec.execute(args)


def test_wsl_remote_exec_forwards_name_command_and_tty(monkeypatch):
    monkeypatch.setattr(interface, "is_wsl", lambda: True)
    calls = []

    def fake_remote_cli(host, options, *, tty=None):
        calls.append((host, options, tty))
        return 0

    monkeypatch.setattr(interface, "run_remote_cli", fake_remote_cli)

    class FakeTTY(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(interface.sys, "stdin", FakeTTY())
    monkeypatch.setattr(interface.sys, "stdout", FakeTTY())
    args = build_parser().parse_args(
        [
            "containers",
            "exec",
            "--host",
            "xiaoqiaoling-a3-24",
            "--name",
            "dev1",
            "--",
            "pip",
            "install",
            "ty",
        ]
    )
    assert interface.execute(args) == 0
    assert calls == [
        (
            "xiaoqiaoling-a3-24",
            ["containers", "exec", "--name", "dev1", "--", "pip", "install", "ty"],
            True,
        )
    ]


def test_hints_skipped_for_containers_exec(capsys):
    args = build_parser().parse_args(
        ["containers", "exec", "--host", "xiaoqiaoling-a3-24"]
    )
    hints.show(args)
    assert capsys.readouterr() == ("", "")
