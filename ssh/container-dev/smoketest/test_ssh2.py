import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SSH = Path(__file__).resolve().parents[2]
HTTP_PROXY_HELPER = SSH / "ssh_common/http_proxy.py"
loader = importlib.machinery.SourceFileLoader("ssh2_test", str(SSH / "ssh2"))
SPEC = importlib.util.spec_from_loader(loader.name, loader)
MODULE = importlib.util.module_from_spec(SPEC)
loader.exec_module(MODULE)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for key in MODULE.HOST_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("USG0_IP", "192.0.2.10")
    monkeypatch.delenv("USG1_IP", raising=False)


def test_gateway_binding_and_all_proxy_values(monkeypatch):
    host, ip = "suzhou-one", "192.0.2.10"
    monkeypatch.setenv("GIT_SSH_COMMAND", "do-not-forward-local-command")
    command = MODULE.build_command(["-p", "2222", host, "true"])
    assert command[:5] == [
        "/mnt/c/Windows/System32/OpenSSH/ssh.exe",
        "-b",
        ip,
        "-p",
        "2222",
    ]
    check = subprocess.run(
        ["sh", "-c", command[-1] + "; env"], capture_output=True, text=True, check=True
    )
    values = dict(
        line.split("=", 1) for line in check.stdout.splitlines() if "=" in line
    )
    assert values["USG_IP"] == ip
    assert values["SSH_HOSTNAME_ALIAS"] == host.rsplit("@", 1)[-1]
    assert values["DEVTOOLS_HTTP_PROXY"] == f"http://{ip}:3128"
    for key in MODULE.PROXY_ENV_KEYS:
        assert values[key] == f"http://{ip}:3128"
    assert "GIT_SSH_COMMAND" not in command[-1]


@pytest.mark.parametrize("host", ["xiaoqiaoling-one", "hidevlab-1"])
def test_native_route_does_not_forward_local_git_command(monkeypatch, host):
    monkeypatch.setenv("GIT_SSH_COMMAND", "local-only")
    command = MODULE.build_command([host, "true"])
    assert "GIT_SSH_COMMAND" not in command[-1]


def test_internet_access_route_drops_local_proxy_environment(monkeypatch):
    monkeypatch.setenv("DEVTOOLS_HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("OPENAI_API_KEY", "preserve-this")
    command = MODULE.build_command(["hidevlab-1", "env"])[-1]
    assert "DEVTOOLS_HTTP_PROXY" not in command
    assert "HTTP_PROXY" not in command
    assert "OPENAI_API_KEY" in command


@pytest.mark.parametrize("target", ["xiaoqiaoling-one", "user@lianqiuhu-one"])
def test_native_route_and_quoted_environment(monkeypatch, target):
    value = "test ' quoted $HOME; $(false)\nnext"
    monkeypatch.setenv("OPENAI_API_KEY", value)
    monkeypatch.setenv("https_proxy", "http://native-proxy:3128")
    command = MODULE.build_command([target, "true"])
    assert command[:2] == ["/usr/bin/ssh", target]
    check = subprocess.run(
        [
            "sh",
            "-c",
            command[-1]
            + '; python3 -c \'import os,json;print(json.dumps([os.environ["OPENAI_API_KEY"],os.environ["https_proxy"]]))\'',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(check.stdout) == [value, "http://native-proxy:3128"]


def test_native_proxy_uses_ssh_config_helper(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVTOOLS_HTTP_PROXY", "http://192.0.2.20:3128")
    monkeypatch.setenv("USG_IP", "192.0.2.99")
    monkeypatch.setenv("http_proxy", "http://wrong:8080")
    monkeypatch.setenv("GIT_SSH_COMMAND", "do-not-forward")
    command = MODULE.build_command(["xiaoqiaoling-one", "true"])[-1]
    assert "GIT_SSH_COMMAND" not in command
    nc = tmp_path / "ncat"
    nc.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    nc.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + ":" + os.environ["PATH"])
    env["USG_IP"] = "192.0.2.99"
    result = subprocess.run(
        [
            sys.executable,
            str(SSH / "ssh_common/http_proxy.py"),
            "ssh.github.com",
            "443",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "--proxy",
        "192.0.2.20:3128",
        "--proxy-type",
        "http",
        "ssh.github.com",
        "443",
    ]


@pytest.mark.parametrize(
    "options", [["-s"], ["-N"], ["-o", "BatchMode=yes", "-s"], ["-p2222", "-N"]]
)
def test_non_shell_modes_are_passed_unchanged(options):
    assert MODULE.build_command([*options, "xiaoqiaoling-one", "sftp"]) == [
        "/usr/bin/ssh",
        *options,
        "xiaoqiaoling-one",
        "sftp",
    ]


def test_unknown_host_and_missing_bind_rejected(monkeypatch):
    with pytest.raises(ValueError, match="unsupported"):
        MODULE.build_command(["unknown"])
    monkeypatch.delenv("USG0_IP")
    with pytest.raises(ValueError, match="USG0_IP"):
        MODULE.build_command(["suzhou-one"])


@pytest.mark.parametrize(
    "location",
    (
        "ai-infra-dev/ssh/container-dev/devtools/openeuler24.03-lts-aarch64/socat",
        ".ssh/socat",
    ),
)
@pytest.mark.parametrize("authenticated", [False, True])
def test_proxy_can_use_synced_socat_without_ncat(tmp_path, authenticated, location):
    home = tmp_path / "home with spaces"
    socat = home / location
    socat.parent.mkdir(parents=True)
    socat.write_text(
        f"#!{sys.executable}\n"
        + """import sys
from pathlib import Path

assert sys.argv[1] == 'STDIO'
address, _, auth_path = sys.argv[2].partition(',proxyauthfile=')
assert address == 'PROXY:proxy.example:ssh.github.com:443,proxyport=8888'
assert 'test-user' not in sys.argv[2]
credentials = Path(auth_path).read_bytes() if auth_path else b''
sys.stdout.buffer.write(credentials)
"""
    )
    socat.chmod(0o755)
    userinfo = "test-user:p%2B%25%24%28test%29@" if authenticated else ""
    env = {
        "HOME": str(home),
        "PATH": str(tmp_path / "empty-bin"),
        "DEVTOOLS_HTTP_PROXY": f"http://{userinfo}proxy.example:8888",
    }
    result = subprocess.run(
        [sys.executable, str(HTTP_PROXY_HELPER), "ssh.github.com", "443"],
        env=env,
        capture_output=True,
        check=True,
        timeout=5,
    )
    assert result.stdout == (b"test-user:p+%$(test)" if authenticated else b"")
    assert not result.stderr


@pytest.mark.parametrize(
    "value", ["https://user:secret@proxy:8080", "http://proxy:bad", "http://proxy/path"]
)
def test_invalid_proxy_errors_do_not_disclose_credentials(value):
    result = subprocess.run(
        [sys.executable, str(HTTP_PROXY_HELPER), "ssh.github.com", "443"],
        env={**os.environ, "DEVTOOLS_HTTP_PROXY": value},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 1 and not result.stdout
    assert "DEVTOOLS_HTTP_PROXY" in result.stderr
    assert value not in result.stderr
    assert "secret" not in result.stderr


@pytest.mark.parametrize("host", ["xiaoqiaoling-one", "user@lianqiuhu-one"])
def test_session_proxy_survives_system_override(monkeypatch, host):
    monkeypatch.setenv("http_proxy", "http://other-proxy:8080")
    proxy = "http://session-proxy:3128"
    monkeypatch.setenv("DEVTOOLS_HTTP_PROXY", proxy)
    command = MODULE.build_command([host, "true"])[-1]
    result = subprocess.run(
        [
            "bash",
            "-c",
            command
            + '; export http_proxy=http://system:8080 all_proxy=http://system:8080 ALL_PROXY=http://system:8080; source "$1"; '
            + 'printf "%s\\n" "$http_proxy" "$https_proxy" "$HTTP_PROXY" "$HTTPS_PROXY" "$all_proxy" "$ALL_PROXY"',
            "bash",
            str(SSH / "createuser/session-proxy.bash"),
        ],
        env={},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [proxy] * 6


def test_missing_session_proxy_preserves_system_configuration():
    environment = dict(os.environ, http_proxy="http://system:8080")
    environment.pop("DEVTOOLS_HTTP_PROXY", None)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; printf "%s" "$http_proxy"',
            "bash",
            str(SSH / "createuser/session-proxy.bash"),
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "http://system:8080"
