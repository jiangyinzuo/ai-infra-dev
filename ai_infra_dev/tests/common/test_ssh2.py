import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
HTTP_PROXY_HELPER = Path(__file__).resolve().parents[2] / "common/http_proxy.py"
SESSION_PROXY = Path(__file__).resolve().parents[2] / "ops/createuser/session-proxy.bash"
loader = importlib.machinery.SourceFileLoader("ssh2_test", str(SCRIPTS / "ssh2"))
SPEC = importlib.util.spec_from_loader(loader.name, loader)
MODULE = importlib.util.module_from_spec(SPEC)
loader.exec_module(MODULE)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for key in MODULE.HOST_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize(
    "target", ["suzhou-one", "xiaoqiaoling-one", "user@lianqiuhu-one"]
)
def test_proxy_hosts_use_wsl_ssh_and_quote_environment(monkeypatch, target):
    value = "test ' quoted $HOME; $(false)\nnext"
    proxy = "http://192.0.2.20:3128"
    monkeypatch.setenv("OPENAI_API_KEY", value)
    monkeypatch.setenv("DEVTOOLS_HTTP_PROXY", proxy)
    monkeypatch.setenv("http_proxy", "http://wrong:8080")
    monkeypatch.setenv("GIT_SSH_COMMAND", "do-not-forward")

    command = MODULE.build_command(["-p", "2222", target, "true"])
    assert command[:4] == ["/usr/bin/ssh", "-p", "2222", target]
    assert "GIT_SSH_COMMAND" not in command[-1]

    check = subprocess.run(
        [
            "sh",
            "-c",
            command[-1]
            + "; python3 -c 'import os,json;print(json.dumps(dict(os.environ)))'",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    values = json.loads(check.stdout)
    assert values["OPENAI_API_KEY"] == value
    assert values["SSH_HOSTNAME_ALIAS"] == target.rsplit("@", 1)[-1]
    assert values["DEVTOOLS_HTTP_PROXY"] == proxy
    for key in MODULE.PROXY_ENV_KEYS:
        assert values[key] == proxy


def test_internet_access_host_drops_proxy_environment(monkeypatch):
    monkeypatch.setenv("DEVTOOLS_HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("OPENAI_API_KEY", "preserve-this")
    monkeypatch.setenv("GIT_SSH_COMMAND", "local-only")
    command = MODULE.build_command(["hidevlab-1", "env"])
    assert command[:2] == ["/usr/bin/ssh", "hidevlab-1"]
    assert "DEVTOOLS_HTTP_PROXY" not in command[-1]
    assert "HTTP_PROXY" not in command[-1]
    assert "GIT_SSH_COMMAND" not in command[-1]
    assert "OPENAI_API_KEY" in command[-1]


@pytest.mark.parametrize(
    "options", [["-s"], ["-N"], ["-o", "BatchMode=yes", "-s"], ["-p2222", "-N"]]
)
def test_non_shell_modes_are_passed_unchanged(options):
    assert MODULE.build_command([*options, "suzhou-one", "sftp"]) == [
        "/usr/bin/ssh",
        *options,
        "suzhou-one",
        "sftp",
    ]


def test_unknown_host_is_rejected():
    with pytest.raises(ValueError, match="unsupported"):
        MODULE.build_command(["unknown"])


def test_http_proxy_helper_uses_ncat(tmp_path):
    nc = tmp_path / "ncat"
    nc.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    nc.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "DEVTOOLS_HTTP_PROXY": "http://192.0.2.20:3128",
    }
    result = subprocess.run(
        [sys.executable, str(HTTP_PROXY_HELPER), "ssh.github.com", "443"],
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
    "location",
    (
        "ai-infra-dev/devtools/openeuler24.03-lts-aarch64/socat",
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


@pytest.mark.parametrize(
    "host", ["suzhou-one", "xiaoqiaoling-one", "user@lianqiuhu-one"]
)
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
            str(SESSION_PROXY),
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
            str(SESSION_PROXY),
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "http://system:8080"
