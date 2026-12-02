import os
from pathlib import Path
import subprocess
import sys

import pytest

HELPER = Path(__file__).resolve().parents[2] / "ssh_common/http_proxy.py"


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
        [sys.executable, str(HELPER), "ssh.github.com", "443"],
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
        [sys.executable, str(HELPER), "ssh.github.com", "443"],
        env={**os.environ, "DEVTOOLS_HTTP_PROXY": value},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 1 and not result.stdout
    assert "DEVTOOLS_HTTP_PROXY" in result.stderr
    assert value not in result.stderr
    assert "secret" not in result.stderr
