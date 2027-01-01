#!/usr/bin/env python3
"""Launch the GitHub SSH HTTP CONNECT proxy on Python 3.9.9 or newer."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import NoReturn, Optional
from urllib.parse import unquote, urlsplit

_SYNCED_SOCAT = "ai-infra-dev/devtools/openeuler24.03-lts-aarch64/socat"


def _validate_host(host: str) -> str:
    host = host.removeprefix("[").removesuffix("]")
    if not re.fullmatch(r"[A-Za-z0-9._:%-]+", host):
        raise ValueError("代理或 SSH 目标主机名无效")
    return host


def _address_host(host: str) -> str:
    validated = _validate_host(host)
    return f"[{validated}]" if ":" in validated else validated


def parse_proxy(value: str) -> tuple[str, int, Optional[str]]:
    """解析 HTTP CONNECT 代理 URL，返回 (hostname, port, 'user:pass' | None)。"""
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or not parsed.hostname
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
        proxy_host = _validate_host(parsed.hostname)
        proxy_port = 80 if parsed.port is None else parsed.port
        if not 1 <= proxy_port <= 65535:
            raise ValueError
        credentials = None
        if parsed.username is not None:
            username = unquote(parsed.username)
            password = unquote(parsed.password or "")
            if ":" in username or any(char in username + password for char in "\r\n\0"):
                raise ValueError
            credentials = f"{username}:{password}"
        return proxy_host, proxy_port, credentials
    except (TypeError, ValueError):
        raise ValueError(
            "DEVTOOLS_HTTP_PROXY 必须是有效的 HTTP CONNECT 代理 URL"
        ) from None


def _exec_socat(address: str, credentials: Optional[str]) -> NoReturn:
    home = Path.home()
    for socat in (home / ".ssh/socat", home / _SYNCED_SOCAT):
        if socat.is_file() and os.access(socat, os.X_OK):
            break
    else:
        raise ValueError(
            "缺少 ncat 或可执行的 socat，请先运行 createuser --apply 或 binaries install-socat --host HOST"
        )
    args = [str(socat), "STDIO", address]
    if credentials is None:
        os.execv(socat, args)

    # socat 会 seek 认证文件，tmpfs 上的匿名文件可避免凭据进入 argv。
    with tempfile.TemporaryFile(dir="/dev/shm") as auth:
        auth.write(credentials.encode("utf-8"))
        auth.flush()
        os.set_inheritable(auth.fileno(), True)
        args[-1] += f",proxyauthfile=/proc/self/fd/{auth.fileno()}"
        os.execv(socat, args)


def main() -> int:
    if sys.version_info[:3] < (3, 9, 9):
        print("error: github-proxy.py requires Python 3.9.9 or newer", file=sys.stderr)
        return 1
    if len(sys.argv) != 3:
        print("usage: github-proxy.py HOST PORT", file=sys.stderr)
        return 2
    try:
        raw_proxy_host, proxy_port, credentials = parse_proxy(
            os.environ.get("DEVTOOLS_HTTP_PROXY", "")
        )
        proxy_host = _address_host(raw_proxy_host)
        host = sys.argv[1]
        target_host = _address_host(host)
        port = int(sys.argv[2])
        if not 1 <= port <= 65535:
            raise ValueError("SSH 目标端口超出范围")
        # 首次克隆发生在同步前，宿主机用已有的 ncat 引导。
        ncat = shutil.which("ncat")
        if ncat:
            args = [
                ncat,
                "--proxy",
                f"{proxy_host}:{proxy_port}",
                "--proxy-type",
                "http",
            ]
            if credentials is not None:
                args.extend(["--proxy-auth", credentials])
            os.execv(ncat, [*args, host, str(port)])
        address = f"PROXY:{proxy_host}:{target_host}:{port},proxyport={proxy_port}"
        _exec_socat(address, credentials)
    except (OSError, ValueError) as error:
        print(f"error: GitHub HTTP CONNECT proxy: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
