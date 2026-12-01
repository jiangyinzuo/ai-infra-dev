#!/usr/bin/env python3
"""Test an HTTP CONNECT proxy against GitHub endpoints."""

from __future__ import annotations

import argparse
import base64
import http.client
import os
import re
import socket
import sys
from dataclasses import dataclass
from html import unescape
from urllib.parse import unquote, urlsplit

DEFAULT_TARGETS = ("ssh.github.com:443", "github.com:443")
MAX_ERROR_BODY = 400
CONNECT_HINTS = {
    400: "代理端口可达，但代理拒绝 CONNECT。优先核对代理主机、端口、协议和允许的目标。",
    403: "代理端口可达，但策略拒绝了这个目标。检查访问控制和目标白名单。",
    407: "代理要求认证。检查代理 URL 中的用户名、密码和 URL 编码。",
    502: "代理未能连接上游目标。检查代理到 GitHub 的网络路径和上游状态。",
    504: "代理连接上游目标超时。检查代理到 GitHub 的网络路径和超时设置。",
}


@dataclass(frozen=True)
class Proxy:
    host: str
    port: int
    authorization: str | None


@dataclass(frozen=True)
class Target:
    host: str
    port: int


def parse_proxy(value: str) -> Proxy:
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
        port = parsed.port or 80
        username = unquote(parsed.username or "")
        password = unquote(parsed.password or "")
        if ":" in username or any(char in username + password for char in "\r\n\0"):
            raise ValueError
        authorization = None
        if parsed.username is not None:
            credentials = f"{username}:{password}".encode("utf-8")
            authorization = base64.b64encode(credentials).decode("ascii")
        return Proxy(parsed.hostname, port, authorization)
    except (TypeError, ValueError):
        example_url = "http://user:password@proxy.example:8080"
        raise ValueError(f"代理必须是有效的 HTTP URL，例如 {example_url}") from None


def parse_target(value: str) -> Target:
    if value.startswith("["):
        closing = value.find("]")
        if closing < 0 or closing + 1 >= len(value) or value[closing + 1] != ":":
            raise ValueError(f"目标格式无效：{value}，应为 HOST:PORT")
        host = value[1:closing]
        port_text = value[closing + 2 :]
    else:
        try:
            host, port_text = value.rsplit(":", 1)
        except ValueError:
            raise ValueError(f"目标格式无效：{value}，应为 HOST:PORT") from None
    try:
        port = int(port_text)
    except ValueError:
        raise ValueError(f"目标端口无效：{value}") from None
    if not host or not 1 <= port <= 65535:
        raise ValueError(f"目标格式无效：{value}，应为 HOST:PORT")
    return Target(host, port)


def authority(target: Target) -> str:
    host = f"[{target.host}]" if ":" in target.host else target.host
    return f"{host}:{target.port}"


def response_version(response: http.client.HTTPResponse) -> str:
    version = "1.1" if response.version == 11 else "1.0"
    return f"HTTP/{version}"


def clean_body(body: bytes) -> str:
    text = body.decode("utf-8", "replace")
    text = re.sub(r"(?is)<(?:script|style)\b[^>]*>.*?</(?:script|style)>", " ", text)
    text = re.sub(r"(?s)<[^>]*>", " ", text)
    text = re.sub(r"\s+", " ", unescape(text)).strip()
    return text[:MAX_ERROR_BODY]


def connect_hint(status: int) -> str:
    return CONNECT_HINTS.get(
        status,
        "代理已收到 CONNECT，但没有建立隧道。结合响应头和响应体判断代理策略或上游连通性。",
    )


def check_tcp(proxy: Proxy, timeout: float) -> bool:
    try:
        with socket.create_connection((proxy.host, proxy.port), timeout=timeout):
            return True
    except OSError as error:
        print(f"TCP 失败：{type(error).__name__}: {error}")
        print("定位提示：代理 TCP 不可达。检查代理 DNS、路由、防火墙和端口。")
        return False


def check_connect(proxy: Proxy, target: Target, timeout: float) -> bool:
    target_authority = authority(target)
    request = [
        f"CONNECT {target_authority} HTTP/1.1",
        f"Host: {target_authority}",
        "Connection: close",
    ]
    if proxy.authorization is not None:
        request.append(f"Proxy-Authorization: Basic {proxy.authorization}")
    request_bytes = ("\r\n".join(request) + "\r\n\r\n").encode("ascii")

    try:
        connection = socket.create_connection((proxy.host, proxy.port), timeout=timeout)
    except OSError as error:
        print(f"  TCP 失败：{type(error).__name__}: {error}")
        print("  定位提示：代理 TCP 不可达，CONNECT 请求尚未建立。")
        return False

    try:
        connection.settimeout(timeout)
        connection.sendall(request_bytes)
        response = http.client.HTTPResponse(connection)
        response.begin()
        status_line = (
            f"{response_version(response)} {response.status} {response.reason}"
        )
        print(f"  CONNECT：{status_line}")
        if response.status != 200:
            details = {
                name: response.getheader(name)
                for name in ("Server", "Via", "X-Squid-Error")
                if response.getheader(name)
            }
            if response.getheader("Proxy-Authenticate"):
                details["Proxy-Authenticate"] = "present"
            if details:
                print(f"  响应头：{details}")
            try:
                body = response.read(MAX_ERROR_BODY)
            except (OSError, http.client.HTTPException):
                body = b""
            if body and (message := clean_body(body)):
                print(f"  响应体：{message}")
            print(f"  定位提示：{connect_hint(response.status)}")
            return False

        if target.host == "ssh.github.com" and target.port == 443:
            banner = response.fp.readline(256).decode("ascii", "replace").strip()
            if banner.startswith("SSH-"):
                print(f"  SSH banner：{banner}")
                print("  定位提示：TCP、CONNECT 和 GitHub SSH banner 均通过。")
                return True
            print(f"  SSH banner 无效：{banner or '<empty>'}")
            print(
                "  定位提示：CONNECT 已成功，但目标没有返回 SSH banner。检查目标主机和端口。"
            )
            return False
        print("  定位提示：CONNECT 隧道已建立，HTTPS 代理链路可用。")
        return True
    except (OSError, http.client.HTTPException) as error:
        print(f"  CONNECT 失败：{type(error).__name__}: {error}")
        print("  定位提示：代理 TCP 已建立，但 CONNECT 响应不完整或读取超时。")
        return False
    finally:
        connection.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="测试 HTTP CONNECT 代理是否能访问 GitHub SSH/HTTPS 端点。"
    )
    parser.add_argument(
        "--proxy",
        default=os.environ.get("DEVTOOLS_HTTP_PROXY"),
        help="HTTP 代理 URL，默认读取 DEVTOOLS_HTTP_PROXY",
    )
    parser.add_argument(
        "--target",
        action="append",
        metavar="HOST:PORT",
        help="额外测试目标，可重复。默认测试 ssh.github.com:443 和 github.com:443",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="每次连接和读取的超时时间，默认 5 秒",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.proxy:
        parser.error("未设置 DEVTOOLS_HTTP_PROXY，请使用 --proxy 或导出环境变量")
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")

    try:
        proxy = parse_proxy(args.proxy)
        targets = [parse_target(value) for value in (args.target or DEFAULT_TARGETS)]
    except ValueError as error:
        parser.error(str(error))

    auth = "yes" if proxy.authorization is not None else "no"
    print("(请在远程服务器执行)")
    print("定位思路：")
    print("  1. 先测代理 TCP，区分代理地址不可达和 HTTP 请求被拒绝。")
    print("  2. 再测 CONNECT，确认代理是否允许访问目标端口。")
    print("  3. 对 ssh.github.com:443 检查 SSH banner，确认隧道端点确实是 GitHub SSH。")
    print("  4. 对 github.com:443 只检查 HTTPS CONNECT 是否建立。")
    print(f"代理：{proxy.host}:{proxy.port}，认证：{auth}")
    print("NOTE: 有时候联不通可能是因为端口号换了，比如8080变成8888")
    if not check_tcp(proxy, args.timeout):
        return 1
    print("TCP：通过")
    print("定位提示：代理 TCP 可达，继续判断 CONNECT 响应。")

    passed = True
    for target in targets:
        print(f"目标：{authority(target)}")
        passed = check_connect(proxy, target, args.timeout) and passed

    print(f"结果：{'通过' if passed else '失败'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
