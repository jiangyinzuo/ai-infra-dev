#!/usr/bin/env python3
"""Huawei iBMC Redfish CLI helper (proxy-free).

Supports querying system power/health/POST state, reading recent SEL entries,
triggering PowerCycle/ForcePowerCycle (optionally waiting for SSH recovery),
and capturing a KVM screenshot.

Never hardcode credentials here; use an SSH config entry, CLI flags, or
enter the password interactively.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import http.client
import getpass
import json
import os
from pathlib import Path
import ssl
import re
import shlex
import subprocess
import sys
import time
import threading
from typing import Any, Dict, List, Optional

DEFAULT_SSH_CONFIG = Path.home() / ".ssh" / "config"

DEFAULT_CONCURRENCY = 2
DEFAULT_USER = "Administrator"
DEFAULT_TIMEOUT = 10
DEFAULT_WAIT_TIMEOUT = 720
DEFAULT_WAIT_INTERVAL = 15
DEFAULT_BOOT_DELAY = 60

RESET_DESCRIPTIONS = {
    "On": ("开机上电", "低风险：仅在关机状态下给主机上电。"),
    "GracefulShutdown": (
        "优雅关机（ACPI 关机）",
        "中风险：通知操作系统安全关机并断电，运行中的任务会被终止。",
    ),
    "PowerCycle": (
        "安全冷重启（优雅下电再上电）",
        "中风险：先通知操作系统关机（超时则强行下电，通常最长 600s），再重新上电；运行中的任务会中断。",
    ),
    "ForceRestart": (
        "强制热重启（硬复位）",
        "高风险：不等操作系统落盘直接复位 CPU，可能导致未保存数据丢失或文件系统异常。",
    ),
    "ForceOff": (
        "强制硬断电（直接关机）",
        "高风险：不等操作系统落盘直接切断电源且不会自动开机，可能导致未保存数据丢失或文件系统异常。",
    ),
    "ForcePowerCycle": (
        "强制冷重启（硬断电再上电）",
        "高风险：不等操作系统落盘直接切断电源再重新上电，可能导致未保存数据丢失或文件系统异常。",
    ),
    "Nmi": (
        "触发 NMI 不可屏蔽中断",
        "高风险：直接向 CPU 注入 NMI（常用于触发内核 crash dump），会导致系统立即中断或重启。",
    ),
}
RESET_TYPES = tuple(RESET_DESCRIPTIONS.keys())


def confirm_reset(reset_type: str, target: str, bmc_host: str) -> bool:
    """Print operation meaning and risk warning, then ask for confirmation."""
    title, risk = RESET_DESCRIPTIONS[reset_type]
    label = f"{target} (BMC: {bmc_host})" if target != bmc_host else bmc_host
    print(
        f"即将执行 BMC 电源操作:\n"
        f"  目标机器: {label}\n"
        f"  操作类型: {reset_type} — {title}\n"
        f"  风险提示: {risk}",
        flush=True,
    )
    reply = input("确认执行该操作？请输入 y/yes 继续 [y/N]: ").strip()
    return reply.lower() in ("y", "yes")


class BMCClient:
    """Minimal Huawei iBMC Redfish client with keep-alive reuse (proxy-free)."""

    def __init__(
        self,
        host: str,
        user: str,
        password: str,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.host = host
        token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        self.auth_header = f"Basic {token}"
        self.timeout = timeout
        self.ssl_ctx = ssl.create_default_context()
        self.ssl_ctx.check_hostname = False
        self.ssl_ctx.verify_mode = ssl.CERT_NONE
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._conns: List[http.client.HTTPSConnection] = []

    def _get_conn(self) -> http.client.HTTPSConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = http.client.HTTPSConnection(
                self.host,
                timeout=self.timeout,
                context=self.ssl_ctx,
            )
            self._local.conn = conn
            with self._conns_lock:
                self._conns.append(conn)
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
            self._local.conn = None

    def close(self) -> None:
        with self._conns_lock:
            conns, self._conns = self._conns, []
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass
        self._local.conn = None

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        body = None
        headers = {
            "Authorization": self.auth_header,
            "Connection": "keep-alive",
        }
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.will_close:
                    self._reset_conn()
                if resp.status >= 400:
                    text = raw.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"HTTP {resp.status} {method} {path}: {text}")
                return raw
            except (http.client.HTTPException, OSError, TimeoutError) as exc:
                self._reset_conn()
                if attempt == 0 and method == "GET":
                    continue
                raise RuntimeError(f"Connection failed {path}: {exc}") from exc
        raise RuntimeError(f"Connection failed {path}")

    def get_json(self, path: str) -> Dict[str, Any]:
        return json.loads(self._request("GET", path).decode("utf-8"))

    def post_json(
        self,
        path: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        raw = self._request("POST", path, payload)
        return json.loads(raw.decode("utf-8")) if raw else {}

    def post_bytes(self, path: str, payload: Dict[str, Any]) -> bytes:
        return self._request("POST", path, payload)

    def system_summary(self) -> Dict[str, Any]:
        sys_info = self.get_json("/redfish/v1/Systems/1")
        oem = (sys_info.get("Oem") or {}).get("Huawei") or {}
        power_watts = None
        try:
            power_info = self.get_json("/redfish/v1/Chassis/1/Power")
            controls = power_info.get("PowerControl") or []
            if controls:
                power_watts = controls[0].get("PowerConsumedWatts")
        except RuntimeError:
            pass
        return {
            "PowerState": sys_info.get("PowerState"),
            "Health": (sys_info.get("Status") or {}).get("Health"),
            "Severity": ((sys_info.get("Status") or {}).get("Oem") or {})
            .get("Huawei", {})
            .get("Severity"),
            "PostState": oem.get("PostState"),
            "PowerConsumedWatts": power_watts,
            "HealthSummary": oem.get("HealthSummary"),
            "SafePowerOffTimoutSeconds": oem.get("SafePowerOffTimoutSeconds"),
        }

    def _fetch_sel(self, uri: str) -> Dict[str, Any]:
        item = self.get_json(uri)
        return {
            "Id": item.get("Id"),
            "Created": item.get("Created"),
            "Severity": item.get("Severity"),
            "Message": item.get("Message"),
        }

    def iter_recent_sel(self, count: int):
        entries = self.get_json("/redfish/v1/Systems/1/LogServices/Log1/Entries")
        uris = [
            uri
            for member in (entries.get("Members") or [])[:count]
            for uri in (member.get("@odata.id") or "",)
            if uri
        ]
        if not uris:
            return
        with ThreadPoolExecutor(max_workers=DEFAULT_CONCURRENCY) as pool:
            yield from pool.map(self._fetch_sel, uris)

    def _fetch_npu(self, uri: str) -> Dict[str, Any]:
        item = self.get_json(uri)
        status = item.get("Status") or {}
        oem = (item.get("Oem") or {}).get("Huawei") or {}
        return {
            "Id": item.get("Id"),
            "Model": item.get("Model"),
            "State": status.get("State"),
            "Health": status.get("Health"),
            "Severity": ((status.get("Oem") or {}).get("Huawei") or {}).get("Severity"),
            "PowerOn": oem.get("PowerOn"),
            "PowerWatts": oem.get("PowerWatts"),
        }

    def iter_npu_health(self):
        try:
            processors = self.get_json("/redfish/v1/Systems/1/Processors")
        except RuntimeError:
            return
        uris = [
            uri
            for member in (processors.get("Members") or [])
            for uri in (member.get("@odata.id") or "",)
            if "/Npu" in uri or "/npu" in uri
        ]
        if not uris:
            return
        with ThreadPoolExecutor(max_workers=DEFAULT_CONCURRENCY) as pool:
            yield from pool.map(self._fetch_npu, uris)

    def reset(self, reset_type: str) -> Dict[str, Any]:
        return self.post_json(
            "/redfish/v1/Systems/1/Actions/ComputerSystem.Reset",
            {"ResetType": reset_type},
        )

    def capture_screenshot(self, output_path: Path, wait_seconds: float = 3.0) -> int:
        self.post_json(
            "/redfish/v1/Managers/1/DiagnosticService/Actions/"
            + "DiagnosticService.CaptureScreenShot",
            {},
        )
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        data = self.post_bytes(
            "/redfish/v1/Managers/1/Actions/Oem/Huawei/Manager.GeneralDownload",
            {"TransferProtocol": "HTTPS", "Path": "/tmp/web/manualscreen.jpeg"},
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(data)
        return len(data)


def _parse_single_value(raw: str, field: str) -> str:
    try:
        values = shlex.split(raw, comments=True)
    except ValueError as exc:
        raise RuntimeError(f"Invalid quoting in {field}: {exc}") from exc
    if len(values) != 1:
        raise RuntimeError(f"{field} must be a single value (quote if needed)")
    return values[0]


def _read_ssh_hosts(config_path: Path) -> dict[str, dict[str, str]]:
    """Read the first explicit Host block per alias without expanding patterns."""
    hosts: dict[str, dict[str, str]] = {}
    if not config_path.is_file():
        return hosts
    entry: Optional[dict[str, str]] = None
    with config_path.open(encoding="utf-8-sig") as config:
        for raw_line in config:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            line = re.sub(r"^(\w+)\s*=\s*", r"\1 ", line)
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            key, value = parts[0].lower(), parts[1]
            if key == "host":
                entry = {}
                for alias in shlex.split(value, comments=True):
                    if not any(char in alias for char in "*?!["):
                        hosts.setdefault(alias, entry)
            elif key == "match":
                entry = None
            elif entry is not None and key in {
                "bmchost",
                "hostname",
                "user",
                "password",
            }:
                entry.setdefault(key, value)
    return hosts


def resolve_target(
    target: str,
    arg_user: Optional[str],
    arg_password: Optional[str],
    ssh_config: Path,
) -> tuple[str, str, str, Optional[str]]:
    """Resolve the BMC endpoint, credentials, and optional SSH recovery alias."""
    hosts = _read_ssh_hosts(ssh_config)
    entry = hosts.get(target)
    if entry is None:
        user = DEFAULT_USER if arg_user is None else arg_user
        return target, user, resolve_password(arg_password), None

    ssh_alias = None
    bmc_alias = target
    if "bmchost" in entry:
        ssh_alias = target
        bmc_alias = _parse_single_value(entry["bmchost"], "BMCHost")
        entry = hosts.get(bmc_alias)
        if entry is None:
            raise RuntimeError(
                f"BMCHost '{bmc_alias}' for '{target}' not found in {ssh_config}"
            )
    elif not any(
        "bmchost" in host and _parse_single_value(host["bmchost"], "BMCHost") == target
        for host in hosts.values()
    ):
        raise RuntimeError(f"Host '{target}' in {ssh_config} has no BMCHost configured")

    if "hostname" not in entry:
        raise RuntimeError(
            f"BMC Host '{bmc_alias}' in {ssh_config} has no HostName configured"
        )
    bmc_host = _parse_single_value(entry["hostname"], "HostName")
    user = arg_user
    if user is None:
        user = (
            _parse_single_value(entry["user"], "User")
            if "user" in entry
            else DEFAULT_USER
        )
    password = resolve_password(arg_password, entry.get("password"))
    return bmc_host, user, password, ssh_alias


def resolve_password(
    arg_password: Optional[str], configured_password: Optional[str] = None
) -> str:
    if arg_password is not None:
        return arg_password
    env_password = os.environ.get("BMC_PASSWORD")
    if env_password is not None:
        return env_password
    if configured_password is not None:
        return _parse_single_value(configured_password, "Password")
    if sys.stdin.isatty():
        return getpass.getpass("BMC password: ")
    raise RuntimeError("Missing password: pass --password or set BMC_PASSWORD")


def wait_for_ssh(
    ssh_host: str,
    ssh_bin: str,
    timeout: int,
    interval: int,
    initial_delay: int,
    check_npu: bool,
) -> int:
    if initial_delay > 0:
        print(f"Waiting {initial_delay}s before polling {ssh_host}...", flush=True)
        time.sleep(initial_delay)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        probe = subprocess.run(
            [ssh_bin, ssh_host, "uptime"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
        if probe.returncode == 0:
            print(f"{ssh_host} is up at {time.strftime('%H:%M:%S')}", flush=True)
            if check_npu:
                subprocess.run([ssh_bin, ssh_host, "uptime; npu-smi info"], check=False)
            return 0
        time.sleep(interval)
    print(f"Timed out waiting for {ssh_host} after {timeout}s", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Huawei iBMC CLI based on the DMTF Redfish REST protocol "
            + "(/redfish/v1/* over HTTPS, bypassing HTTP proxies; "
            + "screenshot uses Huawei iBMC OEM extensions)."
        ),
        epilog=(
            "Note: This script only wraps common BMC operations. For additional "
            + "capabilities, explore the self-describing Redfish tree starting at "
            + "https://<BMC_HOST>/redfish/v1/ (follow @odata.id, Actions, and Oem.Huawei) "
            + "or use iBMC SSH CLI (ipmcget/ipmcset)."
        ),
    )
    parser.add_argument(
        "host", help="SSH Host with BMCHost, linked BMC alias, or BMC IP/hostname"
    )
    parser.add_argument(
        "-u", "--user", help=f"BMC username (default: BMC Host User or {DEFAULT_USER})"
    )
    parser.add_argument(
        "-p",
        "--password",
        default=None,
        help="BMC password (default: BMC_PASSWORD, BMC Host Password, or interactive prompt)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"HTTP timeout in seconds (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--ssh-config",
        type=Path,
        default=DEFAULT_SSH_CONFIG,
        help=f"SSH config path for BMCHost and BMC credentials (default: {DEFAULT_SSH_CONFIG})",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "status",
        help="Show power, health, POST state, alarm summary, and per-NPU status",
    )

    sel_p = sub.add_parser("sel", help="Show latest BMC SEL entries")
    sel_p.add_argument(
        "-n",
        "--count",
        type=int,
        default=10,
        help="Number of recent SEL entries to fetch (default: 10)",
    )

    reset_p = sub.add_parser("reset", help="Send ComputerSystem.Reset action")
    reset_p.add_argument(
        "--type",
        dest="reset_type",
        choices=RESET_TYPES,
        default="PowerCycle",
        help="Redfish ResetType (default: PowerCycle)",
    )
    reset_p.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt",
    )
    reset_p.add_argument(
        "--wait-ssh",
        nargs="?",
        const="",
        default=None,
        help="Wait for SSH after reset (defaults to the server alias that has BMCHost)",
    )
    reset_p.add_argument(
        "--ssh-bin",
        default="ssh2",
        help="SSH command for --wait-ssh (default: ssh2)",
    )
    reset_p.add_argument(
        "--wait-timeout",
        type=int,
        default=DEFAULT_WAIT_TIMEOUT,
        help=f"Seconds to wait for SSH (default: {DEFAULT_WAIT_TIMEOUT})",
    )
    reset_p.add_argument(
        "--wait-interval",
        type=int,
        default=DEFAULT_WAIT_INTERVAL,
        help=f"Polling interval in seconds (default: {DEFAULT_WAIT_INTERVAL})",
    )
    reset_p.add_argument(
        "--initial-delay",
        type=int,
        default=DEFAULT_BOOT_DELAY,
        help=f"Initial sleep before polling SSH (default: {DEFAULT_BOOT_DELAY})",
    )
    reset_p.add_argument(
        "--no-npu-check",
        action="store_true",
        help="Skip running npu-smi info once SSH comes back",
    )

    shot_p = sub.add_parser(
        "screenshot", help="Capture and download KVM JPEG screenshot"
    )
    shot_p.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination path for manualscreen.jpeg",
    )
    shot_p.add_argument(
        "--wait",
        type=float,
        default=3.0,
        help="Seconds to wait after triggering capture (default: 3.0)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    client: Optional[BMCClient] = None
    try:
        bmc_host, user, password, ssh_alias = resolve_target(
            args.host,
            args.user,
            args.password,
            args.ssh_config,
        )
        client = BMCClient(bmc_host, user, password, timeout=args.timeout)

        if args.command == "status":
            print(
                json.dumps(client.system_summary(), indent=2, ensure_ascii=False),
                flush=True,
            )
            for npu in client.iter_npu_health():
                print(json.dumps(npu, ensure_ascii=False), flush=True)
            return 0

        if args.command == "sel":
            for entry in client.iter_recent_sel(args.count):
                print(json.dumps(entry, ensure_ascii=False), flush=True)
            return 0

        if args.command == "screenshot":
            size = client.capture_screenshot(Path(args.output), wait_seconds=args.wait)
            print(f"Saved {size} bytes to {args.output}")
            return 0

        if args.command == "reset":
            wait_target = None
            if args.wait_ssh is not None:
                wait_target = args.wait_ssh or ssh_alias
                if not wait_target:
                    raise RuntimeError(
                        "--wait-ssh requires a server alias when targeting the BMC directly"
                    )
            if not args.yes and not confirm_reset(args.reset_type, args.host, bmc_host):
                print("Aborted.")
                return 1
            resp = client.reset(args.reset_type)
            print(json.dumps(resp, ensure_ascii=False))
            if wait_target:
                return wait_for_ssh(
                    ssh_host=wait_target,
                    ssh_bin=args.ssh_bin,
                    timeout=args.wait_timeout,
                    interval=args.wait_interval,
                    initial_delay=args.initial_delay,
                    check_npu=not args.no_npu_check,
                )
            return 0
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            client.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
