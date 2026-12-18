"""Container-side TCP readiness wait for MemCache MetaService ports."""

from __future__ import annotations

import socket
import sys
import time
from collections.abc import Sequence


def wait_ports_ready(
    address: str,
    ports: Sequence[int],
    timeout_seconds: float,
    *,
    poll_interval: float = 0.2,
) -> dict[int, str]:
    """Wait until all TCP ports accept connections; return remaining unready ports and last errors."""
    deadline = time.monotonic() + timeout_seconds
    pending = list(ports)
    errors: dict[int, str] = {}
    while True:
        remaining: list[int] = []
        for port in pending:
            try:
                with socket.create_connection((address, port), timeout=1.0):
                    errors.pop(port, None)
            except OSError as error:
                remaining.append(port)
                errors[port] = error.strerror or str(error)
        pending = remaining
        if not pending:
            return {}
        left = deadline - time.monotonic()
        if left <= 0:
            return {port: errors.get(port, "timed out") for port in pending}
        time.sleep(min(poll_interval, left))


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 3:
        print("usage: memcache_ports.py <address> <timeout_seconds> <port>...", file=sys.stderr)
        return 2
    address = args[0]
    timeout = float(args[1])
    ports = [int(port) for port in args[2:]]
    unready = wait_ports_ready(address, ports, timeout)
    if unready:
        detail = ", ".join(f"{address}:{port} ({reason})" for port, reason in unready.items())
        print(f"未就绪端口：{detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
