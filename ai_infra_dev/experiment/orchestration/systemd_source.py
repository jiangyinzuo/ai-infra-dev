"""Identify the systemd service that started an experiment controller."""

import json
import os
import subprocess


def launching_service() -> dict[str, str] | None:
    invocation = os.environ.get("INVOCATION_ID")
    if not invocation:
        return None
    for scope in ("user", "system"):
        try:
            result = subprocess.run([
                "busctl", f"--{scope}", "--json=short", "get-property", "org.freedesktop.systemd1",
                "/org/freedesktop/systemd1/unit/self", "org.freedesktop.systemd1.Unit", "Id", "InvocationID",
            ], capture_output=True, text=True, timeout=5, check=False)
        except FileNotFoundError:
            return None
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            unit, actual = (json.loads(line)["data"] for line in result.stdout.splitlines())
            # An interactive shell may have inherited a different service's invocation ID.
            if unit.endswith(".service") and bytes(actual).hex() == invocation:
                return {"unit": unit, "scope": scope, "invocation_id": invocation}
    return None
