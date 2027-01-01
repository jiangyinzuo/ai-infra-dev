"""Printed process execution and Docker inventory."""

import json
from ai_infra_dev.common.terminal import run


def containers() -> list:
    ids = run("docker", "ps", "-aq", capture_output=True, text=True).stdout.split()
    if not ids:
        return []
    return json.loads(
        run("docker", "inspect", *ids, capture_output=True, text=True).stdout
    )
