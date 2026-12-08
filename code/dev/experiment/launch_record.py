"""Read service names from an experiment's recorded deployment."""

import json
from pathlib import Path


def launch_services(directory: Path) -> dict[str, dict]:
    entries = json.loads((directory / "launch.json").read_bytes())
    if entries and "role" not in entries[0]:
        # Earlier P/D snapshots wrote the services in this order without their names.
        return dict(zip(("prefill", "decode", "proxy"), entries, strict=False))
    return {entry["role"]: entry for entry in entries}
