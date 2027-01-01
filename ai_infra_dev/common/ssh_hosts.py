"""从 ~/.ssh/config 构造 Ansible 主机目标与 JSON 清单。"""

from __future__ import annotations

import fnmatch
from pathlib import Path
import shlex

from .config import HOST_GROUPS
from .remote import SCRIPTS_DIR
from .ssh_config import host_passwords


def inventory_group(hosts: dict, ssh: str, ssh_config: str) -> dict:
    """Build one inventory group for Ansible-backed host queries."""
    return {
        "hosts": hosts,
        "vars": {
            "ansible_connection": "ssh",
            "ansible_ssh_executable": ssh,
            "ansible_ssh_args": shlex.join(
                [
                    "-F",
                    ssh_config,
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ControlMaster=no",
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                ]
            ),
        },
    }


def build_inventory(targets, host_variables=None, inventory_group_name=None):
    """Build inventories while leaving tool-specific variables to the caller."""
    children = {}
    for index, target in enumerate(targets):
        variables = host_variables(target) if host_variables else {}
        group = inventory_group(
            {target["host"]: variables}, target["ssh"], target["config"]
        )
        children[f"target_{index}"] = group
    if inventory_group_name:
        children = {inventory_group_name: {"children": children}}
    return {"all": {"children": children}}


def load_targets(args):
    selected = [name for name in HOST_GROUPS if not args.group or name in args.group]
    missing = set(args.group or []) - set(selected)
    if missing:
        raise ValueError("Unknown groups: " + ", ".join(sorted(missing)))

    ssh_home = Path.home() / ".ssh"
    config = ssh_home / "config"
    public_key = str(ssh_home / "id_ed25519.pub")
    ssh_executable = str(SCRIPTS_DIR / "ssh2")
    all_hosts = host_passwords(config)

    targets = []
    for name in selected:
        matches = [h for h in all_hosts if fnmatch.fnmatchcase(h, name + "*")]
        for host in sorted(matches):
            if args.host_glob and not any(
                fnmatch.fnmatchcase(host, pattern) for pattern in args.host_glob
            ):
                continue
            targets.append(
                {
                    "group": name,
                    "host": host,
                    "ssh": ssh_executable,
                    "python": "/usr/bin/python3",
                    "public_key": public_key,
                    "config": str(config),
                }
            )
    if not targets:
        raise ValueError("No hosts selected")
    return targets
