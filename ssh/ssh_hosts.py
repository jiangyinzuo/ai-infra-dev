#!/usr/bin/env python3
"""从 ~/.ssh/config 生成 Ansible JSON 主机清单（依赖 sshconf）。"""

import argparse
import fnmatch
import json
from pathlib import Path
import shlex
import sys

SSH_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SSH_DIR), str(SSH_DIR.parent)]
from ai_infra_dev.common.config import HOST_GROUPS
from ssh_config import host_passwords


def inventory_group(hosts: dict, ssh: str, ssh_config: str) -> dict:
    """Build one inventory group for either NPU or machine-information queries."""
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
    ssh_executable = str(SSH_DIR / "ssh2")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", action="append", help="Profile group to select; repeatable"
    )
    parser.add_argument(
        "--host-glob", action="append", help="Further filter aliases; repeatable"
    )
    parser.add_argument(
        "--inventory-group", required=True, help="Ansible playbook target group"
    )
    args = parser.parse_args()
    try:
        targets = load_targets(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(build_inventory(targets, inventory_group_name=args.inventory_group))
    )


if __name__ == "__main__":
    main()
