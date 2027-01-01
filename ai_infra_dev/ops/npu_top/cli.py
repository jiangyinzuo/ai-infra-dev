"""查询 NPU 使用率，或持续监测低利用率。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from ai_infra_dev.common.completers import host_groups, ssh_hosts
from ai_infra_dev.common.ssh_hosts import build_inventory, load_targets

from . import watch

ASSETS_DIR = Path(__file__).resolve().parent


def _query(args: argparse.Namespace) -> int:
    if args.inventory and (args.group or args.host_glob):
        raise ValueError("--inventory 不能与 --group/--host-glob 同用")
    environment = dict(os.environ)
    plugins = str(ASSETS_DIR / "callback_plugins")
    existing = environment.get("ANSIBLE_CALLBACK_PLUGINS")
    environment["ANSIBLE_CALLBACK_PLUGINS"] = plugins + (
        os.pathsep + existing if existing else ""
    )
    environment["ANSIBLE_STDOUT_CALLBACK"] = "npu_top"
    with tempfile.TemporaryDirectory(prefix="npu-top-") as directory:
        path = args.inventory
        if path is None:
            targets = load_targets(args)
            inventory = build_inventory(targets, inventory_group_name="npu_servers")
            path = Path(directory) / "inventory.json"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            path.chmod(0o600)
        command = [
            "ansible-playbook",
            "-i",
            str(path),
            str(ASSETS_DIR / "npu-smi.yml"),
        ]
        if args.containers:
            command += ["-e", "npu_containers=true"]
        extra = getattr(args, "extra_args", ())
        return subprocess.run([*command, *extra], env=environment, check=False).returncode


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "npu-top",
        help="查询多机 NPU 利用率与空闲排行，或监测低利用率",
        description=__doc__,
        allow_abbrev=False,
    )
    actions = parser.add_subparsers(dest="npu_top_action", required=True)
    query_parser = actions.add_parser(
        "query",
        allow_abbrev=False,
        help="查询 NPU 使用情况",
        description="查询 NPU 使用情况；默认所有组，其余参数传给 ansible-playbook。",
    )
    query_parser.add_argument(
        "-i", "--inventory", type=Path, help="直接使用 Ansible inventory，不按组生成"
    )
    query_parser.add_argument(
        "--group", action="append", help="选择组，可重复，默认全部"
    ).completer = host_groups
    query_parser.add_argument(
        "--host-glob", action="append", help="主机名通配符，可重复"
    ).completer = ssh_hosts()
    query_parser.add_argument(
        "--containers", action="store_true", help="显示进程所属容器"
    )
    query_parser.set_defaults(handler=_query, accepts_extra_args=True, extra_args=[])

    watch_parser = actions.add_parser(
        "watch",
        allow_abbrev=False,
        help="持续监测低利用率",
        description=watch.__doc__,
    )
    watch.add_arguments(watch_parser)
    watch_parser.set_defaults(handler=watch.execute)
