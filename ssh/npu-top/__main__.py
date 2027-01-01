#!/usr/bin/env python3
"""查询 NPU 使用率，或持续监测低利用率。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parents[1])]
import watch


def _query(args: argparse.Namespace, extra: list[str]) -> int:
    try:
        environment = dict(os.environ)
        plugins = str(ROOT / "callback_plugins")
        existing = environment.get("ANSIBLE_CALLBACK_PLUGINS")
        environment["ANSIBLE_CALLBACK_PLUGINS"] = plugins + (
            os.pathsep + existing if existing else ""
        )
        environment["ANSIBLE_STDOUT_CALLBACK"] = "npu_top"
        with tempfile.TemporaryDirectory(prefix="npu-top-") as directory:
            path = args.inventory
            if path is None:
                from ssh_hosts import build_inventory, load_targets

                targets = load_targets(args)
                inventory = build_inventory(targets, inventory_group_name="npu_servers")
                path = Path(directory) / "inventory.json"
                path.write_text(json.dumps(inventory), encoding="utf-8")
                path.chmod(0o600)
            command = [
                "ansible-playbook",
                "-i",
                str(path),
                str(ROOT / "npu-smi.yml"),
            ]
            if args.containers:
                command += ["-e", "npu_containers=true"]
            return subprocess.run(
                [*command, *extra], env=environment, check=False
            ).returncode
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="npu-top", description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    query_parser = actions.add_parser(
        "query", allow_abbrev=False, help="查询 NPU 使用情况",
        description="查询 NPU 使用情况；默认所有组，其余参数传给 ansible-playbook。",
    )
    query_parser.add_argument(
        "-i", "--inventory", type=Path, help="直接使用 Ansible inventory，不按组生成"
    )
    query_parser.add_argument("--group", action="append", help="选择组，可重复，默认全部")
    query_parser.add_argument("--host-glob", action="append", help="主机名通配符，可重复")
    query_parser.add_argument("--containers", action="store_true", help="显示进程所属容器")
    watch_parser = actions.add_parser(
        "watch", allow_abbrev=False, help="持续监测低利用率", description=watch.__doc__,
    )
    watch.add_arguments(watch_parser)
    args, extra = parser.parse_known_args()
    if args.action == "query":
        if args.inventory and (args.group or args.host_glob):
            query_parser.error("--inventory 不能与 --group/--host-glob 同用")
        return _query(args, extra)
    if extra:
        watch_parser.error("无法识别的参数：" + " ".join(extra))
    return watch.run(args, watch_parser)


if __name__ == "__main__":
    sys.exit(main())
