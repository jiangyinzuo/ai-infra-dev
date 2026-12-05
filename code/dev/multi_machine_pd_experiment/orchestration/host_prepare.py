"""Run Ansible host checks before streaming any image pulls and container creation."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ..remote_process import on_host, stream_prepare
from ssh_common.config import REMOTE_USER
from ssh_common.remote import SSH_DIR

_ROOT = Path(__file__).resolve().parents[1]
_ROLES = ("prefill", "decode")
_NODE_KEYS = ("container", "image", "image_pull_min_free_bytes", "bindfs_home")


def _inventory(config: dict) -> dict:
    return {"all": {
        "hosts": {config[role]["host"]: {
            "pd_role": role,
            "pd_node": {key: config[role][key] for key in _NODE_KEYS if key in config[role]},
        } for role in _ROLES},
        "vars": {
            "ansible_connection": "ssh",
            "ansible_user": REMOTE_USER,
            "ansible_ssh_executable": str(SSH_DIR / "ssh2"),
            "ansible_ssh_args": "-oBatchMode=yes -oControlMaster=no -oServerAliveInterval=15 -oServerAliveCountMax=3",
        },
    }}


def prepare_hosts(config: dict, logs: Path, *, check_only: bool = False) -> None:
    playbook = shutil.which("ansible-playbook")
    if playbook is None:
        raise RuntimeError("prepare 需要控制端安装 ansible-core（uv tool install ansible-core）")
    inventory = _inventory(config)
    hosts = inventory["all"]["hosts"]
    log = logs / "host-prepare.log"
    with TemporaryDirectory(prefix="pd-host-prepare-") as path:
        directory = Path(path)
        inventory_file = directory / "inventory.json"
        inventory_file.write_text(json.dumps(inventory), encoding="utf-8")
        command = [playbook, "-i", str(inventory_file), str(_ROOT / "container_prepare.yml"), "--forks", "2", "--timeout", "8"]
        if not check_only:
            command += ["--extra-vars", json.dumps({"pd_plan_directory": path})]
        print(f"Ansible 并行检查 P/D 宿主机 {', '.join(hosts)}，日志 {log}", flush=True)
        if status := stream_prepare(command, log, env={**os.environ, "ANSIBLE_STDOUT_CALLBACK": "default"}):
            raise RuntimeError(f"宿主机检查失败（{status}），未开始准备操作，日志 {log}")
        if check_only:
            print("宿主机检查通过，未执行镜像拉取或容器创建", flush=True)
            return
        plans = {role: json.loads((directory / f"{role}.json").read_bytes()) for role in _ROLES}

    source = None
    for role in _ROLES:
        plan = plans[role]
        if not plan["create"]:
            continue
        if source is None:
            source = (_ROOT / "container_prepare.py").read_text(encoding="utf-8")
        host = config[role]["host"]
        options = hosts[host]["pd_node"].copy()
        if plan["pull_min_free_bytes"] is not None:
            # 沿用镜像大小估算；实际执行仍复查容器、镜像和可用空间。
            options["image_pull_min_free_bytes"] = plan["pull_min_free_bytes"]
        action_log = logs / f"{role}-container-prepare.log"
        print(f"{role} {host}/{options['container']} 复查并执行容器准备，日志 {action_log}", flush=True)
        transport = on_host(host, "python3", "-c", source, json.dumps(options))
        if status := stream_prepare(transport, action_log):
            raise RuntimeError(f"{role} 容器准备失败（{status}），日志 {action_log}")
