"""Run Ansible host checks before streaming container preparation."""

import json
import os
import shlex
import shutil
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from ssh_common.command_errors import run_with_errors
from ssh_common.config import CONTAINER_DEV_DIR, REMOTE_USER
from ssh_common.container import container_rebuild_hint
from ssh_common.remote import SSH_DIR, devtools_command

from ..remote_process import on_host, stream_action, stream_prepare
from ..topology import backend_roles

_ROOT = Path(__file__).resolve().parents[1]
_NODE_KEYS = ("host", "container", "image", "image_pull_min_free_bytes", "bindfs_home", "model")


def _repair_command(action: str, host: str) -> list[str]:
    if action == "sync-repo":
        return devtools_command("--no-hints", "git-repo", "update", "--ai-infra-dev-only", host=host)
    return devtools_command("--no-hints", "binaries", "install-bindfs", host=host)


def _repair_host(action: str, host: str, log: Path) -> int:
    # 宿主机修复只在 experiment run 的准备阶段加载容器管理模块。
    if str(CONTAINER_DEV_DIR) not in sys.path:
        sys.path.insert(0, str(CONTAINER_DEV_DIR))
    if action == "sync-repo":
        from workflow.update_git_repo import update

        repair = partial(update, host, ai_infra_dev_only=True)
    else:
        from workflow.bindfs import install

        repair = partial(install, host)
    return stream_action(partial(run_with_errors, repair, host=host), log)


def _node_options(node: dict, role: str) -> dict:
    host = node["host"]
    sync_all = shlex.join(devtools_command("sync-all", host=host))
    return {
        **{key: node[key] for key in _NODE_KEYS if node.get(key) is not None},
        "require_host_network": role != "server" and node.get("address") is None,
        "rebuild_hint": container_rebuild_hint(node["container"], host=host),
        "sync-repo_hint": f"\n同步宿主机的 ai-infra-dev：\n{shlex.join(_repair_command('sync-repo', host))}\n"
                          f"如需完整同步开发环境，从 WSL 执行：\n{sync_all}",
        "install-bindfs_hint": f"\n从控制端同步 bindfs：\n{shlex.join(_repair_command('install-bindfs', host))}",
        "ssh_prefix": [str(SSH_DIR / "ssh2"), "-T", f"{REMOTE_USER}@{host}"],
    }


def _inventory(config: dict) -> dict:
    return {"all": {
        "hosts": {config[role]["host"]: {
            "pd_role": role,
            "pd_node": _node_options(config[role], role),
        } for role in backend_roles(config)},
        "vars": {
            "ansible_connection": "ssh",
            "ansible_user": REMOTE_USER,
            "ansible_ssh_executable": str(SSH_DIR / "ssh2"),
            "ansible_ssh_args": "-oBatchMode=yes -oControlMaster=no -oServerAliveInterval=15 -oServerAliveCountMax=3",
        },
    }}


def prepare_hosts(config: dict, logs: Path, *, check_only: bool = False) -> dict[str, dict]:
    playbook = shutil.which("ansible-playbook")
    if playbook is None:
        raise RuntimeError("prepare 需要控制端安装 ansible-core：\nuv tool install ansible-core")
    inventory = _inventory(config)
    roles = backend_roles(config)
    hosts = inventory["all"]["hosts"]
    log = logs / "host-prepare.log"
    with TemporaryDirectory(prefix="pd-host-prepare-") as path:
        directory = Path(path)
        inventory_file = directory / "inventory.json"
        inventory_file.write_text(json.dumps(inventory), encoding="utf-8")
        command = [playbook, "-i", str(inventory_file), str(_ROOT / "container_prepare.yml"), "--forks", "2", "--timeout", "8"]
        command += ["--extra-vars", json.dumps({"pd_plan_directory": path})]
        print(f"Ansible 检查宿主机 {', '.join(hosts)}，日志 {log}", flush=True)
        environment = {**os.environ, "ANSIBLE_STDOUT_CALLBACK": "default", "ANSIBLE_CALLBACK_RESULT_FORMAT": "yaml"}
        attempted = set()
        while True:
            if status := stream_prepare(command, log, env=environment):
                raise RuntimeError(f"宿主机检查失败（{status}），未开始准备操作，日志 {log}")
            plans = {role: json.loads((directory / f"{role}.json").read_bytes()) for role in roles}
            repairs = [(plan["action"], config[role]["host"]) for role, plan in plans.items()
                       if plan["action"] in {"sync-repo", "install-bindfs"}]
            if not repairs:
                break
            for action, host in repairs:
                if check_only or (action, host) in attempted:
                    raise RuntimeError(f"{host} 缺少宿主机依赖（{action}），日志 {log}")
                command_line = _repair_command(action, host)  # Canonical command shown as a manual remedy.
                repair_log = logs / f"{host}-{action}.log"
                print(f"准备宿主机依赖，日志 {repair_log}\n{shlex.join(command_line)}", flush=True)
                if status := _repair_host(action, host, repair_log):
                    raise RuntimeError(f"{host} {action} 失败（{status}），未开始容器准备，日志 {repair_log}")
                attempted.add((action, host))
            log = logs / f"host-prepare-recheck-{len(attempted)}.log"
            print(f"重新检查宿主机，日志 {log}", flush=True)
        if check_only:
            print("宿主机检查通过，未同步仓库、拉取镜像、创建或启动容器", flush=True)
            return plans

    source = None
    for role in roles:
        plan = plans[role]
        if plan["action"] == "reuse":
            continue
        if source is None:
            source = (_ROOT / "container_prepare.py").read_text(encoding="utf-8")
        host = config[role]["host"]
        options = hosts[host]["pd_node"].copy()
        if (budget := plan.get("pull_min_free_bytes")) is not None:
            # 沿用镜像大小估算；实际执行仍复查容器、镜像和可用空间。
            options["image_pull_min_free_bytes"] = budget
        action_log = logs / f"{role}-container-prepare.log"
        print(f"{role} {host}/{options['container']} 复查并执行容器准备，日志 {action_log}", flush=True)
        transport = on_host(host, "python3", "-B", "-c", source, json.dumps(options))
        if status := stream_prepare(transport, action_log):
            raise RuntimeError(f"{role} 容器准备失败（{status}），日志 {action_log}")
    return plans
