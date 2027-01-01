"""Check all hosts before preparing containers in parallel."""

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_infra_dev.common.config import REMOTE_USER
from ai_infra_dev.common.container import container_rebuild_hint
from ai_infra_dev.common.remote import SCRIPTS_DIR, devtools_command

from ..parallel import Command, run_commands
from ..progress import show_failure
from ..remote_process import on_host
from ..topology import backend_roles

_ROOT = Path(__file__).resolve().parents[1]
_NODE_KEYS = ("host", "container", "image", "image_pull_min_free_bytes", "bindfs_home", "model")


def _repair_command(action: str, host: str) -> list[str]:
    if action == "sync-repo":
        return devtools_command("--no-hints", "repo-update", "dev-env", "--ai-infra-dev-only", host=host)
    return devtools_command("--no-hints", "binaries", "install-bindfs", host=host)


def _run_logged(command, log, *, env=None, echo=False):
    with log.open("wb") as output:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                env=env, check=False)
    if echo:  # inspect 的临时日志在返回后会被删除。
        print(log.read_text(errors="replace"), end="", flush=True)
    elif result.returncode:
        show_failure(log)
    return result.returncode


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
        "ssh_prefix": [str(SCRIPTS_DIR / "ssh2"), "-T", f"{REMOTE_USER}@{host}"],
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
            "ansible_ssh_executable": str(SCRIPTS_DIR / "ssh2"),
            "ansible_ssh_args": "-oBatchMode=yes -oControlMaster=no -oServerAliveInterval=15 -oServerAliveCountMax=3",
        },
    }}


def prepare_hosts(
    config: dict,
    logs: Path,
    *,
    check_only: bool = False,
    allow_unreachable: bool = False,
) -> dict[str, dict]:
    if allow_unreachable and not check_only:
        raise ValueError("allow_unreachable 仅支持 check_only 模式")
    roles = backend_roles(config)
    playbook = shutil.which("ansible-playbook")
    if playbook is None:
        if allow_unreachable:
            print("警告：本机未安装 ansible-playbook，已跳过宿主机检查并回退为离线预览", flush=True)
            return {
                role: {"action": "skipped", "reason": "本机未安装 ansible-playbook，无法执行宿主机检查"}
                for role in roles
            }
        raise RuntimeError("prepare 需要控制端安装 ansible-core：\nuv tool install ansible-core")
    inventory = _inventory(config)
    hosts = inventory["all"]["hosts"]
    log = logs / "host-prepare.log"
    with TemporaryDirectory(prefix="pd-host-prepare-") as path:
        directory = Path(path)
        inventory_file = directory / "inventory.json"
        inventory_file.write_text(json.dumps(inventory), encoding="utf-8")
        command = [playbook, "-i", str(inventory_file), str(_ROOT / "container_prepare.yml"), "--forks", "2", "--timeout", "8"]
        extra_vars: dict[str, object] = {"pd_plan_directory": path}
        if allow_unreachable:
            extra_vars["pd_allow_unreachable"] = True
        command += ["--extra-vars", json.dumps(extra_vars)]
        print(f"Ansible 检查宿主机 {', '.join(hosts)}，日志 {log}", flush=True)
        environment = {**os.environ, "ANSIBLE_STDOUT_CALLBACK": "default", "ANSIBLE_CALLBACK_RESULT_FORMAT": "yaml"}
        attempted = set()
        while True:
            if status := _run_logged(command, log, env=environment, echo=check_only):
                raise RuntimeError(f"宿主机检查失败（{status}），未开始准备操作，日志 {log}")
            plans = {role: json.loads((directory / f"{role}.json").read_bytes()) for role in roles}
            for plan in plans.values():
                if plan.get("action") == "unreachable" and isinstance(plan.get("error"), str):
                    plan["error"] = " ".join(plan["error"].removeprefix("Task failed: ").split())
            repairs = [(plan["action"], config[role]["host"]) for role, plan in plans.items()
                       if plan["action"] in {"sync-repo", "install-bindfs"}]
            if not repairs:
                break
            for action, host in repairs:
                if check_only or (action, host) in attempted:
                    raise RuntimeError(f"{host} 缺少宿主机依赖（{action}），日志 {log}")
                command_line = _repair_command(action, host)
                repair_log = logs / f"{host}-{action}.log"
                print(f"准备宿主机依赖，日志 {repair_log}\n{shlex.join(command_line)}", flush=True)
                if status := _run_logged(command_line, repair_log):
                    raise RuntimeError(f"{host} {action} 失败（{status}），未开始容器准备，日志 {repair_log}")
                attempted.add((action, host))
            log = logs / f"host-prepare-recheck-{len(attempted)}.log"
            print(f"重新检查宿主机，日志 {log}", flush=True)
        if check_only:
            if any(plan.get("action") == "unreachable" for plan in plans.values()):
                print("警告：部分或全部宿主机无法连接，已回退为离线预览", flush=True)
            else:
                print("宿主机检查通过，未同步仓库、拉取镜像、创建或启动容器", flush=True)
            return plans

    source = None
    commands = []
    for role in roles:
        plan = plans[role]
        if plan["action"] == "reuse":
            print(f"{role} {config[role]['host']} 复用容器 {config[role]['container']}", flush=True)
            continue
        if source is None:
            source = (_ROOT / "container_prepare.py").read_text(encoding="utf-8")
        host = config[role]["host"]
        options = hosts[host]["pd_node"].copy()
        if (budget := plan.get("pull_min_free_bytes")) is not None:
            # 沿用镜像大小估算；实际执行仍复查容器、镜像和可用空间。
            options["image_pull_min_free_bytes"] = budget
        action_log = logs / f"{role}-container-prepare.log"
        transport = on_host(host, "python3", "-B", "-c", source, json.dumps(options))
        commands.append(Command(role, host, action_log, transport))
    run_commands("容器准备", commands)
    return plans
