"""Stage the selected Git sources from the controller, never the model directory."""

import json
import re
import shlex
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from ai_infra_dev.common.container_command import container_exec
from ai_infra_dev.dev.repositories import VLLM
from ai_infra_dev.common.git_command import git
from ai_infra_dev.common.git_repositories import AI_INFRA_DEV, ASCEND, push_checkout
from ai_infra_dev.common.remote import REPO_ROOT
from ai_infra_dev.dev.worktree_sync import NON_FAST_FORWARD, sync_worktree

from ai_infra_dev.common.dependency import DependencyWhenExecuteOnRemote

from ai_infra_dev.experiment.directories import experiment_directory
from ai_infra_dev.experiment.parallel import Command, parallel_map, run_commands
from ai_infra_dev.experiment.remote_process import checkout_path, container_home, expand_home, in_container
from ai_infra_dev.experiment.topology import backend_roles

_WORKSPACE = ASCEND.path.parent.relative_to(AI_INFRA_DEV.path)
_REVISION = r"[a-f0-9]{40}"
_PROBE = r'''
set -e
export GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
path=$1
if [[ ! -e $path && ! -L $path ]]; then
    printf '__PD_SOURCE__missing\n'
    exit 0
fi
if [[ -L $path || ! -e $path/.git || $(git -c "safe.directory=$path" -C "$path" rev-parse --show-toplevel) != "$(realpath -- "$path")" ]]; then
    printf '不是独立的 Git 工作目录：%s\n' "$path" >&2
    exit 1
fi
if ! revision=$(git -c "safe.directory=$path" -C "$path" rev-parse --verify --quiet HEAD); then
    # Git 接收端可能在上次传输中断后尚未收到提交。
    git -c "safe.directory=$path" -C "$path" symbolic-ref --quiet HEAD >/dev/null
    revision=missing
fi
if [[ $revision != missing ]]; then
    changes=$(git -c "safe.directory=$path" -C "$path" status --porcelain --untracked-files="$2" --ignore-submodules="$3")
    [[ -z $changes ]] || { printf '存在未提交的源码修改，未覆盖：%s\n' "$path" >&2; exit 1; }
fi
printf '__PD_SOURCE__%s\n' "$revision"
'''


def _revision(node: dict, path: Path, *, controller: bool = False, quiet: bool = False) -> str | None:
    if not quiet:
        print(f"{node['host']}/{node['container']} 检查源码 {path}", flush=True)
    status_args = ("all", "none") if controller else ("no", "dirty")
    command = in_container(node["host"], node["container"], "bash", "-c", _PROBE, "pd-source", str(path), *status_args)
    result = subprocess.run(command, check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
    if result.stderr and not quiet:
        print(result.stderr, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"{node['host']}/{node['container']} 检查源码失败（{result.returncode}）：{path}\n{result.stderr.strip()}")
    output = result.stdout
    match = re.search(rf"^__PD_SOURCE__(missing|{_REVISION})\r?$", output, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"{node['host']} 未返回源码检查结果：{path}")
    revision = match[1]
    if not quiet:
        print(f"{path}：{'缺失' if revision == 'missing' else revision}", flush=True)
    return None if revision == "missing" else revision


def check_remote_controller(config: dict, driver: str) -> None:
    def check(role):
        node = config[role]
        _require_remote_controller(node, checkout_path(container_home(node)), driver, quiet=True)

    parallel_map(check, backend_roles(config))


def _require_remote_controller(node: dict, root: Path, driver: str, *, quiet: bool = False) -> None:
    if (actual := _revision(node, root, controller=True, quiet=quiet)) != driver:
        raise ValueError(f"{node['host']}/{node['container']} 的 {root} HEAD={actual}，实验要求 {driver}")


def prepare_sources(config: dict, worktrees: list[str], core_worktrees: list[str], *, driver: str,
                    run_id: str, logs: Path) -> tuple[dict[str, str], dict[str, str], dict[str, Path]]:
    workspace = REPO_ROOT / _WORKSPACE
    cores = {}
    for name in core_worktrees:
        core = workspace / name
        if not (core / ".git").exists() or core.is_symlink():
            raise ValueError(f"未找到本机 vLLM Core 工作树：{core}")
        commit = _local_revision(core)
        if f"vllm-{commit}" in worktrees:
            raise ValueError("Core 同步目录与选中的 vLLM-Ascend 工作树重名")
        cores[name] = commit
    selected = {}
    for name in worktrees:
        source = workspace / name
        if not (source / ".git").is_file():
            raise ValueError(f"未找到本机 vLLM-Ascend 工作树：{source}")
        selected[name] = _local_revision(source)

    roles = backend_roles(config)
    paths = parallel_map(lambda role: container_home(config[role]), roles)
    homes = dict(zip(roles, paths, strict=True))
    commands = []
    # 独立进程让每台机器的 Git/SSH 及其子进程直接继承自己的日志描述符。
    worker = REPO_ROOT / "ai_infra_dev/experiment/orchestration/source_prepare.py"
    for role, home in homes.items():
        node = config[role]
        if not home.is_absolute():
            raise ValueError(f"{node['host']} 的容器 HOME 必须是绝对路径")
        node["home"] = str(home)
        target = {key: node[key] for key in ("host", "container", "home")}
        argv = [sys.executable, "-EP", "-B", "-u", str(worker), json.dumps(target),
                driver, json.dumps(selected), json.dumps(cores)]
        commands.append(Command(role, node["host"], logs / f"{role}-source-prepare.log", argv))
    run_commands("源码同步", commands)
    freeze_runtime_sources(config, run_id, selected, cores, logs)
    source_dirs = {role: experiment_directory(config, homes[role], run_id) / role / "sources" for role in roles}
    return selected, cores, source_dirs


def freeze_runtime_sources(config: dict, run_id: str, revisions: dict[str, str], core_revisions: dict[str, str],
                           logs: Path) -> None:
    if not (revisions or core_revisions):
        return
    commands = []
    for role in backend_roles(config):
        node = config[role]
        home = Path(node["home"])
        root = checkout_path(home)
        target = experiment_directory(config, home, run_id) / role / "sources"
        native = node.get("native_artifacts_dir")
        command = in_container(
            node["host"], node["container"], "python3", "-I", "-B",
            str(root / "ai_infra_dev/experiment/orchestration/freeze_sources.py"), str(root), str(target),
            json.dumps(revisions), json.dumps(core_revisions), expand_home(native, home) if native else "",
        )
        commands.append(Command(role, node["host"], logs / f"{role}-source-freeze.log", command))
    run_commands("固化源码", commands, timeout=600)


def _local_revision(source: Path) -> str:
    revision = git(source, "rev-parse", "--verify", "HEAD", capture=True)
    if git(source, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=dirty", capture=True):
        raise ValueError(f"{source} 有未提交的源码修改，请提交后再运行")
    return revision


def _prepare_node(node, driver, selected, cores):
    # 新运行可以快进远端开发仓。暂停后继续时只核验记录的提交。
    branch = AI_INFRA_DEV.branch or "main"
    root = checkout_path(Path(node["home"]))
    local_ascend = REPO_ROOT / _WORKSPACE / ASCEND.path.name
    wrap = partial(container_exec, node["container"], attach_stdin=True)
    host = node["host"]
    ascend = root / _WORKSPACE / ASCEND.path.name
    pending = []
    for name, commit in selected.items():
        path = ascend.with_name(name)
        actual = _revision(node, path)
        if actual != commit:
            pending.append((name, actual))

    def push(repo, path, source, tip=None):
        print(f"同步 {source} -> {host}/{node['container']}:{path}", flush=True)
        if status := push_checkout(replace(repo, path=path, parent_checkout=None), source, host, tip=tip, wrap_command=wrap):
            raise RuntimeError(f"{host}:{path} 同步失败（{status}），未强制覆盖远端内容")

    if _revision(node, root, controller=True) != driver:
        push(AI_INFRA_DEV, root, REPO_ROOT, (branch, driver))
        _require_remote_controller(node, root, driver)
    if pending and _revision(node, ascend) is None:
        push(ASCEND, ascend, local_ascend)
    for name, actual in pending:
        status = sync_worktree(
            REPO_ROOT / "code", name, [host], DependencyWhenExecuteOnRemote.REMOTE_HAS_VLLM_ASCEND,
            remote_main=ascend, wrap_command=wrap, tracked_only=True, expected_remote=actual,
        )
        if status:
            message = f"{host}:{ascend.with_name(name)} 工作树同步失败（{status}）"
            if status == NON_FAST_FORWARD:
                command = shlex.join([
                    sys.executable, str(REPO_ROOT), "repo-update", "vllm-ascend-worktree",
                    "--host", host, "--container", node["container"], "--remote-home", str(root.parent),
                    "--worktree", name, "--replace-head", actual, selected[name],
                ])
                message += ("\n确认该工作树未被其他任务使用、且要替换远端历史后，可手动执行（先备份旧 HEAD）：\n"
                            + command)
            raise RuntimeError(message)

    for name, commit in cores.items():
        source = ascend.with_name(name)
        if _revision(node, source) == commit:
            continue
        # 不切换现有 Core 工作树；需要传输时同步到按提交命名的独立目录。
        staged = ascend.with_name(f"vllm-{commit}")
        actual = _revision(node, staged)
        if actual is None:
            push(VLLM, staged, local_ascend.with_name(name), ("pd-core", commit))
        elif actual != commit:
            raise ValueError(f"{host}:{staged} 的 HEAD={actual}，预期={commit}；未修改已有源码")


if __name__ == "__main__":
    try:
        _prepare_node(json.loads(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]), json.loads(sys.argv[4]))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
