"""Stage the selected Git sources from the controller, never the model directory."""

import re
import shlex
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

from container_command import container_exec
from repositories import VLLM
from ssh_common.git_command import git
from ssh_common.git_repositories import AI_INFRA_DEV, ASCEND, push_checkout
from ssh_common.remote import REPO_ROOT
from worktree_sync import NON_FAST_FORWARD, sync_worktree

from pyscript_common.dependency import DependencyWhenExecuteOnRemote

from ..remote_process import checkout_path, container_home, in_container
from ..topology import backend_roles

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
    # Git 接收端可能已初始化，但上次传输中断、尚未收到提交。
    git -c "safe.directory=$path" -C "$path" symbolic-ref --quiet HEAD >/dev/null
    revision=missing
fi
if [[ $revision != missing ]]; then
    changes=$(git -c "safe.directory=$path" -C "$path" status --porcelain --untracked-files=no --ignore-submodules=dirty)
    [[ -z $changes ]] || { printf '存在未提交的源码修改，未覆盖：%s\n' "$path" >&2; exit 1; }
fi
printf '__PD_SOURCE__%s\n' "$revision"
'''


def _revision(node: dict, path: Path) -> str | None:
    print(f"{node['host']}/{node['container']} 检查源码 {path}", flush=True)
    command = in_container(node["host"], node["container"], "bash", "-c", _PROBE, "pd-source", str(path))
    result = subprocess.run(command, check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
    if result.stderr:
        print(result.stderr, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"{node['host']}/{node['container']} 检查源码失败（{result.returncode}）：{path}")
    output = result.stdout
    match = re.search(rf"^__PD_SOURCE__(missing|{_REVISION})\r?$", output, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"{node['host']} 未返回源码检查结果：{path}")
    revision = match[1]
    print(f"{path}：{'缺失' if revision == 'missing' else revision}", flush=True)
    return None if revision == "missing" else revision


def prepare_sources(config: dict, worktrees: list[str], core_worktrees: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    if not worktrees and not core_worktrees:
        return {}, {}
    workspace = REPO_ROOT / _WORKSPACE
    local_ascend = workspace / ASCEND.path.name
    cores = {}
    for name in core_worktrees:
        core = workspace / name
        if not (core / ".git").exists() or core.is_symlink():
            raise ValueError(f"未找到本机 vLLM Core 工作树：{core}")
        commit = _local_revision(core)
        if f"vllm-{commit}" in worktrees:
            raise ValueError("Core 同步目录与选中的 vLLM-Ascend 工作树重名")
        cores[name] = commit
    driver = git(REPO_ROOT, "rev-parse", "--verify", "HEAD", capture=True)
    branch = AI_INFRA_DEV.branch or "main"
    selected = {}
    for name in worktrees:
        source = workspace / name
        if not (source / ".git").is_file():
            raise ValueError(f"未找到本机 vLLM-Ascend 工作树：{source}")
        selected[name] = _local_revision(source)

    for role in backend_roles(config):
        node = config[role]
        host = node["host"]
        root = checkout_path(container_home(node))
        if not root.is_absolute():
            raise ValueError(f"{host} 的容器 HOME 必须是绝对路径")
        node["home"] = str(root.parent)
        wrap = partial(container_exec, node["container"], attach_stdin=True)
        _prepare_node(node, root, wrap, driver, branch, local_ascend, selected, cores)
    return selected, cores


def _local_revision(source: Path) -> str:
    revision = git(source, "rev-parse", "--verify", "HEAD", capture=True)
    if git(source, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=dirty", capture=True):
        raise ValueError(f"{source} 有未提交的源码，请提交后再自动准备")
    return revision


def _prepare_node(node, root, wrap, driver, branch, local_ascend, selected, cores):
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

    if _revision(node, root) != driver:
        push(AI_INFRA_DEV, root, REPO_ROOT, (branch, driver))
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
                    sys.executable, str(REPO_ROOT / "code/dev"), "repo-update", "vllm-ascend-worktree",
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
