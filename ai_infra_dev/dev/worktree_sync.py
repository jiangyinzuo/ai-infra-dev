"""通过 SSH 同步工作树文件与暂存区，复用远端 vLLM-Ascend 主仓。"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from uuid import uuid4

from ai_infra_dev.common import remote
from ai_infra_dev.common.git_command import git, git_command
from ai_infra_dev.common.git_repositories import AI_INFRA_DEV, ASCEND

from ai_infra_dev.common.dependency import DependencyWhenExecuteOnRemote

# _UPDATE reserves this status for a confirmed non-fast-forward.
NON_FAST_FORWARD = 23


def worktree_name(value: str) -> str:
    if not value.strip() or value in (".", "..", ".git") or "/" in value or "\\" in value:
        raise argparse.ArgumentTypeError("--worktree 只接受 workspace 下的工作树目录名")
    return value


_REMOTE = r'''
set -euo pipefail
export GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL= GIT_LFS_SKIP_SMUDGE=1
repo=$1
[[ $repo = /* ]] || repo="$HOME/$repo"
dest="${repo%/*}/$2"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$repo"
fail() { printf '%s\n' "$*" >&2; exit 1; }
require_destination() {
    [[ ! -e $dest && ! -L $dest ]] || fail "远端目标已存在：$dest"
}
remove_ref() {
    if git -C "$repo" show-ref --verify --quiet "$1"; then
        git -C "$repo" update-ref -d "$1" "$2"
    fi
}
'''
_REQUIRE_MAIN = r'''
[[ -d $repo/.git ]] && git -C "$repo" rev-parse --verify --quiet HEAD >/dev/null ||
    fail "远端 vLLM-Ascend 主仓不存在或无效：$repo"
'''
_CHECK_UPDATE = r'''
require_linked_target() {
    [[ ! -L $dest && -f $dest/.git ]] || fail "远端目标不是 linked worktree：$dest"
    common=$(at_dest rev-parse --path-format=absolute --git-common-dir)
    [[ $common -ef $repo/.git ]] || fail "远端工作树不属于指定主仓：$dest"
}
update_target() {
    require_linked_target
    current=$(at_dest rev-parse --verify HEAD)
    [[ $current = "$expected" ]] || fail "远端 HEAD 已变化（$expected -> $current），请重新运行 prepare：$dest"
    actual_branch=$(at_dest symbolic-ref --quiet HEAD || :)
    [[ -z $actual_branch || $actual_branch = "$branch" ]] ||
        fail "远端工作树位于不同分支（$actual_branch），未移动该分支：$dest"
    for state in rebase-merge rebase-apply sequencer MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD; do
        [[ ! -e $(at_dest rev-parse --path-format=absolute --git-path "$state") ]] ||
            fail "远端工作树正在执行 Git 操作（$state），未更新：$dest"
    done
    local submodules=dirty
    if [[ $replace = 1 ]]; then submodules=none; fi
    changes=$(GIT_OPTIONAL_LOCKS=0 at_dest status --porcelain --untracked-files=all --ignore-submodules="$submodules")
    [[ -z $changes ]] || fail "远端工作树有未提交或未跟踪的文件，未更新：$dest"
}
at_dest() { git -c "safe.directory=$dest" -C "$dest" "$@"; }
'''
_INSPECT = _REMOTE + _REQUIRE_MAIN + _CHECK_UPDATE + r'''
[[ -e $dest || -L $dest ]] || exit 0
require_linked_target
current=$(at_dest rev-parse --verify HEAD)
printf '%s\n' "$current"
if [[ $current != "$3" ]]; then
    at_dest log -5 --oneline --no-decorate --no-color "$current" --
fi
'''
_RECEIVE = _REMOTE + _REQUIRE_MAIN + _CHECK_UPDATE + r'''
expected=$3 branch=$4 replace=$5
if [[ -n $expected ]]; then update_target; else require_destination; fi
exec git -C "$repo" -c receive.shallowUpdate=true receive-pack .
'''
_UPDATE = _REMOTE + _REQUIRE_MAIN + _CHECK_UPDATE + r'''
commit=$3 branch=$4 ref=$5 expected=$6 replace=$7 non_ff=$8
trap 'remove_ref "$ref" "$commit"' EXIT
update_target
[[ $(git -C "$repo" rev-parse --verify "$ref") = "$commit" ]] || fail '收到的工作树提交与预期不一致'
if [[ $replace = 1 ]]; then
    backup="refs/ai-infra-dev/worktree-backup/${ref##*/}"
    at_dest update-ref "$backup" "$current" ''
    printf '已备份远端旧 HEAD %s → %s\n' "$current" "$backup"
    if [[ -n $actual_branch ]]; then
        at_dest -c submodule.recurse=false checkout --no-overwrite-ignore -B "${actual_branch#refs/heads/}" "$commit"
    else
        at_dest -c submodule.recurse=false checkout --no-overwrite-ignore --detach "$commit"
    fi
    action=覆盖
else
    status=0
    at_dest merge-base --is-ancestor "$current" "$commit" || status=$?
    if [[ $status = 1 ]]; then
        printf '远端 HEAD=%s 不是本机 %s 的祖先（领先、分叉或历史不足），拒绝非快进更新：%s\n' "$current" "$commit" "$dest" >&2
        exit "$non_ff"
    fi
    [[ $status = 0 ]] || exit "$status"
    # 接收端只写临时 ref；由 Git 在目标工作树中快进，更新 HEAD、索引和文件。
    at_dest -c submodule.recurse=false merge --ff-only --no-overwrite-ignore "$commit"
    action=快进
fi
[[ $(at_dest rev-parse --verify HEAD) = "$commit" ]] || fail "更新后 HEAD 与预期不一致：$dest"
printf '已%s %s：%s -> %s\n' "$action" "$dest" "$current" "$commit"
'''
_INSTALL = _REMOTE + r'''
commit=$3 branch=$4 ref=$5 tracked_only=$6
stage= checkout= metadata= new_branch= published=
cleanup() {
    code=$?
    if [[ -n $published && $code != 0 ]]; then
        # 还原暂存路径以清理登记，目标仅由当前进程在下方创建。
        mv -T -- "$dest" "$checkout" || :
        printf '%s/.git\n' "$checkout" > "$metadata/gitdir" || :
    fi
    if [[ -n $checkout && -f $checkout/.git ]]; then
        git -C "$repo" worktree remove --force "$checkout" || :
    fi
    if [[ $code != 0 && -n $new_branch ]]; then
        git -C "$repo" update-ref -d "$new_branch" "$commit" || :
    fi
    if [[ -n $stage ]]; then rm -rf -- "$stage"; fi
    remove_ref "$ref" "$commit"
}
trap cleanup EXIT
''' + _REQUIRE_MAIN + r'''
require_destination
stage=$(mktemp -d -- "${dest%/*}/.worktree-sync.XXXXXXXX")
if [[ $tracked_only = 0 ]]; then
    tar -xf - --no-same-owner --same-permissions -C "$stage"
    [[ -f $stage/complete ]] || fail '工作树数据传输不完整'
fi
require_destination

if [[ -f $stage/index-objects.pack ]]; then
    git -C "$repo" unpack-objects < "$stage/index-objects.pack"
fi
checkout="$stage/tree/$2"
mkdir -- "${checkout%/*}"
options=()
if [[ $tracked_only = 0 ]]; then options+=(--no-checkout); fi
if [[ $branch == HEAD ]]; then
    options+=(--detach -- "$checkout" "$commit")
else
    if tip=$(git -C "$repo" rev-parse --verify --quiet "$branch"); then
        [[ $tip == "$commit" ]] || fail "远端分支已有不同提交：${branch#refs/heads/}"
    else
        git -C "$repo" update-ref "$branch" "$commit" ''
        new_branch=$branch
    fi
    options+=(-- "$checkout" "${branch#refs/heads/}")
fi
git -C "$repo" -c worktree.useRelativePaths=false worktree add "${options[@]}"
[[ $(git -C "$checkout" rev-parse HEAD) == "$commit" ]] || fail '远端分支在同步时发生变化'
metadata=$(git -C "$checkout" rev-parse --absolute-git-dir)
if [[ $tracked_only = 0 ]]; then
    if [[ -f $stage/git/index ]]; then
        mv -- "$stage/git/"* "$metadata/"
    fi
    mv -- "$checkout/.git" "$stage/files/.git"
    rmdir -- "$checkout"
    mv -T -- "$stage/files" "$checkout"
fi
# worktree move 会把并发创建的目录当作父目录。精确重命名后修复 Git 的反向链接。
mv -nT -- "$checkout" "$dest"
[[ ! -e $checkout ]] || fail "远端目标已存在：$dest"
published=1
git -C "$repo" -c worktree.useRelativePaths=false worktree repair -- "$dest"
printf '已同步 %s 到 %s\n' "$commit" "$dest"
'''


def _keep_worktree_file(member: tarfile.TarInfo):
    # 子模块的源码同样传输，但 Git 指针文件只在源主仓有效。
    return None if Path(member.name).name == ".git" else member


def _snapshot_index(source: Path, commit: str, temporary: Path) -> None:
    paths = git(
        source, "rev-parse", "--path-format=absolute", "--git-path", "index", "--shared-index-path", capture=True,
    ).splitlines()
    index = Path(paths[0])
    if not index.is_file():
        return
    metadata = temporary / "git"
    metadata.mkdir()
    for path in (index, *map(Path, paths[1:])):
        shutil.copyfile(path, metadata / path.name)
    entries = subprocess.check_output(
        git_command(source, "ls-files", "--stage", "-z"),
        env={**os.environ, "GIT_INDEX_FILE": str(metadata / "index")},
    )
    tracked = set(subprocess.check_output(git_command(source, "ls-tree", "-r", "--object-only", commit)).splitlines())
    staged = set()
    for entry in entries.split(b"\0")[:-1]:
        mode, oid, _stage = entry.partition(b"\t")[0].split()
        # Gitlink 引用的对象属于子模块，不在主仓对象库中。
        if mode != b"160000" and oid not in tracked:
            staged.add(oid)
    if staged:
        with (temporary / "index-objects.pack").open("wb") as pack:
            subprocess.run(
                git_command(source, "pack-objects", "--stdout"),
                input=b"\n".join(sorted(staged)) + b"\n", stdout=pack, check=True,
            )


def _send_worktree(ssh: list[str], source: Path, snapshot: Path) -> int:
    with subprocess.Popen(ssh, stdin=subprocess.PIPE) as receiver:
        assert receiver.stdin is not None
        try:
            with receiver.stdin as stream, tarfile.open(fileobj=stream, mode="w|") as archive:
                for item in snapshot.iterdir():
                    archive.add(item, arcname=item.name)
                archive.add(source, arcname="files", filter=_keep_worktree_file)
                archive.addfile(tarfile.TarInfo("complete"))
        except BrokenPipeError:
            return receiver.wait() or 1
        return receiver.wait()


def _connect_script(
    host: str, name: str, dependencies: DependencyWhenExecuteOnRemote, remote_main: Path,
    wrap_command: Callable[[list[str]], list[str]] | None, script: str, *args: str,
) -> list[str]:
    arguments = ["bash", "-c", script, "repo-update", str(remote_main), name, *args]
    command = shlex.join(wrap_command(arguments) if wrap_command else arguments)
    transport = remote.ssh_arguments(host, dependencies.prepare_command(host, command, remote.checked_command), tty=False)
    if wrap_command is not None:
        transport[1:1] = ["-oBatchMode=yes", "-oConnectTimeout=8", "-oServerAliveInterval=15", "-oServerAliveCountMax=3"]
    return transport


def _confirm_replacement(source: Path, commit: str, destination: str, remote_log: str) -> bool:
    local_log = git(source, "log", "-5", "--oneline", "--no-decorate", "--no-color", commit, "--", capture=True)
    print(f"本机 {source} 最近 5 条提交\n{local_log}", flush=True)
    print(f"远端 {destination} 最近 5 条提交\n{remote_log.rstrip()}", flush=True)
    if sys.stdin.isatty():
        try:
            answer = input("用本机已提交的源码覆盖远端工作树？[y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() in ("y", "yes"):
            return True
    print(f"已取消覆盖 {destination}", flush=True)
    return False


def _sync_host(
    connect: Callable[..., list[str]], source: Path, snapshot: Path | None, commit: str, branch: str,
    *, remote_main: Path, expected_remote: str | None = None, replace: bool = False,
) -> int:
    ref = f"refs/ai-infra-dev/worktree-sync/{uuid4().hex}"

    replace_arg = "1" if replace else "0"
    *transport, target, receiver = connect(_RECEIVE, expected_remote or "", branch, replace_arg)
    env = {**os.environ, "GIT_SSH_COMMAND": shlex.join(transport), "GIT_SSH_VARIANT": "ssh", "GIT_NO_LAZY_FETCH": "1"}
    destination = remote_main.with_name(source.name)
    shown = str(destination) if destination.is_absolute() else f"~/{destination}"
    print(f"同步 {source} -> {target}:{shown}", flush=True)
    complete = False
    try:
        tags = "--no-follow-tags" if replace else "--follow-tags"
        result = subprocess.run(git_command(
            source, "push", "--atomic", "--no-verify", tags, "--recurse-submodules=no",
            f"--receive-pack={receiver}", "--",
            f"{target}:{remote_main.as_posix()}", f"{commit}:{ref}",
        ), env=env, check=False)
        if result.returncode:
            return result.returncode
        if expected_remote is not None:
            command = connect(_UPDATE, commit, branch, ref, expected_remote, replace_arg, str(NON_FAST_FORWARD))
            status = subprocess.run(command, stdin=subprocess.DEVNULL, check=False).returncode
        else:
            install = connect(_INSTALL, commit, branch, ref, "1" if snapshot is None else "0")
            status = (subprocess.run(install, stdin=subprocess.DEVNULL, check=False).returncode
                      if snapshot is None else _send_worktree(install, source, snapshot))
        complete = status == 0
        return status
    finally:
        if not complete:
            subprocess.run(connect(_REMOTE + 'remove_ref "$3" "$4"', ref, commit), check=False)


def sync_worktree(
    code_dir: Path, name: str, hosts: list[str], dependencies: DependencyWhenExecuteOnRemote,
    *, remote_main: Path = ASCEND.path, wrap_command: Callable[[list[str]], list[str]] | None = None,
    tracked_only: bool = False, expected_remote: str | None = None,
    replacement_commit: str | None = None, force: bool = False,
) -> int:
    main = code_dir / ASCEND.path.relative_to(AI_INFRA_DEV.path / "code")
    source = main.with_name(name)
    if not (main / ".git").is_dir() or source.is_symlink() or not (source / ".git").is_file():
        raise ValueError(f"--worktree 必须指定 {main.parent} 下的 vLLM-Ascend linked worktree：{name}")
    common = git(source, "rev-parse", "--path-format=absolute", "--git-common-dir", capture=True)
    if not (main / ".git").samefile(common):
        raise ValueError(f"{source} 不是 {main} 的 worktree")
    commit = git(source, "rev-parse", "--verify", "HEAD", capture=True)
    if replacement_commit is not None and commit != replacement_commit:
        raise ValueError(f"本机工作树 HEAD 已变化（预期 {replacement_commit}，实际 {commit}）；请重新检查差异")
    branch = git(source, "rev-parse", "--symbolic-full-name", "HEAD", capture=True)
    destination = remote_main.with_name(name)
    shown = str(destination) if destination.is_absolute() else f"~/{destination}"
    with ExitStack() as stack:
        snapshot = None
        for host in dict.fromkeys(hosts):
            connect = partial(_connect_script, host, name, dependencies, remote_main, wrap_command)
            remote_head = expected_remote
            replace = replacement_commit is not None
            if force:
                result = subprocess.run(
                    connect(_INSPECT, commit), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, check=False,
                )
                if result.returncode:
                    return result.returncode
                inspected_head, _, remote_log = result.stdout.partition("\n")
                if inspected_head == commit:
                    print(f"远端 {host}:{shown} 的 HEAD 已与本机一致（{commit}）", flush=True)
                    continue
                if inspected_head:
                    if not _confirm_replacement(source, commit, f"{host}:{shown}", remote_log):
                        return 1
                    current = git(source, "rev-parse", "--verify", "HEAD", capture=True)
                    if current != commit:
                        raise ValueError(f"本机工作树 HEAD 已变化（预期 {commit}，实际 {current}）；请重新检查差异")
                    remote_head, replace = inspected_head, True

            if not tracked_only and not replace and snapshot is None:
                directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="worktree-sync-"))
                snapshot = Path(directory)
                _snapshot_index(source, commit, snapshot)
            if status := _sync_host(
                connect, source, None if replace else snapshot, commit, branch,
                remote_main=remote_main, expected_remote=remote_head, replace=replace,
            ):
                return status
    return 0
