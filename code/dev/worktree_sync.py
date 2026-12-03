"""通过 SSH 同步工作树文件与暂存区，复用远端 vLLM-Ascend 主仓。"""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from uuid import uuid4

from pyscript_common.dependency import DependencyWhenExecuteOnRemote
from ssh_common import remote
from ssh_common.git_command import git, git_command
from ssh_common.git_repositories import ASCEND, AI_INFRA_DEV


_REMOTE = r'''
set -euo pipefail
export GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
repo="$HOME/$1" dest="$HOME/${1%/*}/$2"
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
require_destination
'''
_RECEIVE = _REMOTE + _REQUIRE_MAIN + 'exec git -C "$repo" -c receive.shallowUpdate=true receive-pack .'
_INSTALL = _REMOTE + r'''
commit=$3 branch=$4 ref=$5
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
stage=$(mktemp -d -- "${dest%/*}/.worktree-sync.XXXXXXXX")
tar -xf - --no-same-owner --same-permissions -C "$stage"
[[ -f $stage/complete ]] || fail '工作树数据传输不完整'
require_destination

if [[ -f $stage/index-objects.pack ]]; then
    git -C "$repo" unpack-objects < "$stage/index-objects.pack"
fi
checkout="$stage/tree/$2"
mkdir -- "${checkout%/*}"
options=(--no-checkout)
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
if [[ -f $stage/git/index ]]; then
    mv -- "$stage/git/"* "$metadata/"
fi
mv -- "$checkout/.git" "$stage/files/.git"
rmdir -- "$checkout"
mv -T -- "$stage/files" "$checkout"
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


def _sync_host(
    host: str, source: Path, snapshot: Path, commit: str, branch: str,
    dependencies: DependencyWhenExecuteOnRemote,
) -> int:
    ref = f"refs/ai-infra-dev/worktree-sync/{uuid4().hex}"

    def connect(script: str, *args: str) -> list[str]:
        command = shlex.join(["bash", "-c", script, "repo-update", str(ASCEND.path), source.name, *args])
        return remote.ssh_arguments(host, dependencies.prepare_command(host, command, remote.checked_command), tty=False)

    *transport, target, receiver = connect(_RECEIVE)
    env = {**os.environ, "GIT_SSH_COMMAND": shlex.join(transport), "GIT_SSH_VARIANT": "ssh", "GIT_NO_LAZY_FETCH": "1"}
    print(f"同步 {source} -> {target}:~/{ASCEND.path.parent}/{source.name}", flush=True)
    complete = False
    try:
        result = subprocess.run(git_command(
            source, "push", "--atomic", "--no-verify", "--follow-tags", "--recurse-submodules=no",
            f"--receive-pack={receiver}", "--",
            f"{target}:{ASCEND.path.as_posix()}", f"{commit}:{ref}",
        ), env=env, check=False)
        if result.returncode:
            return result.returncode
        status = _send_worktree(connect(_INSTALL, commit, branch, ref), source, snapshot)
        complete = status == 0
        return status
    finally:
        if not complete:
            subprocess.run(connect(_REMOTE + 'remove_ref "$3" "$4"', ref, commit), check=False)


def sync_worktree(
    code_dir: Path, name: str, hosts: list[str], dependencies: DependencyWhenExecuteOnRemote,
) -> int:
    main = code_dir / ASCEND.path.relative_to(AI_INFRA_DEV.path / "code")
    source = main.with_name(name)
    if not (main / ".git").is_dir() or source.is_symlink() or not (source / ".git").is_file():
        raise ValueError(f"--worktree 必须指定 {main.parent} 下的 vLLM-Ascend linked worktree：{name}")
    common = git(source, "rev-parse", "--path-format=absolute", "--git-common-dir", capture=True)
    if not (main / ".git").samefile(common):
        raise ValueError(f"{source} 不是 {main} 的 worktree")
    commit = git(source, "rev-parse", "--verify", "HEAD", capture=True)
    branch = git(source, "rev-parse", "--symbolic-full-name", "HEAD", capture=True)
    with tempfile.TemporaryDirectory(prefix="worktree-sync-") as directory:
        snapshot = Path(directory)
        _snapshot_index(source, commit, snapshot)
        for host in dict.fromkeys(hosts):
            if status := _sync_host(host, source, snapshot, commit, branch, dependencies):
                return status
    return 0
