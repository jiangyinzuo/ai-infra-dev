"""Send a committed vLLM-Ascend checkout over SSH without a remote upstream."""

from pathlib import Path
import shlex
import subprocess
import tempfile

from ssh_common.remote import ssh_arguments


_RESTORE = """
set -eu
parent="$HOME/vllm-ascend-worktrees"
dest="$parent/$1"
commit=$2
occupied() {
    printf 'error: destination already exists: %s\\n' "$dest" >&2
    exit 1
}
if [ -e "$dest" ] || [ -L "$dest" ]; then occupied; fi

mkdir -p -- "$parent"
stage=$(mktemp -d -- "$parent/.upload.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cat > "$stage/source.bundle"
git init -q "$stage/checkout"
git -C "$stage/checkout" fetch -q --tags -- "$stage/source.bundle" HEAD
if [ "$(git -C "$stage/checkout" rev-parse --verify FETCH_HEAD)" != "$commit" ]; then
    printf 'error: bundle HEAD does not match %s\\n' "$commit" >&2
    exit 1
fi
git -C "$stage/checkout" checkout -q --detach "$commit"

# Stage on the same filesystem and do not replace a concurrent upload.
mv -nT -- "$stage/checkout" "$dest"
if [ -d "$stage/checkout" ]; then occupied; fi
printf 'checkout %s: %s\\n' "$commit" "$dest"
"""


def _git(worktree: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(worktree), *args], text=True
    ).rstrip("\n")


def upload(path: Path, hosts: list[str]) -> int:
    worktree = path.expanduser().resolve()
    if not (worktree / "vllm_ascend/__init__.py").is_file() or Path(
        _git(worktree, "rev-parse", "--show-toplevel")
    ).resolve() != worktree:
        raise ValueError(f"--worktree 必须指定 vllm-ascend Git 工作树根目录：{worktree}")
    if _git(worktree, "status", "--porcelain", "--untracked-files=normal", "--ignore-submodules=none"):
        raise ValueError(f"工作树有未提交或未跟踪的文件，请先提交或移出：{worktree}")
    if _git(worktree, "rev-parse", "--is-shallow-repository") == "true":
        raise ValueError(f"离线 bundle 需要完整历史，请先补全浅克隆：{worktree}")

    commit = _git(worktree, "rev-parse", "--verify", "HEAD")
    tags = _git(worktree, "for-each-ref", f"--merged={commit}", "--format=%(refname)", "refs/tags")
    destination = f"{worktree.name}-{commit[:12]}"
    command = shlex.join(["bash", "-c", _RESTORE, "upload-worktree", destination, commit])
    with tempfile.TemporaryFile() as bundle:
        subprocess.run(
            ["git", "-C", str(worktree), "bundle", "create", "-", "--stdin"],
            input="HEAD\n" + (tags + "\n" if tags else ""),
            text=True,
            stdout=bundle,
            check=True,
        )
        for host in dict.fromkeys(hosts):
            print(f"上传 {commit} -> {host}:~/vllm-ascend-worktrees/{destination}", flush=True)
            bundle.seek(0)
            result = subprocess.run(ssh_arguments(host, command, tty=False), stdin=bundle, check=False)
            if result.returncode:
                return result.returncode
    return 0
