"""Install only the pinned bindfs binary on an Ascend host."""

import shlex
import subprocess

from ssh_common.remote import is_remote_host, ssh_arguments

from .binaries_download import Downloader, Display, _BINDFS_SHA256
from .paths import PLATFORM_DIR

_INSTALL = r'''
set -euo pipefail
case $(uname -m) in aarch64|arm64) ;; *) echo 'bindfs 仅支持 ARM64 目标' >&2; exit 1 ;; esac
dir="$HOME/.local/bin"
target="$dir/bindfs"
mkdir -p -- "$dir"
tmp=$(mktemp -- "$dir/.bindfs.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat > "$tmp"
if ! printf '%s  %s\n' "$1" "$tmp" | sha256sum -c --status; then
    printf 'bindfs 传输不完整或 SHA-256 不匹配\n' >&2
    exit 1
fi
chmod 755 -- "$tmp"
if ! ln -T -- "$tmp" "$target" 2>/dev/null; then
    if [[ -L $target || ! -x $target ]] || ! cmp -s -- "$target" "$tmp"; then
        printf '已有不同的 bindfs，未覆盖：%s\n' "$target" >&2
        exit 1
    fi
fi
printf 'bindfs 已就绪：%s\n' "$target"
'''


def install(args) -> int:
    """Verify the local release and stream it without a remote internet dependency."""
    if not is_remote_host(args.host):
        raise ValueError("install-bindfs 需要指定远程 --host")
    path = Downloader(PLATFORM_DIR, Display(["bindfs"]))._bindfs()
    script = shlex.join(["bash", "-c", _INSTALL, "install-bindfs", _BINDFS_SHA256])
    with (PLATFORM_DIR / path).open("rb") as source:
        return subprocess.run(ssh_arguments(args.host, script, tty=False), stdin=source, check=False).returncode
