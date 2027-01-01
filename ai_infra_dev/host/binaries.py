"""Download and install pinned ARM64 runtime binaries (bindfs, socat)."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
from typing import Optional

from ai_infra_dev.common.config import ARM64_TOOL_PLATFORM, devtools_data_root
from ai_infra_dev.common.remote import add_host_argument, is_remote_host, ssh_arguments

PLATFORM_DIR = devtools_data_root() / ARM64_TOOL_PLATFORM


@dataclass(frozen=True)
class BinarySpec:
    name: str
    url: str
    sha256: str
    remote_dir: str
    file_mode: str
    dir_mode: str
    overwrite: bool


BINARIES = {
    "bindfs": BinarySpec(
        name="bindfs",
        url="https://github.com/jiangyinzuo/ai-infra-dev/releases/download/0.0.1/bindfs",
        sha256="f74c4127450ab32629759cf56d61cddd900795032f73b951b7db59aa24e49f9c",
        remote_dir=".local/bin",
        file_mode="755",
        dir_mode="",
        overwrite=False,
    ),
    "socat": BinarySpec(
        name="socat",
        url=(
            "https://github.com/ernw/static-toolbox/releases/download/"
            + "socat-v1.7.4.4/socat-1.7.4.4-aarch64"
        ),
        sha256="758f023d9a27ae3b7f5f633ef41bed65b812af0dd86b4afede37925e405ddc3d",
        remote_dir=".ssh",
        file_mode="700",
        dir_mode="700",
        overwrite=True,
    ),
}

_INSTALL_SCRIPT = r"""
set -euo pipefail
name=$1 expected=$2 rel_dir=$3 file_mode=$4 dir_mode=$5 overwrite=$6
case $(uname -m) in aarch64|arm64) ;; *) printf '%s 仅支持 ARM64 目标\n' "$name" >&2; exit 1 ;; esac
dir="$HOME/$rel_dir"
target="$dir/$name"
mkdir -p -- "$dir"
if [[ -n $dir_mode ]]; then chmod "$dir_mode" -- "$dir"; fi
tmp=$(mktemp -- "$dir/.$name.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat > "$tmp"
if ! printf '%s  %s\n' "$expected" "$tmp" | sha256sum -c --status; then
    printf '%s 传输不完整或 SHA-256 不匹配\n' "$name" >&2
    exit 1
fi
chmod "$file_mode" -- "$tmp"
if [[ $overwrite == 1 ]]; then
    mv -fT -- "$tmp" "$target"
elif ! ln -T -- "$tmp" "$target" 2>/dev/null; then
    if [[ -L $target || ! -x $target ]] || ! cmp -s -- "$target" "$tmp"; then
        printf '已有不同的 %s，未覆盖：%s\n' "$name" "$target" >&2
        exit 1
    fi
fi
printf '%s 已就绪：%s\n' "$name" "$target"
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_binary(name: str, directory: Optional[Path] = None) -> Path:
    """Ensure the pinned ARM64 binary exists locally and matches its SHA-256."""
    spec = BINARIES.get(name)
    if spec is None:
        raise ValueError(f"unsupported binary: {name}")
    cache = Path(directory) if directory is not None else PLATFORM_DIR
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / spec.name
    if path.is_file() and sha256_file(path) == spec.sha256:
        path.chmod(0o755)
        print(f"[{spec.name}] skip (sha256 matches)", flush=True)
        return path
    if not shutil.which("curl"):
        raise RuntimeError("curl is required")
    print(f"[{spec.name}] download {spec.url}", flush=True)
    fd, tmp_name = tempfile.mkstemp(prefix=spec.name + ".tmp.", dir=cache)
    os.close(fd)
    temporary = Path(tmp_name)
    try:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "10",
                "--max-time",
                "300",
                "--output",
                str(temporary),
                spec.url,
            ],
            check=True,
        )
        if sha256_file(temporary) != spec.sha256:
            raise ValueError(f"SHA-256 mismatch: {spec.name}")
        temporary.chmod(0o755)
        temporary.replace(path)
        print(f"[{spec.name}] saved (sha256 verified)", flush=True)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def download_all(directory: Optional[Path] = None) -> int:
    for name in BINARIES:
        download_binary(name, directory)
    return 0


def install(host: str, name: str) -> int:
    """Verify the local pinned binary and stream it over SSH without remote internet."""
    spec = BINARIES.get(name)
    if spec is None:
        raise ValueError(f"unsupported binary: {name}")
    if not is_remote_host(host):
        raise ValueError(f"install-{name} 需要指定远程 --host")
    path = download_binary(name)
    script = shlex.join(
        [
            "bash",
            "-c",
            _INSTALL_SCRIPT,
            f"install-{name}",
            spec.name,
            spec.sha256,
            spec.remote_dir,
            spec.file_mode,
            spec.dir_mode,
            "1" if spec.overwrite else "0",
        ]
    )
    with path.open("rb") as source:
        return subprocess.run(
            ssh_arguments(host, script, tty=False), stdin=source, check=False
        ).returncode


def register(subparsers):
    parser = subparsers.add_parser("binaries", help=__doc__)
    actions = parser.add_subparsers(dest="binaries_action", required=True)

    download = actions.add_parser(
        "download", help="下载并校验本机 ARM64 运行期二进制（bindfs、socat）"
    )
    download.set_defaults(handler=lambda _args: download_all())

    bindfs = actions.add_parser(
        "install-bindfs",
        help="从本机同步已校验的 bindfs 到远端 ~/.local/bin/bindfs，不覆盖现有不同文件",
    )
    add_host_argument(bindfs, required=True)
    bindfs.set_defaults(handler=lambda args: install(args.host, "bindfs"))

    socat = actions.add_parser(
        "install-socat", help="从本机同步已校验的 socat 到远端 ~/.ssh/socat"
    )
    add_host_argument(socat, required=True)
    socat.set_defaults(handler=lambda args: install(args.host, "socat"))
