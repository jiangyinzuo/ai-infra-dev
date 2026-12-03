"""Converge SELinux labels for SSH login keys on the managed account's home."""

import errno
from pathlib import Path
import os
import re
import shutil
import stat
import subprocess
import sys


SELINUX_ENFORCE = Path("/sys/fs/selinux/enforce")
SSH_TYPE = "ssh_home_t"


def _type_of(context):
    fields = context.split(":", 3)
    return fields[2] if len(fields) >= 3 else None


def _current_type(path):
    try:
        context = os.getxattr(path, "security.selinux", follow_symlinks=False)
    except OSError as exc:
        if exc.errno == errno.ENODATA:
            return None
        raise
    return _type_of(context.decode())


def _tool(name):
    executable = shutil.which(name)
    if executable is None:
        raise ValueError(f"SELinux 已启用，需要安装 {name}")
    return executable


def _needs_rule(matchpathcon, paths):
    for path, mode, _ in paths:
        result = subprocess.run(
            [matchpathcon, "-N", "-n", "-m", mode, str(path)],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        if _type_of(result.stdout.strip()) != SSH_TYPE:
            return True
    return False


def _ensure_ssh_labels(home, *, check):
    if not SELINUX_ENFORCE.exists():
        return False

    home = Path(home)
    if not home.is_absolute():
        raise ValueError(f"home 必须为绝对路径：{home}")
    ssh_dir = home.resolve() / ".ssh"
    if ssh_dir.parent == Path("/"):
        raise ValueError("不能将 / 用作托管账户的 home")
    paths = (
        (ssh_dir, "dir", stat.S_ISDIR),
        (ssh_dir / "authorized_keys", "file", stat.S_ISREG),
    )
    relabel = []
    for path, mode, is_expected_kind in paths:
        try:
            info = path.lstat()
        except FileNotFoundError:
            if not check:
                raise
            relabel.append(path)
            continue
        if not is_expected_kind(info.st_mode):
            raise ValueError(f"不能设置 SELinux 标签：{path} 不是实际的 {mode}")
        if _current_type(path) != SSH_TYPE:
            relabel.append(path)

    matchpathcon = _tool("matchpathcon")
    needs_rule = _needs_rule(matchpathcon, paths)
    semanage = _tool("semanage") if needs_rule else None
    restorecon = _tool("restorecon") if relabel else None
    if check:
        return needs_rule or bool(relabel)

    if needs_rule:
        # file_contexts entries are whitespace-delimited regular expressions.
        prefix = re.sub(
            r"\\([ \t\n\r\v\f])", lambda m: f"\\x{ord(m[1]):02x}", re.escape(str(ssh_dir))
        )
        rule = prefix + "(/authorized_keys)?"
        subprocess.run(
            [semanage, "fcontext", "-a", "-t", SSH_TYPE, rule],
            check=True,
            stdout=sys.stderr,
        )
        if _needs_rule(matchpathcon, paths):
            raise ValueError(f"SELinux 策略未为 {ssh_dir} 和 authorized_keys 匹配 {SSH_TYPE}")
    if relabel:
        subprocess.run([restorecon, "--", *map(str, relabel)], check=True, stdout=sys.stderr)
        for path in relabel:
            if _current_type(path) != SSH_TYPE:
                raise ValueError(f"{path} 的 SELinux 标签未更新为 {SSH_TYPE}")
    return needs_rule or bool(relabel)


if __name__ == "__main__":
    try:
        changed = _ensure_ssh_labels(sys.stdin.read(), check=sys.argv[1] == "--check")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
    print("changed" if changed else "ok")
