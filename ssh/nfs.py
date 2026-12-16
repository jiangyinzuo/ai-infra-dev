#!/usr/bin/env python3
"""检查 NFS 共享，或按宿主机现有的 fstab 配置恢复挂载。"""

import argparse
import json
import mmap
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import time

MIB = 1024 * 1024


def find_mount(path, *, fstab=False):
    # -M 只匹配挂载点。-T 在共享盘掉线后仍可能返回父目录所在的本地文件系统。
    cmd = ["findmnt", "-J", "-l", "-M", str(path), "-o", "TARGET,SOURCE,FSTYPE"]
    if fstab:
        # Docker 容器通常没有 fstab，仍需检查其挂载命名空间内的实际共享。
        if not Path("/etc/fstab").exists():
            return None
        cmd.append("--fstab")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 1 and not result.stderr.strip():
        return None
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "findmnt 查询失败")
    entries = json.loads(result.stdout)["filesystems"]
    if len(entries) != 1 or entries[0]["target"] != str(path):
        raise ValueError(f"{path} 的挂载记录不唯一或路径不匹配")
    record = entries[0]
    if record["fstype"] not in ("nfs", "nfs4"):
        raise ValueError(f"{path} 的文件系统是 {record['fstype']}，需要 NFS")
    return record["source"]


def start_mount(path, source):
    if not source:
        raise ValueError(f"/etc/fstab 未配置 {path} 的 NFS 共享")
    if path.resolve(strict=True) != path or not path.is_dir() or any(path.iterdir()):
        raise ValueError(
            f"需要空的挂载目录，且路径不能包含符号链接或 ..，未挂载 {path}"
        )
    unit = subprocess.check_output(
        ["systemd-escape", "--path", "--suffix=mount", "--", str(path)], text=True
    ).strip()
    what = subprocess.check_output(
        ["systemctl", "show", "--value", "-p", "What", unit], text=True
    ).strip()
    if what != source:
        raise ValueError(f"{unit} 的挂载源 {what!r} 与 fstab 的 {source} 不一致")
    print(f"启动 {unit}，挂载 {source} 到 {path}")
    if subprocess.run(["sudo", "-n", "systemctl", "start", unit]).returncode:
        raise RuntimeError(f"挂载失败，可在宿主机查看 journalctl -b -u {unit}")


def speed_test(root, sample, read_mib, buffered):
    path = (root / sample).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"测速路径必须位于当前 NFS 共享 {root} 内")
    if path.is_dir():
        files = sorted(path.glob("*.safetensors"))
        if not files:
            raise ValueError(f"{path} 下没有 .safetensors 分片，请指定文件")
        path = files[0].resolve(strict=True)
    info = path.stat()
    if not path.is_relative_to(root) or info.st_dev != root.stat().st_dev:
        raise ValueError(f"测速文件必须位于当前 NFS 共享 {root} 内")
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError(f"需要非空的普通文件，收到 {path}")

    limit = min(read_mib * MIB, info.st_size)
    mode = "缓冲读取，可能命中客户端缓存" if buffered else "O_DIRECT"
    print(f"单线程顺序读取 {path}（{mode}）")
    flags = os.O_RDONLY if buffered else os.O_RDONLY | os.O_DIRECT
    # 匿名 mmap 提供按页对齐的缓冲区，不写共享盘，也不清除其他任务的缓存。
    with mmap.mmap(-1, MIB) as block:
        total = 0
        start = time.perf_counter()
        fd = os.open(path, flags)
        try:
            while total < limit:
                with memoryview(block)[: limit - total] as chunk:
                    n = os.readv(fd, [chunk])
                if not n:
                    raise OSError(f"文件提前结束，已读 {total} 字节")
                if not total:
                    first = time.perf_counter() - start
                    first_size = n
                total += n
            elapsed = time.perf_counter() - start
        finally:
            os.close(fd)
    print(f"打开并读取首块 {first_size / 1024:.2f} KiB 耗时 {first * 1000:.2f} ms")
    size = f"{total / MIB:.2f} MiB" if total >= MIB else f"{total} B"
    print(f"读取 {size} 用时 {elapsed:.3f} s，平均 {total / MIB / elapsed:.2f} MiB/s")


def probe(action, mount_point, *, speed=None, read_mib=256, buffered=False):
    root = Path(mount_point)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("挂载点必须是无 .. 的绝对路径")
    expected = find_mount(root, fstab=True)
    current = find_mount(root)
    print(f"{root}  fstab {expected or '未配置'}  实际 {current or '未挂载'}")
    if action == "mount" and not current:
        start_mount(root, expected)
        current = find_mount(root)
    if not current:
        raise RuntimeError(f"{root} 未挂载")
    if expected and expected != current:
        raise RuntimeError(f"{root} 挂载源与 fstab 不一致，已保留现有挂载")
    with os.scandir(root) as entries:
        next(entries, None)
    print(f"已确认 {current} 挂载到 {root}，目录可读")
    if speed:
        speed_test(root, speed, read_mib, buffered)


def run_probe(host, container, options):
    from ssh_common.remote import is_remote_host, ssh_arguments

    # 把相同的标准库检查程序送到目标端，权重数据不会经 SSH 传回控制端。
    seconds = 120 if options["action"] == "mount" else 60
    cmd = [
        "timeout",
        "-k",
        "5",
        str(seconds),
        "python3",
        "-IBu",
        "-",
        "--probe",
        json.dumps(options),
    ]
    if container:
        cmd = ["docker", "exec", "-i", "--", container, *cmd]
    if is_remote_host(host):
        cmd = ssh_arguments(host, shlex.join(cmd), tty=False)
        cmd[1:1] = ["-oBatchMode=yes", "-oConnectTimeout=10"]
    print(f"【{host}{'/' + container if container else ''}】", flush=True)
    try:
        result = subprocess.run(
            cmd, input=Path(__file__).read_bytes(), timeout=seconds + 20
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("等待目标端响应超时，请用 check 复核状态") from None
    if result.returncode in (124, 137):
        raise RuntimeError(f"操作超过 {seconds} 秒，请检查 NFS 连接并用 check 复核状态")
    return result.returncode


def main():
    from ssh_common.arguments import positive_int
    from ssh_common.remote import add_host_argument

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("check", help="检查实际挂载、目录可读性，可选只读测速")
    mount = commands.add_parser("mount", help="按宿主机 fstab 恢复指定挂载并复查")
    for command in (check, mount):
        add_host_argument(command, multiple=True)
        command.add_argument(
            "--mount-point", default="/mnt/share", help="挂载点，默认 /mnt/share"
        )
    check.add_argument("--container", help="在运行中的 Docker 容器内检查")
    check.add_argument(
        "--speed-test",
        dest="speed",
        metavar="PATH",
        help="读取文件或模型目录中的第一个 safetensors 分片",
    )
    check.add_argument(
        "--read-mib", type=positive_int, help="最多读取的 MiB 数，默认 256"
    )
    check.add_argument(
        "--buffered", action="store_true", help="使用普通缓冲读取，默认 O_DIRECT"
    )
    options = vars(parser.parse_args())
    hosts = options.pop("host") or ["localhost"]
    container = options.pop("container", None)
    if options["action"] == "check":
        if not options["speed"] and (options["read_mib"] or options["buffered"]):
            parser.error("--read-mib 和 --buffered 需搭配 --speed-test")
        options["read_mib"] = options["read_mib"] or 256
    failed = False
    for host in dict.fromkeys(hosts):
        try:
            if run_probe(host, container, options):
                failed = True
        except (OSError, RuntimeError) as exc:
            print(f"{host} 检查失败，{exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--probe"]:
            probe(**json.loads(sys.argv[2]))
        else:
            sys.exit(main())
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"NFS 操作失败，{exc}")
