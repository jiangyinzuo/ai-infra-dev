"""下载、列出 NPU 容器镜像，从 WSL 上传归档并导入 Docker。"""

from pathlib import Path
import subprocess

import re
import json
import shlex
import shutil
from ai_infra_dev.common.completers import image_archives
from ai_infra_dev.common.config import NPU_PLATFORMS, REMOTE_DEVTOOLS_DATA_DIR, REMOTE_USER
from ai_infra_dev.common.remote import (
    SCRIPTS_DIR,
    add_host_argument,
    checked_command,
    devtools_ssh_arguments,
    is_wsl,
    is_remote_host,
    ssh_arguments,
)
from ai_infra_dev.common.images import query_images
from ai_infra_dev.common.machine_probe import npu_platform
from ai_infra_dev.common.nightly_images import (
    DEFAULT_BRANCH,
    NIGHTLY_VARIANTS,
    image_for_host,
    latest_nightly_builds,
)
from ai_infra_dev.common.transfer import rsync_command


def _remote_path(path: str) -> str:
    """只在远端展开开头的 ~，其他字符按字面引用。"""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def register(subparsers):
    parser = subparsers.add_parser("images", help="下载、列出镜像与归档上传")
    actions = parser.add_subparsers(dest="images_action", required=True)
    fetcher = actions.add_parser(
        "download", help="探测目标 NPU 平台并拉取最新 openEuler 日构建镜像"
    )
    add_host_argument(fetcher)
    fetcher.set_defaults(handler=execute)
    uploader = actions.add_parser("upload", help="从 WSL 上传镜像归档并导入 Docker")
    add_host_argument(uploader, required=True)
    uploader.add_argument(
        "--archive", required=True, type=Path, help="WSL 本地归档路径"
    ).completer = image_archives
    uploader.set_defaults(handler=upload)
    listing = actions.add_parser(
        "ls",
        help="列出宿主机上受支持的 vllm-ascend 镜像",
    )
    add_host_argument(listing)
    listing.set_defaults(handler=list_images)
    nightly = actions.add_parser(
        "nightly",
        help="输出最新日构建的源码 commit 及 SWR、Harbor 的 docker pull 命令",
    )
    nightly.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出镜像地址、摘要及对应的 vllm-ascend 源码 commit",
    )
    nightly.set_defaults(handler=print_nightly_commands, no_hints=True)


def detect_platform(host=None):
    if is_remote_host(host):
        probe = shlex.join(
            [
                "python3",
                "-c",
                "import json; from ai_infra_dev.common.machine_probe import npu_platform; "
                + "print(json.dumps(npu_platform()))",
            ]
        )
        command = 'cd "$HOME/ai-infra-dev" && ' + probe
        result = subprocess.run(
            ssh_arguments(host, checked_command(host, command), tty=False),
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        report = json.loads(result.stdout)
    else:
        report = npu_platform()
    platform = report.get("platform")
    if platform in NPU_PLATFORMS:
        return platform
    details = "; ".join(report.get("errors", []))
    if report.get("status") == "failed":
        raise RuntimeError(f"服务器 NPU 平台探测失败：{details}")
    message = "无法识别服务器 NPU 平台，支持的平台为 a2、a3、a5"
    if details:
        message += "：" + details
    raise RuntimeError(message)


def execute(args):
    if is_wsl() and not args.host:
        raise ValueError("WSL 必须指定 --host（本地使用 localhost）")
    platform = detect_platform(args.host)
    print(f"检测到 NPU 平台：{platform}", flush=True)
    variant = (platform, "openeuler")
    build = latest_nightly_builds((variant,))[variant]
    if build.source_commits is not None:
        print(
            f"vllm-ascend commit：{build.source_commits.format_summary()}",
            flush=True,
        )
    source = image_for_host(build.swr_image, args.host or "localhost")
    pull = ["docker", "pull", source]
    command = shlex.join(pull)
    print(command, flush=True)
    if is_remote_host(args.host):
        pull = ssh_arguments(args.host, checked_command(args.host, command), tty=False)
    subprocess.run(pull, check=True)
    print("镜像已就绪：" + source, flush=True)
    return 0


def image_from_archive(filename):
    quay = re.fullmatch(
        r"((?:nightly-|v\d|qwen)[A-Za-z0-9_.-]*?)(?:-(\d{8}))?\.tar\.gz", filename
    )
    if quay:
        return (
            "quay.io/ascend/vllm-ascend:"
            + quay[1]
            + ("-" + quay[2] if quay[2] and quay[1].startswith("nightly-") else "")
        )
    match = re.fullmatch(
        r"vllm-ascend[:_]([A-Za-z0-9_][A-Za-z0-9_.-]{0,127})\.tar\.gz", filename
    )
    if not match:
        raise ValueError(
            "归档名应为 vllm-ascend:TAG.tar.gz、vllm-ascend_TAG.tar.gz 或 Quay 的 nightly-/v版本/qwen 开头的 TAG[-YYYYMMDD].tar.gz"
        )
    return "vllm-ascend:" + match[1]


def remote_load(host, image):
    args = [REMOTE_DEVTOOLS_DATA_DIR + "/containers", image]
    with subprocess.Popen(
        devtools_ssh_arguments(host, "ai_infra_dev/host/image_store.py", args, tty=False),
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        status = None
        for line in process.stdout:
            event = json.loads(line)
            if "command" in event:
                print(event["command"], flush=True)
            else:
                status = event["status"]
        returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, process.args)
        if status is None:
            raise RuntimeError("远端未返回镜像状态")
        return status


def upload(args):
    if not is_wsl() or not is_remote_host(args.host):
        raise ValueError("images upload 必须从 WSL 指定远端 --host")
    archive = args.archive.expanduser().absolute()
    image = image_from_archive(archive.name)
    status = remote_load(args.host, image)
    if status != "missing":
        if status == "image":
            print(f"{image}: 镜像已存在，跳过上传和导入", flush=True)
        return 0
    if not archive.is_file():
        raise ValueError("镜像归档不存在：" + str(archive))
    if not shutil.which("rsync"):
        raise ValueError("请先安装 rsync")
    destination = REMOTE_DEVTOOLS_DATA_DIR + "/containers/"
    # --protect-args sends ~ literally; anchor relative destinations at remote HOME.
    transfer_destination = (
        destination[2:] if destination.startswith("~/") else destination
    )
    remote = 'cd "$HOME" && mkdir -p -- ' + _remote_path(destination) + " && exec rsync"
    result = subprocess.run(
        rsync_command(
            args.host,
            SCRIPTS_DIR / "ssh2",
            remote,
            [
                "-rt",
                "--partial",
                "--partial-dir=.rsync-partial",
                "--protect-args",
                "--info=progress2",
            ],
        )
        + [
            "--",
            str(archive),
            f"{REMOTE_USER}@{args.host}:{transfer_destination}",
        ],
        check=False,
    )
    if result.returncode:
        return result.returncode
    if remote_load(args.host, image) == "missing":
        raise RuntimeError("上传后未找到远端归档")
    print("镜像已就绪：" + image, flush=True)
    return 0


def list_images(args):
    if is_wsl() and not is_remote_host(args.host):
        raise ValueError("WSL 请通过 --host 指定服务器")
    return query_images(args.host, check=False).returncode


def format_commit_summary(builds):
    """汇总各变体镜像内 vllm-ascend 源码的 Git Commit。"""
    unique_commits = {
        build.source_commits.unique_commit if build.source_commits is not None else None
        for build in builds
    }
    if len(unique_commits) == 1:
        only_commit = next(iter(unique_commits))
        if only_commit is not None:
            return [f"vllm-ascend commit: {only_commit}"]

    lines = ["vllm-ascend commits:"]
    for build in builds:
        summary = (
            build.source_commits.format_summary()
            if build.source_commits is not None
            else "unknown (missing base build-info)"
        )
        lines.append(f"  {build.chip}/{build.os_name}: {summary}")
    return lines


def print_nightly_commands(args) -> int:
    builds_by_variant = latest_nightly_builds()
    builds = [builds_by_variant[variant] for variant in NIGHTLY_VARIANTS]
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "branch": DEFAULT_BRANCH,
                    "images": [build.to_dict() for build in builds],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    for line in format_commit_summary(builds):
        print(line)
    print()
    for build in builds:
        print(f"docker pull {build.swr_image}")
    print()
    for build in builds:
        print(f"docker pull {build.harbor_image}")
    return 0
