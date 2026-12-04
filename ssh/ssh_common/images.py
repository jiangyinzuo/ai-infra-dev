"""Docker image repositories supported by listing and container creation."""

import shlex
import subprocess
from typing import Optional

from .remote import checked_command, is_remote_host, ssh_arguments
from .terminal import green

SWR_IMAGE = "swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend"
HARBOR_IMAGE = "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend"

IMAGE_REPOSITORIES = (
    "vllm-ascend",
    "quay.io/ascend/vllm-ascend",
    "quay.nju.edu.cn/ascend/vllm-ascend",
    SWR_IMAGE,
    HARBOR_IMAGE,
)


def query_images(
    host: Optional[str] = None,
    *,
    output_format: Optional[str] = None,
    capture_stdout: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """List cached images using the caller's repository filters."""
    command = ["docker", "images"]
    for repository in IMAGE_REPOSITORIES:
        command += ["--filter", "reference=" + repository + ":*"]
    if output_format is not None:
        command += ["--format", output_format]
    shell_command = shlex.join(command)
    print(shell_command, flush=True)
    if is_remote_host(host):
        command = ssh_arguments(host, checked_command(host, shell_command), tty=False)
    return subprocess.run(
        command,
        stdout=subprocess.PIPE if capture_stdout else None,
        text=True,
        check=check,
    )


def select_image(host: Optional[str] = None) -> str:
    result = query_images(
        host, output_format="{{.CreatedAt}}\t{{.Repository}}:{{.Tag}}", capture_stdout=True
    )
    rows = result.stdout.splitlines()
    rows.sort(reverse=True)
    images = [row.split("\t", 1)[1] for row in rows if "\t" in row]
    if not images:
        raise ValueError("没有可用的 vllm-ascend 镜像")
    for index, item in enumerate(images, 1):
        print(f"{index}) {item}")
    while True:
        choice = input(green("选择镜像编号 [1，最新]: ")) or "1"
        if choice.isdigit() and 1 <= int(choice) <= len(images):
            return images[int(choice) - 1]
        print(green("请输入有效编号"))
