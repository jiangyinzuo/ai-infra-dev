"""容器平台选择与远程调度。"""

from ai_infra_dev.common.config import NPU_PLATFORMS
from ai_infra_dev.common.container import container_name
from ai_infra_dev.common.images import select_image
from ai_infra_dev.common.inventory import read_machines, machine_record
from ai_infra_dev.common.remote import (
    SSH_DIR,
    add_host_argument,
    host_alias,
    run_remote_cli,
)


def add_target_args(parser):
    add_host_argument(parser)
    parser.add_argument(
        "--npu-platform",
        choices=NPU_PLATFORMS,
        help="覆盖本地 NPU 探测；远程与机器记录核对",
    )


def detect_local_platform():
    from ai_infra_dev.common.machine_probe import npu_platform

    result = npu_platform()
    if result["platform"] not in NPU_PLATFORMS:
        detail = "; ".join(result["errors"] or result["models"]) or result["status"]
        raise ValueError(
            f"无法识别本地 NPU 平台：{detail}。请指定 --npu-platform a2、a3 或 a5"
        )
    return result["platform"]


def dispatch_create(args, options):
    host_alias(args.host)
    path = SSH_DIR / "machine-info/machines-output.csv"
    row = machine_record(read_machines(path, ("NPUPlatform",)), args.host, path)
    npu = row.get("NPUPlatform", "").lower()
    if npu not in NPU_PLATFORMS:
        raise ValueError(f"{args.host}: 不支持或未探测到 NPU 平台 {npu!r}")
    if args.npu_platform and args.npu_platform != npu:
        raise ValueError("指定平台与机器 CSV 不一致")
    image = args.image or select_image(args.host)
    share = list(getattr(args, "share", ()))
    test_home = getattr(args, "test_home", None)
    if (test_home is None or test_home.startswith("/")) and all(
        item.startswith("/") for item in share
    ):
        args.created_container = container_name(
            image,
            bindfs=not getattr(args, "no_bindfs", False),
            home=test_home,
            share=share,
        )
    return run_remote_cli(
        args.host,
        ["containers", "create", "--npu-platform", npu, "--image", image, *options],
    )
