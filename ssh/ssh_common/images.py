"""Docker image repositories supported by listing and container creation."""

SWR_IMAGE = "swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend"

IMAGE_REPOSITORIES = (
    "vllm-ascend",
    "quay.io/ascend/vllm-ascend",
    "quay.nju.edu.cn/ascend/vllm-ascend",
    SWR_IMAGE,
)


def image_list_command():
    command = ["docker", "images"]
    for repository in IMAGE_REPOSITORIES:
        command += ["--filter", "reference=" + repository + ":*"]
    return command
