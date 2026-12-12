"""识别容器环境、统一自动容器命名并生成容器管理命令。"""

import hashlib
import json
from pathlib import Path
import posixpath
import re
import shlex
import socket
from typing import Dict, Optional, Sequence

from .config import REMOTE_CONTAINER_DEV_DIR, REMOTE_USER
from .images import HARBOR_IMAGE, SWR_IMAGE
from .remote import devtools_command

# 容器创建脚本本身的结构版本；调整挂载、网络或初始化语义时递增，避免复用到旧版容器。
CONTAINER_SPEC_VERSION = "v1"

_NIGHTLY_TAG_RE = re.compile(
    r"^nightly-ci-(?P<branch>.+)-(?P<chip>a2|a3|a5|310p)(?:-(?P<os>openeuler|ubuntu))?"
    + r"-cann(?P<cann>.+)-(?P<date>\d{8})-(?P<rev>r\d+)$"
)
_OS_ABBREVIATIONS = {"openeuler": "oe", "ubuntu": "ub"}
_CANONICAL_REPOS = frozenset((SWR_IMAGE, HARBOR_IMAGE))


def is_container() -> bool:
    if socket.gethostname().endswith("-container") or any(
        Path(path).exists()
        for path in ("/.dockerenv", "/run/.containerenv", "/run/systemd/container")
    ):
        return True
    for path in ("/proc/self/cgroup", "/proc/1/cgroup"):
        if re.search(
            r"(?:docker|kubepods|libpod|lxc)(?:[/:.-]|$)", Path(path).read_text()
        ):
            return True
    return False


def managed(name: str) -> bool:
    return name.lstrip("/").startswith(REMOTE_USER + "-")


def canonical_image_reference(image: str) -> str:
    """将 SWR/Harbor 等互为镜像的地址归一化为同一逻辑镜像引用。"""
    value = image.strip()
    if not value:
        raise ValueError("镜像引用不能为空")
    if "@" in value:
        repo, digest = value.split("@", 1)
        if repo in _CANONICAL_REPOS:
            return f"vllm-ascend@{digest}"
        return f"{repo}@{digest}"
    slash = value.rfind("/")
    colon = value.rfind(":")
    if colon > slash:
        repo, tag = value[:colon], value[colon + 1 :]
        if repo in _CANONICAL_REPOS:
            return f"vllm-ascend:{tag}"
        return f"{repo}:{tag}"
    return value


def _sanitize_slug(text: str, max_length: int = 28) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.lower())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("._-")
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("._-")
    return cleaned or "img"


def _image_slug(canonical_image: str) -> str:
    if "@" in canonical_image:
        _, digest = canonical_image.split("@", 1)
        return _sanitize_slug(digest.replace("sha256:", "sha-")[:16], max_length=16)
    slash = canonical_image.rfind("/")
    colon = canonical_image.rfind(":")
    tag = canonical_image[colon + 1 :] if colon > slash else canonical_image.rsplit("/", 1)[-1]
    match = _NIGHTLY_TAG_RE.fullmatch(tag)
    if match:
        os_short = _OS_ABBREVIATIONS[match.group("os") or "ubuntu"]
        parts = [match.group("chip"), os_short, match.group("date")[2:], match.group("rev")]
        branch = match.group("branch")
        if branch != "main":
            parts.insert(0, _sanitize_slug(branch, max_length=12))
        return "-".join(parts)
    return _sanitize_slug(tag)


def container_spec(
    image: str,
    *,
    bindfs: bool = True,
    home: Optional[str] = None,
    share: Sequence[str] = (),
    version: str = CONTAINER_SPEC_VERSION,
    user: str = REMOTE_USER,
) -> dict:
    """生成用于容器命名和标签的规范配置字典，保证与容器配置一一映射。"""
    normalized_home = posixpath.normpath(home.strip()) if home and home.strip() else None
    normalized_share = sorted(
        {posixpath.normpath(item.strip()) for item in share if item and item.strip()}
    )
    return {
        "bindfs": bool(bindfs),
        "home": normalized_home,
        "image": canonical_image_reference(image),
        "share": normalized_share,
        "user": user,
        "version": version,
    }


def container_name(
    image: str,
    *,
    bindfs: bool = True,
    home: Optional[str] = None,
    share: Sequence[str] = (),
    version: str = CONTAINER_SPEC_VERSION,
    user: str = REMOTE_USER,
) -> str:
    """按统一规则计算确定性容器名：<user>-(no)bindfs-<镜像简写>-<6位hash>-<version>。"""
    spec = container_spec(
        image, bindfs=bindfs, home=home, share=share, version=version, user=user
    )
    encoded = json.dumps(
        spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:6]
    mode = "bindfs" if spec["bindfs"] else "nobindfs"
    slug = _image_slug(spec["image"])
    return f"{spec['user']}-{mode}-{slug}-{digest}-{spec['version']}"


def container_labels(
    image: str,
    *,
    bindfs: bool = True,
    home: Optional[str] = None,
    share: Sequence[str] = (),
    version: str = CONTAINER_SPEC_VERSION,
    user: str = REMOTE_USER,
) -> Dict[str, str]:
    """生成写入 Docker 容器的完整配置标签，便于直接反查容器来源。"""
    spec = container_spec(
        image, bindfs=bindfs, home=home, share=share, version=version, user=user
    )
    return {
        "ai-infra-dev.container.version": spec["version"],
        "ai-infra-dev.container.bindfs": "true" if spec["bindfs"] else "false",
        "ai-infra-dev.container.image": spec["image"],
        "ai-infra-dev.container.home": spec["home"] or "",
        "ai-infra-dev.container.share": json.dumps(spec["share"], separators=(",", ":")),
    }


def container_delete_command(
    name: str, *, host: Optional[str] = None, cleanup_bindfs: bool = False
) -> str:
    options = ["containers", "delete"]
    if host:
        # 远端报错显示在控制端，使用控制端的 HOME 展开入口路径。
        prefix = f'python3 "$HOME/{REMOTE_CONTAINER_DEV_DIR.removeprefix("~/")}"'
        options += ["--host", host]
    else:
        prefix = shlex.join(devtools_command())
    options += ["--name", name, "--cleanup-bindfs" if cleanup_bindfs else "--keep-bindfs"]
    return prefix + " " + shlex.join(options)


def container_rebuild_hint(name: str, *, host: Optional[str] = None) -> str:
    if not managed(name):
        return ""
    return (
        "\n若确认要重建，请先备份容器可写层和匿名卷，再手动删除（保留 bindfs 映射）：\n"
        + container_delete_command(name, host=host)
    )
