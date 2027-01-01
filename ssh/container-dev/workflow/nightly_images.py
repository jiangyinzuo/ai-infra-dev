"""格式化并输出 vLLM-Ascend 最新日构建镜像及其源码 Git Commit。"""

from __future__ import annotations

import json
from typing import Dict, List, Sequence, Tuple

from ai_infra_dev.common.nightly_images import (
    DEFAULT_BRANCH,
    NIGHTLY_VARIANTS,
    NightlyImageBuild,
    image_for_host,
    latest_nightly_builds,
)


def latest_builds(
    variants: Sequence[Tuple[str, str]] = NIGHTLY_VARIANTS,
    *,
    branch: str = DEFAULT_BRANCH,
) -> Dict[Tuple[str, str], NightlyImageBuild]:
    """查询各变体最新已发布的日构建镜像与对应源码提交。"""
    return latest_nightly_builds(variants, branch=branch)


def latest_images(
    variants: Sequence[Tuple[str, str]] = NIGHTLY_VARIANTS,
    *,
    branch: str = DEFAULT_BRANCH,
) -> Dict[Tuple[str, str], str]:
    """返回各变体最新的 SWR 镜像地址。"""
    return {
        variant: build.swr_image
        for variant, build in latest_builds(variants, branch=branch).items()
    }


def format_commit_summary(builds: Sequence[NightlyImageBuild]) -> List[str]:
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


def print_commands(args) -> int:
    builds_by_variant = latest_builds()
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


__all__ = [
    "DEFAULT_BRANCH",
    "NIGHTLY_VARIANTS",
    "NightlyImageBuild",
    "format_commit_summary",
    "image_for_host",
    "latest_builds",
    "latest_images",
    "print_commands",
]
