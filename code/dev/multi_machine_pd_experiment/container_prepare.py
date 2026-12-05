"""Prepare one deployment container on its Docker host."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def _docker_output(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True).strip()


def _inspect(kind: str, reference: str) -> dict | None:
    command = ["docker", kind, "inspect", reference]
    result = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
    if result.returncode == 0:
        return json.loads(result.stdout)[0]
    if any(message in result.stderr for message in (f"No such {kind}: ", "No such object: ")):
        return None
    raise RuntimeError(result.stderr.strip() or f"Docker inspect 失败（{result.returncode}）")


def _download_budget(image: str) -> int:
    platform = _docker_output("info", "--format", "{{.OSType}}/{{.Architecture}}")
    os_name, architecture = platform.split("/", 1)
    architecture = {"aarch64": "arm64", "x86_64": "amd64"}.get(architecture, architecture)
    try:
        output = subprocess.check_output(
            ["docker", "manifest", "inspect", "--verbose", image],
            env={**os.environ, "DOCKER_CLI_EXPERIMENTAL": "enabled"},
            stderr=subprocess.PIPE, text=True, timeout=30,
        )
        manifests = json.loads(output)
        if isinstance(manifests, dict):
            manifests = [manifests]
        matching = []
        for manifest in manifests:
            target = manifest.get("Descriptor", {}).get("platform") or {}
            if target and (target.get("os"), target.get("architecture")) != (os_name, architecture):
                continue
            content = manifest.get("SchemaV2Manifest") or manifest.get("OCIManifest") or manifest
            matching.append(sum(layer["size"] for layer in content["layers"]))
        if not matching or min(matching) <= 0:
            raise ValueError(f"未找到 {platform} 的镜像层")
    except (KeyError, ValueError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise ValueError(
            f"无法估算 {image} 的下载和解压空间：{detail}。"
            "可按镜像实际占用填写 image_pull_min_free_bytes。"
        ) from error
    # Registry manifests describe compressed bytes. Allow room for temporary
    # downloads and expanded layers without assuming that local layers can be reused.
    return 4 * max(matching)


def _prepare(node: dict) -> None:
    name, reference = node["container"], node["image"]
    container = _inspect("container", name)
    image = _inspect("image", reference)
    if container is not None:
        if (image is not None and container["Image"] != image["Id"]) or (
            image is None and container["Config"]["Image"] != reference
        ):
            raise ValueError(f"容器 {name} 的镜像 {container['Image']} 与清单的 {reference} 不匹配")
        if not container["State"]["Running"]:
            raise ValueError(f"容器 {name} 当前为 {container['State']['Status']}，请先恢复或启动")
        print(f"复用容器 {name}（{reference}）", flush=True)
        return

    home = Path(node.get("bindfs_home", "~")).expanduser()
    repo_dir = node.get("repo_dir", "~/ai-infra-dev")
    checkout = home if repo_dir == "~" else home / repo_dir.removeprefix("~/")
    cli = checkout / "ssh/container-dev/devtools/cli.py"
    if not cli.is_file():
        raise FileNotFoundError(f"未找到宿主机创建容器所需的 {cli}，请先同步部署仓库")
    if image is None:
        root = _docker_output("info", "--format", "{{.DockerRootDir}}")
        capacity = os.statvfs(root)
        available = capacity.f_bavail * capacity.f_frsize
        required = node.get("image_pull_min_free_bytes") or _download_budget(reference)
        print(f"Docker 存储 {root}：可用 {available} 字节，镜像 {reference} 需要预留 {required} 字节", flush=True)
        if available < required:
            raise ValueError(f"Docker 存储 {root} 空间不足，缺少 {required - available} 字节")
        subprocess.run(["docker", "pull", reference], check=True)
    create = [sys.executable, str(cli), "--no-hints", "containers", "create",
              "--name", name, "--image", reference, "--no-download-package"]
    if "bindfs_home" in node:
        create += ["--test-home", str(home)]
    subprocess.run(create, check=True)


if __name__ == "__main__":
    try:
        _prepare(json.loads(sys.argv[1]))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
