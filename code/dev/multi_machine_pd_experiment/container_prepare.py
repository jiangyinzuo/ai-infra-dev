"""Prepare one deployment container on its Docker host."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def _docker_output(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True).strip()


def _inspect(kind: str, reference: str) -> dict | None:
    command = ["docker", kind, "inspect", reference]
    result = subprocess.run(command, check=False, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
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


class HostRepoSyncRequired(RuntimeError):
    """Host-side devtools is missing or cannot supply the required API."""


class HostBindfsRequired(RuntimeError):
    """The host needs a bindfs executable before prepare can continue."""


def _host_cli() -> Path:
    # repo_dir 由容器解析。宿主机操作使用登录用户的工具仓库。
    cli = Path.home() / "ai-infra-dev/ssh/container-dev/devtools/cli.py"
    print(f"检查宿主机容器管理入口 {cli}", flush=True)
    if not cli.is_file():
        raise HostRepoSyncRequired(f"宿主机缺少容器管理入口 {cli}")
    return cli


def _incompatible(node: dict, reason: str) -> ValueError:
    return ValueError(reason + node.get("rebuild_hint", ""))


def _recover_stopped(node: dict, container_id: str, *, check_only: bool) -> None:
    cli = _host_cli()
    sys.path[:0] = [str(cli.parent), str(cli.parents[2])]
    try:
        from containers.commands import recovery_and_start as recovery
        recover_and_start = recovery.recover_and_start
        rebuild_required = recovery.ContainerRebuildRequired
        bindfs_required = getattr(recovery, "BindfsRequired", ())
    except (ImportError, AttributeError) as error:
        raise HostRepoSyncRequired(f"无法加载 recover-and-start：{error}") from error
    try:
        recover_and_start(node["container"], expected_stopped_id=container_id, check_only=check_only)
    except rebuild_required as error:
        if isinstance(error, bindfs_required) or str(error).startswith("宿主机缺少 bindfs，无法恢复挂载"):
            raise HostBindfsRequired(str(error) + node.get("rebuild_hint", "")) from error
        raise _incompatible(node, str(error)) from error


def _prepare(node: dict, *, check_only: bool = False) -> dict:
    name, reference = node["container"], node["image"]
    # SSH 非登录 shell 未必加载 ~/.local/bin。
    os.environ["PATH"] = os.pathsep.join([os.environ.get("PATH", os.defpath), str(Path.home() / ".local/bin")])
    print(f"检查容器 {name}", flush=True)
    container = _inspect("container", name)
    if container is None:
        print(f"容器 {name} 不存在，需要创建", flush=True)
    print(f"检查本地镜像 {reference}", flush=True)
    image = _inspect("image", reference)
    if image is None:
        print(f"本地镜像 {reference} 不存在", flush=True)
    else:
        print(f"本地镜像 {reference} 已存在（{image['Id']}）", flush=True)
    if container is not None:
        if (image is not None and container["Image"] != image["Id"]) or (
            image is None and container["Config"]["Image"] != reference
        ):
            raise _incompatible(node, f"容器 {name} 的镜像 {container['Image']} 与清单的 {reference} 不匹配")
        if node.get("require_host_network"):
            mode = container["HostConfig"]["NetworkMode"]
            if mode != "host":
                raise _incompatible(node, f"容器 {name} 的网络模式为 {mode}，自动发现地址需要 host 网络")
        state = container["State"]["Status"]
        if state == "running":
            print(f"复用容器 {name}（{reference}）", flush=True)
            return {"action": "reuse"}
        if state == "dead":
            raise _incompatible(node, f"容器 {name} 当前为 dead，不能恢复启动")
        if state not in ("created", "exited"):
            raise ValueError(f"容器 {name} 当前为 {state}，不能自动启动")
        action = "检查恢复条件" if check_only else "恢复并启动"
        print(f"容器 {name} 当前为 {state}，{action}", flush=True)
        _recover_stopped(node, container["Id"], check_only=check_only)
        return {"action": "recover-and-start"}

    required = None
    if image is None:
        print("查询 Docker 镜像存储盘", flush=True)
        root = _docker_output("info", "--format", "{{.DockerRootDir}}")
        if "image_pull_min_free_bytes" not in node:
            print(f"查询 {reference} 的镜像层大小，估算下载和解压所需空间", flush=True)
        required = node.get("image_pull_min_free_bytes") or _download_budget(reference)
        capacity = os.statvfs(root)
        available = capacity.f_bavail * capacity.f_frsize
        print(f"Docker 存储 {root}：可用 {available} 字节，镜像 {reference} 需要预留 {required} 字节", flush=True)
        if available < required:
            command = [*node.get("ssh_prefix", []), shlex.join(["df", "-h", "--", root])]
            raise ValueError(f"Docker 存储 {root} 空间不足，缺少 {required - available} 字节\n"
                             f"查看 Docker 存储盘：\n{shlex.join(command)}")
    cli = _host_cli()
    print("检查宿主机 bindfs", flush=True)
    if not (bindfs := shutil.which("bindfs")):
        raise HostBindfsRequired("宿主机缺少 bindfs，无法创建容器")
    print(f"宿主机 bindfs：{bindfs}", flush=True)
    plan = {"action": "create", "pull_min_free_bytes": required}
    if check_only:
        if required is not None:
            print(f"计划拉取镜像 {reference}", flush=True)
        print(f"计划使用 bindfs 创建容器 {name}", flush=True)
        return plan
    if required is not None:
        print(f"空间检查通过，拉取镜像 {reference}", flush=True)
        subprocess.run(["docker", "pull", reference], check=True)
    create = [sys.executable, str(cli), "--no-hints", "containers", "create",
              "--name", name, "--image", reference, "--no-download-package"]
    if "bindfs_home" in node:
        create += ["--test-home", str(Path(node["bindfs_home"]).expanduser())]
    if "host" in node:
        create += ["--connection-host", node["host"]]
    print(f"使用 bindfs 创建容器 {name}", flush=True)
    subprocess.run(create, check=True)
    print(f"容器 {name} 准备通过", flush=True)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", type=json.loads)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        plan = _prepare(args.node, check_only=args.check)
        if args.check:
            print("__PD_CONTAINER_PLAN__" + json.dumps(plan), flush=True)
    except (HostRepoSyncRequired, HostBindfsRequired) as error:
        action = "sync-repo" if isinstance(error, HostRepoSyncRequired) else "install-bindfs"
        print(str(error) + args.node.get(action + "_hint", ""), file=sys.stderr, flush=True)
        if not args.check:
            sys.exit(1)
        print("__PD_CONTAINER_PLAN__" + json.dumps({"action": action}), flush=True)
    except subprocess.CalledProcessError as error:
        command = shlex.join(error.cmd)
        if error.cmd[0] == "docker":
            command = shlex.join([*args.node.get("ssh_prefix", []), command])
        sys.exit(f"命令执行失败（{error.returncode}）：\n{command}")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
