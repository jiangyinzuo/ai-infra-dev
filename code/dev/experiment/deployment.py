"""Evaluate an authored Pkl deployment or read its resolved runtime manifest."""

from pathlib import Path

import yaml
from aisbench.plan import stages
from pkl_config import evaluate
from tiny_random import read_tiny_preset

from .network import deployment_networks
from .topology import backend_roles

# network loads remote_process, which adds the repository's ssh directory for direct CLI invocations.
from ssh_common.config import is_internet_access_host
from ssh_common.images import HARBOR_IMAGE, SWR_IMAGE


def load_deployment(path: Path) -> dict:
    """Evaluate the entire deployment (including its role modules) on the controller."""
    if path.suffix != ".pkl":
        raise ValueError(f"部署清单须为 .pkl：{path}")
    manifest = path.expanduser().resolve()
    config = evaluate(manifest, Path(__file__).with_name("deployment-schema.pkl"))
    try:
        _check_deployment(config, manifest.parent)
        if preset := config.pop("tiny_random"):
            config["tiny_random"] = read_tiny_preset(manifest.parent / preset)
            config["served_model"] = config["tiny_random"]["served_model_name"]
    except ValueError as error:
        raise ValueError(f"{manifest}：{error}") from error
    roles = backend_roles(config)
    default_tag = config.pop("image_tag")
    for role in roles:
        node = config[role]
        tag = node.pop("image_tag") or default_tag
        if tag is None:
            raise ValueError(f"{manifest}：{role} 缺少 image_tag")
        url = node.pop("image_url")
        if url is None:
            url = SWR_IMAGE if is_internet_access_host(node["host"]) else HARBOR_IMAGE
        node["image"] = f"{url}:{tag}"
    for role in ("server", "prefill", "decode", "proxy"):
        if config[role] is None:
            del config[role]
    for group in config["groups"].values():
        for role in ("server", "prefill", "decode"):
            if role in roles:
                group[role] = {"config": group[role]}
            else:
                del group[role]
    return config


def load_snapshot(path: Path) -> dict:
    """Read the resolved deployment manifest stored in a runtime directory."""
    config = yaml.safe_load(path.read_bytes())
    if not isinstance(config, dict):
        raise TypeError(f"{path} 必须是展开后的部署清单")
    return config


def _check_deployment(config: dict, directory: Path) -> None:
    from .memcache_meta_service import validate_memcache_meta_service

    node_roles = {role for role in ("server", "prefill", "decode", "proxy") if config[role] is not None}
    if node_roles not in ({"server"}, {"prefill", "decode", "proxy"}):
        raise ValueError("部署须指定 server，或同时指定 prefill、decode 和 proxy，不能混用")
    roles = backend_roles(config)
    standalone = roles == ("server",)
    deployment_networks(config, preview=True)
    if standalone:
        if config.get("memcache_meta_service") is not None:
            raise ValueError("memcache_meta_service 需要 P/D 部署")
    else:
        for role in roles:
            for port in ("rpc_port", "kv_port"):
                if config[role][port] is None:
                    raise ValueError(f"{role} 缺少 {port}")
        if config["proxy"]["port"] == config["decode"]["port"]:
            raise ValueError("Proxy 与 D 共用容器，需要不同的 HTTP 端口")
    stages(config["benchmark"])
    for name, group in config["groups"].items():
        group_roles = {role for role in ("server", "prefill", "decode") if group[role] is not None}
        if group_roles != set(roles):
            raise ValueError(f"{name} 的服务配置必须与部署角色一致：{', '.join(roles)}")
        if standalone and group["proxy"] is not None:
            raise ValueError(f"{name} 的 proxy.command 需要 P/D 部署")
        ascend, core = ascend_worktree(config, name), core_worktree(config, name)
        if core is not None and (ascend is None or core == ascend):
            raise ValueError(f"{name} 的 vllm_worktree 需要与 vllm_ascend_worktree 分别指定不同目录")
        if not standalone and ascend is None and group["proxy"] is None:
            raise ValueError(f"{name} 请指定 proxy.command 或 vllm_ascend_worktree")
    validate_memcache_meta_service(config, directory)


def ascend_worktree(config: dict, group: str) -> str | None:
    """Read the group's worktree override, or its deployment default."""
    return config["groups"][group].get("vllm_ascend_worktree", config.get("vllm_ascend_worktree"))


def core_worktree(config: dict, group: str) -> str | None:
    """Read the group's Core override; omit a worktree to use the image package."""
    return config["groups"][group].get("vllm_worktree", config.get("vllm_worktree"))
