"""Evaluate an authored Pkl deployment or read a prepared YAML snapshot."""

from pathlib import Path

import yaml
from aisbench.plan import stages
from pkl_config import evaluate


def load_deployment(path: Path) -> dict:
    """Evaluate the entire deployment (including its role modules) on the controller."""
    if path.suffix != ".pkl":
        raise ValueError(f"部署清单须为 .pkl：{path}")
    manifest = path.expanduser().resolve()
    config = evaluate(manifest, Path(__file__).with_name("deployment-schema.pkl"))
    try:
        _check_deployment(config, manifest.parent)
    except ValueError as error:
        raise ValueError(f"{manifest}：{error}") from error
    for group in config["groups"].values():
        for role in ("prefill", "decode"):
            group[role] = {"config": group[role]}
    return config


def load_snapshot(path: Path) -> dict:
    """Read the resolved manifest produced by prepare, without evaluating Pkl."""
    config = yaml.safe_load(path.read_bytes())
    if not isinstance(config, dict):
        raise TypeError(f"{path} 必须是展开后的部署清单")
    return config


def _check_deployment(config: dict, directory: Path) -> None:
    from .memcache_meta_service import validate_memcache_meta_service
    from .network import deployment_addresses

    deployment_addresses(config, preview=True)
    if config["proxy"]["port"] == config["decode"]["port"]:
        raise ValueError("Proxy 与 D 共用容器，需要不同的 HTTP 端口")
    stages(config["benchmark"])
    for name, group in config["groups"].items():
        ascend, core = ascend_worktree(config, name), core_worktree(config, name)
        if core is not None and (ascend is None or core == ascend):
            raise ValueError(f"{name} 的 vllm_worktree 需要与 vllm_ascend_worktree 分别指定不同目录")
        if ascend is None and group["proxy"] is None:
            raise ValueError(f"{name} 请指定 proxy.command 或 vllm_ascend_worktree")
    validate_memcache_meta_service(config, directory)


def ascend_worktree(config: dict, group: str) -> str | None:
    """Read the group's worktree override, or its deployment default."""
    return config["groups"][group].get("vllm_ascend_worktree", config.get("vllm_ascend_worktree"))


def core_worktree(config: dict, group: str) -> str | None:
    """Read the group's Core override; omit a worktree to use the image package."""
    return config["groups"][group].get("vllm_worktree", config.get("vllm_worktree"))
