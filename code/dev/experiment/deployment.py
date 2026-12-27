"""Evaluate an authored Pkl deployment or read its resolved runtime manifest."""

from __future__ import annotations

from pathlib import Path

from aisbench.plan import stages
from pkl_config import evaluate
from tiny_random import read_tiny_preset

from .coordinators import DEFAULT_COORDINATOR, EXAMPLE_PROXY, coordinator_spec
from .image_selection import BuildIterator, HostProber, resolve_deployment_images
from .network import deployment_networks
from .topology import backend_roles
from .yaml_compat import safe_load

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "configs/experiment/schema.pkl"
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _tiny_preset_path(directory: Path, value: str) -> Path:
    if value.startswith("repo:"):
        relative = Path(value.removeprefix("repo:"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"无效的 repo tiny_random 路径：{value}")
        return (_REPO_ROOT / relative).resolve()
    return (directory / value).resolve()


def load_deployment(
    path: Path,
    *,
    worktree: str | None = None,
    coordinator: str | None = None,
    workspace: Path | None = None,
    host_prober: HostProber | None = None,
    build_iterator: BuildIterator | None = None,
    allow_remote_fallback: bool = False,
) -> dict:
    """Evaluate a deployment .pkl on the controller, resolve images and auto container names."""
    if path.suffix != ".pkl":
        raise ValueError(f"部署清单须为 .pkl：{path}")
    manifest = path.expanduser().resolve()
    config = evaluate(manifest, SCHEMA_PATH)
    try:
        # Pkl 已把继承值展开到每组。选镜像、同步与冻结源码前统一覆盖。
        if worktree is not None:
            config["vllm_ascend_worktree"] = worktree
            for group in config["groups"].values():
                group["vllm_ascend_worktree"] = worktree
        if coordinator is not None:
            config["coordinator"] = coordinator
        elif config.get("coordinator") is None and backend_roles(config) != ("server",):
            config["coordinator"] = DEFAULT_COORDINATOR
            # Preserve existing custom ProxyCommand recipes when upgrading their manifest.
            for group in config["groups"].values():
                if group.get("proxy"):
                    group["coordinator"] = EXAMPLE_PROXY
        _check_deployment(config, manifest.parent)
        if preset := config.pop("tiny_random"):
            config["tiny_random"] = read_tiny_preset(_tiny_preset_path(manifest.parent, preset))
            config["served_model"] = config["tiny_random"]["served_model_name"]
        resolve_deployment_images(
            config,
            manifest,
            workspace=workspace,
            host_prober=host_prober,
            build_iterator=build_iterator,
            allow_remote_fallback=allow_remote_fallback,
        )
    except ValueError as error:
        message = str(error)
        if not message.startswith(str(manifest)):
            raise ValueError(f"{manifest}：{message}") from error
        raise
    roles = backend_roles(config)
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
    config = safe_load(path.read_bytes())
    if not isinstance(config, dict):
        raise TypeError(f"{path} 必须是展开后的部署清单")
    if backend_roles(config) != ("server",) and config.get("coordinator") is None:
        # Resolved manifests predating the coordinator field launched example-proxy.
        config["coordinator"] = EXAMPLE_PROXY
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
        if config.pop("coordinator", None) is not None:
            raise ValueError("coordinator 仅适用于 P/D 部署")
        config.pop("coordinators", None)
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
        if not standalone:
            kind = coordinator_name(config, name)
            spec = coordinator_spec(config, kind)
            if spec.get("requires_worktree") and ascend is None and group["proxy"] is None:
                raise ValueError(f"{name} 的 {kind} 需要 proxy.command 或 vllm_ascend_worktree")
    validate_memcache_meta_service(config, directory)


def coordinator_name(config: dict, group: str) -> str:
    return config["groups"][group].get("coordinator") or config.get("coordinator") or DEFAULT_COORDINATOR


def ascend_worktree(config: dict, group: str) -> str | None:
    """Read the group's worktree override, or its deployment default."""
    return config["groups"][group].get("vllm_ascend_worktree", config.get("vllm_ascend_worktree"))


def core_worktree(config: dict, group: str) -> str | None:
    """Read the group's Core override; omit a worktree to use the image package."""
    return config["groups"][group].get("vllm_worktree", config.get("vllm_worktree"))
