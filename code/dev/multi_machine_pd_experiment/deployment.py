"""Evaluate an authored Pkl deployment or read a prepared YAML snapshot."""

import json
import subprocess
from pathlib import Path

import yaml


def load_deployment(path: Path) -> dict:
    """Evaluate the entire deployment (including its role modules) on the controller."""
    if path.suffix != ".pkl":
        raise ValueError(f"部署清单须为 .pkl：{path}")
    manifest = path.expanduser().resolve()
    schema = Path(__file__).resolve().with_name("deployment-schema.pkl").as_uri()
    command = [
        "pkl", "eval", "--no-project", "--allowed-modules=pkl:,file:.*\\.pkl$,^repl:text$",
        "--allowed-resources=^$", "--expression", f"import({json.dumps(schema)}).render(module)",
        "--", manifest.as_uri(),
    ]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10, check=False)
    except FileNotFoundError as error:
        raise ValueError("控制端 PATH 中未找到 pkl；请安装：https://github.com/apple/pkl/releases") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"{manifest}：Pkl 求值超时") from error
    if result.returncode:
        raise ValueError(f"{manifest}：Pkl 求值失败\n{result.stderr.strip()}")
    config = json.loads(result.stdout)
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
    benchmark = config["benchmark"]
    if bool(benchmark["perf_config"]) != bool(benchmark["perf_concurrency"]):
        raise ValueError("perf_config 与非空的 perf_concurrency 须一起指定")
    if not (benchmark["perf_concurrency"] or benchmark["accuracy_config"]):
        raise ValueError("至少配置一项测评")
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
