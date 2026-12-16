"""Build the command and readiness check for each P/D coordinator."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

EXAMPLE_PROXY = "example-proxy"
MINDIE_MOTOR_COORD = "mindie-motor-coord"
# vLLM-Ascend 从 PR #24319 引入 mindie-motor-coord 运行时依赖。
# 多实例高并发调度时预期性能优于 example-proxy，默认采用 Motor。
DEFAULT_COORDINATOR = MINDIE_MOTOR_COORD


class Endpoint(Protocol):
    @property
    def address(self) -> str: ...

    @property
    def port(self) -> int: ...


@dataclass(frozen=True)
class CoordinatorContext:
    prefill: Endpoint
    decode: Endpoint
    port: int
    layerwise: bool
    decode_worktree: Path | None
    frozen_sources: bool
    custom_command: list[str] | None


@dataclass(frozen=True)
class CoordinatorLaunch:
    command: list[str]
    cwd: Path | None = None
    environment: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Readiness:
    path: str
    check_body: Callable[[bytes], bool] | None = None


@dataclass(frozen=True)
class Coordinator:
    build: Callable[[CoordinatorContext], CoordinatorLaunch]
    readiness: Readiness
    requires_worktree: bool = False
    preflight: tuple[str, ...] = ()


def _example_proxy(ctx: CoordinatorContext) -> CoordinatorLaunch:
    cwd = None
    if ctx.custom_command:
        command = ctx.custom_command
    else:
        if ctx.decode_worktree is None:
            raise ValueError("example-proxy 需要 vllm_ascend_worktree 或 proxy.command")
        file = ("load_balance_proxy_layerwise_server_example.py" if ctx.layerwise
                else "load_balance_proxy_server_example.py")
        script = ctx.decode_worktree / "examples/disaggregated_prefill_v1" / file
        command = ["python3", str(script)]
        if ctx.frozen_sources:
            cwd = ctx.decode_worktree
    return CoordinatorLaunch([
        *command, "--host", ctx.decode.address, "--port", str(ctx.port),
        "--prefiller-hosts", ctx.prefill.address, "--prefiller-ports", str(ctx.prefill.port),
        "--decoder-hosts", ctx.decode.address, "--decoder-ports", str(ctx.decode.port),
    ], cwd=cwd)


def _mindie_motor_coord(ctx: CoordinatorContext) -> CoordinatorLaunch:
    # Layerwise Mooncake needs concurrent dispatch with callbacks to the Coordinator on D.
    return CoordinatorLaunch([
        "python3", "-m", "coord", "--host", ctx.decode.address, "--port", str(ctx.port),
        "--prefill", f"{ctx.prefill.address}:{ctx.prefill.port}",
        "--decode", f"{ctx.decode.address}:{ctx.decode.port}",
        "--dispatch-mode", "cdp" if ctx.layerwise else "cpcd",
    ], environment={"POD_IP": ctx.decode.address} if ctx.layerwise else {})


def _mindie_motor_ready(body: bytes) -> bool:
    # /v1/models can answer after a model is discovered on just one side.
    try:
        return any(model["p_instances_num"] > 0 and model["d_instances_num"] > 0
                   for model in json.loads(body)["data"])
    except (KeyError, TypeError, ValueError):
        return False


COORDINATORS = {
    EXAMPLE_PROXY: Coordinator(_example_proxy, Readiness("/healthcheck"), requires_worktree=True),
    MINDIE_MOTOR_COORD: Coordinator(
        _mindie_motor_coord, Readiness("/v1/models", _mindie_motor_ready),
        preflight=(
            "bash", "-ec",
            "python3 -m coord --help >/dev/null || { "
            "echo '请使用带有 mindie-motor-coord 独立启动入口的镜像，或选择 --coordinator example-proxy' >&2; exit 1; }",
        ),
    ),
}


def get_coordinator(name: str) -> Coordinator:
    try:
        return COORDINATORS[name]
    except KeyError as error:
        raise ValueError(f"未知 Coordinator 类型 {name}，可选类型为 {', '.join(COORDINATORS)}") from error
