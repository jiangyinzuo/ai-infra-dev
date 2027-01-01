"""Render the launch command and readiness probe for a P/D coordinator from Pkl specs."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from ai_infra_dev.common.pkl_config import evaluate

EXAMPLE_PROXY = "example-proxy"
MINDIE_MOTOR_COORD = "mindie-motor-coord"
DEFAULT_COORDINATOR = MINDIE_MOTOR_COORD
COORDINATOR_NAMES = (EXAMPLE_PROXY, MINDIE_MOTOR_COORD)
COORDINATOR_CONFIG = Path(__file__).resolve().parents[1] / "configs/coordinator.pkl"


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


def _mindie_motor_ready(body: bytes) -> bool:
    # /v1/models can answer after a model is discovered on just one side.
    try:
        return any(model["p_instances_num"] > 0 and model["d_instances_num"] > 0
                   for model in json.loads(body)["data"])
    except (KeyError, TypeError, ValueError):
        return False


_READINESS_CHECKS: dict[str, Callable[[bytes], bool] | None] = {
    "http_ok": None,
    "motor_models": _mindie_motor_ready,
}


@lru_cache(maxsize=1)
def _default_specs() -> dict[str, dict[str, Any]]:
    return evaluate(COORDINATOR_CONFIG, COORDINATOR_CONFIG)["coordinators"]


def coordinator_spec(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    specs = config.get("coordinators")
    if isinstance(specs, Mapping) and name in specs:
        return specs[name]
    defaults = _default_specs()
    if name in defaults:
        return defaults[name]
    available = ", ".join(specs if isinstance(specs, Mapping) else defaults)
    raise ValueError(f"未知 Coordinator 类型 {name}，可选类型为 {available}")


def coordinator_readiness(spec: Mapping[str, Any]) -> Readiness:
    check = spec.get("readiness_check", "http_ok")
    if check not in _READINESS_CHECKS:
        raise ValueError(f"未知 Coordinator 就绪检查类型：{check}")
    return Readiness(spec["readiness_path"], _READINESS_CHECKS[check])


def _substitute(template: str, values: Mapping[str, str]) -> str:
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", value)
    return rendered


def build_coordinator(spec: Mapping[str, Any], ctx: CoordinatorContext) -> CoordinatorLaunch:
    values = {
        "decode_address": ctx.decode.address,
        "port": str(ctx.port),
        "prefill_address": ctx.prefill.address,
        "prefill_port": str(ctx.prefill.port),
        "decode_port": str(ctx.decode.port),
    }
    cwd = None
    if ctx.custom_command and (template_args := spec.get("custom_args")):
        command = [*ctx.custom_command, *(_substitute(arg, values) for arg in template_args)]
    else:
        script_rel = (spec.get("layerwise_script") or spec.get("script")) if ctx.layerwise else spec.get("script")
        if script_rel:
            if ctx.decode_worktree is None:
                raise ValueError(f"{spec['name']} 需要 vllm_ascend_worktree 或 proxy.command")
            values["script"] = str(ctx.decode_worktree / script_rel)
            if ctx.frozen_sources:
                cwd = ctx.decode_worktree
        template = (spec.get("layerwise_command") or spec["command"]) if ctx.layerwise else spec["command"]
        command = [_substitute(arg, values) for arg in template]
    env_template = {**(spec.get("env") or {}), **(spec.get("layerwise_env") or {} if ctx.layerwise else {})}
    environment = {key: _substitute(val, values) for key, val in env_template.items()}
    return CoordinatorLaunch(command, cwd=cwd, environment=environment)
