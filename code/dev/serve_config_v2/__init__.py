"""Read a role's native vLLM options and process environment from Pkl."""

from dataclasses import dataclass
from pathlib import Path

from pkl_config import evaluate
from tiny_random import read_tiny_preset, validate_tiny_preset

from .parallelism import device_count, parallelism


@dataclass(frozen=True)
class RoleRecipe:
    serve: dict
    env: dict[str, str]

    def __post_init__(self):
        if not isinstance(self.serve, dict):
            raise ValueError("角色配方的 serve 必须是 vLLM 参数映射")
        model = self.serve.get("model")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("角色配方的 model 必须是非空模型路径或名称")
        _validate_env(self.env)

    @property
    def device_count(self) -> int:
        return device_count(parallelism(self.serve, "serve"))


def _validate_env(env):
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and k and "=" not in k and "\0" not in k
        and isinstance(v, str) and "\0" not in v for k, v in env.items()
    ):
        raise ValueError("角色配方的 env 必须是有效的字符串环境变量映射")


@dataclass(frozen=True)
class PDRecipe:
    prefill: dict
    decode: dict
    proxy: dict
    env: dict[str, str]
    tiny_random: dict

    def __post_init__(self):
        _validate_env(self.env)
        validate_tiny_preset(self.tiny_random, "tiny_random")
        endpoints = []
        for role in ("prefill", "decode", "proxy"):
            options = getattr(self, role)
            if not isinstance(options, dict) or not isinstance(options.get("host"), str) or not options["host"]:
                raise ValueError(f"本机 {role} 需要监听地址 host")
            port = options.get("port")
            if type(port) is not int or not 1 <= port <= 65535 or port in endpoints:
                raise ValueError(f"本机 {role} 需要独立的有效 HTTP 端口，收到 {port!r}")
            endpoints.append(port)
        if not isinstance(self.proxy.get("script"), str) or not self.proxy["script"].strip():
            raise ValueError("本机 P/D 配方需要 proxy.script")

    @property
    def device_count(self) -> int:
        return sum(device_count(parallelism(getattr(self, role), role)) for role in ("prefill", "decode"))


def recipe_from_mapping(data: dict) -> RoleRecipe | PDRecipe:
    if set(data) == {"serve", "env"}:
        return RoleRecipe(**data)
    if set(data) == {"prefill", "decode", "proxy", "env", "tiny_random"}:
        return PDRecipe(**data)
    raise ValueError("Pkl 配方须提供 serve，或同时提供 prefill、decode、proxy 和 tiny_random")


def read_recipe(path: Path) -> RoleRecipe | PDRecipe:
    if path.suffix != ".pkl":
        raise ValueError(f"--config 需要角色配方 .pkl：{path}")
    data = evaluate(path, Path(__file__).with_name("recipe-schema.pkl"))
    if "tiny_random" in data:
        if not isinstance(data["tiny_random"], str):
            raise ValueError("tiny_random 必须指向本地 JSON 配方")
        data["tiny_random"] = read_tiny_preset(path.expanduser().resolve().parent / data["tiny_random"])
    return recipe_from_mapping(data)
