"""Read a role's native vLLM options and process environment from Pkl."""

from dataclasses import dataclass, field
from pathlib import Path

from ai_infra_dev.common.pkl_config import evaluate
from ai_infra_dev.dev.tiny_random import read_tiny_preset, validate_tiny_preset

from .parallelism import device_count, parallelism


@dataclass(frozen=True)
class RoleRecipe:
    serve: dict
    env: dict[str, str]
    runtime_dir: str = "/tmp"
    platform: str | None = None
    devices: int | list[int] | None = None

    def __post_init__(self):
        if not isinstance(self.serve, dict):
            raise ValueError("角色配方的 serve 必须是 vLLM 参数映射")
        model = self.serve.get("model")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("角色配方的 model 必须是非空模型路径或名称")
        if self.platform not in (None, "cuda", "ascend"):
            raise ValueError(f"不支持的单服务 platform：{self.platform!r}")
        _validate_env(self.env)

    @property
    def model(self) -> str | None:
        model = self.serve.get("model")
        if model and model.startswith("./"):
            # Bundled model metadata is located in the target checkout, including over SSH.
            return str(Path(__file__).resolve().parents[3] / model)
        return model

    @property
    def serve_options(self) -> dict:
        return {key: value for key, value in self.serve.items() if key != "model"}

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
    platform: str = "ascend"
    role_env: dict[str, dict[str, str]] = field(default_factory=dict)
    runtime_dir: str = "/tmp"
    model_path: str | None = None
    devices: int | list[int] | None = None

    def __post_init__(self):
        _validate_env(self.env)
        if self.model_path is not None and (not isinstance(self.model_path, str) or not Path(self.model_path).is_absolute()):
            raise ValueError("P/D 配方的 model_path 必须是目标机器上的绝对路径")
        if self.platform not in ("ascend", "cuda"):
            raise ValueError(f"不支持的 P/D platform：{self.platform!r}")
        if not isinstance(self.role_env, dict) or self.role_env.keys() - {"prefill", "decode"}:
            raise ValueError("role_env 只接受 prefill 和 decode 的环境变量")
        for env in self.role_env.values():
            _validate_env(env)
        validate_tiny_preset(self.tiny_random, "tiny_random")
        if self.platform == "cuda":
            model = self.tiny_random.get("model")
            if not isinstance(model, str) or not model.strip():
                raise ValueError("GPU P/D 的 tiny_random 需要默认模型 model")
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
        if "args" in self.proxy and not (
            isinstance(self.proxy["args"], list) and all(isinstance(arg, str) for arg in self.proxy["args"])
        ):
            raise ValueError("proxy.args 必须是原生代理的字符串参数列表")
        if "trace" in self.proxy and not isinstance(self.proxy["trace"], bool):
            raise ValueError("proxy.trace 必须是布尔值")

    @property
    def model(self) -> str | None:
        if self.model_path is not None:
            return self.model_path
        return self.tiny_random["model"] if self.platform == "cuda" else None

    @property
    def device_count(self) -> int:
        return sum(device_count(parallelism(getattr(self, role), role)) for role in ("prefill", "decode"))


def recipe_from_mapping(data: dict) -> RoleRecipe | PDRecipe:
    runtime_dir = data.get("runtime_dir", "/tmp")
    if not isinstance(runtime_dir, str) or "\0" in runtime_dir or not runtime_dir.startswith(("/", "~/")):
        raise ValueError("runtime_dir 需要目标机器上的绝对路径或 ~/ 开头的路径")
    keys = data.keys() - {"runtime_dir", "devices"}
    required = {"prefill", "decode", "proxy", "env", "tiny_random"}
    if {"serve", "env"} <= keys <= {"serve", "env", "platform"}:
        recipe = RoleRecipe(**data)
    elif required <= keys <= required | {"platform", "role_env", "model_path"}:
        recipe = PDRecipe(**data)
    else:
        raise ValueError("Pkl 配方须提供 serve，或同时提供 prefill、decode、proxy 和 tiny_random")
    devices = recipe.devices
    if devices is None:
        return recipe
    if isinstance(devices, list):
        if any(type(i) is not int or i < 0 for i in devices):
            raise ValueError("devices 列表只能包含非负整数设备 ID")
        if len(set(devices)) != len(devices):
            raise ValueError("devices 列表中的设备 ID 重复")
        count = len(devices)
    elif type(devices) is int:
        count = devices
    else:
        raise ValueError("devices 必须是正整数卡数或设备 ID 列表")
    if count != recipe.device_count:
        raise ValueError(f"devices 数量须与并行配置一致，需要 {recipe.device_count} 张，收到 {count} 张")
    return recipe


def read_recipe(path: Path) -> RoleRecipe | PDRecipe:
    if path.suffix != ".pkl":
        raise ValueError(f"--config 需要角色配方 .pkl：{path}")
    pkg_root = Path(__file__).resolve().parents[2]
    fields = evaluate(path, pkg_root / "configs/serve-schema.pkl", preset_directory=pkg_root / "tinyrandom_model")
    # Drop absent launcher fields; keep native vLLM nulls such as hf_overrides.quantization_config.
    data = {key: value for key, value in fields.items() if value is not None}
    if "tiny_random" in data:
        if not isinstance(data["tiny_random"], str):
            raise ValueError("tiny_random 必须指向本地 JSON 配方")
        data["tiny_random"] = read_tiny_preset(path.expanduser().resolve().parent / data["tiny_random"])
    return recipe_from_mapping(data)
