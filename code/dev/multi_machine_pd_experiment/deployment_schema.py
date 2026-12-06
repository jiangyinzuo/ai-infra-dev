"""Validate the resolved control-plane manifest before contacting P or D."""

from ipaddress import IPv4Address
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

_Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
_Text = Annotated[str, StringConstraints(min_length=1)]
_Image = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_./:@-]*$")]
_Port = Annotated[int, Field(ge=1, le=65535)]
_Positive = Annotated[int, Field(gt=0)]
_NpuId = Annotated[int, Field(ge=0)]


def _worktree_name(name: str) -> str:
    if not name.strip() or name in (".", "..", ".git") or "/" in name or "\\" in name:
        raise ValueError("只接受工作区下的单层目录名")
    return name


def _service_ip(address: str) -> str:
    ip = IPv4Address(address)
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
        raise ValueError("IPv4 地址必须可供 P/D 节点互访")
    return address


_Worktree = Annotated[str, AfterValidator(_worktree_name)]
_ServiceIP = Annotated[str, AfterValidator(_service_ip)]


class _ManifestModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class _Node(_ManifestModel):
    host: _Name
    container: _Name
    image: _Image
    image_pull_min_free_bytes: _Positive | None = None
    bindfs_home: _Text | None = None
    model: _Text
    devices: Annotated[list[_NpuId], Field(min_length=1)]
    port: _Port
    rpc_port: _Port
    kv_port: _Port
    address: _ServiceIP | None = None
    home: _Text | None = None
    native_artifacts_dir: _Text | None = None
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("address", "bindfs_home", "home", "image_pull_min_free_bytes")
    @classmethod
    def _omit_or_set(cls, value: str | int | None) -> str | int:
        if value is None:
            raise ValueError("请省略该字段或填写有效值")
        return value

    @field_validator("native_artifacts_dir")
    @classmethod
    def _native_path(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("/", "~/")):
            raise ValueError("需要容器内的绝对路径或 ~/ 路径")
        return value

    @field_validator("devices")
    @classmethod
    def _unique_devices(cls, devices: list[int]) -> list[int]:
        if len(set(devices)) != len(devices):
            raise ValueError("设备 ID 不能重复")
        return devices


class _Proxy(_ManifestModel):
    port: _Port


class _ProxyCommand(_ManifestModel):
    command: Annotated[list[_Text], Field(min_length=1)]

class _Scenario(_ManifestModel):
    config: _Text
    config_args: dict[str, object] = Field(default_factory=dict)

    @field_validator("config")
    @classmethod
    def _supported_config_file(cls, value: str) -> str:
        if Path(value).suffix not in (".yaml", ".yml", ".py"):
            raise ValueError("场景 config 只支持 .yaml、.yml 或 .py 文件")
        return value


class _Group(_ManifestModel):
    prefill: _Scenario
    decode: _Scenario
    vllm_ascend_worktree: _Worktree | None = None
    vllm_worktree: _Worktree | None = None
    proxy: _ProxyCommand | None = None

    @field_validator("proxy")
    @classmethod
    def _omit_or_set_proxy(cls, value: _ProxyCommand | None) -> _ProxyCommand:
        if value is None:
            raise ValueError("请省略 proxy 或填写 proxy.command")
        return value


class _Benchmark(_ManifestModel):
    perf_config: _Text | None = None
    perf_concurrency: list[_Positive] = Field(default_factory=list)
    accuracy_config: _Text | None = None
    tokenizer_path: _Text | None = None
    dataset_cache: _Text | None = None
    gpqa_dataset: _Text | None = None

    @field_validator("tokenizer_path", "dataset_cache")
    @classmethod
    def _omit_or_set_path(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("请省略该字段或填写路径")
        return value

    @model_validator(mode="after")
    def _check_stages(self) -> Self:
        if bool(self.perf_config) != bool(self.perf_concurrency):
            raise ValueError("perf_config 与非空的 perf_concurrency 须一起指定")
        if len(set(self.perf_concurrency)) != len(self.perf_concurrency):
            raise ValueError("perf_concurrency 不能包含重复档位")
        if not (self.perf_concurrency or self.accuracy_config):
            raise ValueError("至少配置一项测评")
        return self


class Deployment(_ManifestModel):
    prefill: _Node
    decode: _Node
    proxy: _Proxy
    groups: Annotated[dict[_Name, _Group], Field(min_length=1)]
    benchmark: _Benchmark
    served_model: _Text
    parallel_start: bool = False
    env: dict[str, str] = Field(default_factory=dict)
    setup: str | None = None
    runtime_dir: _Text
    required_op_symbols: list[_Text] = Field(default_factory=list)
    vllm_ascend_worktree: _Worktree | None = None
    vllm_worktree: _Worktree | None = None

    @model_validator(mode="after")
    def _check_topology(self) -> Self:
        if self.prefill.host == self.decode.host:
            raise ValueError("P 和 D 需要不同的 SSH 别名")
        if self.prefill.address is not None and self.prefill.address == self.decode.address:
            raise ValueError("P 和 D 的 IPv4 地址相同")
        if self.proxy.port == self.decode.port:
            raise ValueError("Proxy 与 D 共用容器，需要不同的 HTTP 端口")
        for role, node in (("prefill", self.prefill), ("decode", self.decode)):
            if node.address is None:
                interface = node.env.get("HCCL_SOCKET_IFNAME", self.env.get("HCCL_SOCKET_IFNAME"))
                if not interface or any(char.isspace() for char in interface):
                    raise ValueError(f"{role} 请设置单一网卡名 HCCL_SOCKET_IFNAME 或显式指定 address")
        for name, group in self.groups.items():
            worktree = group.vllm_ascend_worktree if "vllm_ascend_worktree" in group.model_fields_set else self.vllm_ascend_worktree
            core = group.vllm_worktree if "vllm_worktree" in group.model_fields_set else self.vllm_worktree
            if core is not None and (worktree is None or core == worktree):
                raise ValueError(f"{name} 的 vllm_worktree 需要与 vllm_ascend_worktree 分别指定不同目录")
            if worktree is None and group.proxy is None:
                raise ValueError(f"{name} 请指定 proxy.command 或 vllm_ascend_worktree")
        return self
