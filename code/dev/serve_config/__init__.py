"""User-authored serve configuration; no implicit vLLM parameter defaults."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ServeConfig:
    device_count: int
    serve_command: list[str]
    model: str | None = None
    env: dict[str, str] = field(default_factory=dict)
