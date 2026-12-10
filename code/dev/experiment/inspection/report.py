"""Engine-independent data supplied by experiment inspection adapters."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

PHASE_LABELS = {
    "preparation": "准备",
    "service": "服务",
    "measurement": "测评",
    "orchestration": "编排入口",
}
_PHASE_ALIASES = {
    **{phase: phase for phase in PHASE_LABELS},
    **{label: phase for phase, label in PHASE_LABELS.items()},
    "环境准备": "preparation",
    "服务启动": "service",
    "测评运行": "measurement",
    "执行": "orchestration",
    "execution": "orchestration",
}
_PHASE_ORDER = {phase: index for index, phase in enumerate(PHASE_LABELS)}


@dataclass(frozen=True)
class ScriptReference:
    """Source of a reconstructed snippet and the inputs needed to understand it."""

    path: Path
    symbol: str = ""
    arguments: Sequence[str] = ()
    source_note: str | None = None


@dataclass(frozen=True)
class Command:
    """A native subprocess invocation owned by any experiment component."""

    phase: str
    component: str
    argv: Sequence[str]
    host: str | None = None
    container: str | None = None
    environment: Mapping[str, str] = field(default_factory=dict)
    cwd: Path | str | None = None
    config: Path | bytes | None = None
    temporary_directories: Sequence[str] = ()
    log: Path | None = None
    status: str | None = None
    facts: Mapping[str, object] = field(default_factory=dict)
    group: str | None = None
    bash: str | None = None
    reference: ScriptReference | None = None


@dataclass
class Report:
    facts: dict[str, Any] = field(default_factory=dict)
    commands: list[Command] = field(default_factory=list)
    artifacts: dict[Path, bytes] = field(default_factory=dict)
    group_order: tuple[str, ...] = ()
    samples: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    path_bases: dict[str, Path] = field(default_factory=dict)

    def local_path(self, path: Path) -> str:
        if not path.is_absolute() or not self.path_bases:
            return str(path)
        for label, root in self.path_bases.items():
            if path.is_relative_to(root):
                return f"[{label}] {path.relative_to(root)}"
        label, root = next(iter(self.path_bases.items()))
        return f"[{label}] {os.path.relpath(path, root)}"

    def add_command(self, command: Command) -> None:
        phase = _PHASE_ALIASES.get(command.phase)
        if phase is None:
            raise ValueError(f"{command.component} 使用了未知的复现阶段：{command.phase!r}")
        self.commands.append(command if phase == command.phase else replace(command, phase=phase))

    def add_artifact(self, path: Path, content: bytes | str) -> None:
        self.artifacts[path] = content.encode("utf-8") if isinstance(content, str) else content

    def ordered_commands(self) -> list[Command]:
        """Shared setup first, then each group's phases, then optional orchestration entrypoints."""
        groups = {group: i for i, group in enumerate(self.group_order, start=1)}

        def order(command: Command) -> tuple[int, int]:
            group = len(groups) + 1 if command.phase == "orchestration" else groups.get(command.group, 0)
            return group, _PHASE_ORDER[command.phase]

        return sorted(self.commands, key=order)
