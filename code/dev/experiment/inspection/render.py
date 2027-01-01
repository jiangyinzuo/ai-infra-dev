"""Render an ordered reproduction report and references to its local artifacts."""

import hashlib
from pathlib import Path

import yaml
from ai_infra_dev.common.terminal import title

from ..command_display import format_invocation, show_command
from .report import PHASE_LABELS, Command, Report, ScriptReference


def _show_reference(ref: ScriptReference, command: Command, report: Report, preview: bool) -> None:
    if command.host:
        print("  目标：" + "/".join(filter(None, (command.host, command.container))))
    if command.cwd is not None:
        print(f"  工作目录：{command.cwd}")
    if command.log is not None:
        print(f"  本地日志：{report.local_path(command.log)}")
    location = report.local_path(ref.path)
    print(f"  实现：{location}" + (f"#{ref.symbol}" if ref.symbol else ""))
    if ref.source_note:
        print(f"  实现来源：{ref.source_note}")
    if command.environment:
        print("  环境：" + format_invocation((), command.environment, preview=preview))
    if ref.arguments:
        print("  参数：" + format_invocation(ref.arguments, preview=preview))


def _show_command(command: Command, report: Report, preview: bool) -> None:
    heading = " · ".join(part for part in (PHASE_LABELS[command.phase], command.group, command.component) if part)
    print(title(f"【{heading}】"))
    for key, value in command.facts.items():
        print(f"{key}：{value}")
    if command.status:
        print(f"状态：{command.status}")
    if command.reference is not None:
        _show_reference(command.reference, command, report, preview)
    elif command.argv and command.host is not None and command.container is not None:
        config = command.config
        show_command(None, command.argv, host=command.host, container=command.container,
                     environment=command.environment, cwd=command.cwd, config_file=config,
                     temp_dirs=command.temporary_directories, log=command.log, preview=preview,
                     bash=command.bash, config_label=report.local_path(config) if isinstance(config, Path) else None)
    elif command.argv:
        if command.host is not None:
            print(f"目标宿主机：{command.host}")
        if command.cwd is not None:
            print(f"工作目录：{command.cwd}")
        if command.log is not None:
            print(f"本地日志：{report.local_path(command.log)}")
        print("命令：" + (command.bash or format_invocation(command.argv, command.environment, preview=preview)))


def _show_artifact(path: Path, content: bytes, label: str) -> None:
    metadata = f"{label}；大小={len(content)}；SHA-256={hashlib.sha256(content).hexdigest()}"
    if path.suffix == ".py":
        print(f"Python 配置：{metadata}")
        return
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        print(f"配置二进制：{metadata}")
        return
    print(f"原生配置：{metadata}")
    print(text.rstrip("\n"))
    print("── 配置结束 ──")


def render(report: Report, *, preview: bool = False) -> None:
    if report.path_bases:
        print(title("【本地路径基准】"))
        for label, root in report.path_bases.items():
            print(f"  [{label}] {root}")
    for name, value in report.facts.items():
        print(title(f"【{name}】"))
        print(value if isinstance(value, str) else yaml.safe_dump(value, allow_unicode=True, sort_keys=False).rstrip())
    for command in report.ordered_commands():
        _show_command(command, report, preview)
    for path, content in report.artifacts.items():
        _show_artifact(path, content, report.local_path(path))
