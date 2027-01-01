"""One terminal renderer for independent operations with separate, unmodified logs."""

import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path


def _tail(log: Path, start: int, lines: int) -> str:
    """Read a bounded suffix, excluding any earlier launch in the same file."""
    try:
        with log.open("rb") as source:
            source.seek(max(start, source.seek(0, 2) - 65536))
            tail = source.read(65536).decode(errors="replace").splitlines()[-lines:]
    except OSError:
        return ""
    return "\n".join(tail)


def show_failure(log: Path, start: int = 0) -> None:
    print(f"失败日志 {log}（末尾最多 30 行）", flush=True)
    if tail := _tail(log, start, 30):
        print(re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", tail), flush=True)


@dataclass
class _Row:
    host: str
    log: Path
    start_byte: int = 0
    detail: str = ""
    started: float | None = None
    elapsed: float = 0
    status: str = ""


def _display(rows):
    if not sys.stdout.isatty() or os.environ.get("TERM") == "dumb":
        return None
    try:
        from rich.console import Console, Group
        from rich.live import Live
        from rich.panel import Panel
        from rich.text import Text
    except ImportError:
        return None

    console = Console(file=sys.stdout)

    def panels():
        visible = [(name, row) for name, row in rows.items() if row.started is not None]
        height = (console.height - 1) // max(1, len(visible))
        windows = []
        for name, row in visible:
            elapsed = row.elapsed if row.status else time.monotonic() - row.started
            header = Text(f"{name} · {row.host} · {row.detail} · {row.status or '进行中'} {elapsed:.0f}s")
            header.append(f"\n{row.log.absolute()}", style="dim")
            windows.append(header)
            lines = height - len(console.render_lines(header)) - 2
            if lines < 1:
                continue
            content = Text.from_ansi(_tail(row.log, row.start_byte, lines), no_wrap=True, overflow="ellipsis")
            windows.append(Panel(content, height=lines + 2, border_style="cyan"))
        return Group(*windows)

    return Live(console=console, get_renderable=panels, refresh_per_second=3, transient=True,
                redirect_stdout=False, redirect_stderr=False)


class LogWindows:
    """Only Rich renders live logs. Workers always write to their own files."""

    def __init__(self, phase: str, nodes):
        self.phase = phase
        self.rows = {name: _Row(host, log) for name, host, log in nodes}
        self.display = _display(self.rows)

    def __enter__(self):
        if self.display:
            print(f"{self.phase}，日志目录 {next(iter(self.rows.values())).log.parent}", flush=True)
            self.display.start()
        return self

    def start(self, name: str, detail: str = "", *, start_byte: int = 0) -> None:
        row = self.rows[name]
        row.start_byte = start_byte
        row.detail = detail or self.phase
        row.started = time.monotonic()
        if self.display:
            self.display.refresh()
        else:
            print(f"{name} {row.host} 开始 {row.detail}，日志 {row.log}", flush=True)

    def finish(self, name: str, status: str = "通过") -> None:
        row = self.rows[name]
        row.elapsed = time.monotonic() - row.started
        row.status = status
        if not self.display:
            self._summary(name, row)

    def _summary(self, name, row):
        print(f"{name} {self.phase}{row.status}（{row.host}，{row.elapsed:.1f}s）", flush=True)

    def __exit__(self, *_):
        if self.display:
            self.display.stop()
        for name, row in self.rows.items():
            if row.started is None:
                continue
            if not row.status:
                self.finish(name, "已中止")
            if self.display:
                self._summary(name, row)
            if row.status in {"失败", "超时"}:
                show_failure(row.log, row.start_byte)
