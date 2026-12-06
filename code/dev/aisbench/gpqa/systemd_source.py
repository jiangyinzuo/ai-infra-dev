"""Locate AISBench results from a systemd service invocation."""

import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunSource:
    unit: str
    directory: Path | None
    decode: tuple[str, str] | None = None
    group: str | None = None


def _output_directory(argv: list[str], cwd: Path | None) -> Path | None:
    if "multi-machine-pd-experiment" not in argv:
        return None
    options = argv[argv.index("multi-machine-pd-experiment") + 1:]
    if options[:1] == ["run"]:
        options = options[1:]
    elif not options or not options[0].startswith("--"):
        return None
    # 历史 systemd 日志保留旧命令行，用于定位已结束实验的归档。
    args = iter(options)
    for arg in args:
        if arg.startswith("--output="):
            return _resolve_path(arg.split("=", 1)[1], cwd)
        if arg == "--output":
            return _resolve_path(next(args, ""), cwd)
    return None


def _resolve_path(value: str, cwd: Path | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return cwd / path if cwd is not None else None


def _experiment_directory(text: str) -> str | None:
    entries = re.findall(r"Current exp folder: (.+)$", text, re.MULTILINE)
    return entries[-1].strip() if entries else None


def _pd_source(unit: str, output: Path, group: str, *, running: bool) -> RunSource | None:
    group_dir = output / group
    archive = group_dir / "aisbench-results.tar.gz"
    if archive.is_file():
        return RunSource(unit, archive, group=group)
    log = group_dir / "accuracy.log"
    try:
        directory = _experiment_directory(log.read_text(encoding="utf-8", errors="replace"))
    except FileNotFoundError:
        directory = None
    if directory is None:
        return RunSource(unit, None, group=group) if running else None
    import yaml

    node = yaml.safe_load((output / "deployment.yaml").read_bytes())["decode"]
    return RunSource(unit, Path(directory), (node["host"], node["container"]), group)


def _argument_value(argv: list[str], option: str) -> str | None:
    for index, value in enumerate(argv):
        if value == option:
            return argv[index + 1] if index + 1 < len(argv) else None
        if value.startswith(option + "="):
            return value.split("=", 1)[1]
    return None


def _running_source(unit: str, props: dict[str, str], cwd: Path, group: str | None = None) -> RunSource | None:
    try:
        cmdline = Path(f"/proc/{int(props['MainPID'])}/cmdline").read_bytes()
    except (OSError, KeyError, ValueError):
        return None
    argv = cmdline.decode(errors="surrogateescape").split("\0")
    output = _output_directory(argv, cwd)
    group = group or _argument_value(argv, "--group")
    if output is None or group is None or group in {".", ".."}:
        return None
    return _pd_source(unit, output, group, running=True)


def _unit_source(systemctl: list[str], journalctl: list[str], unit: str, *, explicit: bool) -> RunSource | None:
    details = subprocess.check_output([
        *systemctl, "show", "-p", "SubState", "-p", "InvocationID", "-p", "MainPID", "-p", "WorkingDirectory",
        "--", unit,
    ], text=True, timeout=5)
    props = dict(line.split("=", 1) for line in details.splitlines() if "=" in line)
    invocation = props.get("InvocationID")
    running = props.get("SubState") == "running" and bool(invocation)
    if not running and not explicit:
        return None
    cwd = Path(workdir) if (workdir := props.get("WorkingDirectory")) else (Path("/") if running else None)
    selector = [f"_SYSTEMD_INVOCATION_ID={invocation}"] if running else ["-u", unit, "-I"]
    journal = subprocess.run([
        *journalctl, "--no-pager", "-o", "cat", "--grep",
        r"Current exp folder: |multi-machine-pd-experiment |^Step [0-9]+ .*/accuracy (started|exit=)",
        *selector,
    ], capture_output=True, text=True, timeout=5)
    no_matches = journal.returncode == 1 and not journal.stdout and (
        not journal.stderr or journal.stderr.startswith("No journal entry found for the invocation")
    )
    if no_matches:
        return _running_source(unit, props, cwd) if running else None
    journal.check_returncode()
    if directory := _experiment_directory(journal.stdout):
        if (path := _resolve_path(directory, cwd)) is not None:
            return RunSource(unit, path)
        if not running:
            raise ValueError(f"{unit} 的历史日志使用相对路径，但未找到工作目录，请直接指定结果路径")
    steps = re.findall(r"^Step \d+ ([^/]+)/accuracy (started|exit=\d+)$", journal.stdout, re.MULTILINE)
    if not steps:
        return _running_source(unit, props, cwd) if running else None
    if running and steps[-1][1] != "started":
        return None
    group = steps[-1][0]
    if group in {".", ".."}:
        return None
    for line in reversed(journal.stdout.splitlines()):
        if "multi-machine-pd-experiment " not in line:
            continue
        try:
            argv = shlex.split(line)
        except ValueError:
            continue
        if output := _output_directory(argv, cwd):
            return _pd_source(unit, output, group, running=running)
    return _running_source(unit, props, cwd, group) if running else None


def discover(unit: str | None, *, system: bool) -> list[RunSource]:
    scope = [] if system else ["--user"]
    systemctl = ["systemctl", *scope]
    journalctl = ["journalctl", *scope] if not system else ["journalctl", "--system"]
    if unit:
        units = [unit]
    else:
        running = subprocess.check_output([
            *systemctl, "list-units", "--type=service", "--state=running", "--plain", "--no-legend", "--no-pager",
        ], text=True, timeout=5)
        units = [line.split()[0] for line in running.splitlines() if line.strip()]
    sources = [source for name in units
               if (source := _unit_source(systemctl, journalctl, name, explicit=unit is not None)) is not None]
    if unit and not sources:
        raise ValueError(f"未从 {unit} 最后一次运行定位到 AISBench 结果，请指定预测文件、目录或归档")
    return sources
