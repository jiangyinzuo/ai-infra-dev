"""Locate experiment runs from systemd service invocations."""

import re
import shlex
import subprocess
from dataclasses import replace
from pathlib import Path

from aisbench.plan import stage_kind

from .run_source import (
    RunSource,
    argument,
    experiment_directory,
    experiment_sources,
    native_source,
    standalone_sources,
)


def _resolve_path(value: str | None, cwd: Path | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return cwd / path if cwd is not None else None


def _command_sources(unit, argv, cwd, mode, active, group=None, stage=None):
    if output := _resolve_path(argument(argv, "--output"), cwd):
        group = group or argument(argv, "--group")
        stage = stage or argument(argv, "--stage")
        if sources := experiment_sources(output, unit=unit, group=group, stage=stage, mode=mode, active=active):
            return sources
        if "aisbench" in argv and "run" in argv:
            return standalone_sources(output, unit=unit, group=group, mode=mode, stage=stage)
    return []


def _main_argv(props):
    try:
        data = Path(f"/proc/{int(props['MainPID'])}/cmdline").read_bytes()
    except (OSError, KeyError, ValueError):
        return []
    return data.rstrip(b"\0").decode(errors="surrogateescape").split("\0")


def _with_invocation_result(sources, props):
    result = props.get("Result")
    failed = (props.get("SubState") == "failed" or (result and result != "success")
              or (not result and props.get("ExecMainStatus", "0") != "0"))
    if not failed:
        return sources
    reports = []
    for source in sources:
        if (source.group_dir and source.directory is None and source.archive is None and source.exit_code is None
                and (source.stage is None or not (source.group_dir / f"{source.stage}.log").is_file())):
            source = replace(source, startup_failed=True)
        reports.append(source)
    return reports


def _unit_sources(systemctl, journalctl, unit, *, explicit, mode, requested_stage=None) -> list[RunSource]:
    details = subprocess.check_output([
        *systemctl, "show", "-p", "SubState", "-p", "InvocationID", "-p", "MainPID", "-p", "WorkingDirectory",
        "-p", "Result", "-p", "ExecMainStatus", "--", unit,
    ], text=True, timeout=5)
    props = dict(line.split("=", 1) for line in details.splitlines() if "=" in line)
    invocation = props.get("InvocationID")
    running = props.get("SubState") == "running" and bool(invocation)
    if not running and not explicit:
        return []
    cwd = Path(workdir) if (workdir := props.get("WorkingDirectory")) else (Path("/") if running else None)
    argv = _main_argv(props) if running else []
    if sources := _command_sources(unit, argv, cwd, mode, running, stage=requested_stage):
        return sources
    selector = [f"_SYSTEMD_INVOCATION_ID={invocation}"] if running else ["-u", unit, "-I"]
    journal = subprocess.run([
        *journalctl, "--no-pager", "-o", "cat", "--grep",
        r"本次部署日志在 |Current exp folder: |--output[= ]|^Step [0-9]+ .*/[^/ ]+ (started|exit=)",
        *selector,
    ], capture_output=True, text=True, timeout=5, check=False)
    no_matches = journal.returncode == 1 and not journal.stdout and (
        not journal.stderr or journal.stderr.startswith("No journal entry found for the invocation")
    )
    if not no_matches:
        journal.check_returncode()
    steps = re.findall(r"^Step \d+ ([^/\n]+)/([^/\s]+) (?:started|exit=\d+)$", journal.stdout, re.MULTILINE)
    group, stage = next(((g, s) for g, s in reversed(steps) if stage_kind(s) and mode in {"auto", stage_kind(s)}
                         and requested_stage in {None, s}), (None, None))
    stage = requested_stage or stage
    for line in reversed(journal.stdout.splitlines()):
        if marker := re.search(r"本次部署日志在 (.+)$", line):
            path = _resolve_path(marker[1].strip(), cwd)
            if path is not None and (sources := experiment_sources(path, unit=unit, mode=mode, group=group, stage=stage, active=running)):
                return sources if running else _with_invocation_result(sources, props)
        if "--output" in line:
            try:
                command = shlex.split(line)
            except ValueError:
                continue
            if sources := _command_sources(unit, command, cwd, mode, running, group, stage):
                return sources if running else _with_invocation_result(sources, props)
    if not requested_stage and (directory := experiment_directory(journal.stdout)):
        if (path := _resolve_path(directory, cwd)) is not None:
            return [native_source(path, unit, argv=argv)]
        raise ValueError(f"{unit} 的历史日志使用相对路径，但未找到工作目录，请直接指定结果路径")
    if not requested_stage and any(Path(word).name == "ais_bench" for word in argv):
        work = _resolve_path(argument(argv, "--work-dir"), cwd)
        if work and work.is_dir():
            runs = [p for p in work.iterdir() if p.is_dir()]
            return [native_source(max(runs, key=lambda p: p.stat().st_mtime_ns, default=work), unit, argv=argv)]
    return []


def discover(unit: str | None, *, system: bool, mode: str, stage=None) -> list[RunSource]:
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
    sources = [source for name in units for source in
               _unit_sources(systemctl, journalctl, name, explicit=unit is not None, mode=mode, requested_stage=stage)]
    if unit and not sources:
        raise ValueError(f"未从 {unit} 最后一次运行定位到 AISBench 结果，请指定预测文件、目录或归档")
    return sources
