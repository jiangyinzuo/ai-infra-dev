"""Reproduce the MemCache configuration and the shared pool for selected clients."""

from __future__ import annotations

import hashlib
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...memcache_meta_service import (
    LOCAL_CONFIG_REL,
    META_CONFIG_REL,
    apply_memcache_plan,
    build_memcache_plan,
    memcache_roles,
    meta_service_command,
)
from ...records import launch_services, read_object
from ...topology import backend_roles
from ..context import Context
from ..report import Command, Report


@dataclass(frozen=True)
class Client:
    group: str
    role: str
    launch: dict[str, Any]


def _shell_path(target: str) -> str:
    if target == "~":
        return '"$HOME"'
    if target.startswith("~/"):
        return f'"$HOME"{shlex.quote(target[1:])}'
    return shlex.quote(target)


def _heredoc_delimiter(content: str) -> str:
    delimiter = "EOF"
    lines = set(content.splitlines())
    while delimiter in lines:
        delimiter = f"MEMCACHE_{delimiter}"
    return delimiter


def _write_config_command(target: str, content: str) -> tuple[list[str], str]:
    delimiter = _heredoc_delimiter(content)
    body = content if content.endswith("\n") else content + "\n"
    path_expr = _shell_path(target)
    bash = (
        f'mkdir -p -- "$(dirname -- {path_expr})"\n'
        f"cat <<'{delimiter}' > {path_expr}\n"
        f"{body}"
        f"{delimiter}"
    )
    argv = ["bash", "-ec", bash, "memcache-config", target]
    return argv, bash


def _verify_config_command(target: str, digest: str | None) -> tuple[list[str], str]:
    path_expr = _shell_path(target)
    if digest:
        bash = f"printf '%s  %s\\n' {shlex.quote(digest)} {path_expr} | sha256sum -c -"
        return ["bash", "-ec", bash, "memcache-verify", target], bash
    bash = f"sha256sum -- {path_expr}"
    return ["sha256sum", "--", target], bash


def _clients(ctx: Context, group: str) -> tuple[str, ...]:
    if ctx.evidence_directory is None:
        return memcache_roles(ctx.config, [group], ctx.manifest.parent)
    scenarios = {}
    for role in backend_roles(ctx.config):
        archived = ctx.evidence_directory / group / f"{role}.yaml"
        if ctx.actual_run and archived.is_file() and archived.resolve().is_relative_to(ctx.evidence_directory):
            scenarios[role] = {"config": str(archived)}
        else:
            scenarios[role] = ctx.config["groups"][group][role]
    return memcache_roles({"groups": {group: scenarios}}, [group], ctx.manifest.parent)


def _configuration(
    ctx: Context,
    report: Report,
    group: str,
    role: str,
    node: Mapping[str, Any],
    target: str,
    relative: Path,
    generated: str | None,
) -> None:
    facts: dict[str, Any] = {"容器配置路径": target}
    sample = ctx.source.get("environments", {}).get(group, {}).get(role, {})
    if any(sample.get(key, {}).get("identifier") not in (None, node[key]) for key in ("host", "container")):
        sample = {}
    captured = next((item for item in sample.get("configs") or () if item.get("path") == target), {})
    content = captured.get("content")
    if content is not None:
        facts["配置来源"] = "prepare 环境采样"
    elif generated is not None and ctx.evidence_directory is None:
        content = generated
        facts["配置来源"] = "按所选部署组生成"
    if (
        content is None
        and ctx.runtime_directory is not None
        and Path(target) == ctx.role_runtime(role) / relative
    ):
        stored = ctx.runtime_directory / relative
        if stored.is_file():
            content = stored.read_text(encoding="utf-8")
            facts["配置来源"] = report.local_path(stored)
    digest = captured.get("sha256")
    if digest:
        facts["记录 SHA-256"] = digest
    if content is not None:
        actual_digest = hashlib.sha256(content.encode()).hexdigest()
        if digest and digest != actual_digest:
            content = None
            facts["配置来源"] = "内容与记录 SHA-256 不一致，需提供匹配的配置"
        else:
            facts["SHA-256"] = actual_digest
    if content is None:
        argv, bash = _verify_config_command(target, digest)
        facts.setdefault("配置来源", "需提供已有的容器配置，未保存文件内容")
    else:
        report.add_artifact(Path(group) / role / Path(target).name, content)
        argv, bash = _write_config_command(target, content)
    report.add_command(Command(
        phase="preparation",
        component=f"MemCache {role} {relative.name}",
        host=node["host"],
        container=node["container"],
        argv=argv,
        bash=bash,
        facts=facts,
    ))


def _selected_clients(ctx: Context, run: Path | None) -> list[Client]:
    clients: list[Client] = []
    for group in ctx.groups:
        directory = run / group if run else None
        launches = launch_services(directory) if directory and (directory / "launch.json").is_file() else {}
        clients.extend(Client(group, role, launches.get(role, {})) for role in _clients(ctx, group))
    return clients


def _client_configs(ctx: Context, report: Report, clients: Sequence[Client], generated: Mapping[Path, str]) -> None:
    config = ctx.config
    seen: set[tuple[str, str, str]] = set()
    for client in clients:
        group, role, launch = client.group, client.role, client.launch
        environment = launch.get("env")
        if environment is None:
            environment = {**(config.get("env") or {}), **(config[role].get("env") or {})}
        path = environment.get("MMC_LOCAL_CONFIG_PATH")
        if not path:
            report.facts.setdefault("MemCache 客户端配置", {})[f"{group}/{role}"] = "未记录 MMC_LOCAL_CONFIG_PATH"
            continue
        node = {**config[role], **launch}
        key = node["host"], node["container"], path
        if key not in seen:
            seen.add(key)
            _configuration(ctx, report, group, role, node, path, LOCAL_CONFIG_REL, generated.get(LOCAL_CONFIG_REL))


def _recorded_status(record: Mapping[str, Any], facts: dict[str, Any]) -> str:
    state = record["status"]
    if state == "ready":
        if (ready_seconds := record.get("ready_seconds")) is not None:
            facts["就绪耗时"] = f"{ready_seconds:.1f}s"
        return "启动后已观测到端口就绪"
    if state == "failed":
        code = record.get("exit_code")
        return f"启动后提前退出（{code}）" if code is not None else "启动后提前退出"
    if state == "timeout":
        return "等待端口就绪超时"
    return "已尝试启动，就绪未记录"


def _meta_service(
    ctx: Context,
    report: Report,
    service: Mapping[str, Any],
    record: Mapping[str, Any],
    owner: str,
    group: str,
    generated: Mapping[Path, str],
    run: Path | None,
) -> None:
    node = {**ctx.config[owner], **record}
    environment = record.get("env")
    path = (environment or {}).get("MMC_META_CONFIG_PATH") or record.get("config") or service.get("config")
    facts: dict[str, Any] = {
        "服务角色": owner,
        "监听端口": dict(record.get("ports") or service.get("ports") or {}),
        "地址": record.get("address", service.get("address", "127.0.0.1")),
    }
    if path:
        _configuration(ctx, report, group, owner, node, path, META_CONFIG_REL, generated.get(META_CONFIG_REL))
    else:
        facts["配置路径"] = "未记录 MMC_META_CONFIG_PATH"
    log = run / "memcache-meta.log" if run else None
    log = log if log and log.is_file() else None
    if record.get("command"):
        argv = record["command"]
        environment = record["env"]
        status = _recorded_status(record, facts)
    elif path:
        argv, environment = meta_service_command({**service, "config": path})
        status = "计划，未见本次启动记录" if run else "计划，所选部署组共用一个服务"
    else:
        report.facts["MemCache MetaService"] = facts
        return
    report.add_command(Command(
        phase="service",
        component="MemCache MetaService",
        host=node["host"],
        container=node["container"],
        argv=argv,
        environment=environment,
        status=status,
        facts=facts,
        log=log,
    ))


def build(ctx: Context, report: Report) -> None:
    config = ctx.config
    roles = backend_roles(config)
    if not all(config.get(role) is not None for role in roles):
        return
    run = ctx.evidence_directory if ctx.actual_run else None
    record = read_object(run / "memcache-meta-launch.json") if run else {}
    service = config.get("memcache_meta_service") or {}
    clients = _selected_clients(ctx, run)
    if not clients:
        return
    generated: dict[Path, str] = {}
    if ctx.evidence_directory is None:
        roots = {role: ctx.role_runtime(role) for role in roles}
        plan = build_memcache_plan(config, ctx.groups, ctx.manifest.parent, roots, preview=True)
        if plan is not None:
            # Apply the preview plan so downstream engine adapters inspect the same MMC_LOCAL_CONFIG_PATH.
            apply_memcache_plan(config, plan)
            generated = {item.relative_path: item.content for item in plan.files}
    _client_configs(ctx, report, clients, generated)
    owner = record.get("role") or service.get("role")
    if owner:
        _meta_service(ctx, report, service, record, owner, clients[0].group, generated, run)
    else:
        report.facts["MemCache MetaService"] = "使用外部池，清单未指定托管服务"
