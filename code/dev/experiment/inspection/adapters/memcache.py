"""Reproduce the MemCache configuration and the shared pool for selected clients."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...memcache_meta_service import (
    _LOCAL_CONFIG,
    _META_CONFIG,
    _memcache_roles,
    resolve_memcache_configs,
    meta_service_command,
)
from ...records import launch_services, read_object
from ..context import Context
from ..report import Command, Report


_WRITE_CONFIG = '''import os, sys, tempfile
from pathlib import Path
path = Path(sys.argv[1]).expanduser()
content = sys.argv[2].encode('utf-8')
path.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=path.parent) as directory:
    staged = Path(directory) / 'config'
    staged.write_bytes(content)
    try:
        os.link(staged, path)
    except FileExistsError:
        if path.read_bytes() != content:
            sys.exit(f'已有 MemCache 配置内容不同：{path}')'''


@dataclass(frozen=True)
class Client:
    group: str
    role: str
    launch: dict[str, Any]


def _clients(ctx: Context, group: str, launches: dict[str, dict]) -> tuple[tuple[str, ...], list[str]]:
    """Use the archived native scenario even if its original prepare directory moved."""
    roles = ('prefill', 'decode')
    if ctx.evidence_directory is None:
        return _memcache_roles(ctx.config, [group], ctx.manifest.parent), []
    scenarios = {}
    missing = []
    directory = ctx.frozen_root.parent if ctx.frozen_root else ctx.manifest.parent
    for role in roles:
        settings = ctx.config['groups'][group][role]
        reference = settings.get('config', settings) if isinstance(settings, dict) else settings
        archived = ctx.evidence_directory / group / f'{role}.yaml'
        if ctx.actual_run and archived.is_file() and archived.resolve().is_relative_to(ctx.evidence_directory):
            reference = str(archived)
        elif isinstance(reference, str):
            local = (directory / reference).resolve()
            if ctx.frozen_root and local.is_relative_to(ctx.frozen_root) and local.is_file():
                reference = str(local)
            else:
                reference = {}
                missing.append(role)
        scenarios[role] = {'config': reference}
    clients = _memcache_roles({'groups': {group: scenarios}}, [group], ctx.manifest.parent)
    # An older run may retain only launch settings. A captured client path is
    # supporting evidence when the native scenario itself is no longer available.
    clients += tuple(role for role in missing if launches.get(role, {}).get('env', {}).get('MMC_LOCAL_CONFIG_PATH'))
    return clients, missing


def _configuration(ctx: Context, report: Report, group: str, role: str, node: dict, path: str,
                   relative: Path, generated: str | None) -> None:
    target = str(path)
    facts = {'容器配置路径': target}
    sample = ctx.source.get('environments', {}).get(group, {}).get(role, {})
    if any(sample.get(key, {}).get('identifier') not in (None, node[key]) for key in ('host', 'container')):
        sample = {}
    captured = next((item for item in sample.get('configs') or () if item.get('path') == target), {})
    content = captured.get('content')
    if content is not None:
        facts['配置来源'] = 'prepare 环境采样'
    elif generated is not None and ctx.evidence_directory is None:
        content = generated
        facts['配置来源'] = '按所选部署组生成'
    if (content is None and ctx.runtime_directory is not None and ctx.frozen_root is None
            and Path(target) == ctx.role_runtime(role) / relative):
        stored = ctx.runtime_directory / relative
        if stored.is_file():
            content = stored.read_text(encoding='utf-8')
            facts['配置来源'] = report.local_path(stored)
    if content is None and ctx.frozen_root and Path(target) == ctx.checkout(role) / relative:
        local = (ctx.frozen_root / relative).resolve()
        if local.is_relative_to(ctx.frozen_root) and local.is_file():
            content = local.read_text(encoding='utf-8')
            facts['配置来源'] = report.local_path(local)
    digest = captured.get('sha256')
    if digest:
        facts['记录 SHA-256'] = digest
    if content is not None:
        actual_digest = hashlib.sha256(content.encode()).hexdigest()
        if digest and digest != actual_digest:
            content = None
            facts['配置来源'] = '内容与记录 SHA-256 不一致，需提供匹配的配置'
        else:
            facts['SHA-256'] = actual_digest
    if content is None:
        verify = '''import hashlib, sys
from pathlib import Path
path = Path(sys.argv[1]).expanduser()
with path.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
print(digest, path)
if sys.argv[2] and digest != sys.argv[2]:
    sys.exit('MemCache 配置与记录 SHA-256 不一致')'''
        argv = ['python3', '-c', verify, target, digest or '']
        facts.setdefault('配置来源', '需提供已有的容器配置，未保存文件内容')
    else:
        report.add_artifact(Path(group) / role / Path(target).name, content)
        argv = ['python3', '-c', _WRITE_CONFIG, target, content]
    report.add_command(Command(phase='preparation', component=f'MemCache {role} {relative.name}',
                               host=node['host'], container=node['container'], argv=argv, facts=facts))


def _selected_clients(ctx: Context, run: Path | None) -> tuple[list[Client], list[str]]:
    clients, unknown = [], []
    for group in ctx.groups:
        directory = run / group if run else None
        launches = launch_services(directory) if directory and (directory / 'launch.json').is_file() else {}
        roles, missing = _clients(ctx, group, launches)
        unknown.extend(f'{group}/{role}' for role in missing)
        clients.extend(Client(group, role, launches.get(role, {})) for role in roles)
    return clients, unknown


def _client_configs(ctx: Context, report: Report, clients: Sequence[Client], generated: dict[Path, str]) -> None:
    config = ctx.config
    seen = set()
    for client in clients:
        group, role, launch = client.group, client.role, client.launch
        environment = launch.get('env')
        if environment is None:
            environment = {**(config.get('env') or {}), **(config[role].get('env') or {})}
        path = environment.get('MMC_LOCAL_CONFIG_PATH')
        if not path:
            report.facts.setdefault('MemCache 客户端配置', {})[f'{group}/{role}'] = '未记录 MMC_LOCAL_CONFIG_PATH'
            continue
        node = {**config[role], **launch}
        key = node['host'], node['container'], path
        if key not in seen:
            seen.add(key)
            _configuration(ctx, report, group, role, node, path, _LOCAL_CONFIG, generated.get(_LOCAL_CONFIG))


def _meta_service(ctx: Context, report: Report, service: dict, record: dict, owner: str, group: str,
                  generated: dict[Path, str], run: Path | None) -> None:
    node = {**ctx.config[owner], **record}
    environment = record.get('env')
    path = (environment or {}).get('MMC_META_CONFIG_PATH') or record.get('config') or service.get('config')
    ports = record.get('ports', service.get('ports', []))
    facts = {'服务角色': owner, '监听端口': ports,
             '地址': record.get('address', service.get('address', '127.0.0.1'))}
    if path:
        _configuration(ctx, report, group, owner, node, path, _META_CONFIG, generated.get(_META_CONFIG))
    else:
        facts['配置路径'] = '未记录 MMC_META_CONFIG_PATH'
    log = run / 'memcache-meta.log' if run else None
    log = log if log and log.is_file() else None
    if record.get('reused') or record.get('external'):
        argv = ['ss', '-lnt']
        status = '复用已有服务，核对监听端口'
        environment = {}
    elif record.get('command'):
        argv = record['command']
        status = '有启动记录，未记录就绪结果'
        if environment is None:
            facts['环境来源'] = '启动记录缺少环境，按配置路径还原'
            environment = meta_service_command({'config': path})[1] if path else {}
    elif path:
        argv, environment = meta_service_command({'config': path})
        status = '计划，未见本次启动记录' if run else '计划，所选部署组共用一个服务'
        if log:
            status = '有服务日志，启动参数按冻结清单还原，就绪状态未知'
    else:
        report.facts['MemCache MetaService'] = facts
        return
    report.add_command(Command(phase='service', component='MemCache MetaService', host=node['host'],
                               container=node['container'], argv=argv, environment=environment,
                               status=status, facts=facts, log=log))


def build(ctx: Context, report: Report) -> None:
    config = ctx.config
    if 'prefill' not in config or 'decode' not in config:
        return
    run = ctx.evidence_directory if ctx.actual_run else None
    record = read_object(run / 'memcache-meta-launch.json') if run else {}
    service = config.get('memcache_meta_service') or {}
    clients, unknown = _selected_clients(ctx, run)
    if not clients:
        if unknown and (service or record):
            report.facts['MemCache 部署组'] = f'缺少场景配置，无法确认哪些角色使用池：{", ".join(unknown)}'
        if not (record and unknown and set(ctx.groups) == set(config['groups'])):
            return
    generated = {}
    if ctx.evidence_directory is None and service.get('local_service') is not None:
        for client in clients:
            config[client.role].setdefault('env', {})
        roots = {role: ctx.role_runtime(role) for role in ('prefill', 'decode')}
        generated = resolve_memcache_configs(config, ctx.groups, ctx.manifest.parent, roots)
    _client_configs(ctx, report, clients, generated)
    owner = record.get('role') or service.get('role')
    if owner:
        group = clients[0].group if clients else ctx.groups[0]
        _meta_service(ctx, report, service, record, owner, group, generated, run)
    else:
        report.facts['MemCache MetaService'] = '使用外部池，清单未指定托管服务'
