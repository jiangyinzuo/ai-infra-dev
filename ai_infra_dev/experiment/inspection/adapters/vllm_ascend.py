"""Recover vLLM-Ascend preparation and service commands from a plan or a run archive."""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path
from typing import Any

import yaml
from ai_infra_dev.dev.serve_config.native import render_scenario
from ai_infra_dev.common.remote import REPO_ROOT

from ...deployment import ascend_worktree, core_worktree
from ...orchestration.freeze_sources import WORKSPACE
from ...records import launch_services, read_object, service_log_path
from ...remote_process import expand_home
from ...topology import backend_roles
from ..context import Context
from ..report import Command, Report
from .vllm_prepare import add_preparation


def _selected_revision(ctx: Context, key: str, name: str | None) -> str | None:
    if not name:
        return None
    if Path(name).name != name or name in {'.', '..', '.git'}:
        raise ValueError(f'无效的工作树名称 {name!r}')
    revisions = ctx.source.setdefault(key, {})
    if name not in revisions and ctx.evidence_directory is None:
        workspace = REPO_ROOT / WORKSPACE
        path = workspace / name
        if path.resolve().parent == workspace.resolve() and (path / '.git').exists():
            result = subprocess.run(['git', '-C', str(path), 'rev-parse', '--verify', 'HEAD'],
                                    capture_output=True, text=True, check=False)
            if result.returncode == 0:
                revisions[name] = result.stdout.strip()
    return revisions.get(name)


def _input_model(argv: list[str], fallback: str) -> str:
    # The tiny-model launcher passes the original model as bash -c's first positional argument.
    if argv[:2] == ['bash', '-c'] and len(argv) > 4 and 'VLLM_TINY_MODEL_DIR' in argv[2]:
        return argv[4]
    if 'serve' in argv and argv.index('serve') + 1 < len(argv):
        return argv[argv.index('serve') + 1]
    return fallback


def _safe_file(path: Path, root: Path | None) -> bool:
    return root is not None and path.resolve().is_relative_to(root.resolve()) and path.is_file()


def _status(timing: dict[str, Any]) -> str:
    if timing.get('reused'):
        return '复用已有服务，本组没有重新启动'
    if timing.get('ready_offset_seconds') is not None:
        return '启动后已观测到服务就绪'
    if timing.get('launch_offset_seconds') is not None:
        return '已尝试启动，就绪未记录'
    return '已记录启动命令，未记录是否启动'


def _captured_config(sample: dict[str, Any], target: str | None) -> str | None:
    return next((item['content'] for item in sample.get('configs') or ()
                 if target and item.get('path') == target and item.get('content') is not None), None)


def _scenario(ctx: Context, directory: Path, archived: Path | None, ref: str | dict,
              snapshot: dict[str, Any], role: str, sample: dict[str, Any]) -> str | dict:
    if ctx.evidence_directory is None:
        return ref
    if archived and _safe_file(archived, ctx.evidence_directory):
        return yaml.safe_load(archived.read_bytes())
    if isinstance(ref, dict) or _safe_file(directory / ref, ctx.frozen_root):
        return ref
    local, remote = snapshot.get('local'), snapshot.get('remote', {}).get(role)
    if local and remote and Path(ref).is_relative_to(local):
        target = Path(remote) / Path(ref).relative_to(local)
        content = _captured_config(sample, str(target))
        if content is not None:
            return yaml.safe_load(content)
    raise FileNotFoundError(f'{role} 缺少冻结配置 {ref}')


def _service_plan(ctx: Context, group: str, roles: tuple[str, ...], directory: Path, root: Path | None,
                  revision: str | None, core_revision: str | None,
                  samples: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    deploy = importlib.import_module('ai_infra_dev.experiment.vllm-ascend.deploy')
    snapshot = ctx.source.get('script_snapshot') or {}
    remote = snapshot.get('remote', {})
    config_directory = ctx.source_manifest.parent if ctx.source_manifest is not None else directory
    settings = dict(ctx.config['groups'][group])
    for role in roles:
        ref = settings[role]['config']
        archived = root / f'{role}.yaml' if root else None
        settings[role] = {'config': _scenario(ctx, config_directory, archived, ref, snapshot, role, samples.get(role, {}))}
    config = {**ctx.config, 'groups': {**ctx.config['groups'], group: settings},
              **{role: {**ctx.config[role], 'home': str(ctx.home(role))} for role in roles}}
    source_dirs = [Path(remote[role]) if role in remote else ctx.role_runtime(role) / 'sources' for role in roles]
    services = deploy.services(config, group, config_directory, dry_run=True, source_dirs=source_dirs,
                               expected_commit=revision, expected_core_commit=core_revision,
                               source_root=ctx.frozen_root)
    plans = {}
    for service in services:
        plans[service.role] = {**vars(service), 'env': service.environment, 'cwd': service.worktree}
        if ctx.evidence_directory is None and service.role in ctx.live_containers:
            environment = importlib.import_module('ai_infra_dev.experiment.vllm-ascend.environment')
            fallback = expand_home(config[service.role]['model'], ctx.home(service.role))
            samples[service.role] = environment.sample_environment(config, service, _input_model(service.command, fallback))
    return plans


def _service_entry(planned: dict[str, Any], record: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    entry = planned.copy()
    git = sample.get('git') or {}
    for field, revision in (('worktree', 'commit'), ('core', 'core_commit')):
        info = git.get(field) or {}
        if info.get('path'):
            entry[field] = info['path']
        if info.get('revision'):
            entry[revision] = info['revision']
    if planned:
        entry['cwd'] = entry.get('worktree')
    sampled_python = (sample.get('container', {}).get('selected_python') or {}).get('path')
    if sampled_python:
        entry['python'] = sampled_python
    entry.update(record)
    if record.get('cwd') and 'worktree' not in record:
        entry['worktree'] = record['cwd']
    argv = record.get('command') or []
    if not record.get('python') and 'vllm.entrypoints.cli.main' in argv:
        index = argv.index('vllm.entrypoints.cli.main')
        if index >= 2 and argv[index - 1] == '-m':
            entry['python'] = argv[index - 2]
    return entry


def _service_config(ctx: Context, directory: Path, root: Path | None, group: str, role: str,
                    planned: dict[str, Any], entry: dict[str, Any], sample: dict[str, Any]) -> Path | bytes | None:
    if root and _safe_file(root / f'{role}.yaml', ctx.evidence_directory):
        return root / f'{role}.yaml'
    if planned.get('config_file') is not None:
        return planned['config_file']
    content = _captured_config(sample, entry.get('config_file'))
    if content is not None:
        return content.encode('utf-8')
    ref = ctx.config['groups'][group][role]['config']
    if isinstance(ref, str) and _safe_file(directory / ref, ctx.frozen_root):
        return directory / ref
    if isinstance(ref, dict):
        return render_scenario(ref)
    return None


def _service_facts(ctx: Context, role: str, entry: dict[str, Any], config: Path | bytes | None) -> dict[str, Any]:
    facts = {'vLLM-Ascend': entry.get('commit') or '镜像安装或未记录',
             'vLLM Core': entry.get('core_commit') or '镜像安装或未记录'}
    if role == 'proxy':
        if entry.get('coordinator'):
            facts['Coordinator'] = entry['coordinator']
        return facts
    node = ctx.config[role]
    requested = node['devices']
    devices = (entry.get('env') or {}).get('ASCEND_RT_VISIBLE_DEVICES')
    if isinstance(requested, int) and (entry.get('auto_device_count') or devices is None):
        devices, count = '启动时自动选择', requested
    else:
        if devices is None:
            devices = ','.join(map(str, requested))
        count = len(devices.split(',')) if devices else 0
    facts.update({'模型': entry['model'], 'Tokenizer': entry['model'], '设备 ID': devices,
                  '设备数': count, '镜像': node.get('image'),
                  '服务解释器': str(entry.get('python') or '镜像 vllm')})
    if entry.get('config_file') and config is None:
        facts['配置输入'] = f"需提供记录的容器文件 {entry['config_file']}，归档未保存内容"
    argv = entry['command']
    if '--tokenizer' in argv and argv.index('--tokenizer') + 1 < len(argv):
        facts['Tokenizer'] = argv[argv.index('--tokenizer') + 1]
    benchmark_tokenizer = (ctx.config.get('benchmark') or {}).get('tokenizer_path')
    if benchmark_tokenizer:
        facts['测评 Tokenizer'] = expand_home(benchmark_tokenizer, ctx.home(role))
    return facts


def _build_group(ctx: Context, report: Report, group: str, roles: tuple[str, ...]) -> None:
    run = ctx.evidence_directory if ctx.actual_run else None
    root = run / group if run else None
    recorded = launch_services(root) if root and _safe_file(root / 'launch.json', run) else {}
    timing = read_object(root / 'startup.json').get('services', {}) if root and _safe_file(root / 'startup.json', run) else {}
    samples = dict(ctx.source.get('environments', {}).get(group, {}))
    ascend, core = ascend_worktree(ctx.config, group), core_worktree(ctx.config, group)
    revision = _selected_revision(ctx, 'revisions', ascend)
    core_revision = _selected_revision(ctx, 'core_revisions', core)
    expected = (*roles, 'proxy') if len(roles) > 1 else roles
    directory = ctx.frozen_root.parent if ctx.frozen_root else ctx.manifest.parent
    plan = {}
    if any(not recorded.get(role, {}).get('command') for role in expected):
        try:
            plan = _service_plan(ctx, group, roles, directory, root, revision, core_revision, samples)
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            if ctx.evidence_directory is None:
                raise
            report.facts[f'{group} 服务计划'] = f'归档输入不足，未记录的服务命令无法还原：{error}'

    for role in expected:
        record = recorded.get(role, {})
        sample = samples.get(role) or {}
        planned = plan.get(role, {})
        entry = _service_entry(planned, record, sample)
        if role in roles:
            fallback = (sample.get('model') or {}).get('path') or expand_home(ctx.config[role]['model'], ctx.home(role))
            entry['model'] = _input_model(entry.get('command') or [], fallback)
            if sample:
                report.samples.setdefault(group, {})[role] = sample
            add_preparation(ctx, report, group, role, entry, sample, ascend, core, revision, core_revision)
        if not entry.get('command'):
            continue
        config = _service_config(ctx, directory, root, group, role, planned, entry, sample) if role in roles else None
        if isinstance(config, Path):
            report.add_artifact(config, config.read_bytes())
        log = service_log_path(root, role, record) if root else None
        report.add_command(Command(
            phase='service', component=f'{group}/{role}', group=group, argv=entry['command'],
            host=entry.get('host'), container=entry.get('container'), environment=entry.get('env') or {},
            cwd=entry.get('cwd', entry.get('worktree')), temporary_directories=entry.get('temp_dirs') or (),
            status=_status(timing.get(role, {})) if record.get('command') else '服务计划，未记录启动',
            config=config, log=log if log and _safe_file(log, run) else None, facts=_service_facts(ctx, role, entry, config),
        ))


def build(ctx: Context, report: Report) -> None:
    roles = backend_roles(ctx.config)
    for group in ctx.groups:
        _build_group(ctx, report, group, roles)
