"""Reproduce native AISBench measurements from a plan or local run evidence."""

from __future__ import annotations

import hashlib
import shlex
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_infra_dev.aisbench.plan import Stage, numbered_stages, option_value, stages
from ai_infra_dev.aisbench.run import build_command

from ...directories import experiment_directory
from ...network import service_network
from ...orchestration.benchmark import _inject_resume, _remote_task, benchmark_environment, task_config_path
from ...records import read_object
from ...remote_process import expand_home, synced_path
from ...topology import client_role, endpoint_port
from ..context import Context
from ..report import Command, Report
from .aisbench_perf import Measurement, compact_perf
from .aisbench_preparation import Preparation


@dataclass(frozen=True)
class _Group:
    name: str
    work_dir: Path
    directory: Path | None
    exits: dict[str, Any]
    results: dict[str, Any]

    def file(self, name: str) -> Path | None:
        if self.directory is None:
            return None
        return _local_file(self.directory, self.directory / name)

    def record(self, name: str) -> dict[str, Any]:
        path = self.file(name)
        return read_object(path) if path else {}

    def status(self, stage: Stage, step: int, invocation: Sequence[str], *, logged: bool, recorded: bool) -> str:
        if self.directory is None:
            return '计划'
        if stage.id in self.exits:
            return f'已尝试，记录退出码 {self.exits[stage.id]}'
        if logged or stage.id in self.results:
            return '已尝试，未记录退出码'
        if recorded:
            return '启动前已记录参数，缺少执行证据'
        if option_value(invocation, '--stage') not in (None, stage.id) or step < int(option_value(invocation, '--step') or 1):
            return '本次运行选项跳过该阶段'
        return '计划，未见执行记录（可能跳过）'


def _logged_command(log: Path) -> list[str] | None:
    with log.open(encoding='utf-8', errors='replace') as stream:
        first = stream.readline()
    try:
        argv = shlex.split(first)
    except ValueError:
        return None
    return argv if argv and Path(argv[0]).name == 'ais_bench' else None


def _source_root(ctx: Context, config_file: Path) -> Path | None:
    if ctx.frozen_root is not None and config_file.resolve().is_relative_to(ctx.frozen_root.resolve()):
        return ctx.frozen_root
    # Read older run records that kept the runtime snapshot under a separate prepared directory.
    old_root = ctx.source.get("prepared_dir")
    local = (ctx.source.get("script_snapshot") or {}).get("local")
    return Path(old_root) / local if old_root and local else ctx.frozen_root


def _local_file(root: Path, candidate: Path) -> Path | None:
    path = candidate.resolve()
    return path if path.is_relative_to(root.resolve()) and path.is_file() else None


def _config_candidates(ctx: Context, group: _Group, stage: Stage, config_file: Path, checkout: Path,
                       remote_file: Path, record: dict[str, Any]) -> Iterator[tuple[Path, str]]:
    if ctx.evidence_directory is None:
        if config_file.is_file():
            yield config_file, '清单'
        return
    if path := group.file(f'{stage.id}{remote_file.suffix}'):
        yield path, '运行配置副本'
    if record.get('config_file') and record.get('config_sha256'):
        if path := _local_file(ctx.evidence_directory, ctx.manifest.parent / record['config_file']):
            yield path, '证据目录中的记录文件'
    if ctx.config['benchmark'].get('config_root') == 'repo':
        if path := _local_file(ctx.evidence_directory, config_file):
            yield path, '实验输入'
        return
    root = ctx.frozen_root
    if root is not None:
        candidates = [config_file]
        if record.get('config_file'):
            candidates.append(Path(record['config_file']))
        if remote_file.is_relative_to(checkout):
            candidates.append(root / remote_file.relative_to(checkout))
        for candidate in candidates:
            if path := _local_file(root, candidate):
                yield path, '准备快照'

class _Client:
    """Resolve one client's native paths, commands and shared input files for this report."""

    def __init__(self, ctx: Context, report: Report) -> None:
        self.ctx = ctx
        self.report = report
        self.preparation = Preparation(report, ctx)
        role = client_role(ctx.config)
        self.node = ctx.config[role]
        self.home = ctx.home(role)
        self.checkout = ctx.checkout(role)
        preview = not ctx.all_containers_live
        self.address = service_network(ctx.config, role, preview=preview).address
        self.environment = benchmark_environment(ctx.config, self.home, self.address)
        self.tokenizer = expand_home(ctx.config['benchmark'].get('tokenizer_path') or self.node['model'], self.home)
        self.digests: dict[Path, str] = {}

    def invocation(self, stage: Stage, config_file: Path, work_dir: Path, record: dict[str, Any],
                   inputs: dict[str, Any], log: Path | None) -> tuple[list[str], str]:
        if saved := record.get('command'):
            return saved, '阶段元数据'
        if log is not None and (logged := _logged_command(log)):
            return logged, '阶段日志首行'
        if stage.config.startswith('repo:'):
            remote_file = _remote_task(self.ctx.manifest.parent, stage.config, self.home)
        else:
            root = _source_root(self.ctx, config_file)
            remote_file = synced_path(config_file, self.checkout, source_root=root)
        if 'args' in record:
            # The legacy writer stored command[1:-1], even when the last option value looked like a config.
            return ['ais_bench', *record['args'], str(remote_file)], '旧版阶段元数据，配置位置参数按冻结清单还原'
        address = option_value(stage.args, '--host-ip') if self.address.startswith('<') else self.address
        argv = build_command(stage, remote_file, address=address or self.address, port=endpoint_port(self.ctx.config),
                             model_name=self.ctx.config['served_model'], tokenizer_path=self.tokenizer, work_dir=work_dir / stage.id)
        if inputs.get('reused_from'):
            _inject_resume(argv, stage, evaluate=inputs.get('reused') is not None and inputs['reused'] == inputs.get('expected'))
            return argv, '按清单和续跑输入记录还原'
        return argv, '清单计划'

    def verified_config(self, candidates: Iterator[tuple[Path, str]], remote: str, expected: str,
                        facts: dict[str, Any]) -> Path | None:
        if expected:
            facts['记录配置 SHA-256'] = expected
        for path, origin in candidates:
            content = self.report.artifacts.get(path)
            if content is None:
                content = path.read_bytes()
            digest = self.digests.get(path) or hashlib.sha256(content).hexdigest()
            if expected and digest != expected:
                facts['配置核验'] = f'{self.report.local_path(path)} 与记录 SHA-256 不一致'
                continue
            self.report.add_artifact(path, content)
            self.digests[path] = digest
            facts['配置来源'] = f'{origin} {self.report.local_path(path)}'
            return path
        facts.setdefault('配置核验', f'缺少原生配置内容，需提供 {remote}')
        return None

    def measurement(self, group: _Group, step: int, stage: Stage, invocation: Sequence[str]) -> Command:
        directory = group.directory
        record = group.record(f'.stage-metadata/{stage.id}.json')
        inputs = group.record(stage.input_file)
        log = group.file(f'{stage.id}.log')
        config_file = task_config_path(self.ctx.manifest.parent, stage.config)
        argv, origin = self.invocation(stage, config_file, group.work_dir, record, inputs, log)
        facts = {**inputs, '步骤': step, '命令来源': origin}
        if stage.gpqa_dataset:
            facts['数据路径'] = stage.gpqa_dataset
        if stage.id in group.results:
            facts['归档结果'] = group.results[stage.id]
        environment = record.get('environment')
        if environment is None:
            address = option_value(argv, '--host-ip') or self.address
            environment = (self.environment if address == self.address
                           else benchmark_environment(self.ctx.config, self.home, address))
            if directory:
                facts['环境来源'] = '按冻结清单还原，阶段未单独记录'
        expected = record.get('config_sha256') or ''
        if stage.config.startswith('repo:') and self.ctx.evidence_directory is not None:
            commit = self.ctx.source.get('ai_infra_dev_commit', '未记录')
            facts['配置来源'] = f"ai-infra-dev commit {commit}:{stage.config.removeprefix('repo:')}"
            if expected:
                facts['记录配置 SHA-256'] = expected
            native = None
        else:
            sources = _config_candidates(self.ctx, group, stage, config_file, self.checkout, Path(argv[-1]), record)
            native = self.verified_config(sources, argv[-1], expected, facts)
        host = record.get('host') or self.node['host']
        container = record.get('container') or self.node['container']
        status = group.status(stage, step, invocation, logged=log is not None, recorded=bool(record))
        command = Command(phase='measurement', component=f'AISBench {stage.id}', group=group.name, argv=argv,
                          host=host, container=container, environment=environment, config=native, log=log,
                          status=status, facts=facts)
        config_digest = self.digests[native] if native else expected
        self.preparation.inputs(stage, command, self.tokenizer, config_digest, inputs.get('dataset_sha256') or '')
        if directory and inputs.get('reused_from'):
            if work_dir := option_value(argv, '--work-dir', '-w'):
                self.preparation.resume(directory, stage, inputs, work_dir, command)
            else:
                facts['续跑输入'] = '缺少原生工作目录，无法确定已复用预测的位置'
        return command


def build(ctx: Context, report: Report) -> None:
    tasks = stages(ctx.config.get('benchmark', {}))
    selected = ctx.source.get('stage_ids')
    selected_stages = set(selected) if selected is not None else None
    invocation = ctx.source.get('run_invocation') or ()
    options = ctx.source.get('run_options') or {}
    if not tasks or any(options.get(key) for key in ('serve_only', 'startup_only')) or (
        ctx.actual_run and any(flag in invocation for flag in ('--serve-only', '--startup-only'))
    ):
        return
    client = _Client(ctx, report)
    run = ctx.evidence_directory if ctx.actual_run else None
    run_id = ctx.source.get('runtime_id') or (run.name if run else 'manual')
    if not ctx.source.get('runtime_id') and run and (identity := _local_file(run, run / 'run-id')):
        run_id = identity.read_text().strip()
    results_root = experiment_directory(ctx.config, client.home, run_id) / 'results'
    group_indices = {name: index for index, name in enumerate(ctx.config['groups'], start=1)}
    for name in ctx.groups:
        directory = run / name if run else None
        if directory and not directory.resolve().is_relative_to(run.resolve()):
            raise ValueError(f'测评组目录不在选定证据目录内：{name}')
        exits = _local_file(directory, directory / 'benchmark-exits.json') if directory else None
        results = _local_file(directory, directory / 'benchmark-results.json') if directory else None
        group = _Group(name, results_root / name, directory, read_object(exits) if exits else {},
                       read_object(results) if results else {})
        steps = numbered_stages(tasks, group_indices[name], 1, None)
        if selected_stages is not None:
            steps = {step: stage for step, stage in steps.items() if stage.id in selected_stages}
        measurements: Iterator[Measurement] = ((step, stage, client.measurement(group, step, stage, invocation))
                                               for step, stage in steps.items())
        if ctx.actual_run:
            commands = (command for _, _, command in measurements)
        else:
            commands = compact_perf(measurements, preview=ctx.evidence_directory is None)
        for command in commands:
            report.add_command(command)
