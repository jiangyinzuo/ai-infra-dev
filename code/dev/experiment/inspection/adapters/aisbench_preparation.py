"""Describe the controller operations that publish and check native AISBench inputs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aisbench.plan import Stage, option_value

from ..context import Context
from ..report import Command, Report

_CONTROLLER = Path('code/dev/experiment/orchestration')


@dataclass
class Preparation:
    report: Report
    ctx: Context
    copied: set[tuple[str, ...]] = field(default_factory=set)
    checked: set[tuple[str, str, str, str, tuple[str, ...], tuple[tuple[str, str], ...]]] = field(default_factory=set)

    def _step(self, component: str, filename: str, symbol: str, arguments: tuple[str, ...], command: Command,
              facts: dict[str, Any], *, environment: Mapping[str, str] | None = None, group: str | None = None) -> None:
        reference = self.ctx.script_reference(_CONTROLLER / filename, symbol, arguments)
        self.report.add_command(Command('preparation', component, (), host=command.host, container=command.container,
                                        reference=reference, group=group, environment=environment or {}, facts=facts))

    def inputs(self, stage: Stage, command: Command, tokenizer: str, config_digest: str, dataset_digest: str) -> None:
        host, container = command.host, command.container
        assert host is not None and container is not None
        remote = command.argv[-1]
        if isinstance(command.config, Path):
            files = (str(command.config), remote)
            copy_key = (host, container, *files, config_digest)
            if copy_key not in self.copied:
                self.copied.add(copy_key)
                self._step(f'AISBench 配置 {stage.id}', 'snapshot.py', 'publish', files, command,
                           {'配置 SHA-256': config_digest})

        arguments = (remote, option_value(command.argv, '--path') or tokenizer)
        if stage.gpqa_dataset:
            arguments += (stage.gpqa_dataset,)
        for flag in ('--custom-dataset-path', '--custom-dataset-meta-path'):
            if (value := option_value(command.argv, flag)) is not None:
                arguments += (flag, value)
        env = {k: v for k, v in command.environment.items() if k in (
            'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'ASCEND_RT_VISIBLE_DEVICES', 'AIS_BENCH_DATASETS_CACHE')}
        key = (host, container, config_digest, dataset_digest, arguments, tuple(sorted(env.items())))
        if key not in self.checked:
            self.checked.add(key)
            facts = {k: v for k, v in (('配置 SHA-256', config_digest), ('数据集 SHA-256', dataset_digest)) if v}
            self._step(f'AISBench 数据准备与检查 {stage.id}', 'benchmark.py', '_inspect_inputs', arguments,
                       command, facts, environment=env)

    def resume(self, group_dir: Path, stage: Stage, inputs: Mapping[str, Any], work_dir: str, command: Command) -> None:
        # The previous run may have moved or be outside the selected evidence. Preserve its recorded
        # path as an input without opening it or attributing any of its current contents to this run.
        previous = Path(inputs['reused_from']) / 'aisbench-results.tar.gz'
        arguments = (str(previous), group_dir.name, stage.id, command.argv[-1], work_dir)
        facts = {key: inputs[key] for key in ('expected', 'reused', 'dataset_sha256', 'model', 'aisbench_args') if key in inputs}
        target = inputs.get('reused_predictions_path')
        if target:
            arguments += (target,)
            checkpoint = (group_dir / '.stage-metadata' / f'{stage.id}.reused.jsonl').resolve()
            if checkpoint.is_relative_to(group_dir.resolve()) and checkpoint.is_file():
                arguments += (str(checkpoint),)
                with checkpoint.open('rb') as stream:
                    facts['本次预测副本 SHA-256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        self._step(f'AISBench 续跑预测 {stage.id}', 'benchmark.py', '_prepare_accuracy', arguments,
                   command, facts, group=group_dir.name)
