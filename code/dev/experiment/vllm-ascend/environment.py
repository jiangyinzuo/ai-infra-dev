"""Record the environment and native build evidence of each prepared backend."""

from __future__ import annotations

import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..inspection import environment
from ..remote_process import container_home, expand_home
from .runtime_prepare import COMMAND_RECORD

if TYPE_CHECKING:
    from .deploy import Service


def sample_environment(config: dict[str, Any], service: Service, model: str) -> dict[str, Any]:
    paths = [service.environment.get('MMC_LOCAL_CONFIG_PATH')]
    meta = config.get('memcache_meta_service') or {}
    if meta.get('role') == service.role:
        paths.append(meta.get('config'))
    if isinstance(service.config_file, Path):
        paths.append(service.command[-1])
    return environment.capture_environment(service, model, tuple(dict.fromkeys(path for path in paths if path)))


def save_prepared_environment(config: dict[str, Any], plan: Iterable[Service], logs: Path) -> None:
    def capture(service: Service) -> tuple[str, dict[str, Any]]:
        node = config[service.role]
        model = node['model']
        if model == '~' or model.startswith('~/'):
            model = expand_home(model, container_home(node))
        sample = sample_environment(config, service, model)
        log = logs / f'{service.role}-prepare.log'
        if log.is_file():
            with log.open(encoding='utf-8', errors='replace') as lines:
                sample['native_build_commands'] = [json.loads(line.removeprefix(COMMAND_RECORD))
                                                   for line in lines if line.startswith(COMMAND_RECORD)]
        return service.role, sample

    with ThreadPoolExecutor() as executor:
        samples = dict(executor.map(capture, (s for s in plan if s.role != 'proxy')))
    path = logs / 'environment.json'
    path.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'已记录 prepare 环境证据：{path}', flush=True)
