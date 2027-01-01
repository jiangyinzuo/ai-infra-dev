"""Consumer-visible reproduction of selected MemCache clients and resumed AISBench stages."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def controller_imports(monkeypatch):
    here = Path(__file__).resolve()
    monkeypatch.syspath_prepend(str(here.parents[1]))
    monkeypatch.syspath_prepend(str(here.parents[3] / 'ssh'))


def _context(tmp_path, config, groups, *, actual=False, source=None):
    from ai_infra_dev.experiment.inspection.context import Context

    return Context(config=config, manifest=tmp_path / 'deployment.yaml', groups=tuple(groups),
                   source=source or {}, runtime_directory=None, evidence_directory=tmp_path if actual else None,
                   frozen_root=None, actual_run=actual)


@pytest.mark.parametrize('checkpoint_saved', [False, True])
def test_reproduce_saved_stage_argv_and_python_copy(tmp_path, checkpoint_saved):
    from ai_infra_dev.experiment.inspection.adapters import aisbench
    from ai_infra_dev.experiment.inspection.report import Report

    stage = 'accuracy-native'
    group = tmp_path / 'one'
    records = group / '.stage-metadata'
    records.mkdir(parents=True)
    authored = tmp_path / 'task.py'
    authored.write_bytes(b'seed = 999\n')
    copy = group / f'{stage}.py'
    copy.write_bytes(b'seed = 23\n')
    argv = ['ais_bench', '-meval', '--work-dir', '/results/native', '--reuse', 'reused', '/frozen/task.py']
    env = {'AIS_BENCH_DATASETS_CACHE': '/captured cache'}
    metadata = {'args': argv[1:-1], 'environment': env, 'config_file': str(authored), 'host': 'observed',
                'container': 'bench', 'config_sha256': hashlib.sha256(copy.read_bytes()).hexdigest()}
    inputs = {'expected': 10, 'reused': 10, 'dataset_sha256': 'd' * 64, 'reused_from': '/archived/one'}
    checkpoint = records / f'{stage}.reused.jsonl'
    if checkpoint_saved:
        metadata['command'] = argv
        inputs['reused_predictions_path'] = '/results/native/reused/predictions/model/GPQA_diamond.jsonl'
        checkpoint.write_bytes(b'{"id": 0, "success": true}\n')
    else:
        (group / f'{stage}.log').write_text(shlex.join(argv) + '\n')
    (records / f'{stage}.json').write_text(json.dumps(metadata))
    (group / f'{stage}-input.json').write_text(json.dumps(inputs))
    config = {'served_model': 'fixture', 'runtime_dir': '/runtime', 'groups': {'one': {}},
              'server': {'model': '/tokenizer', 'host': 'plan-host', 'container': 'plan-container', 'port': 8000},
              'benchmark': {'tasks': [{'name': name, 'config': str(authored), 'aisbench_args': []}
                                      for name in ('native', 'other')]}}
    ctx = _context(tmp_path, config, ['one'], actual=True, source={'run_invocation': ['run', '--stage', stage]})
    report = Report()
    aisbench.build(ctx, report)
    recorded, skipped = [cmd for cmd in report.commands if cmd.phase == 'measurement']
    assert recorded.argv == argv and recorded.environment == env
    assert (recorded.host, recorded.container) == ('observed', 'bench')
    assert recorded.facts['expected'] == 10 and recorded.facts['dataset_sha256'] == 'd' * 64
    assert report.artifacts[recorded.config] == copy.read_bytes()
    assert skipped.config is None and '跳过' in skipped.status
    assert authored not in report.artifacts
    [resume] = [cmd for cmd in report.commands if '续跑预测' in cmd.component]
    assert resume.reference.symbol == '_prepare_accuracy' and resume.reference.path.name == 'benchmark.py'
    assert '/archived/one/aisbench-results.tar.gz' in resume.reference.arguments
    if checkpoint_saved:
        assert str(checkpoint) in resume.reference.arguments and inputs['reused_predictions_path'] in resume.reference.arguments
        assert resume.facts['本次预测副本 SHA-256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()


@pytest.mark.parametrize('counts', [(8, 1, 20, 9, 4, 101), (17, 3, 200, 91, 50, 9), None])
def test_planned_perf_loop_replays_each_native_invocation(tmp_path, counts):
    from ai_infra_dev.experiment.inspection.adapters import aisbench
    from ai_infra_dev.experiment.inspection.report import Report

    home = tmp_path / "container's home $1"
    native = tmp_path / "perf config '$var.py"
    native.write_text('datasets = []\n')
    batches = (8, 1, 20, 9, 4, 101)
    options = ['-mperf', '--custom-dataset-path=~/data sets/$v', '--debug',
               '--custom-dataset-meta-path', "literal ' $(uname) *"]
    tasks = []
    for i, batch in enumerate(batches):
        if counts == batches:
            args = [*options, '--batch-size', str(batch), f'--num-prompts={counts[i]}']
        else:
            args = [*options, f'--batch-size={batch}']
            if counts is not None:
                args.extend(['--num-prompts', str(counts[i])])
        tasks.append({'name': 'perf', 'config': str(native), 'aisbench_args': args})
    config = {'served_model': 'model $v', 'runtime_dir': "~/run's $dir", 'benchmark': {'tasks': tasks},
              'groups': {name: {} for name in ['dcp-2', 'dcp-4', 'dcp-8', 'kvoffload']},
              'server': {'host': 'host', 'container': 'bench', 'model': '~/models/$test', 'port': 8000,
                         'address': '192.0.2.8'}}
    ctx = _context(tmp_path, config, ['kvoffload'])
    ctx.frozen_root = tmp_path

    compact = Report()
    aisbench.build(ctx, compact)
    [loop] = [cmd for cmd in compact.commands if cmd.phase == 'measurement']
    assert 'step 19–24' in loop.component and '# step 19–24' in loop.bash
    assert loop.config == native and loop.argv[-1] == f'~/ai-infra-dev/{native.name}'
    prep = [cmd.reference for cmd in compact.commands if cmd.phase == 'preparation']
    assert [(ref.path.name, ref.symbol) for ref in prep] == [('benchmark.py', 'check_inputs')]
    assert loop.argv[-1] in prep[0].arguments
    assert '~/data sets/$v' in prep[0].arguments

    stub = tmp_path / 'ais_bench'
    stub.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CAPTURE'], 'a') as out:
    json.dump([sys.argv[1:], {k: os.environ[k] for k in json.loads(os.environ['CAPTURE_ENV'])}], out)
    out.write('\\n')
''')
    stub.chmod(0o755)
    output = tmp_path / 'argv.jsonl'
    expected_env = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'ASCEND_RT_VISIBLE_DEVICES': '',
                    'NO_PROXY': '127.0.0.1,localhost,192.0.2.8', 'no_proxy': '127.0.0.1,localhost,192.0.2.8',
                    'AIS_BENCH_DATASETS_CACHE': str(home / "run's $dir" / 'aisbench-inputs')}
    env = dict(os.environ, HOME=str(home), PATH=f'{tmp_path}:{os.environ["PATH"]}', CAPTURE=str(output),
               CAPTURE_ENV=json.dumps(list(expected_env)))
    subprocess.run(['bash', '-c', loop.bash], env=env, timeout=5, check=True)
    captured = [json.loads(line) for line in output.read_text().splitlines()]

    def resolve(value):
        return value.replace('~/', str(home) + '/', 1) if value.startswith('~/') or '=~/' in value else value

    expected = []
    for task, batch in zip(tasks, batches, strict=True):
        work_dir = home / "run's $dir" / 'manual/results/kvoffload' / f'perf-c{batch:02}'
        argv = [*(resolve(word) for word in task['aisbench_args']), '--host-ip', '192.0.2.8', '--host-port', '8000',
                '--model-name', 'model $v', '--path', str(home / 'models/$test'), '--work-dir', str(work_dir),
                str(home / 'ai-infra-dev' / native.name)]
        expected.append([argv, expected_env])
    assert captured == expected


def test_planned_loops_split_on_stage_or_invocation_changes(tmp_path):
    from ai_infra_dev.aisbench.plan import stages
    from ai_infra_dev.aisbench.run import build_command
    from ai_infra_dev.experiment.inspection.adapters.aisbench_perf import compact_perf
    from ai_infra_dev.experiment.inspection.report import Command

    def row(step, batch, *, mode='perf', options=(), **changes):
        args = ['--mode', mode, '--batch-size', str(batch), *options]
        [stage] = stages({'tasks': [{'name': 'perf', 'config': 'a.py', 'aisbench_args': args}]})
        argv = build_command(stage, tmp_path / 'a.py', address=None, port=None, model_name=None, tokenizer_path=None,
                             work_dir=tmp_path / stage.id)
        cmd = Command(phase='measurement', component=stage.id, argv=argv, host='h', container='c',
                      environment={'A': 'a'}, config=tmp_path / 'a.py', facts={'步骤': step})
        return step, stage, replace(cmd, **changes)

    rows = [row(1, 1), row(2, 2), row(3, 4, mode='pressure'), row(4, 8, mode='all'),
            row(5, 16, options=['--debug']), row(6, 20), row(7, 24), row(10, 32),
            row(11, 40, host='other'), row(12, 48, host='other', environment={'A': 'b'}),
            row(13, 64, host='other', environment={'A': 'b'}, config=tmp_path / 'other.py')]
    commands = list(compact_perf(rows, preview=False))
    assert [c.component for c in commands] == ['AISBench perf · step 1–2', 'perf-c04', 'accuracy-perf', 'perf-c16',
                                               'AISBench perf · step 6–7', 'perf-c32', 'perf-c40', 'perf-c48', 'perf-c64']
    assert [c.argv for c in commands if c.bash is None] == [rows[i][2].argv for i in (2, 3, 4, 7, 8, 9, 10)]
    pressure = [row(1, 1, mode='pressure'), row(2, 2, mode='pressure')]
    assert list(compact_perf(pressure, preview=False)) == [cmd for _, _, cmd in pressure]


@pytest.mark.parametrize('matching_snapshot', [True, False])
def test_archived_config_must_match_recorded_digest(tmp_path, matching_snapshot):
    from ai_infra_dev.experiment.inspection.adapters import aisbench
    from ai_infra_dev.experiment.inspection.report import Report

    run = tmp_path / 'run'
    group = run / 'one'
    records = group / '.stage-metadata'
    records.mkdir(parents=True)
    snapshot = run / 'snapshot'
    snapshot.mkdir()
    native = snapshot / 'task.py'
    original = b'seed = 42\n'
    digest = hashlib.sha256(original).hexdigest()
    native.write_bytes(original if matching_snapshot else b'changed again\n')
    stage = 'accuracy'
    copy = group / f'{stage}.py'
    copy.write_bytes(b'changed after the run\n')
    # This field names an existing file outside the selected evidence, even with the right digest.
    external = tmp_path / 'original.py'
    external.write_bytes(original)
    # Legacy metadata excludes the positional config even if the preceding option ends in its filename.
    args = ['--custom-dataset-path', '/data/task.py']
    (records / f'{stage}.json').write_text(json.dumps({'args': args, 'environment': {},
        'config_file': str(external), 'config_sha256': digest}))
    config = {'served_model': 'm', 'runtime_dir': '/runtime', 'groups': {'one': {}},
              'server': {'host': 'h', 'container': 'c', 'model': '/model', 'port': 8000},
              'benchmark': {'tasks': [{'name': stage, 'config': str(native), 'aisbench_args': []}]}}
    ctx = _context(run, config, ['one'], actual=True)
    ctx.frozen_root = snapshot
    report = Report()
    aisbench.build(ctx, report)
    [cmd] = [cmd for cmd in report.commands if cmd.phase == 'measurement']
    assert cmd.argv == ['ais_bench', *args, '~/ai-infra-dev/task.py'] and cmd.environment == {}
    assert cmd.config == (native if matching_snapshot else None)
    assert report.artifacts == ({native: original} if matching_snapshot else {})
    assert cmd.facts['记录配置 SHA-256'] == digest


def test_run_evidence_preserves_individual_perf_stages(tmp_path):
    from ai_infra_dev.experiment.inspection.adapters import aisbench
    from ai_infra_dev.experiment.inspection.report import Report

    group = tmp_path / 'one'
    group.mkdir()
    (group / 'benchmark-exits.json').write_text(json.dumps({'perf-c01': 0, 'perf-c02': 17}))
    config = {'served_model': 'fixture', 'runtime_dir': '/runtime', 'groups': {'one': {}},
              'server': {'model': '/tokenizer', 'host': 'observed', 'container': 'bench', 'port': 8000},
              'benchmark': {'perf_config': '/original/config.py', 'perf_concurrency': [1, 2]}}
    invocations = []
    for batch in (1, 2):
        stage = f'perf-c{batch:02}'
        args = ['ais_bench', '-mperf', '--batch-size', str(batch), '--num-prompts', str(batch),
                '--work-dir', f'/archived/one/{stage}', '/snapshot/config.py']
        (group / f'{stage}.log').write_text(shlex.join(args) + '\n')
        (group / f'{stage}.py').write_text(f'batch_size = {batch}\n')
        invocations.append(args)
    report = Report()
    aisbench.build(_context(tmp_path, config, ['one'], actual=True), report)
    measured = [cmd for cmd in report.commands if cmd.phase == 'measurement']
    assert [cmd.argv for cmd in measured] == invocations
    assert [cmd.config for cmd in measured] == [group / 'perf-c01.py', group / 'perf-c02.py']
    assert [cmd.status for cmd in measured] == ['已尝试，记录退出码 0', '已尝试，记录退出码 17']
    assert all(cmd.bash is None for cmd in measured)


def test_shared_pool_writes_config_on_each_selected_client(tmp_path):
    from ai_infra_dev.experiment.inspection.adapters import memcache
    from ai_infra_dev.experiment.inspection.report import Report

    connector = {'kv_connector': 'AscendStoreConnector', 'kv_connector_extra_config': {'backend': 'memcache'}}
    config = {'runtime_dir': '~/runtime',
              'prefill': {'host': 'p', 'container': 'p-box', 'address': '192.0.2.1', 'home': str(tmp_path / 'p')},
              'decode': {'host': 'd', 'container': 'd-box', 'address': '192.0.2.2', 'home': str(tmp_path / 'd')},
              'groups': {'pool': {role: {'config': connector} for role in ('prefill', 'decode')},
                         'other': {role: {'config': {}} for role in ('prefill', 'decode')}},
              'memcache_meta_service': {
                  'role': 'prefill',
                  'ports': {'meta': 1500, 'config_store': 1501, 'metrics': 1502},
                  'setup': 'source /usr/local/Ascend/ascend-toolkit/set_env.sh',
                  'command': ['python3', '-c', 'from memcache_hybrid import MetaService; MetaService.main()'],
                  'env': {'ASCEND_RT_VISIBLE_DEVICES': ''},
                  'startup_timeout_seconds': 30,
                  'mmc-meta.conf': {
                      'ock.mmc.meta_service_url': 'tcp://{address}:1500',
                      'ock.mmc.meta_service.config_store_url': 'tcp://{address}:1501',
                      'ock.mmc.meta_service.metrics_url': 'http://{address}:1502',
                      'ock.mmc.log_level': 'info',
                  },
                  'mmc-local.conf': {
                      'ock.mmc.meta_service_url': 'tcp://{address}:1500',
                      'ock.mmc.local_service.config_store_url': 'tcp://{address}:1501',
                      'ock.mmc.local_service.protocol': 'host_tcp',
                      'ock.mmc.local_service.world_size': 8,
                      'ock.mmc.local_service.dram.size': '2GB',
                      'ock.mmc.local_service.max.dram.size': '2GB',
                  },
              }}
    other = Report()
    memcache.build(_context(tmp_path, config, ['other']), other)
    assert not other.commands
    report = Report()
    memcache.build(_context(tmp_path, config, ['other', 'pool']), report)
    [pool] = [cmd for cmd in report.commands if cmd.phase == 'service']
    for command in report.commands:
        if command.phase == 'preparation':
            subprocess.run(command.argv, check=True, timeout=3)
    for role in ('prefill', 'decode'):
        path = Path(config[role]['env']['MMC_LOCAL_CONFIG_PATH'])
        assert path == Path(config[role]['home']) / 'runtime' / 'manual' / role / 'generated-memcache/mmc-local.conf'
        assert 'tcp://192.0.2.1:1500' in path.read_text()
        assert any(c.host == config[role]['host'] and str(path) in c.argv for c in report.commands)
    assert 'http://192.0.2.1:1502' in Path(pool.environment['MMC_META_CONFIG_PATH']).read_text()


def test_inspect_memcache_renders_heredoc_conf_and_ready_status(tmp_path):
    from ai_infra_dev.experiment.inspection.adapters import memcache
    from ai_infra_dev.experiment.inspection.report import Report

    connector = {'kv_connector': 'AscendStoreConnector', 'kv_connector_extra_config': {'backend': 'memcache'}}
    config = {
        'runtime_dir': '~/runtime',
        'prefill': {'host': 'p', 'container': 'p-box', 'address': '192.0.2.1', 'home': str(tmp_path / 'p')},
        'decode': {'host': 'd', 'container': 'd-box', 'address': '192.0.2.2', 'home': str(tmp_path / 'd')},
        'groups': {'pool': {'prefill': {'config': connector}, 'decode': {'config': {}}}},
        'memcache_meta_service': {
            'role': 'prefill',
            'ports': {'meta': 18650, 'config_store': 18651, 'metrics': 18652},
            'setup': 'source /usr/local/Ascend/ascend-toolkit/set_env.sh',
            'command': ['python3', '-c', 'from memcache_hybrid import MetaService; MetaService.main()'],
            'env': {'ASCEND_RT_VISIBLE_DEVICES': ''},
            'startup_timeout_seconds': 30,
            'mmc-meta.conf': {
                'ock.mmc.meta_service_url': 'tcp://{address}:18650',
                'ock.mmc.meta_service.config_store_url': 'tcp://{address}:18651',
                'ock.mmc.meta_service.metrics_url': 'http://{address}:18652',
                'ock.mmc.log_level': 'debug',
            },
            'mmc-local.conf': {
                'ock.mmc.meta_service_url': 'tcp://{address}:18650',
                'ock.mmc.local_service.config_store_url': 'tcp://{address}:18651',
                'ock.mmc.local_service.protocol': 'device_urma',
                'ock.mmc.local_service.dram.size': '20GB',
                'ock.mmc.local_service.max.dram.size': '20GB',
                'ock.mmc.local_service.storage.enabled': False,
            },
        },
    }
    preview = Report()
    memcache.build(_context(tmp_path, config, ['pool']), preview)
    prep = [cmd for cmd in preview.commands if cmd.phase == 'preparation']
    assert len(prep) == 2
    assert all(cmd.bash and "cat <<'EOF' >" in cmd.bash for cmd in prep)
    assert all("'" not in (cmd.bash or '').replace("<<'EOF'", '') for cmd in prep)
    for cmd in prep:
        subprocess.run(cmd.argv, check=True, timeout=3)
    meta_text = Path(config['memcache_meta_service']['config']).read_text()
    assert 'ock.mmc.log_level = debug' in meta_text
    assert 'ock.mmc.meta_service_url = tcp://127.0.0.1:18650' in meta_text
    local_text = Path(config['prefill']['env']['MMC_LOCAL_CONFIG_PATH']).read_text()
    assert 'ock.mmc.local_service.storage.enabled = false' in local_text

    (tmp_path / 'memcache-meta-launch.json').write_text(json.dumps({
        'role': 'prefill', 'host': 'p', 'container': 'p-box',
        'command': ['bash', '-ec', 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec python3 -c "from memcache_hybrid import MetaService; MetaService.main()"'],
        'env': {'ASCEND_RT_VISIBLE_DEVICES': '', 'MMC_META_CONFIG_PATH': '/task/mmc-meta.conf'},
        'config': '/task/mmc-meta.conf', 'ports': {'meta': 18650, 'config_store': 18651, 'metrics': 18652},
        'address': '127.0.0.1', 'status': 'ready', 'ready_seconds': 1.25,
    }))
    actual = Report()
    memcache.build(_context(tmp_path, config, ['pool'], actual=True), actual)
    [service_cmd] = [cmd for cmd in actual.commands if cmd.phase == 'service']
    assert service_cmd.status == '启动后已观测到端口就绪'
    assert service_cmd.facts['就绪耗时'] == '1.2s'

