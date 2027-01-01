"""Exercise archival launch precedence and the manual native preparation instructions."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def controller_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))


@pytest.mark.parametrize('with_snapshot', [True, False])
def test_archived_launch_drives_native_prep(tmp_path, capsys, with_snapshot):
    from ai_infra_dev.experiment.inspection.adapters import vllm_ascend as adapter
    from ai_infra_dev.experiment.inspection.context import Context
    from ai_infra_dev.experiment.inspection.render import render
    from ai_infra_dev.experiment.inspection.report import Report

    group = tmp_path / 'group'
    group.mkdir()
    argv = ['/recorded venv/bin/python', '-m', 'vllm.entrypoints.cli.main', 'serve', '/recorded model',
            '--config', '/recorded scenario.yaml']
    revision = 'a' * 40
    worktree = '/recorded checkout/ascend'
    (group / 'launch.json').write_text(json.dumps([{
        'role': 'server', 'host': 'archived-host', 'container': 'archived-box', 'command': argv,
        'cwd': worktree, 'worktree': worktree, 'python': argv[0], 'commit': revision,
        'env': {'ASCEND_RT_VISIBLE_DEVICES': '6,7'}, 'temp_dirs': ['TRITON_CACHE_DIR'],
    }]))
    (group / 'startup.json').write_text(json.dumps({'services': {'server': {'reused': True}}}))
    (group / 'server.yaml').write_text('tensor-parallel-size: 2\n')
    config = {'server': {'host': 'different-host', 'container': 'changed', 'model': '/changed model',
                         'home': '/home/fixture', 'devices': [0], 'native_artifacts_dir': '/native staging'},
              'groups': {'group': {'vllm_ascend_worktree': 'ascend', 'server': {'config': 'missing.yaml'}}},
              'tiny_random': True, 'required_op_symbols': ['operation']}
    prepared = tmp_path / 'prepared'
    frozen = prepared / 'ai-infra-dev'
    if with_snapshot:
        for script in ('vllm-ascend/runtime_prepare.py', 'vllm-ascend/runtime_check.py', 'orchestration/freeze_sources.py'):
            path = frozen / 'ai_infra_dev/experiment' / script
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('raise RuntimeError("historical scripts must never be imported")\n')
    ctx = Context(config=config, groups=('group',), manifest=tmp_path / 'deployment.yaml',
                  evidence_directory=tmp_path, runtime_directory=prepared, actual_run=True,
                  frozen_root=frozen if with_snapshot else None, source={'revisions': {'ascend': 'b' * 40}})
    report = Report()
    adapter.build(ctx, report)
    model, pin, copy, venv, vendor, native, install, check, service = report.commands
    implementation = (frozen if with_snapshot else ROOT) / 'ai_infra_dev/experiment'
    assert model.reference.path == implementation / 'vllm-ascend/runtime_prepare.py'
    if not with_snapshot:
        assert '当前代码仓' in model.reference.source_note
    assert model.reference.arguments == ['--model-only', '--tiny-model', '/recorded model']
    assert pin.argv[-3:] == [worktree, revision, 'vllm_ascend']
    assert 'worktree add' in pin.argv[2]
    assert copy.reference.path == implementation / 'orchestration/freeze_sources.py'
    assert copy.reference.symbol == '_copy_native'
    assert copy.reference.arguments == [f'/native staging/{revision}/vllm_ascend', worktree + '/vllm_ascend']
    assert venv.argv == ['python3', '-m', 'venv', '--system-site-packages', '/recorded venv']
    assert vendor.reference.symbol == '_reuse_image_vendor'
    assert vendor.reference.arguments == [worktree, revision, worktree + '/vllm_ascend']
    assert native.reference.path == model.reference.path and native.reference.symbol == '_build_extension'
    assert native.reference.arguments == [argv[0], worktree]
    assert 'git config' in install.argv[2]
    assert '--no-deps --no-build-isolation' in install.argv[2]
    assert install.argv[-2:] == [argv[0], worktree]
    assert check.reference.path == model.reference.path.with_name('runtime_check.py')
    assert check.reference.arguments == [worktree, revision, '', '', 'operation']
    assert check.facts['容器解释器'] == argv[0]
    assert service.phase == 'service' and service.argv == argv and service.cwd == worktree
    assert service.host == 'archived-host' and service.environment['ASCEND_RT_VISIBLE_DEVICES'] == '6,7'
    assert service.facts['设备数'] == 2 and '复用' in service.status
    assert report.artifacts[service.config] == b'tensor-parallel-size: 2\n'
    render(report)
    compact = capsys.readouterr().out
    assert 'runtime_prepare.py' in compact and 'runtime_check.py' in compact
    assert '_copy_native' in compact and '_build_extension' in compact
    assert 'def _check_model' not in compact and 'def _build_extension' not in compact


def test_compact_prep_preserves_recorded_cmake_and_core_inputs(tmp_path):
    from ai_infra_dev.experiment.inspection.adapters.vllm_prepare import add_preparation
    from ai_infra_dev.experiment.inspection.context import Context
    from ai_infra_dev.experiment.inspection.report import Report

    setup = 'source /opt/ascend/env.sh'
    node = {'host': 'host', 'container': 'box', 'home': '/home/test'}
    symbols = ['QuerySize', 'RunKernel']
    ctx = Context(config={'server': node, 'setup': setup, 'required_op_symbols': symbols}, groups=('group',),
                  manifest=tmp_path / 'deployment.yaml', evidence_directory=tmp_path, runtime_directory=None,
                  actual_run=True, frozen_root=None, source={})
    ascend, core = '/target/ascend', '/target/core'
    rev, core_rev = 'a' * 40, 'b' * 40
    python = '/selected venv/bin/python'
    entry = {'model': '/models/base', 'worktree': ascend, 'core': core, 'python': python,
             'env': {'MAX_JOBS': '8', 'ASCEND_RT_VISIBLE_DEVICES': '6,7'}}
    cmake = ['cmake', '--build', '/archived build', '--parallel', '8']
    sample = {'native_build_commands': [{'argv': cmake, 'cwd': ascend}]}
    report = Report()
    add_preparation(ctx, report, 'group', 'server', entry, sample, 'ascend', 'core', rev, core_rev)

    vendor = next(command for command in report.commands if command.reference and command.reference.symbol == '_reuse_image_vendor')
    assert vendor.reference.arguments == [ascend, rev, ascend + '/vllm_ascend']
    assert vendor.environment == {'MAX_JOBS': '8', 'ASCEND_RT_VISIBLE_DEVICES': ''}
    assert vendor.facts['容器准备命令'] == setup
    recorded = next(command for command in report.commands if command.argv == cmake)
    assert recorded.reference is None and recorded.cwd == ascend
    assert recorded.environment == vendor.environment and recorded.facts['容器准备命令'] == setup
    validate = report.commands[-1]
    assert validate.reference.arguments == [ascend, rev, core, core_rev, *symbols]
    assert validate.facts['容器解释器'] == python


def test_prepare_saves_model_config_paths_and_native_build_commands(tmp_path, monkeypatch):
    from ai_infra_dev.experiment.inspection import environment

    writer = importlib.import_module('ai_infra_dev.experiment.vllm-ascend.environment')
    command = {'argv': ['nice', '-n', '10', 'cmake', '--build', '/native build'], 'cwd': '/src'}
    (tmp_path / 'server-prepare.log').write_text('configure complete\nVLLM_ASCEND_PREPARE_COMMAND '
                                               + json.dumps(command) + '\n')
    service = SimpleNamespace(role='server', environment={'MMC_LOCAL_CONFIG_PATH': '/meta'}, config_file=tmp_path / 'config',
                              command=['vllm', 'serve', '/mnt/my model', '--config', '/scenario.yaml'])
    config = {'server': {'model': '/mnt/my model'}, 'memcache_meta_service': {'role': 'server', 'config': '/meta'}}
    monkeypatch.setattr(environment, 'capture_environment', lambda service, model, paths: {'model': model, 'paths': paths})
    writer.save_prepared_environment(config, [service, SimpleNamespace(role='proxy')], tmp_path)
    assert json.loads((tmp_path / 'environment.json').read_bytes()) == {
        'server': {'model': '/mnt/my model', 'paths': ['/meta', '/scenario.yaml'], 'native_build_commands': [command]},
    }


def test_image_only_preview_uses_image_executable_and_selected_devices(tmp_path):
    from ai_infra_dev.experiment.inspection.adapters import vllm_ascend as adapter
    from ai_infra_dev.experiment.inspection.context import Context
    from ai_infra_dev.experiment.inspection.report import Report

    config = {'served_model': 'model-alias', 'runtime_dir': '/container/runtimes',
              'server': {'host': 'local-alias', 'container': 'box', 'port': 8100, 'image': 'registry/fixture:1',
                         'home': '/container/home', 'model': '~/model directory', 'devices': [2, 4]},
              'groups': {'image': {'server': {'config': {'tensor-parallel-size': 2}}}}}
    ctx = Context(config=config, groups=('image',), manifest=tmp_path / 'deployment.pkl', evidence_directory=None,
                  runtime_directory=None, actual_run=False, frozen_root=None, source={})
    report = Report()
    adapter.build(ctx, report)
    model, image, serve = report.commands
    assert model.reference.arguments == ['--model-only', '/container/home/model directory']
    assert 'command -v vllm' in image.argv[2]
    assert serve.argv[:3] == ['vllm', 'serve', '/container/home/model directory']
    assert serve.facts['镜像'] == 'registry/fixture:1' and serve.facts['设备数'] == 2
    assert serve.environment['ASCEND_RT_VISIBLE_DEVICES'] == '2,4'
    assert b'tensor-parallel-size: 2' in serve.config


@pytest.mark.parametrize('recorded_environment', [{}, {'SOC_VERSION': 'Ascend910_9391', 'MAX_JOBS': '3'}])
def test_archived_build_keeps_exact_argv_and_environment(tmp_path, recorded_environment):
    from ai_infra_dev.experiment.inspection.adapters.vllm_prepare import add_preparation
    from ai_infra_dev.experiment.inspection.context import Context
    from ai_infra_dev.experiment.inspection.report import Report

    ctx = Context(config={'server': {'host': 'host', 'container': 'box'}, 'setup': 'source /image/setup.sh'},
                  manifest=tmp_path / 'deployment.yaml', groups=('group',), evidence_directory=tmp_path,
                  runtime_directory=None, source={}, frozen_root=None, actual_run=True)
    entry = {'model': '/model', 'python': '/venv/bin/python', 'worktree': '/checkout',
             'env': {'MAX_JOBS': '8'}}
    argv = ['nice', '-n', '10', 'cmake', '--build', '/build with spaces', '--parallel', '3']
    sample = {'native_build_commands': [{'argv': argv, 'cwd': '/checkout', 'environment': recorded_environment}]}
    report = Report()
    add_preparation(ctx, report, 'group', 'server', entry, sample, 'ascend', None, 'a' * 40, None)
    build = next(command for command in report.commands if command.argv == argv)
    assert build.environment == recorded_environment
    assert build.cwd == '/checkout'
    assert build.facts['容器准备命令'] == 'source /image/setup.sh'


def test_source_reference_rejects_snapshot_symlink_outside_root(tmp_path):
    from ai_infra_dev.experiment.inspection.adapters.vllm_prepare import add_preparation
    from ai_infra_dev.experiment.inspection.context import Context
    from ai_infra_dev.experiment.inspection.report import Report

    frozen = tmp_path / 'frozen'
    link = frozen / 'ai_infra_dev/experiment/vllm-ascend/runtime_prepare.py'
    link.parent.mkdir(parents=True)
    outside = tmp_path / 'untrusted.py'
    outside.write_text('raise RuntimeError("outside snapshot")\n')
    link.symlink_to(outside)
    ctx = Context(config={'server': {'host': 'host', 'container': 'box'}}, groups=('group',),
                  manifest=tmp_path / 'deployment.yaml', evidence_directory=tmp_path, runtime_directory=None,
                  source={}, frozen_root=frozen, actual_run=True)
    report = Report()
    add_preparation(ctx, report, 'group', 'server', {'model': '/model'}, {}, None, None, None, None)
    model = report.commands[0]
    assert model.reference.path == ROOT / 'ai_infra_dev/experiment/vllm-ascend/runtime_prepare.py'
    assert '当前代码仓' in model.reference.source_note
