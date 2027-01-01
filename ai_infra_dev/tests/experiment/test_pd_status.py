import argparse
import json
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

DEV = Path(__file__).resolve().parents[2]


def _cli(path, *args):
    return subprocess.run([sys.executable, '-B', str(DEV.parent), 'experiment', 'status', str(path), *args],
                          cwd=path.parent, text=True, capture_output=True, timeout=8, check=False)


def _report(path, *args):
    result = _cli(path, *args)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _status(run, pid, dataset, *, received, failed):
    folder = run / 'status_tmp'
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f'tmp_{pid}.json'
    path.write_text(json.dumps({'task_name': dataset, 'process_id': pid, 'status': 'inferencing', 'start_time': 1,
                                'total_count': 113, 'finish_count': 83, 'other_kwargs': {
                                    'POST': 17, 'RECV': received, 'FINISH': received + failed, 'FAIL': failed}}))
    return path


def test_multitask_progress_uses_request_counters_and_partial_snapshots(tmp_path):
    run = tmp_path / 'native run'
    _status(run, 53, 'first model/corpus-a', received=10, failed=1)
    other = _status(run, 54, 'second model/corpus-b', received=11, failed=0)
    latest = json.loads(other.read_bytes())
    earlier = {**latest, 'other_kwargs': {'POST': 17, 'RECV': 1, 'FINISH': 1, 'FAIL': 0}}
    other.write_text(json.dumps([earlier, latest]))
    configs = run / 'configs'
    configs.mkdir()
    (configs / 'run.py').write_text("cli_args = dict(batch_size=7, mode='perf')\nraise AssertionError('must not execute')\n")
    report = _report(run)
    assert (report['mode'], report['concurrency'], report['total'], report['posted'], report['received'],
            report['completed'], report['successful'], report['failed']) == ('perf', 7, 226, 34, 21, 22, 21, 1)
    assert {(t['model'], t['dataset']) for t in report['tasks']} == {('first model', 'corpus-a'), ('second model', 'corpus-b')}
    for incomplete in ('', '{"task_name":', '[]'):
        other.write_text(incomplete)
        report = _report(run, '--mode', 'perf')
        assert report['completed'] is None
        assert [(t['task_name'], t['completed']) for t in report['tasks']] == [('first model/corpus-a', 11)]


def test_final_summary_and_saved_details_are_read_per_task(tmp_path):
    run = tmp_path / 'run'
    model = run / 'performances' / 'arbitrary model'
    (model / 'tmp').mkdir(parents=True)
    (model / 'east.json').write_text(json.dumps({key: {'total': count} for key, count in (
        ('Total Requests', 8), ('Success Requests', 7), ('Failed Requests', 1))}))
    (model / 'east_details.jsonl').write_text('unused')
    detail = {'id': 5, 'success': True, 'data_abbr': 'west'}
    (model / 'west_details.jsonl').write_text(json.dumps(detail) + '\n')
    (model / 'tmp' / 'tmp_3.jsonl').write_text('\n'.join(map(json.dumps, (detail, {**detail, 'id': 6, 'success': False}))) + '\n{"id":')
    report = _report(run)
    assert (report['completed'], report['successful'], report['failed'], report['posted']) == (10, 8, 2, None)
    east, west = report['tasks']
    assert east['dataset'] == 'east' and east['total'] == 8
    assert west['dataset'] == 'west' and west['total'] is None


def test_explicit_historical_group_reads_live_and_archived_performance(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import remote_process
    from ai_infra_dev.experiment.orchestration import status

    output = tmp_path / 'output root'
    group = output / 'custom group'
    group.mkdir(parents=True)
    (output / 'deployment.yaml').write_text('groups: {custom group: {}}\ndecode: {host: test-host, container: decode-box}\n')
    (group / 'launch.json').write_text('[]')
    backend_logs = {role: str(group / f'{role}.log') for role in ('prefill', 'decode')}
    for path in backend_logs.values():
        Path(path).touch()
    starting = _report(group, '--mode', 'perf')
    assert (starting['group'], starting['status'], starting['total'], starting['completed']) == ('custom group', 'starting', None, None)
    assert starting['log_paths'] == backend_logs
    parser = argparse.ArgumentParser()
    status.add_arguments(parser)
    run = tmp_path / 'remote archive store' / 'timestamp'
    _status(run, 42, 'another-model/long-requests', received=9, failed=2)
    command = ['ais_bench', '--mode', 'perf', '--batch-size=7', '--num-prompts', '113', '--work-dir', str(run.parent), 'other.py']
    (group / 'perf-c02.log').write_text('completed previous stage\n')
    (group / 'benchmark-exits.json').write_text('{"perf-c02":0}')
    (group / 'perf-c07.log').write_text(f'{shlex.join(command)}\n')
    meta_dir = group / '.stage-metadata'
    meta_dir.mkdir()
    (meta_dir / 'perf-c07.json').write_text(json.dumps({
        'version': 1, 'stage': 'perf-c07', 'work_dir': str(run), 'args': command[1:],
    }))
    (group / '.active-stage').write_text('perf-c07\n')
    proxy = group / 'proxy.log'
    proxy.touch()
    expected_logs = {**backend_logs, 'proxy': str(proxy), 'aisbench': [str(group / 'perf-c07.log')]}

    def transport(host, container, *args):
        assert (host, container) == ('test-host', 'decode-box')
        return args

    monkeypatch.setattr(remote_process, 'in_container', transport)
    assert status.execute(parser.parse_args([str(group), '--mode', 'perf']), parser) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report['group'], report['stage'], report['concurrency'], report['total'], report['completed']) == (
        'custom group', 'perf-c07', 7, 113, 11)
    assert report['tasks'][0]['task_name'] == 'another-model/long-requests'
    assert report['log_paths'] == expected_logs
    model = run / 'performances' / 'another-model'
    model.mkdir(parents=True)
    (model / 'long-requests.json').write_text(json.dumps({key: {'total': count} for key, count in (
        ('Total Requests', 113), ('Success Requests', 111), ('Failed Requests', 2))}))
    with tarfile.open(group / 'aisbench-results.tar.gz', 'w:gz') as archive:
        archive.add(run, arcname=f'run-id/{group.name}/perf-c07/{run.name}')
    (group / 'benchmark-exits.json').write_text('{"perf-c02":0,"perf-c07":0}')
    for log in (group / 'perf-c02.log', group / 'perf-c07.log'):
        os.utime(log, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    finished = _report(group, '--mode', 'perf')
    assert (finished['stage'], finished['status'], finished['completed'], finished['successful'], finished['failed']) == (
        'perf-c07', 'failed', 113, 111, 2)
    assert finished['log_paths'] == expected_logs


def test_unknown_result_directory_is_rejected(tmp_path):
    result = _cli(tmp_path, '--mode', 'perf')
    assert result.returncode != 0 and 'AISBench' in result.stderr


def test_unit_uses_last_registered_run_in_requested_scope_after_stop(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration.deadline import ReturnDeadline
    from ai_infra_dev.experiment.orchestration.run_registry import register

    monkeypatch.setenv('OBSERVABILITY_STATE_DIR', str(tmp_path / 'registry'))
    monkeypatch.setenv('PATH', str(tmp_path))  # Archived lookups also work off the service host.
    for day, scope, label in [('03', 'system', 'system group'), ('01', 'user', 'old group'), ('02', 'user', 'latest group')]:
        run_id = f'202612{day}T120000-42'
        output = tmp_path / label
        group = output / label
        group.mkdir(parents=True)
        (output / 'deployment.yaml').write_text(json.dumps({'groups': {label: {}}}))
        service = {'unit': 'custom.service', 'scope': scope, 'invocation_id': day.zfill(32)}
        (output / 'run-source.json').write_text(json.dumps({'systemd': service}))
        (group / 'error.txt').write_text('deployment failed before AISBench started')
        ReturnDeadline(output, None).finish()
        register(run_id, output)

    def query(*options):
        result = subprocess.run([sys.executable, '-B', str(DEV.parent), 'experiment', 'status', *options],
                                cwd=tmp_path, text=True, capture_output=True, timeout=8, check=True)
        return json.loads(result.stdout)

    assert query() == []
    for options, name in [([], 'latest group'), (['--system'], 'system group')]:
        row = query('--unit', 'custom', '--mode', 'perf', *options)
        assert (row['group'], row['status'], row['stage'], row['tasks']) == (name, 'failed', None, [])

    group = tmp_path / 'latest group' / 'latest group'
    (group / 'benchmark-exits.json').write_text('{"perf-c07":0}')
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'dataset.json').write_text('{"Total Requests":{"total":9},"Success Requests":{"total":9},"Failed Requests":{"total":0}}')
    with tarfile.open(group / 'aisbench-results.tar.gz', 'w:gz') as archive:
        archive.add(model, arcname=f'id/{group.name}/perf-c07/run/performances/model')
    row = query('--unit', 'custom.service', '--mode', 'perf')
    assert (row['stage'], row['status'], row['completed']) == ('perf-c07', 'finished', 9)


def test_zero_exit_needs_native_counts(tmp_path):
    group = tmp_path / 'deployment group'
    group.mkdir()
    (group / 'benchmark-exits.json').write_text('{"perf-c03":0}')
    (group / 'perf-c03.log').write_text('ais_bench --batch-size 3 --num-prompts 113 config.py\n')
    assert _report(group)['status'] == 'completed_without_results'
    model = tmp_path / 'performances' / 'model'
    model.mkdir(parents=True)
    for completed, status in ((40, 'incomplete'), (113, 'finished')):
        (model / 'dataset.json').write_text(json.dumps({key: {'total': count} for key, count in (
            ('Total Requests', 113), ('Success Requests', completed), ('Failed Requests', 0))}))
        with tarfile.open(group / 'aisbench-results.tar.gz', 'w:gz') as archive:
            archive.add(model, arcname=f'run-id/{group.name}/perf-c03/run/performances/model')
        row = _report(group)
        assert (row['status'], row['completed']) == (status, completed)


def test_standalone_stage_prefers_native_batch_size(tmp_path):
    stage = tmp_path / 'trial' / 'perf-c64'
    native = stage / 'timestamp'
    _status(native, 12, 'model/corpus', received=8, failed=0)
    configs = native / 'configs'
    configs.mkdir()
    (configs / 'run.py').write_text("cli_args = dict(mode='perf', batch_size=5, num_prompts=113)\n")
    log = native / 'logs' / 'infer' / 'model' / 'corpus.out'
    log.parent.mkdir(parents=True)
    log.touch()
    report = _report(tmp_path)
    assert (report['group'], report['stage'], report['total'], report['concurrency']) == ('trial', 'perf-c64', 113, 5)
    assert report['log_paths'] == {'aisbench': [str(log)]}


def test_snapshot_rejects_missing_and_unrelated_directories(tmp_path, monkeypatch):
    import pytest

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.perf.progress import snapshot

    for path in (tmp_path, tmp_path / 'absent'):
        with pytest.raises(ValueError, match='AISBench'):
            snapshot(path)


def test_named_status_uses_active_stage_and_filters_archived_predictions(tmp_path):
    group = tmp_path / 'group'
    group.mkdir()
    stages = [{'name': name, 'config': 'alternate.py', 'aisbench_args': ['--mode=all']}
              for name in ('short', 'long', 'math')]
    settings = {'tasks': stages, 'gpqa_inputs': {'accuracy-long': 'diamond.csv'}}
    (tmp_path / 'deployment.yaml').write_text(json.dumps({'benchmark': settings, 'groups': {'group': {}}}))
    (group / '.active-stage').write_text('accuracy-long\n')
    waiting = _report(tmp_path)
    assert (waiting['stage'], waiting['status'], waiting['completed']) == ('accuracy-long', 'waiting', 0)
    with tarfile.open(group / 'aisbench-results.tar.gz', 'w:gz') as archive:
        for name, count in [('short', 1), ('long', 2)]:
            file = tmp_path / 'GPQA_diamond.jsonl'
            file.write_text(''.join(json.dumps({'data_abbr': 'GPQA_diamond', 'id': n, 'success': True,
                                                'prediction': 'Answer: B', 'gold': 'B'}) + '\n' for n in range(count)))
            stage = f'accuracy-{name}'
            archive.add(file, arcname=f'run/group/{stage}/native/predictions/model/{file.name}')
            (group / f'{stage}-input.json').write_text(json.dumps({'expected': count + 3}))
    live = _report(tmp_path)
    assert (live['stage'], live['completed'], live['total']) == ('accuracy-long', 2, 5)
    selected = _report(group, '--stage', 'accuracy-short', '--mode', 'accuracy')
    assert (selected['stage'], selected['completed'], selected['total']) == ('accuracy-short', 1, 4)
    score = {'scores': {'model/math': {'pass_at_1': 0.75}}, 'scored': True, 'complete': True}
    (group / 'benchmark-results.json').write_text(json.dumps({'accuracy-math': score}))
    generic = _report(group, '--stage', 'accuracy-math')
    assert (generic['stage'], generic['status'], generic['scores']) == ('accuracy-math', 'finished', score['scores'])
    assert 'correct' not in generic


def test_serve_only_status_reports_startup_record(tmp_path):
    group = tmp_path / 'single'
    group.mkdir()
    (tmp_path / 'deployment.yaml').write_text('groups: {single: {}}\nbenchmark: {tasks: []}\n')
    (group / 'startup.json').write_text('{"status":"ready"}')
    row = _report(tmp_path)
    assert (row['mode'], row['group'], row['startup_status']) == ('serve', 'single', 'ready')
    assert row['log_paths']['startup'] == str(group / 'startup.json')
    assert 'total' not in row and 'tasks' not in row


def test_runtime_status_surfaces_setup_and_startup_logs(tmp_path):
    output = tmp_path / 'runtime'
    group = output / 'single'
    setup = output / 'setup-logs' / 'single'
    group.mkdir(parents=True)
    setup.mkdir(parents=True)
    (output / 'deployment.yaml').write_text('groups: {single: {}, other: {}}\nbenchmark: {tasks: [{}]}\n')
    (output / 'runtime.json').write_text(json.dumps({
        'runtime_id': 'runtime', 'ai_infra_dev_commit': 'abc', 'groups': ['single'],
        'run_options': {'startup_only': True},
    }))
    (setup / 'server-prepare.log').write_text('prepare log')
    (output / 'host-prepare.log').write_text('host log')
    paused = _report(output)
    assert (paused['group'], paused['status'], paused['startup_status']) == ('single', 'paused', 'not_started')
    assert paused['log_paths']['server_prepare'] == str(setup / 'server-prepare.log')

    (output / 'run-source.json').write_text('{}')
    (group / 'startup.json').write_text('{"status":"ready"}')
    (group / 'server.log').write_text('service log')

    row = _report(output)

    assert (row['mode'], row['startup_status']) == ('serve', 'ready')
    assert row['log_paths'] == {
        'startup': str(group / 'startup.json'),
        'server': str(group / 'server.log'),
        'host_prepare': str(output / 'host-prepare.log'),
        'server_prepare': str(setup / 'server-prepare.log'),
    }


def test_standalone_named_accuracy_reads_native_scores(tmp_path):
    stage = tmp_path / 'group' / 'accuracy-math'
    scores = stage / 'attempt' / 'results' / 'model'
    scores.mkdir(parents=True)
    (tmp_path / 'benchmark-plan.json').write_text(json.dumps({'tasks': [
        {'name': 'math', 'config': 'gpqa.py', 'aisbench_args': ['--mode', 'all']},
    ]}))
    (scores / 'algebra.json').write_text('{"exact_match":75,"details":[]}')
    for source in (tmp_path, stage.parent, stage):
        report = _report(source, '--stage', 'accuracy-math')
        assert (report['status'], report['scores']) == ('finished', {'model/algebra': {'exact_match': 75}})


def test_standalone_gpqa_appears_after_native_predictions(tmp_path):
    stage = tmp_path / 'group' / 'accuracy-quiz'
    native = stage / 'attempt'
    native.mkdir(parents=True)
    (tmp_path / 'benchmark-plan.json').write_text(json.dumps({'tasks': [
        {'name': 'quiz', 'config': 'arbitrary.py', 'aisbench_args': ['--mode', 'all']},
    ]}))
    report = _report(stage)
    assert report['status'] == 'waiting' and 'correct' not in report
    shard = native / 'predictions' / 'model' / 'tmp' / 'tmp_1.jsonl'
    shard.parent.mkdir(parents=True)
    shard.write_text(json.dumps({'data_abbr': 'GPQA_diamond', 'id': 0, 'success': True,
                                 'prediction': 'Answer: C', 'gold': 'C'}) + '\n')
    report = _report(stage)
    assert (report['status'], report['stage'], report['correct']) == ('running', 'accuracy-quiz', 1)
    score = native / 'results' / 'model' / 'GPQA_diamond.json'
    score.parent.mkdir(parents=True)
    score.write_text('{"accuracy":100,"details":{"0":{"correct":true}}}')
    report = _report(stage)
    assert (report['status'], report['total'], report['accuracy_percent']) == ('finished', 1, 100.0)


def test_raw_pd_perf_waits_then_uses_archived_native_config_and_counts(tmp_path):
    group = tmp_path / 'group'
    group.mkdir()
    stage = 'perf-workload-cauto'
    (tmp_path / 'deployment.yaml').write_text(json.dumps({'groups': {'group': {}}, 'benchmark': {'tasks': [
        {'name': 'workload', 'config': 'native.py', 'aisbench_args': ['-mperf']},
    ]}}))
    (group / '.active-stage').write_text(stage)
    report = _report(group)
    assert (report['stage'], report['status'], report['concurrency'], report['total']) == (stage, 'waiting', None, None)
    native = tmp_path / 'native'
    (native / 'configs').mkdir(parents=True)
    (native / 'configs' / 'dump.py').write_text("cli_args = dict(mode='perf', batch_size=None, num_prompts=None)\n"
                                                 "models = [dict(abbr='model', batch_size=7)]\n")
    model = native / 'performances' / 'model'
    model.mkdir(parents=True)
    (model / 'dataset.json').write_text(json.dumps({key: {'total': count} for key, count in (
        ('Total Requests', 11), ('Success Requests', 11), ('Failed Requests', 0))}))
    with tarfile.open(group / 'aisbench-results.tar.gz', 'w:gz') as archive:
        archive.add(native, arcname=f'id/group/{stage}/native')
    report = _report(group)
    assert (report['stage'], report['status'], report['concurrency'], report['total']) == (stage, 'finished', 7, 11)


def test_accuracy_status_reports_inference_integrity_for_gpqa_and_generic(tmp_path):
    # 1. Generic archived AISBench accuracy (splits truncated_think by output_tokens vs max_out_len).
    group = tmp_path / 'leval' / 'bug1'
    group.mkdir(parents=True)
    (tmp_path / 'leval' / 'deployment.yaml').write_text(json.dumps({
        'groups': {'bug1': {}},
        'benchmark': {'tasks': [{'name': 'leval-hit', 'config': 'leval.py', 'aisbench_args': ['--mode', 'all']}]},
    }))
    (group / 'benchmark-results.json').write_text(json.dumps({
        'accuracy-leval-hit': {
            'scores': {'model/LEval_coursera': {'accuracy': 60.0}},
            'scored': True, 'complete': True,
        }
    }))
    preds = [
        {'data_abbr': 'LEval_coursera', 'id': 0, 'success': True, 'output_tokens': 50, 'prediction': 'Normal reasoning. </think>\nAnswer: A'},
        {'data_abbr': 'LEval_coursera', 'id': 1, 'success': True, 'output_tokens': 8192, 'prediction': 'Hit max_out_len without closing tag'},
        {'data_abbr': 'LEval_coursera', 'id': 2, 'success': True, 'output_tokens': 1200, 'prediction': 'Stopped prematurely before closing tag'},
        {'data_abbr': 'LEval_coursera', 'id': 3, 'success': True, 'output_tokens': 400, 'prediction': ('Repeat phrase forever. ' * 30) + '</think> B'},
        {'data_abbr': 'LEval_coursera', 'id': 4, 'success': True, 'output_tokens': 40, 'prediction': 'Corrupted \ufffd token </think> C'},
        {'data_abbr': 'LEval_coursera', 'id': 5, 'success': True, 'output_tokens': 40, 'prediction': 'Done thinking </think>   '},
    ]
    pred_file = tmp_path / 'LEval_coursera.jsonl'
    pred_file.write_text(''.join(json.dumps(row) + '\n' for row in preds))
    cfg_file = tmp_path / 'run_cfg.py'
    cfg_file.write_text("cli_args = dict({'max_out_len': None})\nmodels = [dict(max_out_len=8192)]\n")
    with tarfile.open(group / 'aisbench-results.tar.gz', 'w:gz') as archive:
        archive.add(cfg_file, arcname='run/bug1/accuracy-leval-hit/native/configs/20261227_000001.py')
        archive.add(pred_file, arcname='run/bug1/accuracy-leval-hit/native/predictions/model/LEval_coursera.jsonl')

    report = _report(group, '--stage', 'accuracy-leval-hit')
    assert report['integrity'] == {
        'checked': 6,
        'max_out_len': 8192,
        'output_tokens': {'mean': 1653.7, 'p95': 1200, 'max': 8192},
        'counts': {
            'truncated_think_max_len': 1,
            'truncated_think_premature': 1,
            'repetition_loop': 1,
            'garbled': 1,
            'empty': 1,
        },
        'anomalous_ids': {
            'truncated_think_max_len': [1],
            'truncated_think_premature': [2],
            'repetition_loop': [3],
            'garbled': [4],
            'empty': [5],
        },
    }
    assert report['datasets']['LEval_coursera']['integrity'] == report['integrity']

    # 2. GPQA non-thinking predictions must not false-positive on truncated_think,
    #    and resumed runs surface reused_dropped_premature_ids from gpqa-input.json.
    gpqa_group = tmp_path / 'gpqa_resumed' / 'g'
    gpqa_group.mkdir(parents=True)
    (tmp_path / 'gpqa_resumed' / 'deployment.yaml').write_text(json.dumps({
        'groups': {'g': {}},
        'benchmark': {'tasks': [{'name': 'accuracy', 'config': 'gpqa.py', 'gpqa_dataset': 'GPQA_diamond',
                                 'aisbench_args': ['--mode', 'all']}]},
    }))
    (gpqa_group / 'gpqa-input.json').write_text(json.dumps({
        'expected': 3, 'reused': 2, 'reused_dropped_premature_ids': [2],
    }))
    gpqa_file = tmp_path / 'GPQA_diamond.jsonl'
    gpqa_file.write_text(''.join(json.dumps({
        'data_abbr': 'GPQA_diamond', 'id': idx, 'success': True, 'gold': 'A',
        'prediction': f'Plain non-thinking explanation {idx}. Answer: A',
    }) + '\n' for idx in range(3)))
    with tarfile.open(gpqa_group / 'aisbench-results.tar.gz', 'w:gz') as archive:
        archive.add(gpqa_file, arcname='run/g/accuracy/native/predictions/model/GPQA_diamond.jsonl')
    gpqa_report = _report(gpqa_group)
    assert gpqa_report['integrity'] == {
        'checked': 3,
        'counts': {
            'truncated_think_max_len': 0,
            'truncated_think_premature': 0,
            'repetition_loop': 0,
            'garbled': 0,
            'empty': 0,
        },
        'anomalous_ids': {},
    }
    assert gpqa_report['reused_dropped_premature_ids'] == [2]
