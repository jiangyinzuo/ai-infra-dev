import csv
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2]
REPO = DEV.parent
AISBENCH = DEV / "aisbench"
SUMMARY = "aisbench-performance-summary.csv"


def _cli(*args, **kwargs):
    return subprocess.run([sys.executable, "-B", str(REPO), "aisbench", *map(str, args)],
                          text=True, capture_output=True, timeout=8, **kwargs)


def _status_cli(*args, **kwargs):
    return subprocess.run([sys.executable, "-B", str(REPO), "experiment", "status", *map(str, args)],
                          text=True, capture_output=True, timeout=8, **kwargs)


def _read_summary(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_dataset_preparer_contract_rejects_missing_implementation(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.prepare import load_preparer

    incomplete = tmp_path / "incomplete.py"
    incomplete.write_text(
        "from ai_infra_dev.aisbench.preparation import DatasetPreparer\n"
        "class Incomplete(DatasetPreparer):\n"
        "    pass\n"
        "preparer = Incomplete()\n"
    )
    with pytest.raises(TypeError):
        load_preparer(incomplete)


def test_prepare_gpqa_without_aisbench_or_pd(tmp_path):
    source = tmp_path / "questions.jsonl"
    output = tmp_path / "dataset/gpqa.csv"
    source.write_text(json.dumps({
        "Question": "Which option is correct?", "Correct Answer": "Paris",
        "Incorrect Answer 1": "London", "Incorrect Answer 2": "Berlin", "Incorrect Answer 3": "Rome",
    }) + "\n")
    result = _cli("prepare", "--preparer", AISBENCH / "gpqa/preparer.py", "--source", source,
                  "--output", output, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert f'"source": "{source}"' in result.stdout and f'"output": "{output}"' in result.stdout
    with output.open(newline="") as file:
        header, row = csv.reader(file)
    assert header[7:9] == ["Question", "Correct Answer"]
    assert row[7:] == ["Which option is correct?", "Paris", "London", "Berlin", "Rome"]


def test_perf_preparation_preview_does_not_load_tokenizer_or_write_data(tmp_path):
    model = tmp_path / "absent tokenizer"
    output = tmp_path / "alternative" / "samples.jsonl"
    result = _cli("prepare", "--preparer", AISBENCH / "perf/preparer.py", "--model", model,
                  "--output", output, "--dry-run", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert str(model) in result.stdout and f'"output": "{output}"' in result.stdout
    assert not output.parent.exists()


def test_failed_preparation_preserves_previous_data(tmp_path):
    source = tmp_path / "source"
    source.write_text("old data\n")
    output = tmp_path / "requests.jsonl"
    output.write_text("previous complete dataset\n")
    config = tmp_path / "broken.py"
    config.write_text(
        "from ai_infra_dev.aisbench.preparation import DatasetPreparer\n"
        "class Broken(DatasetPreparer):\n"
        "    def prepare(self, source, output):\n"
        "        output.write_text('partial dataset\\n')\n"
        "        raise ValueError('dataset preparation interrupted')\n"
        "preparer = Broken()\n"
    )
    result = _cli("prepare", "--preparer", config, "--source", source, "--output", output, cwd=tmp_path)
    assert result.returncode != 0 and "dataset preparation interrupted" in result.stderr
    assert output.read_text() == "previous complete dataset\n"
    assert not list(tmp_path.glob(".aisbench-prepare-*"))


def test_run_archives_completed_metrics_even_when_another_stage_fails(tmp_path):
    executable = tmp_path / "ais_bench"
    executable.write_text(f"#!{sys.executable}\n" + '''
import sys
from pathlib import Path
args = sys.argv
work = Path(args[args.index('--work-dir') + 1])
if work.name == 'perf-c08':
    sys.exit(3)
perf = work / '20261204_050000' / 'performances' / 'mock-model'
perf.mkdir(parents=True)
(perf / 'dataset.json').write_text('{"Output Token Throughput": {"total": "123.4 token/s"}}')
(perf / 'dataset.csv').write_text('Performance Parameters,Stage,Average,P90,N\\nTTFT,total,11.7 ms,19.8 ms,1\\n')
''')
    executable.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    output = tmp_path / "results"
    result = _cli("run", "--perf-config", AISBENCH / "perf/config.py", "--concurrency", 1, 8,
                  "--host-port", 8000, "--model-name", "glm", "--path", tmp_path,
                  "--group", "single", "--output", output, cwd=tmp_path, env=env)
    assert result.returncode == 1, result.stderr
    full, partial = _read_summary(output / SUMMARY)
    assert (full["group"], full["concurrency"], full["ttft_p90_ms"], full["output_throughput_tok_s"]) == (
        "single", "1", "19.8", "123.4",
    )
    assert partial["concurrency"] == "8" and not partial["ttft_p90_ms"]
    regenerated = tmp_path / "regenerated.csv"
    result = _cli("summary", output, "--output", regenerated, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert regenerated.read_bytes() == (output / SUMMARY).read_bytes()


def _prediction(question, prediction="Answer: A", *, success=True):
    return json.dumps({"data_abbr": "GPQA_diamond", "id": question, "success": success,
                       "prediction": prediction, "gold": "A"}) + "\n"


def test_progress_uses_snapshot_bounds_and_counts_distinct_questions(tmp_path):
    earlier = tmp_path / "earlier checkpoint.jsonl"
    first = _prediction(0, "Answer: C, on reconsideration Answer: $A$")
    earlier.write_text(first + _prediction(1, success=False))
    results = tmp_path / "custom results" / "predictions" / "custom model"
    (results / "tmp").mkdir(parents=True)
    (results / "GPQA_diamond.jsonl").write_text(first + _prediction(1))
    (results / "tmp" / "tmp_shard.jsonl").write_text(
        first + _prediction(1, success=False) + _prediction(2, "Answer: B") + '{"id":3'
    )
    (results / "GPQA_diamond_failed.jsonl").write_text(json.dumps({
        "data_abbr": "GPQA_diamond", "id": 3, "error_info": "connection closed",
    }) + "\n")
    result = _status_cli(results.parent.parent, "--previous", earlier,
                         "--target-correct", 2, "--start", "2026-01-01T12:00:00+08:00",
                         "--previous-at", "2026-01-01T04:01:00Z", "--at", "2026-01-01T04:03:00Z")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["completed"], report["successful"], report["failed"], report["correct"]) == (4, 3, 1, 2)
    assert report["target"] == {"correct": 2, "reached": True,
                                "lower_bound_seconds": 60.0, "upper_bound_seconds": 180.0}

    archive_path = tmp_path / 'archived GPQA.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        archive.add(results, arcname='accuracy/native/predictions/model')
    for source, counts in [(results / 'GPQA_diamond.jsonl', (2, 2)), (archive_path, (4, 2))]:
        explicit = _status_cli(source, cwd=tmp_path, env={**os.environ, 'PATH': str(tmp_path)})
        assert explicit.returncode == 0, explicit.stderr
        saved = json.loads(explicit.stdout)
        assert (saved['completed'], saved['correct']) == counts


def test_native_arguments_are_forwarded_verbatim_with_native_exit_code(tmp_path):
    executable = tmp_path / "ais_bench"
    executable.write_text(f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(17)\n")
    executable.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    arguments = ["--help", "--native-new-option=some value", "--", "some config.py"]
    run = _cli("--", *arguments, env=env, cwd=tmp_path)
    assert run.returncode == 17, run.stderr
    assert json.loads(run.stdout) == arguments


def _registered_gpqa(tmp_path, run_id, service, answers):
    from ai_infra_dev.experiment.orchestration.deadline import ReturnDeadline
    from ai_infra_dev.experiment.orchestration.run_registry import register

    output = tmp_path / 'local runs' / run_id
    group = output / 'test-group'
    stage = 'accuracy-gpqa'
    records = group / '.stage-metadata'
    records.mkdir(parents=True)
    work = tmp_path / 'remote results' / run_id / group.name / stage
    native = work / '20261208_123456'
    shard = native / 'predictions' / 'model' / 'tmp' / 'tmp_native.jsonl'
    shard.parent.mkdir(parents=True)
    shard.write_text(answers)
    metadata = {'version': 1, 'group': group.name, 'stage': stage, 'work_dir': str(work),
                'args': ['--mode', 'all', '--work-dir', str(work), 'gpqa.py']}
    (records / f'{stage}.json').write_text(json.dumps(metadata))
    (work / '.experiment-stage.json').write_text(json.dumps(metadata))
    (group / '.active-stage').write_text(stage)
    (group / f'{stage}-input.json').write_text('{"expected": 4}')
    (group / f'{stage}.log').write_text('[ais_bench] Current exp folder: /obsolete/path\n')
    (output / 'deployment.yaml').write_text(json.dumps({
        'groups': {'previous group': {}, group.name: {}}, 'decode': {'host': 'test-host', 'container': 'decode-box'},
        'benchmark': {'tasks': [{'name': 'gpqa', 'config': 'gpqa.py', 'aisbench_args': ['--mode', 'all']}],
                      'gpqa_inputs': {stage: 'diamond.csv'}},
    }))
    if service:
        (output / 'run-source.json').write_text(json.dumps({'systemd': service}))
    (output / 'run-id').write_text(run_id)
    deadline = ReturnDeadline(output, None)
    register(run_id, output)
    (output / '.active-group').symlink_to(group.name)
    return group, native, shard, deadline


def test_default_progress_includes_interactive_runs_and_isolates_prediction_errors(tmp_path, monkeypatch, capsys):
    import argparse

    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.setenv('OBSERVABILITY_STATE_DIR', str(tmp_path / 'registry'))
    from ai_infra_dev.experiment import remote_process
    from ai_infra_dev.experiment.orchestration import status

    monkeypatch.setattr(remote_process, 'in_container', lambda host, container, *command: command)
    parser = argparse.ArgumentParser()
    status.add_arguments(parser)
    args = parser.parse_args([])
    # Interactive and older registered controllers may have no systemd identity.
    group, _, _, interactive = _registered_gpqa(tmp_path, '20261208T090000-11', None, _prediction(0))
    # A previous group's directory remains after the controller advances to test-group.
    (group.parent / 'previous group').mkdir()
    service = {'unit': 'custom.service', 'scope': 'user', 'invocation_id': '1' * 32}
    _, _, shard, managed = _registered_gpqa(tmp_path, '20261208T091000-42', service,
                                           _prediction(0, 'Answer: B') + _prediction(1))
    assert status.execute(args, parser) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r['unit'], r['group'], r['completed'], r['correct']) for r in rows] == [
        ('custom.service', 'test-group', 2, 1), (None, 'test-group', 1, 1),
    ]
    shard.write_text('{bad json}\n')
    assert status.execute(args, parser) == 1
    rows = {r['unit']: r for r in json.loads(capsys.readouterr().out)}
    assert rows[None]['correct'] == 1
    assert 'JSON 无效' in rows['custom.service']['error']
    interactive.finish()
    managed.finish()
    assert status.execute(args, parser) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_redirected_unit_reports_live_gpqa_then_local_archive(tmp_path, monkeypatch, capsys):
    import argparse
    from contextlib import redirect_stdout

    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.setenv('OBSERVABILITY_STATE_DIR', str(tmp_path / 'registry'))
    from ai_infra_dev.experiment import remote_process
    from ai_infra_dev.experiment.orchestration import status, systemd_source

    invocation = '32a1' * 8
    monkeypatch.setenv('INVOCATION_ID', invocation)
    unit = 'custom-pair.service'

    def busctl(command, **kwargs):
        assert command[0] == 'busctl' and '/org/freedesktop/systemd1/unit/self' in command
        owner = 'desktop.scope' if '--user' in command else unit
        fields = [{'type': 's', 'data': owner}, {'type': 'ay', 'data': list(bytes.fromhex(invocation))}]
        return subprocess.CompletedProcess(command, 0, '\n'.join(map(json.dumps, fields)), '')

    with (tmp_path / 'controller.log').open('w') as log, redirect_stdout(log):
        with monkeypatch.context() as launch:
            launch.setattr(subprocess, 'run', busctl)
            service = systemd_source.launching_service()
            assert service == {'unit': unit, 'scope': 'system', 'invocation_id': invocation}
            launch.setenv('INVOCATION_ID', 'f' * 32)
            assert systemd_source.launching_service() is None
        group, native, shard, deadline = _registered_gpqa(tmp_path, '20261208T100000-17', service, _prediction(5))
        print(f'本次部署日志在 {group.parent}')

    def transport(host, container, *command):
        assert (host, container) == ('test-host', 'decode-box')
        return command

    monkeypatch.setattr(remote_process, 'in_container', transport)
    parser = argparse.ArgumentParser()
    status.add_arguments(parser)
    args = parser.parse_args(['--unit', unit, '--system'])
    for count in (1, 2):
        assert status.execute(args, parser) == 0
        report = json.loads(capsys.readouterr().out)
        assert (report['unit'], report['stage'], report['completed'], report['correct'], report['accuracy_percent']) == (
            unit, 'accuracy-gpqa', count, 1, 100 / count)
        if count == 1:
            with shard.open('a') as file:
                file.write(_prediction(6, 'Answer: B'))

    (group.parent / '.active-group').unlink()
    (group / '.active-stage').unlink()
    (group / 'accuracy-gpqa.log').unlink()
    (group / 'benchmark-exits.json').write_text('{"accuracy-gpqa":0}')
    archive_path = group / 'aisbench-results.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        archive.add(native.parent, arcname=f'run/{group.name}/accuracy-gpqa')
    deadline.finish()
    archived = _status_cli('--unit', unit, '--system', cwd=tmp_path, env={**os.environ, 'PATH': str(tmp_path)})
    assert archived.returncode == 0, archived.stderr
    report = json.loads(archived.stdout)
    assert (report['unit'], report['source'], report['completed'], report['correct']) == (unit, str(archive_path), 2, 1)


def test_recovery_uses_native_request_total_and_keeps_unknowns(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench import summary

    group = tmp_path / 'group'
    for name, known in [('known', True), ('unknown', False)]:
        run = group / f'perf-{name}-cauto' / name
        (run / 'configs').mkdir(parents=True)
        (run / 'configs' / 'run.py').write_text("cli_args = dict(mode='perf', num_prompts=None)\n"
                                                "models = [dict(batch_size=2)]\n")
        details = run / 'performances' / 'model' / 'dataset_details.jsonl'
        details.parent.mkdir(parents=True)
        details.write_text(''.join(json.dumps({'id': i, 'success': True}) + '\n' for i in range(5 if known else 2)))
        if known:
            (run / 'status_tmp').mkdir()
            (run / 'status_tmp' / 'tmp_1.json').write_text('{"task_name":"model/dataset","total_count":5}')

    def perf_viz(command, *, check):
        archived = Path(command[-1]).parents[1]
        assert archived.name == 'known'
        model = archived / 'performances' / 'model'
        (model / 'dataset.json').write_text('{"Total Requests":{"total":5}}')
        (model / 'dataset.csv').write_text('Performance Parameters,Stage,N\nTTFT,total,5\n')

    monkeypatch.setattr(summary.subprocess, 'run', perf_viz)
    output = tmp_path / SUMMARY
    assert summary.write_summary(group, output, recover=True)
    known, unknown = _read_summary(output)
    assert (known['stage'], known['concurrency'], known['total_requests']) == ('perf-known-cauto', '2', '5')
    assert (unknown['stage'], unknown['concurrency'], unknown['total_requests']) == ('perf-unknown-cauto', '2', '')
