import csv
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

DEV = Path(__file__).resolve().parents[1]
AISBENCH = DEV / "aisbench"
SUMMARY = "aisbench-performance-summary.csv"


def _cli(*args, **kwargs):
    return subprocess.run([sys.executable, "-B", str(DEV), "aisbench", *map(str, args)],
                          text=True, capture_output=True, timeout=8, **kwargs)


def _status_cli(*args, **kwargs):
    return subprocess.run([sys.executable, "-B", str(DEV), "experiment", "status", *map(str, args)],
                          text=True, capture_output=True, timeout=8, **kwargs)


def _read_summary(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_prepare_gpqa_without_aisbench_or_pd(tmp_path):
    source = tmp_path / "questions.jsonl"
    output = tmp_path / "dataset/gpqa.csv"
    source.write_text(json.dumps({
        "Question": "Which option is correct?", "Correct Answer": "Paris",
        "Incorrect Answer 1": "London", "Incorrect Answer 2": "Berlin", "Incorrect Answer 3": "Rome",
    }) + "\n")
    result = _cli("prepare", AISBENCH / "gpqa/config.py", "--source", source, "--output", output, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    with output.open(newline="") as file:
        header, row = csv.reader(file)
    assert header[7:9] == ["Question", "Correct Answer"]
    assert row[7:] == ["Which option is correct?", "Paris", "London", "Berlin", "Rome"]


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


def test_native_arguments_are_forwarded_verbatim_with_native_exit_code(tmp_path):
    executable = tmp_path / "ais_bench"
    executable.write_text(f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(17)\n")
    executable.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    arguments = ["--help", "--native-new-option=some value", "--", "some config.py"]
    run = _cli("--", *arguments, env=env, cwd=tmp_path)
    assert run.returncode == 17, run.stderr
    assert json.loads(run.stdout) == arguments


def test_progress_discovers_all_active_services_and_preserves_explicit_selection(tmp_path):
    results = tmp_path / "arbitrary path" / "predictions" / "model"
    results.mkdir(parents=True)
    (results / "GPQA_diamond.jsonl").write_text(_prediction(0))
    other = tmp_path / "another run" / "predictions" / "model"
    other.mkdir(parents=True)
    (other / "GPQA_diamond.jsonl").write_text(_prediction(0, "Answer: B") + _prediction(1))
    systemctl = tmp_path / "systemctl"
    systemctl.write_text(f"#!{sys.executable}\n" + '''
import os, sys
if 'list-units' in sys.argv:
    print('unrelated.service loaded active running')
    if not os.environ.get('TEST_EMPTY'):
        print('custom.service loaded active running')
        print('another.service loaded active running')
else:
    print('SubState=running')
    print('InvocationID=' + sys.argv[-1])
    print('WorkingDirectory=' + os.getcwd())
''')
    journal = tmp_path / "journalctl"
    journal.write_text(f"#!{sys.executable}\n" + '''
import sys
if sys.argv[-1].endswith('unrelated.service'):
    sys.exit(1)
print('[ais_bench] Current exp folder: ' + ('another run' if sys.argv[-1].endswith('another.service') else 'arbitrary path'))
''')
    for executable in (systemctl, journal):
        executable.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    found = _status_cli(env=env, cwd=tmp_path)
    assert found.returncode == 0, found.stderr
    reports = {row["unit"]: row for row in json.loads(found.stdout)}
    assert {unit: (report["completed"], report["correct"]) for unit, report in reports.items()} == {
        "custom.service": (1, 1), "another.service": (2, 1),
    }
    assert reports["custom.service"]["source"] == str(results.parent.parent)
    empty = _status_cli(env={**env, "TEST_EMPTY": "1"}, cwd=tmp_path)
    assert empty.returncode == 0, empty.stderr
    assert json.loads(empty.stdout) == []
    (other / "GPQA_diamond.jsonl").write_text("{bad json}\n")
    partial = _status_cli(env=env, cwd=tmp_path)
    assert partial.returncode == 1
    reports = {row["unit"]: row for row in json.loads(partial.stdout)}
    assert reports["custom.service"]["correct"] == 1
    assert "JSON 无效" in reports["another.service"]["error"]
    (other / "GPQA_diamond.jsonl").write_text(_prediction(1))
    selected = _status_cli("--unit", "another.service", env=env, cwd=tmp_path)
    assert selected.returncode == 0, selected.stderr
    assert json.loads(selected.stdout)["unit"] == "another.service"


def test_pd_progress_reads_output_from_run_snapshot(tmp_path, monkeypatch, capsys):
    import argparse

    monkeypatch.syspath_prepend(str(DEV))
    from experiment import remote_process
    from experiment.orchestration import run as experiment, systemd_source

    directory = tmp_path / "remote results" / "native timestamp"
    predictions = directory / "predictions" / "model" / "tmp"
    predictions.mkdir(parents=True)
    (predictions / "tmp_native.jsonl").write_text(_prediction(5))
    output = tmp_path / "local output"
    group = output / "test-group"
    group.mkdir(parents=True)
    (output / "deployment.yaml").write_text("decode: {host: custom-decode, container: local-test}\n")
    (group / "accuracy.log").write_text(f"[ais_bench] Current exp folder: {directory}\n")
    decode_log = group / "decode.log"
    decode_log.touch()
    real_run = subprocess.run
    stopped = False

    def run(command, **kwargs):
        if command[0] == "journalctl":
            if stopped:
                assert command[-3:] == ["-u", "custom-pair.service", "-I"]
                messages = f'python3 /custom/dev experiment --output "{output}"\n'
                return subprocess.CompletedProcess(command, 0, messages + "Step 3 test-group/accuracy exit=0\n", "")
            # The live unit redirects stdout to a file, so its journal has no stage marker.
            return subprocess.CompletedProcess(command, 1, "", "")
        return real_run(command, **kwargs)

    def show(command, **kwargs):
        assert command[-1] == "custom-pair.service"
        if stopped:
            return "SubState=dead\nInvocationID=\nMainPID=0\nWorkingDirectory=\n"
        return f"SubState=running\nInvocationID=abc\nMainPID=4242\nWorkingDirectory={tmp_path}\n"

    def transport(host, container, *command):
        assert not stopped, "已结束服务应直接读取本地归档"
        assert (host, container) == ("custom-decode", "local-test")
        return command

    monkeypatch.setattr(systemd_source.subprocess, "check_output", show)
    monkeypatch.setattr(systemd_source.subprocess, "run", run)
    monkeypatch.setattr(remote_process, "in_container", transport)
    real_read_bytes = Path.read_bytes

    def read_bytes(path):
        if path == Path("/proc/4242/cmdline"):
            argv = [sys.executable, "-EP", "-B", str(DEV), "experiment", "run",
                    "--prepared", str(tmp_path / "prepared"), "--group", "test-group",
                    "--stage", "accuracy", "--output", str(output)]
            return b"\0".join(os.fsencode(value) for value in argv) + b"\0"
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    parser = argparse.ArgumentParser()
    experiment.add_arguments(parser)
    args = parser.parse_args(["status", "--unit", "custom-pair.service"])
    assert experiment.execute(args, args.command_parser) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["group"] == "test-group"
    assert (report["unit"], report["source"], report["correct"]) == ("custom-pair.service", str(directory), 1)
    assert report["log_paths"] == {"aisbench": [str(group / "accuracy.log")], "decode": str(decode_log)}
    (group / "accuracy.log").unlink()
    assert experiment.execute(args, args.command_parser) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["group"], report["source"], report["completed"]) == ("test-group", None, 0)
    assert report["log_paths"] == {"decode": str(decode_log)}

    stopped = True
    archive_path = group / "aisbench-results.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(directory, arcname="run/test-group/accuracy/native timestamp")
    assert experiment.execute(args, args.command_parser) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["unit"], report["source"], report["correct"]) == ("custom-pair.service", str(archive_path), 1)


def test_recovery_uses_native_request_total_and_keeps_unknowns(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from aisbench import summary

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
