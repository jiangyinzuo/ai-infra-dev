import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
DEV = REPO / "ai_infra_dev"


def _output(path, run_id, *, mode="perf"):
    path.mkdir(parents=True)
    (path / "run-id").write_text(run_id)
    (path / "deployment.yaml").write_text(yaml.safe_dump({
        "prefill": {"host": "test-p", "container": "prefill"},
        "decode": {"host": "test-d", "container": "decode"},
        "benchmark": {f"{mode}_config": "task.py"},
        "groups": {"dcp-2": {}, "dcp-4": {}},
    }))
    return path


def _archive(directory, members):
    with tarfile.open(directory / "aisbench-results.tar.gz", "w:gz") as archive:
        for path, text in members.items():
            payload = text.encode()
            info = tarfile.TarInfo(f"run/{directory.name}/{path}")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def _prediction(question, answer="A", *, success=True):
    return json.dumps({"data_abbr": "GPQA_diamond", "id": question, "success": success,
                       "prediction": f"Answer: {answer}", "gold": "A"}) + "\n"


def test_status_all_lists_local_history_without_ssh(tmp_path):
    home = tmp_path / "home"
    state = tmp_path / "collector"
    outside = _output(tmp_path / "custom output", "20261208T090000-1")
    legacy = _output(home / "trace-python-log/old/run", "20261206T090000-1", mode="accuracy")
    current = _output(home / "ai-infra-dev-runtime-data/new/run", "20261207T090000-1")
    registry = state / "runs"
    registry.mkdir(parents=True)
    for run in (outside, current):
        (registry / (run / "run-id").read_text()).symlink_to(run)
    (registry / "deleted").symlink_to(tmp_path / "deleted")
    (outside / "dcp-2").mkdir()
    perf_dir = outside / "dcp-2"
    (outside / "aisbench-performance-summary.csv").write_text(
        "group,concurrency,total_requests,successful_requests,failed_requests\n"
        "dcp-2,1,1,1,0\ndcp-2,8,,,\n"
    )
    (perf_dir / "benchmark-exits.json").write_text('{"perf-c01":0,"perf-c08":0,"perf-c16":0}')
    def native_counts(total):
        return json.dumps({"Total Requests": {"total": total}, "Success Requests": {"total": total},
                           "Failed Requests": {"total": 0}})

    details = "".join(json.dumps({"id": n, "success": ok, "data_abbr": "dataset"}) + "\n"
                      for n, ok in ((0, True), (1, True), (2, False)))
    _archive(perf_dir, {
        "perf-c01/native/performances/model/dataset.json": native_counts(1),
        "perf-c01/native/performances/model/dataset.csv": "Performance Parameters,Stage,N\nTTFT,total,1\n",
        "perf-c02/native/performances/model/dataset.json": native_counts(2),
        "perf-c02/native/performances/model/dataset.csv": "Performance Parameters,Stage,N\nTTFT,total,2\n",
        "perf-c08/native/performances/model/dataset_details.jsonl": details,
        "perf-c08/native/performances/model/tmp/tmp_shard.jsonl": details + '{"id":',
    })
    gpqa_dir = legacy / "dcp-4"
    gpqa_dir.mkdir()
    previous = tmp_path / "prior gpqa" / "dcp-4"
    previous.mkdir(parents=True)
    table = "accuracy/native/predictions/model"
    _archive(previous, {f"{table}/GPQA_diamond.jsonl": _prediction(0) + _prediction(1, "B")})
    _archive(gpqa_dir, {
        f"{table}/GPQA_diamond.jsonl": _prediction(0) + _prediction(2),
        f"{table}/tmp/tmp_shard.jsonl": _prediction(0) + _prediction(2) + _prediction(3, success=False),
    })
    (gpqa_dir / "gpqa-input.json").write_text(json.dumps({
        "expected": 5, "reused": 2, "reused_from": str(previous),
    }))
    (outside / "return-time.json").write_text(json.dumps({
        "status": "running", "pid": os.getpid(), "start_time": "0", "boot_id": "previous-boot",
    }))
    env = {**os.environ, "HOME": str(home), "OBSERVABILITY_STATE_DIR": str(state)}
    command = [sys.executable, "-B", str(REPO), "experiment", "status", "-a"]
    rows = json.loads(subprocess.check_output(command, env=env, timeout=5))
    assert [row["output"] for row in rows] == list(map(str, (outside, current, legacy)))
    assert rows[0]["status"] == "interrupted"
    assert rows[0]["groups"] == ["dcp-2"]
    assert rows[0]["results_by_group"]["dcp-2"]["perf"] == {
        "complete_concurrencies": [1, 2], "complete_requests": 3,
        "incomplete": {
            "8": {"successful_requests": 2, "failed_requests": 1},
            "16": {"successful_requests": None, "failed_requests": None},
        },
    }
    assert rows[-1]["results_by_group"]["dcp-4"]["accuracy"] == {
        "expected_questions": 5, "successful_questions": 2, "new_successful_questions": 1,
        "reused_questions": 1, "failed_questions": 1, "correct_questions": 2, "accuracy_percent": 100.0,
    }
    perf = json.loads(subprocess.check_output([*command, "--mode", "perf"], env=env, timeout=5))
    assert [row["output"] for row in perf] == list(map(str, (outside, current)))
    (gpqa_dir / "gpqa-input.json").write_text(json.dumps({"expected": 5, "reused": 2}))
    accuracy = json.loads(subprocess.check_output([*command, "--mode", "accuracy"], env=env, timeout=5))
    assert [row["output"] for row in accuracy] == [str(legacy)]
    scores = accuracy[0]["results_by_group"]["dcp-4"]["accuracy"]
    assert scores["successful_questions"] == 2 and scores["new_successful_questions"] is None


def test_collector_switches_groups_and_preserves_archived_metrics(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration.deadline import ReturnDeadline
    from ai_infra_dev.experiment.orchestration.run_registry import (
        register,
        registered_runs,
    )

    from ai_infra_dev.experiment.collector import _register

    state = tmp_path / "collector"
    monkeypatch.setenv("OBSERVABILITY_STATE_DIR", str(state))
    output = _output(tmp_path / "custom output", "20261208T090000-1")
    marker = output / ".active-group"
    deadline = ReturnDeadline(output, None)
    register("20261208T090000-1", output)
    for group in ("dcp-2", "dcp-4"):
        folder = output / group
        folder.mkdir()
        nodes = [
            {"host": "test-p", "command": ["--host", "192.0.2.1", "--port", "18100"]},
            {"host": "test-d", "command": ["--host", "192.0.2.2", "--port", "18200"]},
        ]
        (folder / "launch.json").write_text(json.dumps(nodes))
    marker.symlink_to("dcp-2")
    routes, jobs = _register(registered_runs(state), "127.0.0.1:19120")
    assert [item["labels"]["group"] for item in jobs["vllm"]] == ["dcp-2", "dcp-2"]
    endpoint = jobs["aisbench_perf"][0]["labels"]["endpoint"]
    status, payload = routes[endpoint].read()
    assert status == 200
    assert b'status="starting"' in payload

    marker.unlink()
    marker.symlink_to("dcp-4")
    _, jobs = _register(registered_runs(state), "127.0.0.1:19120")
    assert [item["labels"]["group"] for item in jobs["vllm"]] == ["dcp-4", "dcp-4"]
    deadline.finish()
    (output / "aisbench-performance-summary.csv").write_text(
        "group,concurrency,output_throughput_tok_s\ndcp-2,64,319.73\n"
    )
    routes, jobs = _register(registered_runs(state), "127.0.0.1:19120")
    assert not jobs["vllm"]
    assert not jobs["aisbench"]
    assert [item["labels"]["group"] for item in jobs["aisbench_perf"]] == ["dcp-2"]
    status, payload = routes[jobs["aisbench_perf"][0]["labels"]["endpoint"]].read()
    assert status == 200
    assert b'aisbench_perf_output_throughput_tok_s{concurrency="64"} 319.73' in payload
    assert b"aisbench_perf_stage_info" not in payload


def test_startup_run_scrapes_only_vllm_in_its_own_network_namespace(tmp_path, monkeypatch):
    import shlex

    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration.deadline import ReturnDeadline
    from ai_infra_dev.experiment import collector as collect

    output = tmp_path / "startup"
    group = output / "single"
    group.mkdir(parents=True)
    (output / "run-id").write_text("startup")
    (output / "deployment.yaml").write_text(yaml.safe_dump({
        "server": {"host": "test-host"}, "groups": {"single": {}}, "benchmark": {"tasks": []},
    }))
    (group / "launch.json").write_text(json.dumps([{
        "role": "server", "host": "test-host", "container": "test-box",
        "address": "127.0.0.1", "port": 18929,
    }]))
    (output / ".active-group").symlink_to(group.name)
    deadline = ReturnDeadline(output, None)
    try:
        routes, jobs = collect._register({output}, "127.0.0.1:19120")
        assert not jobs["aisbench"] and not jobs["aisbench_perf"]
        target, = jobs["vllm"]
        assert target["labels"]["role"] == "server"
        commands = []

        def read(*command, **_kwargs):
            commands.append(shlex.split(command[-1]))
            return b"vllm:num_requests_running 0\n"

        monkeypatch.setattr(collect, "_read", read)
        assert routes[target["labels"]["endpoint"]].read() == (200, b"vllm:num_requests_running 0\n")
        assert commands == [["docker", "exec", "--", "test-box", "curl", "--noproxy", "*", "-fsS",
                             "--max-time", "5", "http://127.0.0.1:18929/metrics"]]
    finally:
        deadline.finish()


def test_history_separates_tasks_with_same_concurrency(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(REPO))
    from ai_infra_dev.experiment.orchestration.history_results import group_results, summary_rows

    group = tmp_path / 'group'
    group.mkdir()
    tasks = [{'name': name, 'config': 'workload.py', 'aisbench_args': [
        '--mode', 'perf', '--batch-size', '2', '--num-prompts', str(count),
    ]} for name, count in [('long', 40), ('short', 12)]]
    (tmp_path / 'aisbench-performance-summary.csv').write_text(
        'group,task,concurrency,total_requests,successful_requests,failed_requests\n'
        'group,long,2,40,40,0\ngroup,short,2,2,2,0\ngroup,extra,2,8,8,0\n'
    )
    from ai_infra_dev.experiment.collector import _performance_summary

    series = _performance_summary(tmp_path / 'aisbench-performance-summary.csv', 'group').decode().splitlines()
    assert 'aisbench_perf_total_requests{concurrency="2",task="long"} 40' in series
    assert 'aisbench_perf_total_requests{concurrency="2",task="short"} 2' in series
    (group / 'benchmark-results.json').write_text('{"perf-extra-c02":{"expected":8}}')
    counts = group_results(group, 'auto', {'tasks': tasks}, summary_rows(tmp_path)['group'])
    assert counts['long']['complete_requests'] == 40
    assert counts['extra']['complete_requests'] == 8
    assert counts['short'] == {'complete_concurrencies': [], 'complete_requests': 0,
                               'incomplete': {2: {'successful_requests': 2, 'failed_requests': 0}}}


def test_history_and_metrics_retain_native_loads(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.summary import SUMMARY_NAME, write_summary
    from ai_infra_dev.experiment.orchestration.history_results import group_results, summary_rows
    from ai_infra_dev.experiment.collector import _performance_summary

    group = tmp_path / 'group'
    group.mkdir()
    metrics = json.dumps({'Total Requests': {'total': 9}, 'Success Requests': {'total': 9},
                          'Failed Requests': {'total': 0}, 'Max Concurrency': {'total': 3}})
    percentiles = 'Performance Parameters,Stage,N\nTTFT,total,9\n'
    _archive(group, {
        'perf-batch-cauto/native/configs/config.py': "models = [dict(batch_size=4)]\n",
        'perf-batch-cauto/native/performances/model/dataset.json': metrics,
        'perf-batch-cauto/native/performances/model/dataset.csv': percentiles,
        'perf-unknown-cauto/native/performances/model/dataset.json': metrics,
        'perf-unknown-cauto/native/performances/model/dataset.csv': percentiles,
    })
    tasks = [{'name': name, 'config': 'native.py', 'aisbench_args': ['--mode=perf']} for name in ('batch', 'unknown')]
    summary = tmp_path / SUMMARY_NAME
    assert write_summary(group, summary)
    rows = summary_rows(tmp_path)['group']
    assert (rows['batch', None]['concurrency'], rows['unknown', None]['concurrency']) == ('4', '')
    assert rows['unknown', None]['max_concurrency'] == '3'
    counts = group_results(group, 'perf', {'tasks': tasks}, rows)
    assert counts['batch']['complete_concurrencies'] == [4]
    assert counts['unknown']['completed_with_unknown_concurrency'] is True
    assert counts['unknown']['complete_requests'] == 9
    series = _performance_summary(summary, group.name).decode().splitlines()
    assert 'aisbench_perf_total_requests{concurrency="",task="unknown",stage="perf-unknown-cauto"} 9' in series


def test_history_recovers_gpqa_kind_from_persisted_input_and_results(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration.history_results import group_results

    group = tmp_path / 'group'
    group.mkdir()
    tasks = [{'name': name, 'config': 'native.py', 'aisbench_args': ['--mode', 'all']}
             for name in ('from-input', 'from-result')]
    _archive(group, {f'accuracy-{name}/run/predictions/model/GPQA_diamond.jsonl': _prediction(0)
                     for name in ('from-input', 'from-result')})
    (group / 'accuracy-from-input-input.json').write_text('{"expected": 3}')
    (group / 'benchmark-results.json').write_text('{"accuracy-from-result":{"expected":4,"accuracy_percent":null}}')
    results = group_results(group, 'accuracy', {'tasks': tasks}, {})
    assert (results['from-input']['expected_questions'], results['from-result']['expected_questions']) == (3, 4)
    assert results['from-result']['successful_questions'] == results['from-input']['successful_questions'] == 1


def test_collector_generalizes_accuracy_datasets_live_and_archived(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration.deadline import ReturnDeadline
    from ai_infra_dev.experiment import collector as collect

    output = tmp_path / "leval-run"
    group = output / "bug1"
    group.mkdir(parents=True)
    (output / "run-id").write_text("20261227T130000-1")
    (output / "deployment.yaml").write_text(yaml.safe_dump({
        "server": {"host": "hidevlab-4-52", "container": "box", "model": "/mnt/share/weight/Qwen3.8-Flash-Next-w4a8-mxfp"},
        "served_model": "qwen38",
        "groups": {"bug1": {}},
        "benchmark": {
            "tasks": [
                {"name": "leval-warm", "config": "repo:ai_infra_dev/aisbench/leval_coursera/config.py",
                 "aisbench_args": ["--mode", "all", "--num-prompts", "45"]},
                {"name": "leval-hit", "config": "repo:ai_infra_dev/aisbench/leval_coursera/config.py",
                 "aisbench_args": ["--mode", "all", "--num-prompts", "45"]},
            ]
        },
    }))
    (group / "launch.json").write_text(json.dumps([{
        "role": "server", "host": "hidevlab-4-52", "container": "box",
        "address": "127.0.0.1", "port": 18301,
    }]))
    (output / "memcache-meta-launch.json").write_text(json.dumps({
        "role": "server", "host": "hidevlab-4-52", "container": "box",
        "address": "127.0.0.1", "ports": {"meta": 18650, "config_store": 18651, "metrics": 18652},
        "status": "ready",
    }))
    (output / ".active-group").symlink_to("bug1")
    (group / ".active-stage").write_text("accuracy-leval-hit\n")
    (group / "benchmark-results.json").write_text(json.dumps({
        "accuracy-leval-warm": {
            "scores": {"vllm-api-stream-chat/LEval_coursera": {"accuracy": 86.67}},
            "scored": True, "complete": True,
        },
        "accuracy": {
            "expected": 198, "successful": 198, "failed": 0,
            "scored": True, "complete": True, "accuracy_percent": 88.89,
        },
    }))

    deadline = ReturnDeadline(output, None)
    try:
        routes, jobs = collect._register({output}, "127.0.0.1:19120")
        assert len(jobs["memcache"]) == 1
        assert jobs["memcache"][0]["labels"]["instance"] == "hidevlab-4-52"
        assert jobs["memcache"][0]["labels"]["group"] == "bug1"
        assert jobs["memcache"][0]["labels"]["model"] == "Qwen3.8-Flash-Next-w4a8-mxfp"
        assert all(item["labels"]["model"] == "Qwen3.8-Flash-Next-w4a8-mxfp" for item in jobs["aisbench"])
        by_stage = {item["labels"]["stage"]: item["labels"]["endpoint"] for item in jobs["aisbench"]}
        assert set(by_stage) == {"accuracy-leval-hit", "accuracy-leval-warm", "accuracy"}

        monkeypatch.setattr(collect, "_status", lambda *_args, **_kw: {
            "mode": "accuracy", "stage": "accuracy-leval-hit", "total": 45,
            "datasets": {"LEval_coursera": {
                "completed": 30, "successful": 30, "failed": 0,
                "integrity": {
                    "checked": 30,
                    "max_out_len": 8192,
                    "counts": {
                        "truncated_think_max_len": 1, "truncated_think_premature": 1,
                        "repetition_loop": 0, "garbled": 1, "empty": 0,
                    },
                    "anomalous_ids": {"truncated_think_max_len": [7], "truncated_think_premature": [20], "garbled": [11]},
                },
            }},
            "scores": {"vllm-api-stream-chat/LEval_coursera": {"accuracy": 84.44}},
            "observed_at": "2026-12-27T05:00:00+00:00",
        })
        status, live_payload = routes[by_stage["accuracy-leval-hit"]].read()
        assert status == 200
        live_text = live_payload.decode()
        assert 'aisbench_accuracy_questions{dataset="LEval_coursera",state="total"} 45' in live_text
        assert 'aisbench_accuracy_questions{dataset="LEval_coursera",state="completed"} 30' in live_text
        assert 'aisbench_accuracy_percent{dataset="LEval_coursera"} 84.44' in live_text
        assert 'aisbench_accuracy_anomalies{dataset="LEval_coursera",kind="truncated_think_max_len"} 1' in live_text
        assert 'aisbench_accuracy_anomalies{dataset="LEval_coursera",kind="truncated_think_premature"} 1' in live_text
        assert 'aisbench_accuracy_anomalies{dataset="LEval_coursera",kind="garbled"} 1' in live_text

        _archive(group, {
            "accuracy-leval-warm/native/configs/20261227_000001.py": "models = [dict(max_out_len=8192)]\n",
            "accuracy-leval-warm/native/predictions/model/LEval_coursera.jsonl": (
                json.dumps({"data_abbr": "LEval_coursera", "id": 0, "success": True, "output_tokens": 50,
                            "prediction": "Thinking </think> A"}) + "\n"
                + json.dumps({"data_abbr": "LEval_coursera", "id": 1, "success": True, "output_tokens": 8192,
                              "prediction": "Hit max length without close"}) + "\n"
                + json.dumps({"data_abbr": "LEval_coursera", "id": 2, "success": True, "output_tokens": 1200,
                              "prediction": "Stopped early without close"}) + "\n"
            ),
            "accuracy/native/configs/20261227_000001.py": "models = [dict(max_out_len=65536)]\n",
            "accuracy/native/predictions/model/GPQA_diamond.jsonl": (
                json.dumps({"data_abbr": "GPQA_diamond", "id": 0, "success": True, "output_tokens": 100,
                            "gold": "A", "prediction": "Answer: A"}) + "\n"
            ),
        })
        status, warm_payload = routes[by_stage["accuracy-leval-warm"]].read()
        assert status == 200
        warm_text = warm_payload.decode()
        assert 'aisbench_accuracy_percent{dataset="LEval_coursera"} 86.67' in warm_text
        assert 'aisbench_accuracy_questions{dataset="LEval_coursera",state="total"} 3' in warm_text
        assert 'aisbench_accuracy_questions{dataset="LEval_coursera",state="correct"} 3' in warm_text
        assert 'aisbench_accuracy_output_tokens{dataset="LEval_coursera",stat="mean"} 3147.3' in warm_text
        assert 'aisbench_accuracy_output_tokens{dataset="LEval_coursera",stat="p95"} 1200' in warm_text
        assert 'aisbench_accuracy_anomalies{dataset="LEval_coursera",kind="truncated_think_max_len"} 1' in warm_text
        assert 'aisbench_accuracy_anomalies{dataset="LEval_coursera",kind="truncated_think_premature"} 1' in warm_text
        assert 'aisbench_accuracy_anomalies{dataset="LEval_coursera",kind="repetition_loop"} 0' in warm_text

        status, gpqa_payload = routes[by_stage["accuracy"]].read()
        assert status == 200
        gpqa_text = gpqa_payload.decode()
        assert 'aisbench_accuracy_percent{dataset="GPQA_diamond"} 88.89' in gpqa_text
        assert 'aisbench_accuracy_questions{dataset="GPQA_diamond",state="total"} 198' in gpqa_text
        assert 'aisbench_accuracy_questions{dataset="GPQA_diamond",state="correct"} 1' in gpqa_text
        assert 'aisbench_accuracy_anomalies{dataset="GPQA_diamond",kind="truncated_think_max_len"} 0' in gpqa_text
        assert 'aisbench_accuracy_anomalies{dataset="GPQA_diamond",kind="truncated_think_premature"} 0' in gpqa_text
    finally:
        deadline.finish()


def test_collector_streams_completed_perf_stages_before_archive_and_dashboard_shows_ttft(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import collector as collect

    group = tmp_path / "dcp-2"
    stage_meta = group / ".stage-metadata"
    stage_meta.mkdir(parents=True)

    done_work = tmp_path / "results" / "dcp-2" / "perf-cold32k-c01"
    perf_dir = done_work / "20261227_134500" / "performances" / "vllm-api-stream-chat"
    perf_dir.mkdir(parents=True)
    (perf_dir / "dataset.json").write_text(json.dumps({
        "Total Requests": {"total": 1},
        "Success Requests": {"total": 1},
        "Failed Requests": {"total": 0},
        "Output Token Throughput": {"total": "45.6 token/s"},
    }))
    (perf_dir / "dataset.csv").write_text(
        "Performance Parameters,Stage,Average,Median,P90,P99,N\n"
        "TTFT,total,3120.5 ms,3120.5 ms,3120.5 ms,3120.5 ms,1\n"
        "TPOT,total,21.4 ms,21.4 ms,21.4 ms,21.4 ms,1\n"
    )
    (stage_meta / "perf-cold32k-c01.json").write_text(json.dumps({"work_dir": str(done_work)}))

    # An in-progress stage without summary json/csv must be skipped rather than emitting empty metrics.
    active_work = tmp_path / "results" / "dcp-2" / "perf-cold32k-c08"
    (active_work / "20261227_134600" / "performances" / "vllm-api-stream-chat" / "tmp").mkdir(parents=True)
    (stage_meta / "perf-cold32k-c08.json").write_text(json.dumps({"work_dir": str(active_work)}))

    monkeypatch.setattr(collect, "_performance_progress", lambda _g: b'aisbench_perf_stage_info{stage="perf-cold32k-c08",concurrency="8",status="running"} 1\n')
    payload = collect._performance_metrics(tmp_path / "aisbench-performance-summary.csv", group, lambda: True).decode()
    assert 'aisbench_perf_summary_available 1' in payload
    assert 'aisbench_perf_summary_load_available{concurrency="1",task="cold32k"} 1' in payload
    assert 'aisbench_perf_ttft_median_ms{concurrency="1",task="cold32k"} 3120.5' in payload
    assert 'aisbench_perf_tpot_median_ms{concurrency="1",task="cold32k"} 21.4' in payload
    assert 'aisbench_perf_output_throughput_tok_s{concurrency="1",task="cold32k"} 45.6' in payload
    assert 'concurrency="8",task="cold32k"' not in payload
    assert 'aisbench_perf_stage_info{stage="perf-cold32k-c08",concurrency="8",status="running"} 1' in payload

    dashboard = json.loads((REPO / "observability/grafana/dashboards/pd-overview.json").read_text(encoding="utf-8"))
    top_panels = {panel["id"]: panel for panel in dashboard["panels"]}
    assert "vllm:time_to_first_token_seconds_sum" in top_panels[17]["targets"][0]["expr"]
    assert "vllm:time_to_first_token_seconds_bucket" in top_panels[18]["targets"][0]["expr"]
    perf_row = top_panels[6]
    summary_panel = next(p for p in perf_row["panels"] if p["id"] == 63)
    organize = next(t for t in summary_panel["transformations"] if t["id"] == "organize")
    assert organize["options"]["indexByName"]["ttft_median_ms"] < organize["options"]["indexByName"]["prefill_host"]


def test_collector_keeps_archived_perf_groups_visible_during_multigroup_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration.deadline import ReturnDeadline
    from ai_infra_dev.experiment import collector as collect

    output = tmp_path / "multigroup"
    (output / "dcp-2").mkdir(parents=True)
    (output / "dcp-4").mkdir(parents=True)
    (output / "run-id").write_text("20261227T213210-1")
    (output / "deployment.yaml").write_text(yaml.safe_dump({
        "prefill": {"host": "hidevlab-3-51"},
        "decode": {"host": "hidevlab-4-52"},
        "groups": {"dcp-2": {}, "dcp-4": {}},
        "benchmark": {"tasks": [
            {"name": "cold32k", "config": "repo:ai_infra_dev/aisbench/perf/cold32k/c01.py",
             "aisbench_args": ["--mode", "perf", "--batch-size", "1", "--num-prompts", "1"]},
        ]},
    }))
    _archive(output / "dcp-2", {
        "perf-cold32k-c01/20261227_134500/performances/model/ds.json": json.dumps({
            "Total Requests": {"total": 1}, "Success Requests": {"total": 1}, "Failed Requests": {"total": 0},
            "Output Token Throughput": {"total": "37.0 token/s"},
        }),
        "perf-cold32k-c01/20261227_134500/performances/model/ds.csv": (
            "Performance Parameters,Stage,Median,P90,P99,N\n"
            "TTFT,total,4416.6 ms,4416.6 ms,4416.6 ms,1\n"
        ),
    })
    (output / "dcp-4" / "launch.json").write_text(json.dumps([]))
    (output / ".active-group").symlink_to("dcp-4")
    deadline = ReturnDeadline(output, None)
    try:
        routes, jobs = collect._register({output}, "127.0.0.1:19120")
        perf_targets = {item["labels"]["group"]: item["labels"]["endpoint"] for item in jobs["aisbench_perf"]}
        assert set(perf_targets) == {"dcp-2", "dcp-4"}
        status, payload = routes[perf_targets["dcp-2"]].read()
        assert status == 200
        text = payload.decode()
        assert 'aisbench_perf_ttft_median_ms{concurrency="1",task="cold32k"} 4416.6' in text
        assert 'aisbench_perf_output_throughput_tok_s{concurrency="1",task="cold32k"} 37' in text
    finally:
        deadline.finish()
