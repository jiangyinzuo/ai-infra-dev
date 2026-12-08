import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
DEV = REPO / "code/dev"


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
    (outside / "return-time.json").write_text(json.dumps({
        "status": "running", "pid": os.getpid(), "start_time": "0", "boot_id": "previous-boot",
    }))
    env = {**os.environ, "HOME": str(home), "OBSERVABILITY_STATE_DIR": str(state)}
    command = [sys.executable, "-B", str(DEV), "multi-machine-pd-experiment", "status", "-a"]
    rows = json.loads(subprocess.check_output(command, env=env, timeout=5))
    assert [row["output"] for row in rows] == list(map(str, (outside, current, legacy)))
    assert rows[0]["status"] == "interrupted"
    assert rows[0]["groups"] == ["dcp-2"]
    perf = json.loads(subprocess.check_output([*command, "--mode", "perf"], env=env, timeout=5))
    assert [row["output"] for row in perf] == list(map(str, (outside, current)))


def test_collector_switches_groups_and_preserves_archived_metrics(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(DEV))
    from multi_machine_pd_experiment.orchestration.deadline import ReturnDeadline
    from multi_machine_pd_experiment.orchestration.run_registry import (
        register,
        registered_runs,
    )

    from observability.collect import _register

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
