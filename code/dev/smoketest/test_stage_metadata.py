import hashlib
import json
import sys
from pathlib import Path

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))

from aisbench.gpqa import progress as gpqa
from aisbench.perf import progress as perf
from aisbench.plan import Stage
from experiment.orchestration import benchmark, run_source


def test_managed_metadata_keeps_reuse_selector_and_explicit_stage(tmp_path):
    output = tmp_path / "group"
    stage_dir = tmp_path / "remote" / "group" / "accuracy"
    command = ["ais_bench", "--mode", "eval", "--reuse", "reused", "--work-dir", str(stage_dir), "accuracy.py"]
    task_config = tmp_path / "accuracy.py"
    task_config.write_text("models = []\n")
    stage = Stage("accuracy", "accuracy", "accuracy.py", gpqa_dataset="GPQA_diamond")
    benchmark._write_stage_metadata(output, stage_dir, "group", stage, command, config_file=task_config,
                                    host="recorded-host", container="recorded-client")

    record = json.loads((output / ".stage-metadata" / "accuracy.json").read_text())
    assert record == {
        "version": 1, "group": "group", "stage": "accuracy", "work_dir": str(stage_dir),
        "args": command[1:-1], "command": command, "environment": {},
        "host": "recorded-host", "container": "recorded-client",
        "config_file": str(task_config), "config_sha256": hashlib.sha256(task_config.read_bytes()).hexdigest(),
    }
    config = {
        "benchmark": {"tasks": [{"name": "accuracy", "kind": "accuracy", "config": "accuracy.py",
                                   "gpqa_dataset": "GPQA_diamond", "aisbench_args": ["--mode", "all"]}]},
        "server": {"host": "example", "container": "client"},
    }
    source = run_source._group_source(output, config, None, "auto", None)
    assert (source.group, source.stage, source.directory, source.managed_stage) == (
        "group", "accuracy", stage_dir, True)
    assert source.native_args == tuple(command[1:-1])
    assert source.decode == ("example", "client")
    assert run_source._group_source(output, config, None, "auto", "accuracy-gpqa") is None


def test_nested_stage_timestamps_and_empty_managed_roots(tmp_path):
    empty = tmp_path / "empty-stage"
    assert perf.snapshot(empty, known=True)["status"] == "waiting"

    native = empty / "20261208T120000"  # AISBench creates a timestamp below the managed stage root.
    configs = native / "configs"
    configs.mkdir(parents=True)
    (configs / "run.py").write_text("cli_args = dict(batch_size=4, num_prompts=10, mode='perf')\n")
    status = native / "status_tmp" / "tmp_1.json"
    status.parent.mkdir()
    status.write_text(json.dumps({"task_name": "model/dataset", "total_count": 10, "finish_count": 3,
                                 "other_kwargs": {"POST": 3, "RECV": 2, "FINISH": 3, "FAIL": 1}}))
    report = perf.snapshot(empty, known=True, managed=True)
    assert (report["status"], report["concurrency"], report["completed"], report["successful"], report["failed"]) == (
        "running", 4, 3, 2, 1)

    predictions = native / "predictions" / "model"
    predictions.mkdir(parents=True)
    row = {"id": 7, "data_abbr": "GPQA_diamond", "success": True, "prediction": "ANSWER: A", "gold": "A"}
    (predictions / "GPQA_diamond.jsonl").write_text(json.dumps(row) + "\n")
    outcomes, _ = gpqa.snapshot(str(empty), None)
    assert outcomes == {"7": True}
