import hashlib
import json
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEV))

from ai_infra_dev.aisbench.gpqa import progress as gpqa
from ai_infra_dev.aisbench.perf import progress as perf
from ai_infra_dev.aisbench.plan import Stage
from ai_infra_dev.experiment.orchestration import benchmark, results, run_source


def test_managed_metadata_keeps_reuse_selector_and_explicit_stage(tmp_path):
    output = tmp_path / "group"
    stage_dir = tmp_path / "remote" / "group" / "accuracy"
    task_config = DEV / "aisbench/gpqa/config.py"
    reference = "repo:ai_infra_dev/aisbench/gpqa/config.py"
    command = ["ais_bench", "--mode", "eval", "--reuse", "reused", "--work-dir", str(stage_dir),
               str(tmp_path / "ai-infra-dev/ai_infra_dev/aisbench/gpqa/config.py")]
    stage = Stage("accuracy", "accuracy", reference, gpqa_dataset="GPQA_diamond")
    benchmark._write_stage_metadata(output, stage_dir, "group", stage, command, config_file=task_config,
                                    host="recorded-host", container="recorded-client")

    record = json.loads((output / ".stage-metadata" / "accuracy.json").read_text())
    assert record == {
        "version": 1, "group": "group", "stage": "accuracy", "work_dir": str(stage_dir),
        "args": command[1:-1], "command": command, "environment": {},
        "host": "recorded-host", "container": "recorded-client",
        "config_file": reference, "config_sha256": hashlib.sha256(task_config.read_bytes()).hexdigest(),
    }
    config = {
        "benchmark": {"tasks": [{"name": "accuracy", "kind": "accuracy", "config": reference,
                                   "gpqa_dataset": "GPQA_diamond", "aisbench_args": ["--mode", "all"]}]},
        "server": {"host": "example", "container": "client"},
    }
    source = run_source._group_source(output, config, None, "auto", None)
    assert (source.group, source.stage, source.directory, source.managed_stage) == (
        "group", "accuracy", stage_dir, True)
    assert source.native_args == tuple(command[1:-1])
    assert source.decode == ("example", "client")
    assert run_source._group_source(output, config, None, "auto", "accuracy-gpqa") is None


def test_gpqa_reuse_checks_split_config_across_runtime_directories(tmp_path):
    previous = tmp_path / "previous"
    current = tmp_path / "current"
    stage = Stage("accuracy", "accuracy", "config.py", gpqa_dataset="GPQA_diamond")
    model = {"served": "service", "tokenizer": "/model"}
    for directory in (previous, current):
        directory.mkdir()
        (directory / "config.py").write_text('_base_ = ["models.py"]\n')
        (directory / "models.py").write_text('_base_ = ["sampling.py"]\nmodels = []\n')
        (directory / "sampling.py").write_text('temperature = 1\n')
    (previous / stage.input_file).write_text(json.dumps({
        "native_config_sha256": results.native_config_digest(previous / "config.py"),
        "dataset_sha256": "test-dataset",
        "model": model,
    }))
    assert results.check_resume_config(previous, stage, current / "config.py", {}, model) == "test-dataset"
    (current / "sampling.py").write_text('temperature = 0.5\n')
    with pytest.raises(ValueError, match="_base_"):
        results.check_resume_config(previous, stage, current / "config.py", {}, model)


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
