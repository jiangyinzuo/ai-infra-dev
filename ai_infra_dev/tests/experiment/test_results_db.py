"""Tests for the WSL-local DuckDB experiment results ledger."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest
import yaml

from ai_infra_dev import cli as root_cli
from ai_infra_dev.experiment import cli as experiment_cli
from ai_infra_dev.experiment import results_db


def _write_archive(group_dir: Path, members: dict[str, str]) -> None:
    with tarfile.open(group_dir / "aisbench-results.tar.gz", "w:gz") as archive:
        for rel_path, text in members.items():
            payload = text.encode("utf-8")
            info = tarfile.TarInfo(f"run/{group_dir.name}/{rel_path}")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def _make_perf_run(root: Path, run_id: str, *, include_csv: bool = True) -> Path:
    run_dir = root / run_id
    (run_dir / "dcp-2").mkdir(parents=True)
    (run_dir / "dcp-4").mkdir(parents=True)
    (run_dir / "run-id").write_text(run_id + "\n", encoding="utf-8")
    (run_dir / "return-time.json").write_text(json.dumps({"status": "finished", "return_at": None}), encoding="utf-8")
    (run_dir / "run-source.json").write_text(json.dumps({
        "runtime_id": run_id,
        "ai_infra_dev_commit": "deadbeef1234",
        "source_manifest": "/home/u/ai-infra-dev/ai_infra_dev/configs/experiment/manifests/a5-hidevlab/perf-glm53.pkl",
        "image_selection": {"mode": "auto", "tag": "v0.19.0rc1-a5-20261211"},
    }), encoding="utf-8")
    (run_dir / "deployment.yaml").write_text(yaml.safe_dump({
        "served_model": "glm53",
        "vllm_ascend_worktree": "wt-base",
        "vllm_worktree": "core-base",
        "prefill": {"host": "lianqiuhu-a5-128", "model": "/mnt/share/GLM-5.3-w4a4c8"},
        "decode": {"host": "lianqiuhu-a5-129", "model": "/mnt/share/GLM-5.3-w4a4c8"},
        "benchmark": {"tasks": [{"name": "cold32k", "config": "c.py", "aisbench_args": ["--mode", "perf"]}]},
        "groups": {"dcp-2": {}, "dcp-4": {"vllm_ascend_worktree": "wt-opt"}},
    }), encoding="utf-8")
    (run_dir / "dcp-2" / "launch.json").write_text(json.dumps([
        {"role": "prefill", "host": "lianqiuhu-a5-128", "commit": "aaa111", "core_commit": "bbb222"},
    ]), encoding="utf-8")
    (run_dir / "dcp-2" / "startup.json").write_text(json.dumps({
        "status": "ready", "elapsed_seconds": 312.5,
        "started_at": "2026-12-11T01:00:00+00:00", "finished_at": "2026-12-11T01:05:12+00:00",
    }), encoding="utf-8")
    if include_csv:
        # Legacy CSV header without task/stage columns + incomplete stage row.
        (run_dir / "aisbench-performance-summary.csv").write_text(
            "group,concurrency,total_requests,successful_requests,failed_requests,ttft_median_ms,tpot_median_ms,output_throughput_tok_s\n"
            "dcp-2,64,64,64,0,4910.3,46.3,815.46\n"
            "dcp-2,128,,,,,\n",
            encoding="utf-8",
        )
    # dcp-4 has only an archived perf tarball (no rows in summary CSV).
    _write_archive(run_dir / "dcp-4", {
        "perf-cold32k-c01/20261211_120000/performances/model/ds.json": json.dumps({
            "Total Requests": {"total": 1},
            "Success Requests": {"total": 1},
            "Failed Requests": {"total": 0},
            "Output Token Throughput": {"total": "42.5 token/s"},
        }),
        "perf-cold32k-c01/20261211_120000/performances/model/ds.csv": (
            "Performance Parameters,Stage,Average,Median,P90,P99,N\n"
            "TTFT,total,3100.0 ms,3100.0 ms,3100.0 ms,3100.0 ms,1\n"
            "TPOT,total,22.0 ms,22.0 ms,22.0 ms,22.0 ms,1\n"
        ),
    })
    return run_dir


def _make_accuracy_run(root: Path, run_id: str) -> Path:
    run_dir = root / run_id
    group_dir = run_dir / "bug1"
    group_dir.mkdir(parents=True)
    (run_dir / "run-id").write_text(run_id + "\n", encoding="utf-8")
    (run_dir / "deployment.yaml").write_text(yaml.safe_dump({
        "served_model": "qwen38",
        "server": {"host": "hidevlab-4-52", "model": "/mnt/share/Qwen3.8-Flash-Next"},
        "benchmark": {"tasks": []},
        "groups": {"bug1": {}},
    }), encoding="utf-8")
    (group_dir / "benchmark-results.json").write_text(json.dumps({
        "accuracy-leval-warm": {
            "scores": {"vllm-api-stream-chat/LEval_coursera": {"accuracy": 86.67}},
            "scored": True, "complete": True,
        },
        "accuracy": {
            "expected": 198, "successful": 198, "failed": 0,
            "scored": True, "complete": True, "accuracy_percent": 88.89,
        },
    }), encoding="utf-8")
    _write_archive(group_dir, {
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
    return run_dir


def test_sync_indexes_perf_csv_archive_accuracy_integrity_and_startup(tmp_path):
    perf_run = _make_perf_run(tmp_path / "runs", "20261211T110941-1")
    acc_run = _make_accuracy_run(tmp_path / "runs", "20261227T130000-1")
    db_path = tmp_path / "experiments.duckdb"

    report = results_db.sync_database(db_path, run_dirs=[perf_run, acc_run])
    assert report.rebuilt is True
    assert report.total_runs == 2
    assert report.groups_count == 3
    assert report.perf_count == 3
    assert report.accuracy_count == 2

    run_rows = results_db.run_sql(
        db_path,
        "SELECT run_id, status, site, model, image_tag, manifest FROM runs ORDER BY run_id",
    ).rows
    assert run_rows == [
        ("20261211T110941-1", "finished", "lianqiuhu", "GLM-5.3-w4a4c8",
         "v0.19.0rc1-a5-20261211", "manifests/a5-hidevlab/perf-glm53.pkl"),
        ("20261227T130000-1", "ended", "hidevlab", "Qwen3.8-Flash-Next", None, None),
    ]

    group_rows = results_db.run_sql(
        db_path,
        "SELECT group_name, worktree, ascend_commit, core_commit, startup_status, startup_elapsed_s "
        "FROM run_groups WHERE run_id = ? ORDER BY group_name",
        ["20261211T110941-1"],
    ).rows
    assert group_rows == [
        ("dcp-2", "wt-base", "aaa111", "bbb222", "ready", 312.5),
        ("dcp-4", "wt-opt", None, None, None, None),
    ]

    perf_rows = results_db.run_sql(
        db_path,
        "SELECT group_name, task, stage, concurrency, ttft_median_ms, output_throughput_tok_s, complete "
        "FROM perf_results ORDER BY group_name, concurrency",
    ).rows
    assert perf_rows == [
        ("dcp-2", "perf", "perf-c64", 64, 4910.3, 815.46, True),
        ("dcp-2", "perf", "perf-c128", 128, None, None, None),
        ("dcp-4", "cold32k", "perf-cold32k-c01", 1, 3100.0, 42.5, True),
    ]

    acc_rows = results_db.run_sql(
        db_path,
        "SELECT dataset, accuracy_percent, expected, correct, truncated_max_len, truncated_premature, "
        "output_tokens_mean, output_tokens_p95, max_out_len "
        "FROM accuracy_results ORDER BY dataset",
    ).rows
    assert acc_rows == [
        ("GPQA_diamond", 88.89, 198, 1, 0, 0, 100.0, 100, 65536),
        ("LEval_coursera", 86.67, 3, 3, 1, 1, 3147.3, 1200, 8192),
    ]


def test_incremental_sync_skips_unchanged_updates_changed_and_removes_deleted(tmp_path):
    runs_root = tmp_path / "runs"
    perf_run = _make_perf_run(runs_root, "20261211T110941-1")
    acc_run = _make_accuracy_run(runs_root, "20261227T130000-1")
    db_path = tmp_path / "experiments.duckdb"

    first = results_db.sync_database(db_path, run_dirs=[perf_run, acc_run])
    assert first.rebuilt is True and first.updated_runs == 2

    second = results_db.sync_database(db_path, run_dirs=[perf_run, acc_run])
    assert second.rebuilt is False
    assert second.updated_runs == 0 and second.unchanged_runs == 2 and second.removed_runs == 0

    # Mutate one run's summary CSV -> only that run is reparsed.
    (perf_run / "aisbench-performance-summary.csv").write_text(
        "group,concurrency,total_requests,successful_requests,failed_requests,ttft_median_ms,output_throughput_tok_s\n"
        "dcp-2,64,64,64,0,4100.0,910.0\n",
        encoding="utf-8",
    )
    third = results_db.sync_database(db_path, run_dirs=[perf_run, acc_run])
    assert third.rebuilt is False
    assert third.updated_runs == 1 and third.unchanged_runs == 1
    ttft = results_db.run_sql(
        db_path,
        "SELECT ttft_median_ms, output_throughput_tok_s FROM perf_results WHERE group_name = 'dcp-2'",
    ).rows
    assert ttft == [(4100.0, 910.0)]

    # Delete one run -> removed across all tables.
    shutil.rmtree(acc_run)
    fourth = results_db.sync_database(db_path, run_dirs=[perf_run])
    assert fourth.removed_runs == 1 and fourth.total_runs == 1 and fourth.accuracy_count == 0


def test_results_cli_overview_sql_formats_and_readonly_guard(tmp_path, monkeypatch, capsys):
    runs_root = tmp_path / "runs"
    perf_run = _make_perf_run(runs_root, "20261211T110941-1")
    acc_run = _make_accuracy_run(runs_root, "20261227T130000-1")
    db_path = tmp_path / "experiments.duckdb"
    monkeypatch.setattr(results_db, "discover_runs", lambda roots=None: [perf_run, acc_run])

    parser = root_cli.build_parser()

    args = parser.parse_args(["experiment", "results", "sync", "--db", str(db_path)])
    assert experiment_cli.execute(args, args.command_parser) == 0
    assert "2 runs" in capsys.readouterr().out

    args = parser.parse_args(["experiment", "results", "--db", str(db_path)])
    assert experiment_cli.execute(args, args.command_parser) == 0
    overview = capsys.readouterr().out
    assert "GLM-5.3-w4a4c8" in overview
    assert "LEval_coursera" in overview
    assert "max:1 prem:1" in overview

    args = parser.parse_args([
        "experiment", "results", "sql",
        "SELECT group_name, concurrency, output_throughput_tok_s FROM perf_results WHERE complete ORDER BY concurrency",
        "--db", str(db_path), "--json",
    ])
    assert experiment_cli.execute(args, args.command_parser) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == [
        {"group_name": "dcp-4", "concurrency": 1, "output_throughput_tok_s": 42.5},
        {"group_name": "dcp-2", "concurrency": 64, "output_throughput_tok_s": 815.46},
    ]

    args = parser.parse_args([
        "experiment", "results", "sql",
        "SELECT dataset, accuracy_percent FROM accuracy_results ORDER BY dataset",
        "--db", str(db_path), "--csv", "--no-sync",
    ])
    assert experiment_cli.execute(args, args.command_parser) == 0
    csv_out = capsys.readouterr().out.splitlines()
    assert csv_out == ["dataset,accuracy_percent", "GPQA_diamond,88.89", "LEval_coursera,86.67"]

    args = parser.parse_args(["experiment", "results", "schema", "--db", str(db_path)])
    assert experiment_cli.execute(args, args.command_parser) == 0
    schema_out = capsys.readouterr().out
    assert "perf_results" in schema_out and "accuracy_results" in schema_out

    with pytest.raises(Exception):
        results_db.run_sql(db_path, "DELETE FROM runs")
