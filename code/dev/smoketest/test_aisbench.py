import csv
import json
import os
import subprocess
import sys
from pathlib import Path

DEV = Path(__file__).resolve().parents[1]
AISBENCH = DEV / "aisbench"
SUMMARY = "aisbench-performance-summary.csv"


def _cli(*args, **kwargs):
    return subprocess.run([sys.executable, "-B", str(DEV), "aisbench", *map(str, args)],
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
