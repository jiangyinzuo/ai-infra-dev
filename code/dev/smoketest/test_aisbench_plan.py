import shlex
import subprocess
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[1]
SCHEMA = DEV / "aisbench/plan-schema.pkl"
MANIFEST = DEV / "experiment/deployment-a5-128-129.pkl"


def preview(plan, *extra):
    return subprocess.run(
        [sys.executable, "-B", str(DEV), "aisbench", "run", "--plan", str(plan),
         "--host-port", "8000", "--model-name", "sample", "--path", "tokenizer",
         "--output", str(plan.parent / "results"), "--dry-run", *extra],
        capture_output=True, text=True, timeout=10, check=False,
    )


def deployment_for(plan, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.deployment import load_deployment

    manifest = plan.parent / "deployment.pkl"
    manifest.write_text(f'amends "{MANIFEST.as_uri()}"\nbenchmark {{ tasks = import("{plan.as_uri()}").tasks }}\n')
    return load_deployment(manifest)


def test_plan_preserves_order_and_request_counts_across_entry_points(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from aisbench.plan import stages

    base = tmp_path / "base.pkl"
    base.write_text(f'amends "{SCHEMA.as_uri()}"\n' + '''tasks {
  new { name = "short"; config = "short.py"; aisbench_args { "-m"; "perf"; "--batch-size=4"; "--num-prompts"; "9" } }
  new { name = "gpqa"; config = "gpqa.py"; aisbench_args { "--mode"; "all"; "--dump-eval-details" } }
  new { name = "long"; config = "long.py"; aisbench_args { "--mode=perf"; "--batch-size"; "4"; "--num-prompts"; "23" } }
  new { name = "math"; config = "math with spaces.py"; aisbench_args { "--summarizer"; "name with spaces"; "--debug" } }
}
''')
    plan = tmp_path / "override.pkl"
    plan.write_text('''amends "base.pkl"
tasks { [0] { aisbench_args { [4] = "17" } } }
''')
    expected = [
        ("perf-short-c04", "short.py", 4, 17), ("accuracy-gpqa", "gpqa.py", None, None),
        ("perf-long-c04", "long.py", 4, 23), ("accuracy-math", "math with spaces.py", None, None),
    ]
    jobs = stages(deployment_for(plan, monkeypatch)["benchmark"])
    assert [(s.id, s.config, s.batch_size, s.num_prompts) for s in jobs] == expected

    result = preview(plan)
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert [Path(cmd[cmd.index("--work-dir") + 1]).name for cmd in commands] == [row[0] for row in expected]
    for cmd, job in zip(commands, jobs, strict=True):
        assert cmd[-1] == str(tmp_path / job.config)
        assert tuple(cmd[1:1 + len(job.args)]) == job.args
    assert "--mode" not in commands[-1] and "--dump-eval-details" not in commands[-1]
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "experiment", "run", "--dry-run", "--group", "p-dcp-d-hisparse",
         "--stage", "perf-long-c04", "--config", str(tmp_path / "deployment.pkl")],
        capture_output=True, text=True, timeout=10, check=True,
    )
    command, = (line.strip() for line in result.stdout.splitlines() if line.strip().startswith("Step "))
    assert command.startswith("Step 7 [perf-long-c04] ")
    args = shlex.split(command.split("]  ", 1)[1])
    assert args[args.index("--batch-size") + 1] == "4"
    assert args[args.index("--num-prompts") + 1] == "23"
    assert args[-1] == str(tmp_path / "long.py")
    assert Path(args[args.index("--work-dir") + 1]).parts[-4:] == (
        "dry-run", "results", "p-dcp-d-hisparse", "perf-long-c04",
    )


def test_task_configs_use_the_repository_without_runtime_copies(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment.orchestration import benchmark

    repo_config = DEV / "aisbench/perf/config.py"
    repo_preparer = repo_config.with_name("preparer.py")
    external = tmp_path / "external.py"
    external.write_text("datasets = []\n")
    tasks = [
        {"name": "external", "config": str(external)},
        {"name": "native", "config": str(repo_config), "preparer": str(repo_preparer)},
    ]
    config = {"benchmark": {"tasks": tasks}}
    benchmark.configure_inputs(config, tmp_path, {"accuracy-native"})

    assert tasks[0]["config"] == str(external)
    assert tasks[1]["config"] == "repo:code/dev/aisbench/perf/config.py"
    assert tasks[1]["preparer"] == "repo:code/dev/aisbench/perf/preparer.py"
    remote_home = tmp_path / "container"
    assert benchmark._remote_task(tmp_path, tasks[1]["config"], remote_home) == (
        remote_home / "ai-infra-dev/code/dev/aisbench/perf/config.py"
    )
    with pytest.raises(ValueError, match="必须位于当前 ai-infra-dev 仓库"):
        benchmark.configure_inputs(config, tmp_path, {"accuracy-external"})

def test_empty_plan_allows_deployment_only(tmp_path, monkeypatch):
    plan = tmp_path / "empty.pkl"
    plan.write_text(f'amends "{SCHEMA.as_uri()}"\ntasks = new {{}}\n')
    assert deployment_for(plan, monkeypatch)["benchmark"]["tasks"] == []
    result = preview(plan)
    assert result.returncode == 2 and "至少一个测评任务" in result.stderr


@pytest.mark.parametrize("tasks", [
    '''new { name = "same"; config = "first.py" }
       new { name = "same"; config = "second.py" }''',
    '''new { name = "perf"; config = "p.py"; aisbench_args { "--mode"; "perf"; "--batch-size"; "4" } }
       new { name = "perf"; config = "p.py"; aisbench_args { "--mode=perf"; "--batch-size=4"; "--num-prompts=15" } }''',
])
def test_plan_rejects_duplicate_output_directories(tmp_path, monkeypatch, tasks):
    plan = tmp_path / "duplicate.pkl"
    plan.write_text(f'amends "{SCHEMA.as_uri()}"\ntasks {{\n{tasks}\n}}\n')
    with pytest.raises(ValueError, match="重复"):
        deployment_for(plan, monkeypatch)
    result = preview(plan)
    assert result.returncode == 2 and "重复" in result.stderr
    assert not (tmp_path / "results").exists()
