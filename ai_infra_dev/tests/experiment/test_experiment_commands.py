"""Exercise copy/paste evidence at the native launch boundary, without hosts or accelerators."""

import hashlib
import io
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

DEV = Path(__file__).resolve().parents[2]


@pytest.fixture
def display(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(DEV.parents[1] / "ssh"))
    from ai_infra_dev.experiment.command_display import show_command
    return show_command


@pytest.mark.parametrize(("tty", "no_color", "styled"), [(True, False, True), (False, False, False), (True, True, False)])
def test_shell_argv_and_terminal_title(display, monkeypatch, tty, no_color, styled):
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: tty)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("PROCESS_ONLY", "not-for-the-report")
    if no_color:
        monkeypatch.setenv("NO_COLOR", "")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    value = "spaces ' and \" and $(echo nope) `date`"
    command = ["native program", "", value, "$HOME"]
    display("AISBench", command, host="host-a", container="bench", environment={"OPTION": value})
    output = stream.getvalue()
    assert ("\x1b[" in output.splitlines()[0]) is styled
    assert "host-a/bench" in output
    assert "PROCESS_ONLY" not in output and "not-for-the-report" not in output
    assert shlex.split(output.splitlines()[-1]) == ["env", f"OPTION={value}", *command]


def test_generated_config_and_temp_dirs_run_as_printed(display, tmp_path, capsys):
    cwd = tmp_path / "cwd with ' quotes"
    cwd.mkdir()
    output = tmp_path / "child report"
    config = "kv: |\n  ' $() `date` 雪\n  # no trailing newline".encode()
    child = """import hashlib, json, os, sys
from pathlib import Path
config = Path(sys.argv[-1])
caches = [Path(os.environ[k]) for k in ('TRITON_CACHE_DIR', 'PROMETHEUS_MULTIPROC_DIR')]
Path(sys.argv[1]).write_text(json.dumps([str(Path.cwd()), hashlib.sha256(config.read_bytes()).hexdigest(),
    str(config.parent), [[p.is_dir(), str(p.parent), p.name] for p in caches]]))"""
    keys = ("TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR")
    display("server", [sys.executable, "-c", child, str(output), "<generated>/old.yaml"], host="host", container="box",
            config_file=config, temp_dirs=keys, cwd=cwd)
    evidence = capsys.readouterr().out
    assert "<generated>" not in evidence
    snippet = evidence[evidence.index("\n(\n") + 1:]
    subprocess.run(["bash", "-c", snippet], check=True, timeout=3)
    observed_cwd, digest, temp_root, caches = json.loads(output.read_bytes())
    assert observed_cwd == str(cwd)
    assert digest == hashlib.sha256(config).hexdigest() and digest in evidence
    assert caches == [[True, temp_root, key] for key in keys]
    assert not Path(temp_root).exists()


@pytest.mark.parametrize("preview", [False, True])
def test_native_python_config_replay_resolves_only_preview_home(display, tmp_path, monkeypatch, capsys, preview):
    home = tmp_path / "container home with ' quotes"
    home.mkdir()
    task = home / "native task.py"
    task.write_text("models = []\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    script = "import json, os, sys; print(json.dumps([os.environ['CACHE'], sys.argv[1:]]))"
    display("AISBench", [sys.executable, "-c", script, "--work-dir=~/work files", "~/native task.py"],
            host="host", container="box", environment={"CACHE": "~/data cache"}, config_file=task, preview=preview)

    output = capsys.readouterr().out
    snippet = output.partition("  启动命令（容器内 Bash）：\n")[2]
    observed = json.loads(subprocess.check_output(["bash", "-c", snippet], text=True, timeout=3))
    root = home if preview else Path("~")
    assert observed == [str(root / "data cache"), [f"--work-dir={root / 'work files'}", str(root / task.name)]]
    assert hashlib.sha256(task.read_bytes()).hexdigest() in output


@pytest.mark.parametrize(("prepare", "service", "measurement", "orchestration"), [
    ("preparation", "service", "measurement", "orchestration"),
    ("准备", "服务", "测评", "编排入口"),
    ("环境准备", "服务启动", "测评运行", "执行"),
    ("preparation", "service", "measurement", "execution"),
])
def test_reproduction_orders_aliased_phases_within_each_group(display, capsys, prepare, service, measurement, orchestration):
    from ai_infra_dev.experiment.inspection.render import render
    from ai_infra_dev.experiment.inspection.report import Command, Report

    report = Report(group_order=("first", "second"))
    report.add_command(Command(orchestration, "experiment run", ["true"]))
    report.add_command(Command(measurement, "benchmark", ["true"], group="first"))
    report.add_command(Command("service", "engine", ["true"], group="second"))
    report.add_command(Command(service, "engine", ["true"], group="first"))
    report.add_command(Command(prepare, "runtime", ["true"]))

    render(report)

    headings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("【")]
    assert headings == [
        "【准备 · runtime】", "【服务 · first · engine】", "【测评 · first · benchmark】",
        "【服务 · second · engine】", "【编排入口 · experiment run】",
    ]


def test_reproduction_rejects_unknown_phase(display):
    from ai_infra_dev.experiment.inspection.report import Command, Report

    with pytest.raises(ValueError, match="engine.*unexpected-phase"):
        Report().add_command(Command("unexpected-phase", "engine", ["true"]))


def test_resumed_benchmark_displays_and_records_final_argv(display, tmp_path, monkeypatch, capsys):
    from ai_infra_dev.experiment import remote_process
    from ai_infra_dev.experiment.orchestration import benchmark

    task = tmp_path / "native task.py"
    task.write_text("models = []\n")
    config = {
        "server": {"host": "bench-host", "container": "bench-box", "model": "/models/one", "port": 8111,
                   "home": str(tmp_path)},
        "groups": {"group1": {}}, "served_model": "test-model", "runtime_dir": str(tmp_path),
        "benchmark": {"accuracy_config": task.name, "gpqa_dataset": "gpqa.jsonl"},
    }
    manifest = tmp_path / "deployment.yaml"
    manifest.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["benchmark", str(manifest), "run", "--group", "group1", "--run-id", "resumed",
                                      "--stage", "accuracy", "--reuse", str(tmp_path / "previous")])
    monkeypatch.setattr(benchmark.signal, "signal", lambda *_: None)
    monkeypatch.setattr(benchmark, "_prepare_accuracy", lambda *_: {"expected": 2, "reused": 2})
    monkeypatch.setattr(remote_process, "in_container", lambda *args, **kwargs: ["true"])
    assert benchmark.main() == 0
    evidence = capsys.readouterr().out
    invocations = [shlex.split(line) for line in evidence.splitlines() if line.startswith("env ")]
    [invocation] = invocations
    env_end = invocation.index("ais_bench")
    command = invocation[env_end:]
    assert command[command.index("--mode") + 1] == "eval"
    assert command[-3:] == ["--reuse", "reused", str(task)]
    logs = manifest.parent / "group1"
    assert shlex.split((logs / "accuracy.log").read_text().splitlines()[0]) == command
    assert Path(command[command.index("--work-dir") + 1]) == tmp_path / "resumed/results/group1/accuracy"
    recorded = json.loads((logs / ".stage-metadata/accuracy.json").read_bytes())
    assert recorded["command"] == command
    assert recorded["environment"] == dict(arg.split("=", 1) for arg in invocation[1:env_end])
    assert recorded["environment"]["AIS_BENCH_DATASETS_CACHE"] == str(tmp_path / "aisbench-inputs")
    assert recorded["config_file"] == str(task)
    assert recorded["config_sha256"] == hashlib.sha256(task.read_bytes()).hexdigest()
    assert str(logs / "accuracy.log") in evidence and hashlib.sha256(task.read_bytes()).hexdigest() in evidence
