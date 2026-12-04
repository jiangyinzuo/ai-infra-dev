import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DEV = Path(__file__).resolve().parents[1]
EXPERIMENT = DEV / "multi_machine_pd_experiment"
INSTALLER = EXPERIMENT / "vllm-ascend/runtime_prepare.py"
MANIFEST = EXPERIMENT / "deployment-suzhou-a3-team1-133-135.yaml"


def test_prepare_preview_plans_the_shared_worktree_once(tmp_path):
    output = tmp_path / "logs"
    result = subprocess.run(
        [sys.executable, "-B", str(DEV), "multi-machine-pd-experiment", "prepare",
         "--config", str(MANIFEST), "--output", str(output), "--dry-run"],
        capture_output=True, text=True, timeout=8,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("suzhou-a3-team1-133/") == 1
    assert result.stdout.count("suzhou-a3-team1-135/") == 1
    assert not output.exists()


def test_prepare_can_retry_after_install_failure_without_reinstalling_a_ready_runtime(tmp_path, monkeypatch):
    prepare = runpy.run_path(str(INSTALLER))["_prepare"]
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors.index.json").write_text('{"weight_map":{"weight":"shard.safetensors"}}')
    runtime = tmp_path / "runtime"
    python = str(runtime / "bin/python")
    phase = "fail"
    installations = 0

    def run(command, *, check, env=None):
        nonlocal installations
        if command[0] == "git":
            subprocess.run(command, check=check)
        elif command[1:3] == ["-m", "venv"]:
            (runtime / "bin").mkdir()
        elif command[1:3] == ["-m", "pip"]:
            installations += 1
            trust = Path(env["XDG_CONFIG_HOME"]) / "git/config"
            assert subprocess.check_output(
                ["git", "config", "--file", str(trust), "--get-all", "safe.directory"], text=True,
            ).splitlines() == ["/workspace/vllm-ascend", "/workspace/vllm"]
            if phase == "fail":
                raise subprocess.CalledProcessError(1, command)
            (runtime / "installed").touch()
        elif not (runtime / "installed").is_file():
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setitem(prepare.__globals__, "subprocess", SimpleNamespace(run=run))
    options = (model, python, "verify import", "/workspace/vllm-ascend", "revision")
    with pytest.raises(FileNotFoundError, match="shard.safetensors"):
        prepare(*options)
    assert not runtime.exists()
    (model / "shard.safetensors").write_bytes(b"shard")
    with pytest.raises(subprocess.CalledProcessError):
        prepare(*options)
    assert not runtime.exists()

    phase = "success"
    prepare(*options)
    prepare(*options)
    assert installations == 2

    (runtime / "installed").unlink()
    (runtime / "keep").touch()
    with pytest.raises(subprocess.CalledProcessError):
        prepare(*options)
    assert (runtime / "keep").is_file()
    assert installations == 2
