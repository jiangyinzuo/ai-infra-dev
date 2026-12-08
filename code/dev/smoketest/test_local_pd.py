import json
import os
from contextlib import suppress
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import yaml


DEV = Path(__file__).resolve().parents[1]
CACHE_VARS = ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR")

# A worker ignores TERM so the test covers descendants after the API leader exits.
FAKE_CLI = '''
import json, os, signal, sys, time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
worker = os.fork()
if worker == 0:
    while True:
        signal.pause()
signal.signal(signal.SIGTERM, signal.SIG_DFL)
signal.signal(signal.SIGUSR1, lambda *_: sys.exit(23))
print(json.dumps({
    "argv": sys.argv, "pid": os.getpid(), "worker": worker,
    "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "shared": os.environ["PD_TEST_ENV"],
    "cache": [os.environ.get(key) for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "PROMETHEUS_MULTIPROC_DIR")],
}), flush=True)
while True:
    signal.pause()
'''


def wait_until(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("timed out waiting for local PD subprocesses")
        time.sleep(0.02)


@pytest.mark.parametrize("ending", ["serve stop", "Ctrl-C", "decode failure"])
def test_local_pd_process_lifecycle(tmp_path, monkeypatch, ending):
    monkeypatch.syspath_prepend(str(DEV))
    from process_identity import process_identity
    from serve import stop

    cli = tmp_path / "vllm"
    cli.write_text(f"#!{sys.executable}\n" + FAKE_CLI)
    cli.chmod(0o755)
    script = tmp_path / "proxy's script.py"
    script.write_text(FAKE_CLI)
    model = tmp_path / "quantized model's $(false)"
    model.mkdir()
    source_config = {"model_type": "glm_moe_dsa", "quantization_config": {"quant_method": "modelslim"}}
    (model / "config.json").write_text(json.dumps(source_config))
    if ending != "decode failure":
        (model / "generation_config.json").write_text('{"temperature": 0.5}')
    (model / "quant_model_description.json").write_text("{}")
    (model / "weights.safetensors").touch()
    prefill = {
        "host": "0.0.0.0", "port": 8100, "tensor-parallel-size": 2, "decode-context-parallel-size": 2,
        "kv-transfer-config": {"kv_role": "kv_producer", "kv_port": 22000}, "seed": 11,
    }
    decode = {
        "host": "127.0.0.1", "port": 8200, "tensor-parallel-size": 1,
        "kv-transfer-config": {"kv_role": "kv_consumer", "kv_port": 23000}, "seed": 17,
    }
    preset = {"dtype": "bfloat16", "served_model_name": "tiny glm", "load_format": "dummy",
              "hf_overrides": {"hidden_size": 256, "quantization_config": {"quant_method": "modelslim"}}}
    config = {
        "prefill": prefill, "decode": decode, "tiny_random": preset,
        "env": {"PD_TEST_ENV": "quoted 'shared' value"},
        "proxy": {"script": os.path.relpath(script, DEV.parents[1]), "host": "127.0.0.1", "port": 8192},
    }
    resolved = tmp_path / "serve-1.json"
    resolved.write_text(json.dumps(config))
    process = subprocess.Popen(
        [sys.executable, str(DEV / "local_pd.py"), str(resolved), str(model)], cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
             "ASCEND_RT_VISIBLE_DEVICES": "6,1,4"},
        start_new_session=True,
    )
    roles = ("prefill", "decode", "proxy")
    logs = {role: tmp_path / f"serve-1-{role}.log" for role in roles}
    records = {}
    try:
        def ready():
            assert process.poll() is None, {r: log.read_text() for r, log in logs.items() if log.exists()}
            for role, log in logs.items():
                if role not in records and log.is_file():
                    text = log.read_text()
                    if text.endswith("\n"):
                        records[role] = json.loads(text)
            return records.keys() == logs.keys()

        wait_until(ready)
        caches = set()
        dummy_dirs = set()
        for role, devices in zip(roles, ("6,1", "4", "")):
            child = records[role]
            assert child["devices"] == devices
            assert child["shared"] == "quoted 'shared' value"
            assert os.getpgid(child["pid"]) == os.getpgid(child["worker"]) == child["pid"]
            if role == "proxy":
                assert child["argv"] == [
                    str(script), "--host", "127.0.0.1", "--port", "8192",
                    "--prefiller-hosts", "127.0.0.1", "--prefiller-ports", "8100",
                    "--decoder-hosts", "127.0.0.1", "--decoder-ports", "8200",
                ]
                continue
            _, verb, dummy_path, *args = child["argv"]
            assert verb == "serve"
            options = dict(zip(args[::2], args[1::2], strict=True))
            assert options["--host"] == config[role]["host"]
            assert options["--port"] == str(config[role]["port"])
            yaml_path = tmp_path / f"serve-1-{role}.yaml"
            assert Path(options["--config"]) == yaml_path
            assert yaml.safe_load(yaml_path.read_bytes()) == config[role]
            assert options["--served-model-name"] == "tiny glm"
            assert options["--dtype"] == "bfloat16" and options["--load-format"] == "dummy"
            assert json.loads(options["--hf-overrides"]) == {"hidden_size": 256, "quantization_config": None}
            assert options["--quantization"] == options["--quantization-config"] == "None"
            assert json.loads(options["--model-loader-extra-config"]) == {}
            assert options["--tokenizer"] == str(model)
            dummy = Path(dummy_path)
            dummy_dirs.add(dummy)
            assert {p.name for p in dummy.iterdir()} == {p.name for p in model.glob("*config.json")}
            assert json.loads((dummy / "config.json").read_bytes())["model_type"] == "glm_moe_dsa"
            if (model / "generation_config.json").exists():
                assert json.loads((dummy / "generation_config.json").read_bytes()) == {"temperature": 0.5}
            for value in child["cache"]:
                path = Path(value)
                assert path.is_dir() and path not in caches
                caches.add(path)

        if ending == "serve stop":
            stop({"pid": process.pid, "identity": process_identity(process.pid)}, timeout=5)
        elif ending == "Ctrl-C":
            os.killpg(process.pid, signal.SIGINT)
        else:
            os.kill(records["decode"]["pid"], signal.SIGUSR1)
        assert process.wait(timeout=5) == (23 if ending == "decode failure" else 0)
        wait_until(lambda: all(process_identity(record[key]) is None
                               for record in records.values() for key in ("pid", "worker")))
        assert all(not path.exists() for path in caches | dummy_dirs)
        assert all(log.is_file() for log in logs.values())
        assert all((tmp_path / f"serve-1-{r}.yaml").is_file() for r in ("prefill", "decode"))
        assert json.loads((model / "config.json").read_bytes()) == source_config
    finally:
        if process.poll() is None:
            process.terminate()
        for child in records.values():
            with suppress(ProcessLookupError):
                os.killpg(child["pid"], signal.SIGKILL)
        process.wait(timeout=5)
