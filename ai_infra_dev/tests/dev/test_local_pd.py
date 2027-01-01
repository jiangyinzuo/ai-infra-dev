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


DEV = Path(__file__).resolve().parents[2]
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
    "command": sys.orig_argv,
    "devices": os.environ[os.environ["PD_TEST_MASK"]], "shared": os.environ["PD_TEST_ENV"],
    "other_devices": os.environ[os.environ["PD_OTHER_MASK"]],
    "port": os.environ.get("VLLM_NIXL_SIDE_CHANNEL_PORT"), "trace": os.environ.get("TRACE_PROXY_OUTPUT_PREFIX"),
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


@pytest.mark.parametrize(("cuda", "ending"), [
    (False, "serve stop"), (False, "Ctrl-C"), (False, "decode failure"),
    (True, "serve stop"), (True, "decode failure"),
])
def test_local_pd_process_lifecycle(tmp_path, monkeypatch, cuda, ending):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.dev.process_identity import process_identity
    from ai_infra_dev.dev.serve import stop

    launcher = DEV / "dev/local_pd.py"
    if cuda:
        package = tmp_path / "vllm"
        for component in (package, package / "entrypoints", package / "entrypoints/cli"):
            component.mkdir()
            (component / "__init__.py").touch()
        (package / "entrypoints/cli/main.py").write_text(FAKE_CLI)
        (tmp_path / "nixl.py").touch()
        # Exercise the wrapper protocol without needing the traced vLLM source tree in a CPU test.
        launcher = tmp_path / "ai_infra_dev/dev/local_pd.py"
        launcher.parent.mkdir(parents=True)
        launcher.write_bytes((DEV / "dev/local_pd.py").read_bytes())
        (tmp_path / "ai_infra_dev/__init__.py").touch()
        (tmp_path / "ai_infra_dev/dev/__init__.py").touch()
        for helper in ("serve_config", "serve_resources.py", "tiny_random.py", "pkl_config.py"):
            src = DEV / "dev" / helper
            dst = tmp_path / "ai_infra_dev/dev" / helper
            dst.symlink_to(src, target_is_directory=src.is_dir())
        (tmp_path / "ai_infra_dev/experiment").symlink_to(DEV / "experiment", target_is_directory=True)
        (tmp_path / "ai_infra_dev/common").symlink_to(DEV / "common", target_is_directory=True)
        wrapper = tmp_path / "note/hisparse/trace/proxy_wrapper.py"
        wrapper.parent.mkdir(parents=True)
        wrapper.write_text('import runpy, sys\nsys.argv.pop(0)\nrunpy.run_path(sys.argv[0], run_name="__main__")\n')
    else:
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
        "proxy": {"script": os.path.relpath(script, DEV.parent), "host": "127.0.0.1", "port": 8192},
    }
    visibility, other_mask = "ASCEND_RT_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"
    selected = ["6", "1", "4"]
    selected_model = str(model)
    if cuda:
        visibility, other_mask = other_mask, visibility
        selected = ["GPU-prefill-a", "GPU-prefill-b", "GPU-decode"]
        selected_model = "org/tiny-model"
        preset["model"] = selected_model
        prefill["kv-transfer-config"]["kv_connector"] = "NixlConnector"
        config.update(platform="cuda", role_env={
            "prefill": {"VLLM_NIXL_SIDE_CHANNEL_PORT": "5600"},
            "decode": {"VLLM_NIXL_SIDE_CHANNEL_PORT": "5601"},
        })
        config["proxy"].update(script=str(script), trace=True, args=[
            "--model", "tiny glm", "--port", "8192", "--prefill-engine-id", "prefill", "--decode", "127.0.0.1:8200",
        ])
    monkeypatch.delenv("VLLM_NIXL_SIDE_CHANNEL_PORT", raising=False)
    monkeypatch.delenv("TRACE_PROXY_OUTPUT_PREFIX", raising=False)
    resolved = tmp_path / "serve-1.json"
    resolved.write_text(json.dumps(config))
    process = subprocess.Popen(
        [sys.executable, str(launcher), str(resolved), selected_model], cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
             "PYTHONPATH": os.pathsep.join((str(tmp_path), str(DEV), os.environ.get("PYTHONPATH", ""))),
             "PD_TEST_MASK": visibility, "PD_OTHER_MASK": other_mask,
             visibility: ",".join(selected), other_mask: "unrelated-mask"},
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
        for role, devices in zip(roles, (",".join(selected[:2]), selected[2], "")):
            child = records[role]
            assert child["devices"] == devices
            assert child["other_devices"] == "unrelated-mask"
            assert child["shared"] == "quoted 'shared' value"
            assert os.getpgid(child["pid"]) == os.getpgid(child["worker"]) == child["pid"]
            if role == "proxy":
                assert child["port"] is None
                if cuda:
                    assert child["command"][:2] == [sys.executable, str(wrapper)]
                    assert child["argv"] == [str(script), *config["proxy"]["args"]]
                    assert child["trace"] == str(tmp_path / "serve-1-proxy-trace")
                    continue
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
            if cuda:
                assert child["command"][:3] == [sys.executable, "-m", "vllm.entrypoints.cli.main"]
                assert dummy_path == selected_model
                assert child["port"] == config["role_env"][role]["VLLM_NIXL_SIDE_CHANNEL_PORT"]
                assert json.loads(options["--hf-overrides"]) == preset["hf_overrides"]
                assert not options.keys() & {"--tokenizer", "--quantization", "--quantization-config"}
                assert child["cache"] == [os.environ.get(key) for key in CACHE_VARS]
                continue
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


def test_forwarded_gpu_recipe_preserves_model_selection(tmp_path, monkeypatch):
    import shlex
    from ai_infra_dev import cli as root_cli
    from ai_infra_dev.dev import cli as dev_cli, local_pd
    from ai_infra_dev.dev.serve import launch_config, select_resources
    from ai_infra_dev.dev.serve_config import recipe_from_mapping

    recipe = DEV / "configs/vllm/pd/glm-5.3-hisparse-pd-push.pkl"
    args = root_cli.build_parser().parse_args(["vllm", "serve", "--config", str(recipe), "--devices", "GPU-Z,GPU-A"])
    forwarded = root_cli.build_parser().parse_args(shlex.split(dev_cli.remote_command(args))[3:])
    monkeypatch.setattr("ai_infra_dev.dev.serve_config.read_recipe", lambda _: pytest.fail("Pkl evaluation on the target"))
    monkeypatch.setattr("ai_infra_dev.dev.serve_resources.choose_devices", lambda devices, resource, count: devices)
    # The target needs only its native proxy and the evaluated recipe transported by the controller.
    monkeypatch.setattr(local_pd, "ROOT", tmp_path)
    proxy = tmp_path / forwarded.rendered_config["proxy"]["script"]
    proxy.parent.mkdir(parents=True)
    proxy.touch()
    parsed = recipe_from_mapping(forwarded.rendered_config)
    _, _, rendered = launch_config(forwarded.resource, tmp_path, parsed)
    transported = json.loads(rendered)
    assert transported["role_env"]["decode"]["VLLM_NIXL_SIDE_CHANNEL_PORT"] == "5601"
    assert transported["proxy"]["trace"] and "--prefill-engine-id" in transported["proxy"]["args"]
    assert select_resources(forwarded, parsed) == ("zai-org/GLM-5.3", "CUDA_VISIBLE_DEVICES", "GPU-Z,GPU-A")

    override = tmp_path / "team's local model"
    override.mkdir()
    forwarded.model = str(override)
    assert select_resources(forwarded, parsed)[0] == str(override)
    forwarded.resource = "vllm-ascend"
    with pytest.raises(ValueError, match="vllm serve"):
        launch_config(forwarded.resource, tmp_path, parsed)


def test_gpu_nixl_preflight_runs_before_launch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    import ai_infra_dev.dev.local_pd as local_pd

    resolved = tmp_path / "serve.json"
    resolved.write_text(json.dumps({
        "platform": "cuda", "prefill": {},
        "decode": {"kv-transfer-config": {"kv_connector": "MultiConnector", "kv_connector_extra_config": {
            "connectors": [{"kv_connector": "NixlConnector"}, {"kv_connector": "HiSparseConnector"}],
        }}},
    }))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-P,GPU-D")
    monkeypatch.setattr(local_pd.importlib.util, "find_spec", lambda _: None)
    with pytest.raises(ValueError, match="缺少 NIXL"):
        local_pd.run(resolved, "org/model")
