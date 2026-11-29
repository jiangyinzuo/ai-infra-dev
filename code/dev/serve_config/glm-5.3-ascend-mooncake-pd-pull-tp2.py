"""GLM-5.3 tiny random P/D，使用 vLLM Ascend Mooncake pull，P/D 各两张 NPU。"""

import json
import os
import runpy
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serve_config import ServeConfig

_GLM = runpy.run_path(str(Path(__file__).with_name("glm-5.3-hisparse-pd.py")))
_PROXY = (
    Path(__file__).resolve().parents[2]
    / "vllm-ascend-workspace/vllm-ascend/examples/disaggregated_prefill_v1"
    / "load_balance_proxy_server_example.py"
)

config = ServeConfig(
    model=_GLM["config"].model,
    device_count=4,
    serve_command=[sys.executable, str(Path(__file__).resolve()), "{model}"],
)


def service_commands(model, runtime_dir):
    commands = _GLM["service_commands"](model, transfer_mode="pull", hisparse=False)
    for role in ("prefill", "decode"):
        command = commands[role]
        command[command.index("--tensor-parallel-size") + 1] = "2"
        command[command.index("--kv-transfer-config") + 1] = json.dumps(
            {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
                "engine_id": f"glm-5.3-{role}",
                "kv_port": 36000 if role == "prefill" else 36100,
                "kv_connector_extra_config": {
                    "prefill": {"dp_size": 1, "tp_size": 2},
                    "decode": {"dp_size": 1, "tp_size": 2},
                },
            }
        )
        # Keep Triton binaries off the bindfs-mounted HOME and separate per instance.
        cache = runtime_dir / role / "triton"
        cache.mkdir(parents=True)
        environment = [f"TRITON_CACHE_DIR={cache}"]
        if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
            metrics = cache.with_name("prometheus")
            metrics.mkdir()
            environment.append(f"PROMETHEUS_MULTIPROC_DIR={metrics}")
        commands[role] = ["env", *environment, *command]
    return commands


def main():
    with TemporaryDirectory(prefix="vllm-ascend-glm-pd-", dir="/tmp") as runtime_dir:
        return _GLM["_PD"]["main"](
            lambda model: service_commands(model, Path(runtime_dir)),
            devices_per_role=2,
            visibility_variable="ASCEND_RT_VISIBLE_DEVICES",
            require_nixl=False,
            proxy_command=[
                sys.executable,
                str(_PROXY),
                "--host",
                "127.0.0.1",
                "--port",
                "8192",
                "--prefiller-hosts",
                "127.0.0.1",
                "--prefiller-ports",
                "8100",
                "--decoder-hosts",
                "127.0.0.1",
                "--decoder-ports",
                "8200",
            ],
        )


if __name__ == "__main__":
    sys.exit(main())
