"""GLM-5.3 tiny random P/D，纯 NIXL pull，P/D 各使用两张 NPU。"""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serve_config import ServeConfig

_GLM = runpy.run_path(str(Path(__file__).with_name("glm-5.3-hisparse-pd.py")))

config = ServeConfig(
    model=_GLM["config"].model,
    device_count=4,
    serve_command=[sys.executable, str(Path(__file__).resolve()), "{model}"],
)


def service_commands(model):
    commands = _GLM["service_commands"](model, transfer_mode="pull", hisparse=False)
    for role in ("prefill", "decode"):
        command = commands[role]
        command[command.index("--tensor-parallel-size") + 1] = "2"
    return commands


if __name__ == "__main__":
    sys.exit(
        _GLM["_PD"]["main"](
            service_commands,
            devices_per_role=2,
            visibility_variable="ASCEND_RT_VISIBLE_DEVICES",
        )
    )
