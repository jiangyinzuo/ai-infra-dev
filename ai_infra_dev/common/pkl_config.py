"""Evaluate local Pkl configuration through a checked-in schema on the controller."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


def evaluate(path: Path, schema: Path, *, preset_directory: Path | None = None) -> dict:
    manifest = path.expanduser().resolve()
    expression = f"import({json.dumps(schema.resolve().as_uri())}).render(module)"
    resources = "^$"
    if preset_directory is not None:
        resources = rf"^{re.escape(preset_directory.resolve().as_uri())}/[\w.-]+\.json$"
    command = ["pkl", "eval", "--no-project", "--allowed-modules=pkl:,file:.*\\.pkl$,^repl:text$",
               f"--allowed-resources={resources}", "--expression", expression, "--", manifest.as_uri()]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10, check=True)
    except FileNotFoundError as error:
        raise ValueError("控制端 PATH 中未找到 pkl。安装说明见 https://pkl-lang.org/") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"{manifest}：Pkl 求值超时") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(f"{manifest}：Pkl 求值失败\n{error.stderr.strip()}") from error
    return json.loads(result.stdout)
