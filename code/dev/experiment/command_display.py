"""Display the native command to run inside an experiment container."""

import hashlib
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path

from ai_infra_dev.common.terminal import title


def _shell_word(value: str, preview: bool) -> str:
    if preview:
        flag, equals, path = value.partition("=") if value.startswith("--") else ("", "", value)
        if path == "~" or path.startswith("~/"):
            prefix = shlex.quote(flag + equals) if equals else ""
            suffix = shlex.quote(path[1:]) if path != "~" else ""
            return f'{prefix}"$HOME"{suffix}'
    return shlex.quote(value)


def format_invocation(command: Sequence[str], environment: Mapping[str, str] | None = None, *,
                      preview: bool = False) -> str:
    """Quote native argv and environment, resolving preview HOME paths in the target shell."""
    words = []
    if environment:
        words.append("env")
        words.extend(shlex.quote(key + "=") + _shell_word(value, preview) for key, value in environment.items())
    words.extend(_shell_word(arg, preview) for arg in command)
    return " ".join(words)


def show_command(label: str | None, command: Sequence[str], *, host: str, container: str,
                 environment: Mapping[str, str] | None = None, cwd: Path | str | None = None,
                 config_file: Path | bytes | None = None, log: Path | None = None,
                 temp_dirs: Sequence[str] = (), config_digest: str | None = None, preview: bool = False,
                 bash: str | None = None, config_label: str | None = None) -> None:
    """Print a shell snippet for the login shell used by docker exec.

    As in remote_process.launch, the final argument names the native config.
    For generated UTF-8 YAML, the supervisor replaces it with a temporary file.
    """
    generated = isinstance(config_file, bytes)
    lines = [title(f"【{label}】")] if label else []
    lines.extend((f"  目标：{host}/{container}",
                  f"  工作目录：{cwd if cwd is not None else '容器登录 shell 默认目录'}"))
    if log is not None:
        lines.append(f"  本地日志：{log}")
    if config_file is not None:
        if generated:
            local = log.with_suffix(".yaml") if log is not None else "内联 YAML"
            remote = '"$experiment_tmp/serve.yaml"'
            config_digest = config_digest or hashlib.sha256(config_file).hexdigest()
        else:
            local, remote = config_label or config_file, command[-1]
            if config_digest is None:
                try:
                    with config_file.open("rb") as source:
                        config_digest = hashlib.file_digest(source, "sha256").hexdigest()
                except OSError as error:
                    config_digest = f"无法读取：{error}"
        lines.extend((f"  本地配置：{local}", f"  容器配置：{remote}", f"  SHA-256：{config_digest}"))

    lines.append("  启动命令（容器内 Bash）：")
    if bash is not None:
        lines.append(bash)
        print("\n".join(lines), flush=True)
        return
    # Scope cwd, variables and cleanup to this invocation when pasted into a terminal.
    subshell = generated or temp_dirs or cwd is not None
    if subshell:
        lines.extend(("(", "set -e"))
    if cwd is not None:
        lines.append(f"cd -- {_shell_word(str(cwd), preview)}")
    if generated or temp_dirs:
        lines.extend(('experiment_tmp=$(mktemp -d "${TMPDIR:-/tmp}/multi-machine-XXXXXXXX")',
                      '''trap 'rm -rf -- "$experiment_tmp"' EXIT'''))
    if generated:
        lines.append(f'printf %s {shlex.quote(config_file.decode("utf-8"))} > "$experiment_tmp/serve.yaml"')
    for key in temp_dirs:
        path = f'"$experiment_tmp"/{shlex.quote(key)}'
        lines.extend((f"mkdir -- {path}", f"export {shlex.quote(key)}={path}"))
    # The supervisor's per-process cache directories override explicit environment values.
    if environment and any(key in environment for key in temp_dirs):
        environment = {key: value for key, value in environment.items() if key not in temp_dirs}
    args = command[:-1] if generated else command
    invocation = format_invocation(args, environment, preview=preview)
    lines.append(invocation + ' "$experiment_tmp/serve.yaml"' if generated else invocation)
    if subshell:
        lines.append(")")
    print("\n".join(lines), flush=True)
