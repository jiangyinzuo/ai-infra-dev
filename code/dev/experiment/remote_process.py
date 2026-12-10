"""脚本之间的就绪交接，以及 SSH 容器进程的启动与回收。"""

import hashlib
import os
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stderr, redirect_stdout, suppress
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ssh"))
from container_command import container_exec
from ssh_common.remote import REPO_ROOT, ssh_arguments

CLEANUP_FAILED = 70


def checkout_path(home: Path) -> Path:
    """The shared ai-infra-dev checkout under the container's home."""
    return home / "ai-infra-dev"


def expand_home(value: str, home: Path) -> str:
    if value == "~" or value.startswith("~/"):
        return str(home) + value[1:]
    return value


def synced_path(path: Path, checkout: Path, *, source_root: Path | None = None) -> Path:
    root = source_root if source_root is not None else REPO_ROOT
    if path.is_relative_to(root):
        return checkout / path.relative_to(root)
    return path


def _run_in_container(address, port, stop_at, config_digest, config_size, temp_dirs, *command) -> int:
    deadline = float(stop_at) if stop_at else None
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("Service deadline has elapsed")
    if config_digest and not config_size:
        path = Path(command[-1])
        with path.open("rb") as config:
            if hashlib.file_digest(config, "sha256").hexdigest() != config_digest:
                raise ValueError(f"{path} 与控制端的配置内容不同，请同步 ai-infra-dev")
    if port:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((address, int(port)))

    # docker exec -i 转发 SSH 输入管道的 EOF，据此回收本次启动的进程组。
    identity = os.environ.pop("AI_INFRA_PD_SERVICE_ID", "")
    state = nullcontext()
    stopping = False
    if identity:
        from service_state import record

        def stop(_signum, _frame):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop)
        state = record(int(port), identity)
    with state, tempfile.TemporaryDirectory(prefix="multi-machine-") as directory:
        if config_size:
            content = sys.stdin.buffer.read(int(config_size))
            if hashlib.sha256(content).hexdigest() != config_digest:
                raise ValueError("传入的 vLLM 配置不完整（SHA-256 不一致）")
            path = Path(directory, "serve.yaml")
            path.write_bytes(content)
            command = (*command[:-1], str(path))
        environment = dict(os.environ)
        for key in temp_dirs.split():
            path = Path(directory, key)
            path.mkdir()
            environment[key] = str(path)
        process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL, start_new_session=True)

        def signal_group(sig):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                return False
            return True

        try:
            while not stopping and process.poll() is None and (deadline is None or time.time() < deadline):
                if select.select([0], [], [], 0.2)[0] and not os.read(0, 1):
                    break
            return process.returncode or 0
        finally:
            if signal_group(signal.SIGTERM):
                stop = time.monotonic() + 8
                while time.monotonic() < stop:
                    process.poll()
                    if not signal_group(0):
                        break
                    time.sleep(0.1)
                else:
                    signal_group(signal.SIGKILL)
            process.wait(timeout=2)


class CleanupError(RuntimeError):
    """远端进程或资源的回收未获确认。"""


def on_host(host: str, *command: str) -> list[str]:
    transport = ssh_arguments(host, shlex.join(command), tty=False)
    transport[1:1] = ["-oBatchMode=yes", "-oConnectTimeout=8", "-oServerAliveInterval=15", "-oServerAliveCountMax=3"]
    return transport


def in_container(host: str, container: str, *command: str, attach_stdin: bool = False) -> list[str]:
    return on_host(host, *container_exec(container, command, attach_stdin=attach_stdin))


def _tee_prepare_output(stream, output, terminal) -> None:
    with stream:
        while chunk := stream.read1(65536):
            output.write(chunk)
            output.flush()
            terminal.write(chunk)
            terminal.flush()


def stream_prepare(transport: list[str], log: Path, *, env: dict[str, str] | None = None) -> int:
    """把准备过程的 stdout/stderr 同时写到终端和日志。"""
    with log.open("wb") as output, subprocess.Popen(
        transport, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
    ) as process:
        assert process.stdout is not None
        _tee_prepare_output(process.stdout, output, sys.stdout.buffer)
        return process.wait()


def stream_action(action: Callable[[], int], log: Path) -> int:
    """在串行准备期间，将本地函数及其 Git/SSH 子进程的输出实时写入终端和日志。"""
    sys.stdout.flush()
    sys.stderr.flush()
    with log.open("wb") as output, os.fdopen(os.dup(1), "wb") as terminal, open(os.devnull, "rb") as stdin:
        read_fd, write_fd = os.pipe()
        with ThreadPoolExecutor(max_workers=1) as executor, os.fdopen(write_fd, "wb") as pipe:
            future = executor.submit(_tee_prepare_output, os.fdopen(read_fd, "rb"), output, terminal)
            with ExitStack() as restore:
                for fd, source in ((0, stdin.fileno()), (1, write_fd), (2, write_fd)):
                    saved = os.dup(fd)
                    restore.callback(os.close, saved)
                    restore.callback(os.dup2, saved, fd)
                    os.dup2(source, fd)
                # Python 的流可能包装了其他描述符（例如 pytest）。与子进程一样，指向管道。
                for fd, stream, redirect in ((1, sys.stdout, redirect_stdout), (2, sys.stderr, redirect_stderr)):
                    text = restore.enter_context(os.fdopen(os.dup(fd), "w", buffering=1,
                                                           encoding=stream.encoding, errors=stream.errors))
                    restore.enter_context(redirect(text))
                result = action()
            pipe.close()
            future.result()
            return result


def container_home(node, *, dry_run: bool = False) -> Path:
    if (home := node.get("home")) is not None:
        return Path(home)
    if dry_run:
        return Path("~")
    # 与服务启动使用同一个容器用户和登录 shell，NUL 分隔符隔开登录输出。
    command = in_container(node["host"], node["container"], "bash", "-lc", r'printf "\000%s\000" "$HOME"')
    output = subprocess.check_output(command, stdin=subprocess.DEVNULL, text=True, timeout=12)
    _, _, output = output.partition("\0")
    home, end, _ = output.partition("\0")
    path = Path(home)
    if not end or not path.is_absolute():
        raise ValueError(f"{node['host']}/{node['container']} 未返回绝对 HOME 路径")
    return path


def launch(
    host: str,
    container: str,
    command: list[str],
    log: Path,
    *,
    checkout: Path,
    environment: dict[str, str],
    config_file: Path | bytes | None = None,
    bind: tuple[str, int] | None = None,
    stop_at: float | None = None,
    temp_dirs: tuple[str, ...] = (),
    service_id: str | None = None,
    cwd: Path | None = None,
    label: str | None = None,
) -> subprocess.Popen[bytes]:
    """启动远端命令；冻结配置核验 SHA-256，独立部署随 stdin 传入 YAML。"""
    # Only the controller ships the display module; the remote helper runs standalone.
    from experiment.command_display import show_command

    config_digest = ""
    generated = isinstance(config_file, bytes)
    content = b""
    if config_file is not None:
        content = config_file if generated else config_file.read_bytes()
        suffix = ".yaml" if generated else config_file.suffix
        log.with_suffix(suffix).write_bytes(content)
        config_digest = hashlib.sha256(content).hexdigest()
    show_command(label or log.stem, command, host=host, container=container, environment=environment,
                 cwd=cwd, config_file=config_file, log=log, temp_dirs=temp_dirs, config_digest=config_digest)
    address, port = bind or ("", "")
    identity = ["env", f"AI_INFRA_PD_SERVICE_ID={service_id}"] if service_id else []
    remote = [
        *identity,
        "python3", str(synced_path(Path(__file__).resolve(), checkout)), address, str(port),
        "" if stop_at is None else str(stop_at), config_digest, str(len(content)) if generated else "", " ".join(temp_dirs),
        "env", *(f"{name}={value}" for name, value in environment.items()), *command,
    ]
    shell = "exec " + shlex.join(remote)
    if cwd is not None:
        shell = f"cd -- {shlex.quote(str(cwd))} && {shell}"
    transport = in_container(host, container, "bash", "-lc", shell, attach_stdin=True)
    with log.open("ab") as output:
        process = subprocess.Popen(
            transport, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    if generated:
        assert process.stdin is not None
        try:
            process.stdin.write(content)
            process.stdin.flush()
        except (OSError, KeyboardInterrupt):
            close_process(process, "vLLM", log)
            raise
    return process


def close_process(process: subprocess.Popen[bytes], name: str, log: Path) -> None:
    assert process.stdin is not None
    with suppress(BrokenPipeError):
        process.stdin.close()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise CleanupError(f"{name} 的远端退出未确认，日志 {log}") from None
    if process.returncode == 255:
        raise CleanupError(f"{name} 的 SSH 连接中断，日志 {log}")


def hold_until_closed(ready_file: Path, check_active: Callable[[], None]) -> None:
    check_active()
    ready_file.touch()
    while True:
        if select.select([sys.stdin], [], [], 1)[0] and not os.read(sys.stdin.fileno(), 1):
            return
        check_active()


def interrupt_on_signal(signum, frame):
    raise KeyboardInterrupt


def _script_name(process: subprocess.Popen[bytes]) -> str:
    return next(arg for arg in process.args[1:] if not str(arg).startswith("-"))


def _check_scripts(active: Sequence[subprocess.Popen[bytes]]) -> None:
    for process in active:
        if (code := process.poll()) is not None:
            raise RuntimeError(f"{_script_name(process)} 已退出（{code}）")


def wait_for_shutdown(active: Sequence[subprocess.Popen[bytes]], check: Callable[[], None]) -> None:
    """Hold a ready deployment until a child exits, the deadline fires, or the user stops it."""
    while True:
        check()
        _check_scripts(active)
        time.sleep(1)


def _finish_script(process: subprocess.Popen[bytes]) -> None:
    if process.stdin is not None:
        process.stdin.close()
    try:
        code = process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise CleanupError(f"{_script_name(process)} 回收超时") from None
    if code == CLEANUP_FAILED or code < 0:
        raise CleanupError(f"{_script_name(process)} 的远端回收未确认（{code}）")


@contextmanager
def hold_script(
    command: list[str], *, active: Sequence[subprocess.Popen[bytes]] = (),
    check: Callable[[], None] | None = None,
) -> Iterator[subprocess.Popen[bytes]]:
    """等待子脚本创建就绪文件，关闭其 stdin 后等待回收。"""
    if check is not None:
        check()
    _check_scripts(active)
    with tempfile.TemporaryDirectory(prefix="multi-machine-") as directory:
        ready = Path(directory, "ready")
        process = subprocess.Popen([*command, "--ready-file", str(ready)],
                                   stdin=subprocess.PIPE, start_new_session=True)
        starting = (*active, process)
        try:
            while True:
                if check is not None:
                    check()
                _check_scripts(starting)
                if ready.is_file():
                    break
                time.sleep(0.2)
            yield process
        finally:
            if not ready.is_file() and process.poll() is None:
                process.terminate()
            _finish_script(process)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)


def run_script(command: list[str], *, active: Sequence[subprocess.Popen[bytes]],
               check: Callable[[], None] | None = None) -> int:
    if check is not None:
        check()
    _check_scripts(active)
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        while True:
            if check is not None:
                check()
            _check_scripts(active)
            try:
                return process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if process.poll() is None:
            process.terminate()
        _finish_script(process)


if __name__ == "__main__":
    try:
        sys.exit(_run_in_container(*sys.argv[1:]))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
