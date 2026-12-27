"""Host experiment execution on a remote systemd --user unit so laptop disconnects do not abort runs."""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ssh_common.config import REMOTE_USER
from ssh_common.terminal import title

from ..directories import experiment_directory
from ..records import read_object
from ..remote_process import CONTROLLER_HOST_ENV, PEER_HOSTS_ENV, on_host
from ..topology import backend_roles, client_role
from ..yaml_compat import dump_json_yaml, safe_load

REMOTE_CONTROLLER_FILE = "remote-controller.json"
LOCAL_CONTROLLER_ENV = "AI_INFRA_LOCAL_CONTROLLER"
_UNIT_PREFIX = "ai-infra-dev-exp-"
_TERMINAL_STATES = frozenset({"finished", "stopped", "failed", "interrupted"})
_SYSTEMD_USER_ENV = (
    'export XDG_RUNTIME_DIR="/run/user/$(id -u)" '
    'DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"'
)


@dataclass(frozen=True)
class PeerEndpoint:
    hostname: str
    port: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"hostname": self.hostname}
        if self.port is not None:
            data["port"] = self.port
        return data


@dataclass(frozen=True)
class RemoteController:
    host: str
    unit: str
    scope: str
    remote_dir: str
    peer_hosts: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "host": self.host,
            "unit": self.unit,
            "scope": self.scope,
            "remote_dir": self.remote_dir,
            "peer_hosts": self.peer_hosts,
        }


def is_remote_controller_process() -> bool:
    return bool(os.environ.get(CONTROLLER_HOST_ENV))


def load_remote_controller(output: Path) -> RemoteController | None:
    raw = read_object(output / REMOTE_CONTROLLER_FILE)
    if not raw or not isinstance(raw.get("host"), str) or not isinstance(raw.get("unit"), str):
        return None
    if not isinstance(raw.get("remote_dir"), str):
        return None
    return RemoteController(
        host=raw["host"],
        unit=raw["unit"],
        scope=str(raw.get("scope") or "user"),
        remote_dir=raw["remote_dir"],
        peer_hosts=raw.get("peer_hosts") if isinstance(raw.get("peer_hosts"), dict) else {},
    )


def resolve_ssh_endpoint(host: str) -> PeerEndpoint:
    """Resolve an SSH alias locally via ``ssh -G`` so remote hosts need no ~/.ssh/config alias."""
    try:
        result = subprocess.run(
            ["ssh", "-G", host],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return PeerEndpoint(hostname=host)
    if result.returncode != 0:
        return PeerEndpoint(hostname=host)
    hostname = host
    port: int | None = None
    for line in result.stdout.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        key, value = parts[0].lower(), parts[1].strip()
        if key == "hostname" and value:
            hostname = value
        elif key == "port" and value.isdigit():
            port = int(value)
    return PeerEndpoint(hostname=hostname, port=port)


def _peer_endpoints(config: dict, controller_host: str) -> dict[str, dict[str, Any]]:
    peers: dict[str, dict[str, Any]] = {}
    for role in backend_roles(config):
        node = config.get(role) or {}
        host = node.get("host")
        if not host or host == controller_host or host in peers:
            continue
        endpoint = resolve_ssh_endpoint(host)
        peers[host] = endpoint.to_dict()
    return peers


def probe_remote_controller(config: dict) -> tuple[dict[str, dict[str, Any]] | None, str | None, str | None]:
    """Check whether the client host can host the controller under systemd (--user or system scope)."""
    if is_remote_controller_process() or os.environ.get(LOCAL_CONTROLLER_ENV) == "1":
        return None, None, "已显式选择本地模式"
    client = config.get(client_role(config)) or {}
    controller_host = client.get("host")
    if not controller_host or not client.get("home"):
        return None, None, "缺少远端控制节点信息"
    peers = _peer_endpoints(config, controller_host)
    peer_checks = []
    for alias, entry in peers.items():
        hostname = entry["hostname"]
        port = entry.get("port")
        port_args = ["-p", str(port)] if port and port != 22 else []
        ssh_cmd = shlex.join([
            "ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=5",
            "-oStrictHostKeyChecking=accept-new", *port_args,
            f"{REMOTE_USER}@{hostname}", "true",
        ])
        peer_checks.append(
            f'if ! {ssh_cmd} >/dev/null 2>&1; then printf "__RC_ERR__无法免密 SSH 访问对端 %s (%s)\\n" '
            f'{shlex.quote(alias)} {shlex.quote(hostname)}; exit 0; fi'
        )
    script = "\n".join([
        "set -u",
        'if ! python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then '
        'printf "__RC_ERR__宿主机 python3 版本低于 3.11\\n"; exit 0; fi',
        'if ! command -v systemd-run >/dev/null 2>&1; then '
        'printf "__RC_ERR__宿主机缺少 systemd-run\\n"; exit 0; fi',
        _SYSTEMD_USER_ENV,
        'scope=""',
        'if systemctl --user list-units --no-pager --max-lines=1 >/dev/null 2>&1 '
        '|| systemctl --user is-system-running >/dev/null 2>&1; then scope=user; '
        'elif sudo -n systemd-run --version >/dev/null 2>&1; then scope=system; fi',
        'if [ -z "$scope" ]; then '
        f'printf "__RC_ERR__宿主机既无可用 systemd --user 也无免密 sudo systemd-run\\n"; exit 0; fi',
        *peer_checks,
        'printf "__RC_OK__%s\\n" "$scope"',
    ])
    try:
        result = subprocess.run(
            on_host(controller_host, "bash", "-c", script),
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20, check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return None, None, f"探测远端控制节点失败：{error}"
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()[-1:]
        return None, None, f"无法连接远端控制节点 {controller_host}" + (f"（{detail[0]}）" if detail else "")
    for line in result.stdout.splitlines():
        if line.startswith("__RC_OK__"):
            scope = line.removeprefix("__RC_OK__").strip() or "user"
            return peers, scope, None
        if line.startswith("__RC_ERR__"):
            return None, None, line.removeprefix("__RC_ERR__")
    return None, None, f"远端控制节点 {controller_host} 探测未返回结果"


def _add_bytes(archive: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(data))


def _stage_reuse_group(archive: tarfile.TarFile, previous: Path) -> None:
    group_name = previous.name
    for path in sorted(previous.iterdir()):
        if not path.is_file():
            continue
        arcname = f".reuse/{group_name}/{path.name}"
        if path.suffix == ".yaml":
            # Normalize legacy block YAML to JSON (valid YAML 1.2) for PyYAML-free remote hosts.
            normalized = dump_json_yaml(safe_load(path.read_bytes())).encode("utf-8")
            _add_bytes(archive, arcname, normalized)
        else:
            archive.add(path, arcname=arcname, recursive=False)


def stage_remote_runtime(
    local_runtime: Path,
    config: dict,
    source: dict,
    plan_reuse: Path | None,
    controller_host: str,
    remote_dir: str,
) -> None:
    """Push a PyYAML-free, self-contained runtime snapshot to the remote controller directory."""
    remote_source = dict(source)
    remote_source.pop("source_manifest", None)
    if plan_reuse is not None:
        options = dict(remote_source.get("run_options") or {})
        options["reuse"] = f"{remote_dir}/.reuse"
        remote_source["run_options"] = options

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        _add_bytes(archive, "deployment.yaml", dump_json_yaml(config).encode("utf-8"))
        _add_bytes(archive, "runtime.json", (json.dumps(remote_source, indent=2) + "\n").encode("utf-8"))
        for folder_name in ("generated-memcache", "setup-logs"):
            folder = local_runtime / folder_name
            if folder.is_dir():
                archive.add(folder, arcname=folder_name, recursive=True)
        if plan_reuse is not None:
            _stage_reuse_group(archive, plan_reuse)

    mkdir_and_extract = (
        f"mkdir -p -- {shlex.quote(remote_dir)} && "
        f"tar -xzf - -C {shlex.quote(remote_dir)}"
    )
    result = subprocess.run(
        on_host(controller_host, "bash", "-c", mkdir_and_extract),
        input=buffer.getvalue(), capture_output=True, timeout=180, check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"同步实验目录到远端控制节点 {controller_host}:{remote_dir} 失败：{detail}")


def launch_remote_controller(
    local_runtime: Path,
    config: dict,
    source: dict,
    plan_reuse: Path | None,
    return_at: datetime | None,
    peer_hosts: dict[str, dict[str, Any]],
    *,
    scope: str = "user",
) -> RemoteController:
    """Stage the prepared runtime and start it on the remote host under systemd."""
    from .run_registry import register

    client = config[client_role(config)]
    controller_host = client["host"]
    home = Path(client["home"])
    run_id = source["runtime_id"]
    remote_dir = str(experiment_directory(config, home, run_id) / "controller")
    unit = f"{_UNIT_PREFIX}{run_id}.service"

    stage_remote_runtime(local_runtime, config, source, plan_reuse, controller_host, remote_dir)

    record = RemoteController(
        host=controller_host,
        unit=unit,
        scope=scope,
        remote_dir=remote_dir,
        peer_hosts=peer_hosts,
    )
    (local_runtime / REMOTE_CONTROLLER_FILE).write_text(
        json.dumps(record.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    (local_runtime / "run-id").write_text(run_id + "\n", encoding="utf-8")
    try:
        register(run_id, local_runtime)
    except OSError:
        pass

    remote_repo = str(home / "ai-infra-dev")
    controller_log = f"{remote_dir}/controller.log"
    run_argv = [
        "python3", "-u", "-EP", "-B", f"{remote_repo}/code/dev",
        "experiment", "run", "--runtime-dir", remote_dir,
    ]
    if return_at is not None:
        run_argv.extend(["--return-at", return_at.isoformat()])

    if scope == "system":
        systemd_prefix = [
            "sudo", "-n", "systemd-run",
            f"--uid={REMOTE_USER}", f"--gid={REMOTE_USER}",
            f"--setenv=HOME={home}",
        ]
        env_setup = ""
    else:
        systemd_prefix = ["systemd-run", "--user"]
        env_setup = f"{_SYSTEMD_USER_ENV}\n"

    # Redirect inside the user process instead of StandardOutput=append:, which SELinux
    # blocks systemd PID 1 from opening under /home on enforcing hosts (status=209/STDOUT).
    # Omit --collect so failed units retain ExecMainStatus / Result for diagnostics.
    systemd_cmd = [
        *systemd_prefix,
        f"--unit={unit}",
        f"--working-directory={remote_repo}",
        f"--setenv={CONTROLLER_HOST_ENV}={controller_host}",
        f"--setenv={PEER_HOSTS_ENV}={json.dumps(peer_hosts, separators=(',', ':'))}",
        "--",
        "/bin/bash", "-c", 'exec >>"$1" 2>&1; shift; exec "$@"', "remote-controller",
        controller_log,
        *run_argv,
    ]
    launch_script = f"set -e\n{env_setup}{shlex.join(systemd_cmd)}"
    result = subprocess.run(
        on_host(controller_host, "bash", "-c", launch_script),
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"在 {controller_host} 启动远端控制器 {unit} 失败：{detail}")
    return record


def remote_controller_state(record: RemoteController) -> tuple[str, dict[str, Any]]:
    """Query the live controller state and return-time metadata on the remote host."""
    script = r'''
import json, os, subprocess, sys
from pathlib import Path

remote_dir = Path(sys.argv[1])
unit = sys.argv[2]
scope = sys.argv[3]
state_path = remote_dir / "return-time.json"
info = {}
if state_path.is_file():
    try:
        info = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}

status = info.get("status")
if status in {"running", "stopping"}:
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if info.get("boot_id") and info["boot_id"] != boot_id:
        status = "interrupted"
    else:
        pid = info.get("pid")
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            start = stat.rsplit(")", 1)[1].split()[19]
        except (OSError, ValueError, IndexError):
            start = None
        if start is None or str(start) != str(info.get("start_time")):
            status = "interrupted"

env = dict(os.environ)
uid = os.getuid()
if scope == "user":
    env["XDG_RUNTIME_DIR"] = f"/run/user/{uid}"
    env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path=/run/user/{uid}/bus"
load_state = ""
unit_active = ""
unit_result = ""
exec_status = None
systemctl_cmd = ["systemctl", *(["--user"] if scope == "user" else []), "show",
                 "-p", "LoadState", "-p", "ActiveState", "-p", "Result", "-p", "ExecMainStatus", unit]
try:
    out = subprocess.check_output(
        systemctl_cmd,
        env=env, text=True, stderr=subprocess.DEVNULL, timeout=5,
    )
    props = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    load_state = props.get("LoadState", "")
    unit_active = props.get("ActiveState", "")
    unit_result = props.get("Result", "")
    if load_state == "loaded" and props.get("ExecMainStatus", "").isdigit():
        exec_status = int(props["ExecMainStatus"])
except (OSError, subprocess.SubprocessError):
    pass

exit_code = info.get("exit_code")
if status is None:
    if unit_active in {"active", "activating"}:
        status = "running"
    else:
        # The controller always writes return-time.json before starting work; if the unit
        # exited without creating it, startup failed (never treat unloaded ExecMainStatus=0 as success).
        status = "failed"
        exit_code = exec_status if exec_status not in (None, 0) else 1
elif status == "finished" and exit_code not in (None, 0):
    status = "failed"
elif exit_code is None and status in {"failed", "interrupted"}:
    exit_code = exec_status if exec_status not in (None, 0) else 1

print(json.dumps({
    "state": status,
    "return_at": info.get("return_at"),
    "exit_code": exit_code,
    "load_state": load_state,
    "unit_active": unit_active,
    "unit_result": unit_result,
}))
'''
    try:
        result = subprocess.run(
            on_host(record.host, "python3", "-c", script, record.remote_dir, record.unit, record.scope),
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=12, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unreachable", {}
    if result.returncode != 0:
        return "unreachable", {}
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
                return str(payload.get("state") or "unknown"), payload
            except ValueError:
                pass
    return "unreachable", {}


def sync_remote_artifacts(local_runtime: Path, *, include_logs: bool = False) -> bool:
    """Mirror remote controller metadata (and optionally logs/archives) back to ``local_runtime``."""
    record = load_remote_controller(local_runtime)
    if record is None:
        return False
    tar_args = [
        "tar", "-C", record.remote_dir,
        "--exclude=./.reuse", "--exclude=.reuse",
        "--exclude=./deployment.yaml", "--exclude=deployment.yaml",
        "--exclude=./runtime.json", "--exclude=runtime.json",
    ]
    if not include_logs:
        tar_args.extend(["--exclude=*.log", "--exclude=aisbench-results.tar.gz"])
    tar_args.extend(["-czf", "-", "."])
    script = f'if [ -d {shlex.quote(record.remote_dir)} ]; then {shlex.join(tar_args)}; else exit 44; fi'
    with tempfile.TemporaryFile() as archive_file:
        try:
            copy = subprocess.run(
                on_host(record.host, "bash", "-c", script),
                stdin=subprocess.DEVNULL, stdout=archive_file, stderr=subprocess.DEVNULL,
                timeout=300 if include_logs else 30, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        if copy.returncode != 0:
            return False
        archive_file.seek(0)
        seen_members: set[str] = set()
        try:
            with tarfile.open(fileobj=archive_file, mode="r:gz") as archive:
                for member in archive.getmembers():
                    if not (member.isfile() or member.isdir() or member.issym()):
                        continue
                    rel = Path(member.name)
                    if rel.is_absolute() or ".." in rel.parts:
                        continue
                    seen_members.add(rel.as_posix())
                    dest = local_runtime / rel
                    if member.isdir():
                        dest.mkdir(parents=True, exist_ok=True)
                    elif member.issym():
                        if Path(member.linkname).is_absolute() or ".." in Path(member.linkname).parts:
                            continue
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if dest.is_symlink() or dest.exists():
                            dest.unlink()
                        dest.symlink_to(member.linkname)
                    else:
                        extracted = archive.extractfile(member)
                        if extracted is None:
                            continue
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                            tmp_path = Path(tmp.name)
                            try:
                                tmp.write(extracted.read())
                            except BaseException:
                                tmp_path.unlink(missing_ok=True)
                                raise
                        tmp_path.replace(dest)
        except (OSError, tarfile.TarError):
            return False
    # Remove stale active markers if the remote controller has already cleared them.
    active_group = local_runtime / ".active-group"
    if active_group.is_symlink() and ".active-group" not in seen_members:
        active_group.unlink(missing_ok=True)
    for stage_marker in local_runtime.glob("*/.active-stage"):
        if stage_marker.relative_to(local_runtime).as_posix() not in seen_members:
            stage_marker.unlink(missing_ok=True)
    return True


def follow_remote_controller(local_runtime: Path, record: RemoteController) -> int:
    """Attach read-only to the remote controller log until exit; Ctrl-C detaches without stopping remote."""
    stop_hint = (
        f"ssh {record.host} 'sudo systemctl stop {record.unit}'"
        if record.scope == "system"
        else f"ssh {record.host} 'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user stop {record.unit}'"
    )
    print(title(f"【run · 远端托管】{record.host} · {record.unit} ({record.scope})"), flush=True)
    print(f"  本地目录：{local_runtime}", flush=True)
    print(f"  远端目录：{record.host}:{record.remote_dir}", flush=True)
    print("  本地仅只读跟随（断电/Ctrl-C 均不中断远端）", flush=True)
    print(f"  查看状态：python3 code/dev experiment status {local_runtime}", flush=True)
    print(f"  调整归还：python3 code/dev experiment return-time {local_runtime} --at <ISO8601>", flush=True)
    print(f"  提前停止：{stop_hint}", flush=True)

    is_active_cmd = "systemctl --user is-active" if record.scope == "user" else "systemctl is-active"
    follow_script = "\n".join([
        "set -u",
        *([_SYSTEMD_USER_ENV] if record.scope == "user" else []),
        'log=$1; unit=$2',
        'for _ in $(seq 1 50); do',
        '  [ -f "$log" ] && break',
        f'  active=$({is_active_cmd} "$unit" 2>/dev/null || true)',
        '  if [ "$active" != "active" ] && [ "$active" != "activating" ]; then break; fi',
        '  sleep 0.2',
        'done',
        'touch "$log"',
        'tail -n +1 -f "$log" &',
        'tail_pid=$!',
        'trap \'kill "$tail_pid" 2>/dev/null || true\' EXIT INT TERM HUP',
        'while true; do',
        f'  active=$({is_active_cmd} "$unit" 2>/dev/null || true)',
        '  if [ "$active" != "active" ] && [ "$active" != "activating" ]; then',
        '    sleep 0.5',
        '    break',
        '  fi',
        '  sleep 1',
        'done',
        'kill "$tail_pid" 2>/dev/null || true',
        'wait "$tail_pid" 2>/dev/null || true',
    ])
    log_path = f"{record.remote_dir}/controller.log"
    process = subprocess.Popen(
        on_host(record.host, "bash", "-c", follow_script, "remote-follow", log_path, record.unit),
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        returncode = process.wait()
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        print(f"\n已断开本地跟随，远端实验仍在运行（{record.unit} @ {record.host}）。", flush=True)
        print(f"查看进度：python3 code/dev experiment status {local_runtime}", flush=True)
        print(f"调整归还：python3 code/dev experiment return-time {local_runtime} --at <ISO8601>", flush=True)
        return 130

    if returncode == 255:
        print(
            f"与远端控制器失联（{record.host}），远端可能已重启或网络中断；"
            f"恢复后可用 experiment status {local_runtime} 检查并按需 --reuse 续跑",
            file=sys.stderr, flush=True,
        )
        return 1

    state, info = remote_controller_state(record)
    if sync_remote_artifacts(local_runtime, include_logs=True) and state in _TERMINAL_STATES:
        (local_runtime / ".remote-synced").write_text(state + "\n", encoding="utf-8")
    exit_code = info.get("exit_code")
    if isinstance(exit_code, int):
        final_code = exit_code
    elif state == "finished":
        final_code = 0
    elif state == "stopped":
        final_code = 124
    else:
        final_code = 1
    if final_code != 0:
        local_log = local_runtime / "controller.log"
        if not local_log.is_file() or local_log.stat().st_size == 0:
            journal_cmd = (
                f"ssh {record.host} 'sudo journalctl -u {record.unit} --no-pager -n 40'"
                if record.scope == "system"
                else f"ssh {record.host} 'XDG_RUNTIME_DIR=/run/user/$(id -u) journalctl --user -u {record.unit} --no-pager -n 40'"
            )
            print(f"远端控制器异常退出（state={state}, exit={final_code}），日志为空；请查看：{journal_cmd}",
                  file=sys.stderr, flush=True)
    return final_code


def forward_return_time(local_runtime: Path, at: datetime | None) -> None:
    """Query or update the live return time on the remote controller host."""
    record = load_remote_controller(local_runtime)
    if record is None:
        raise ValueError(f"{local_runtime} 不是远端托管实验目录")
    command = [
        "python3", "-EP", "-B", "$HOME/ai-infra-dev/code/dev",
        "experiment", "return-time", shlex.quote(record.remote_dir),
    ]
    if at is not None:
        command.extend(["--at", shlex.quote(at.isoformat())])
    shell = f"set -e\n{' '.join(command)}"
    result = subprocess.run(
        on_host(record.host, "bash", "-c", shell),
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise ValueError(detail or f"更新远端归还时间失败（{record.host}）")
    if result.stdout:
        print(result.stdout, end="", flush=True)
    sync_remote_artifacts(local_runtime, include_logs=False)
