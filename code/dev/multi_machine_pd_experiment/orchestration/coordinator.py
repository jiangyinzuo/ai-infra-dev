"""通过 MindIE Coordinator 向宿主机申请和释放设备租约。"""

import argparse
import base64
import json
import select
import signal
import subprocess
import sys
import time
import zlib
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from remote_process import (
    CLEANUP_FAILED,
    CleanupError,
    hold_until_closed,
    interrupt_on_signal,
    ssh_transport,
)
from ssh_common.config import REMOTE_USER

# EOF 只释放本次租约，由调用方在服务退出后关闭连接。
_LEASE = r'''
import json
import os
import select
import subprocess
import sys
import time

request = json.loads(sys.argv[1])
end = request.pop('end')
status = handle_request({'action': 'status'})
request['coordination_epoch'] = status['coordination_epoch']
devices = request['devices']
result = handle_request({'action': 'submit-acquire-preflight', **request})
task = result.get('task') or result.get('granted_task')
if not task or task['state'] != 'starting' or sorted(task.get('granted_devices') or ()) != devices:
    if task and task['state'] in {'queued', 'granted'}:
        handle_request({'action': 'cancel', 'task_id': task['task_id']})
    print('Lease denied:', result.get('status'), task and task.get('message'), flush=True)
    sys.exit(75)
identity = {'task_id': task['task_id'], 'fence_token': task['fence_token']}
try:
    subprocess.run(['wall', request['message']], check=True, timeout=10)
    active = handle_request({'action': 'activate', **identity, 'pid': os.getpid(),
                             'heartbeat_ttl_seconds': max(1, int(end - time.time()) + 120)})
    if active['status'] != 'active':
        raise RuntimeError(active['status'])
    print('LEASE READY', task['task_id'], devices, flush=True)
    for period in iter(lambda: max(0, min(10, end - time.time())), 0):
        if select.select([0], [], [], period)[0] and not os.read(0, 1):
            break
finally:
    for attempt in range(2):
        released = handle_request({'action': 'release', **identity, 'free_samples': 2,
                                   'interval_seconds': 2, 'completion_confirmed': True})
        print('Lease', task['task_id'], released['status'], flush=True)
        if released['status'] == 'released':
            break
        if not attempt:
            time.sleep(5)
    else:
        sys.exit('Lease release was not confirmed')
'''


def host_authority(coordinator_python: str) -> str:
    source = subprocess.check_output([
        coordinator_python, "-I", "-B", "-c",
        "from mindie_coordinator.host_queue import bundled_host_source; print(bundled_host_source())",
    ])
    program = base64.b64encode(zlib.compress(source + _LEASE.encode())).decode()
    return f"import base64,zlib; exec(zlib.decompress(base64.b64decode({program!r})))"


@contextmanager
def reserve(
    host: str,
    container: str,
    *,
    authority: str,
    task_id: str,
    devices: list[int],
    service_port: int,
    service_ports: list[int],
    end: float,
    log_file: Path,
) -> Iterator[subprocess.Popen[bytes]]:
    request = {
        "task_id": f"{REMOTE_USER}-{task_id}", "agent_id": REMOTE_USER,
        "container_name": container, "devices": devices, "service_ports": service_ports,
        "service_port": service_port, "estimated_duration_seconds": max(1, int(end - time.time())),
        "end": end,
        "message": f"{host} {REMOTE_USER} P/D NPU {devices} until "
                   f"{datetime.fromtimestamp(end).astimezone().isoformat(timespec='minutes')}",
    }
    command = ["python3", "-u", "-c", authority, json.dumps(request)]
    # 租约数据库通过 SSH 别名配置的管理员身份访问。
    transport = ssh_transport(host, command, use_alias_user=True)
    with log_file.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(transport, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                   start_new_session=True)
        assert process.stdin is not None and process.stdout is not None
        admitted = False
        try:
            if not select.select([process.stdout], [], [], 45)[0]:
                raise RuntimeError(f"{host} lease request timed out")
            result = process.stdout.readline().decode().strip()
            print(result or f"{host} lease process exited", flush=True)
            log.write(result + "\n")
            log.flush()
            if not result.startswith("LEASE READY "):
                raise RuntimeError(f"{host} did not grant all requested devices")
            admitted = True
            yield process
        finally:
            try:
                result, _ = process.communicate(timeout=24)
            except subprocess.TimeoutExpired:
                process.kill()
                result, _ = process.communicate()
            evidence = result.decode(errors="replace").strip()
            print(evidence, flush=True)
            log.write(evidence + "\n")
            if admitted and (process.returncode or not evidence.endswith(" released")):
                raise CleanupError(f"Lease release not confirmed on {host}: {log.name}")


def check_leases(leases: Sequence[subprocess.Popen[bytes]]) -> None:
    if any(lease.poll() is not None for lease in leases):
        raise RuntimeError("A device lease ended")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-end", type=float, required=True)
    parser.add_argument("--coordinator-python", required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    authority = host_authority(args.coordinator_python)
    args.output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    try:
        with ExitStack() as stack:
            leases = []
            for role in ("prefill", "decode"):
                node = config[role]
                kv_ports = range(node["kv_port"], node["kv_port"] + node["kv_port_count"])
                ports = [node["port"], node["rpc_port"], *kv_ports]
                if role == "decode":
                    ports.append(config["proxy"]["port"])
                lease = reserve(
                    node["host"], node["container"], authority=authority,
                    task_id=f"pd-{role}-{args.run_id}", devices=node["devices"],
                    service_port=node["port"], service_ports=ports, end=args.window_end,
                    log_file=args.output / f"{role}-lease.log",
                )
                leases.append(stack.enter_context(lease))
            hold_until_closed(args.ready_file, lambda: check_leases(leases))
    except KeyboardInterrupt:
        return 130
    except CleanupError as error:
        print(error, file=sys.stderr)
        return CLEANUP_FAILED
    return 0


if __name__ == "__main__":
    sys.exit(main())
