"""Run the two GLM-5.3 P/D groups in the reserved WSL time window."""

import argparse
import base64
import json
import os
import select
import shlex
import signal
import subprocess
import sys
import time
import tomllib
import zlib
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from deploy_pd import (
    CleanupError,
    check_running,
    close_process,
    in_container,
    launch,
    running_services,
    services,
    ssh_arguments,
)
from prepare_glm53_aisbench import INPUT, OUTPUT, SEED

CONFIG = Path(__file__).with_name("glm53-pd.toml")
ARTIFACTS = Path("trace-python-log/glm53-hisparse-pd")
CONCURRENCY = (1, 8, 16, 32, 48, 64)
CANN = r'''
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "/usr/local/Ascend/cann-${CANN_VERSION}/share/info/ascendnpu-ir/bin/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"
exec "$@"
'''

# Run inside the same host authority used by mindie-coordinator. EOF releases
# only our own lease, after the controller has closed the service connections.
LEASE = r'''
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


def make_plan(config, group):
    experiment = group == "experiment"
    revision = config[group]
    tp = config["tensor_parallel_size"]
    dp = config["data_parallel_size"]
    block_size = str(config["block_size"])
    args = [
        *config["args"], "--served-model-name", config["served_model"],
        "--tensor-parallel-size", str(tp), "--data-parallel-size", str(dp),
        "--data-parallel-size-local", str(dp), "--data-parallel-backend", "mp",
        "--prefill-context-parallel-size", "1", "--pipeline-parallel-size", "1",
        "--block-size", block_size, "--cp-kv-cache-interleave-size", block_size,
    ]
    extra = {
        "transfer_backend": "memfabric", "memfabric_transfer_protocol": "device_urma",
        "use_layerwise": False,
        "prefill": {"dp_size": dp, "tp_size": tp}, "decode": {"dp_size": dp, "tp_size": tp},
    }
    launch = {"args": args, "env": config["env"]}
    for role, producer in (("prefill", True), ("decode", False)):
        node = config[role]
        kv_role = "kv_producer" if producer else "kv_consumer"
        transfer = {
            "kv_connector": "MooncakeConnectorV2", "kv_role": kv_role,
            "kv_port": node["kv_port"], "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": extra,
        }
        attention = {"indexer_kv_dtype": "fp8"}
        if experiment and not producer:
            attention["hisparse_config"] = {"eager_host_mirror": True, "device_buffer_size": 4096}
            transfer = {
                "kv_connector": "MultiConnector", "kv_role": kv_role,
                "kv_port": node["kv_port"], "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {"connectors": [
                    {"kv_connector": "HiSparseConnector", "kv_role": kv_role,
                     "kv_connector_extra_config": {"host_pool_gib": config["host_pool_gib"],
                                                   "transfer_backend": "memfabric"}},
                    transfer,
                ]},
            }
        graph = ["--enforce-eager"] if producer else [
            "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        ]
        python = Path(node["home"]) / ARTIFACTS / f"runtime-{revision['commit'][:12]}" / "bin/python"
        launch[role] = {
            "host": node["host"], "container": config["container"],
            "address": node["address"], "port": node["port"], "model": config["model"],
            "command": ["bash", "-c", CANN, "vllm", str(python), "-m", "vllm.entrypoints.cli.main", "serve"],
            "args": [
                "--data-parallel-address", node["address"],
                "--data-parallel-rpc-port", str(node["rpc_port"]),
                "--decode-context-parallel-size", str(tp if experiment and producer else 1),
                "--attention-config", json.dumps(attention), "--kv-transfer-config", json.dumps(transfer),
                *graph,
            ],
        }
    checkout = Path(config["decode"]["home"]) / "vllm-ascend-worktrees" / revision["checkout"]
    launch["proxy"] = {"port": config["proxy_port"], "command": [
        "python3", str(checkout / "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"),
        "--max-retries", "1",
    ]}
    return services(launch)


def host_authority(coordinator_python):
    source = subprocess.check_output([
        coordinator_python, "-I", "-B", "-c",
        "from mindie_coordinator.host_queue import bundled_host_source; print(bundled_host_source())",
    ])
    program = base64.b64encode(zlib.compress(source + LEASE.encode())).decode()
    return f"import base64,zlib; exec(zlib.decompress(base64.b64decode({program!r})))"


@contextmanager
def reserve(service, config, authority, run_id, end, logs):
    devices = list(range(config["tensor_parallel_size"] * config["data_parallel_size"]))
    node = config[service.role]
    ports = [service.port, node["rpc_port"], *range(node["kv_port"], node["kv_port"] + len(devices))]
    if service.role == "decode":
        ports.append(config["proxy_port"])
    request = {
        "task_id": f"jiangyinzuo-glm53-{service.role}-{run_id}", "agent_id": "jiangyinzuo",
        "container_name": service.container, "devices": devices, "service_ports": ports,
        "service_port": service.port, "estimated_duration_seconds": max(1, int(end - time.time())),
        "end": end,
        "message": f"{service.host} jiangyinzuo GLM-5.3 P/D NPU 0-7 until "
                   f"{datetime.fromtimestamp(end).astimezone().isoformat(timespec='minutes')}",
    }
    command = shlex.join(["python3", "-u", "-c", authority, json.dumps(request)])
    transport = ssh_arguments(service.host, command, tty=False)
    # The shared host lease database is writable by the alias's configured admin user.
    transport[-2] = service.host
    transport[1:1] = ["-oBatchMode=yes", "-oConnectTimeout=8", "-oServerAliveInterval=15", "-oServerAliveCountMax=3"]
    with (logs / f"{service.role}-lease.log").open("w") as log:
        process = subprocess.Popen(transport, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                   start_new_session=True)
        assert process.stdin is not None and process.stdout is not None
        admitted = False
        try:
            if not select.select([process.stdout], [], [], 45)[0]:
                raise RuntimeError(f"{service.host} lease request timed out")
            result = process.stdout.readline().decode().strip()
            print(result or f"{service.host} lease process exited", flush=True)
            log.write(result + "\n")
            log.flush()
            if not result.startswith("LEASE READY "):
                raise RuntimeError(f"{service.host} did not grant all requested devices")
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
                raise CleanupError(f"Lease release not confirmed on {service.host}: {log.name}")


def limit(end):
    seconds = int(end - time.time())
    if seconds <= 0:
        raise TimeoutError("The benchmark has reached its stop time")
    return seconds


def bench_command(config, proxy, run_id, group, concurrency):
    root = Path(config["decode"]["home"]) / ARTIFACTS
    inputs = root / "aisbench-inputs"
    precision = concurrency is None
    label = "gpqa" if precision else f"perf-c{concurrency:02}"
    generation = {"seed": SEED, "temperature": 1, "top_p": 0.95, "ignore_eos": False} if precision else {
        "seed": SEED, "ignore_eos": True, "truncate_prompt_tokens": INPUT,
    }
    # This AISBench version counts the initial HTTP request as an attempt.
    command = [
        "env", "ASCEND_RT_VISIBLE_DEVICES=", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
        f"NO_PROXY=localhost,127.0.0.1,{proxy.address}", f"no_proxy=localhost,127.0.0.1,{proxy.address}",
        f"AIS_BENCH_DATASETS_CACHE={inputs}", "ais_bench", "--models", "vllm_api_stream_chat",
        "--datasets", "gpqa_gen_0_shot_cot_chat_prompt" if precision else "glm53_fixed_tokenid",
        "--config-dir", str(inputs / "configs"), "--mode", "all" if precision else "perf",
        "--host-ip", proxy.address, "--host-port", str(proxy.port),
        "--model-name", config["served_model"], "--path", config["model"],
        "--batch-size", str(config["gpqa_concurrency"] if precision else concurrency),
        "--max-out-len", str(65536 if precision else OUTPUT),
        "--generation-kwargs", json.dumps(generation), "--request-rate", "0", "--retry", "1",
        "--work-dir", str(root / "results" / run_id / group / label),
    ]
    command += ["--dump-eval-details"] if precision else ["--num-warmups", "1", "--num-prompts", str(concurrency)]
    return label, command


def run_benchmark(proxy, command, log, end, processes, leases):
    seconds = limit(end)
    wrapped = ["timeout", "--foreground", "--signal=TERM", "--kill-after=5s", str(seconds), *command]
    log.write_text(shlex.join(command) + "\n")
    process = launch(replace(proxy, command=wrapped), log, bind_port=False, stop_at=end)
    try:
        while process.poll() is None:
            check_running(processes, log.parent)
            if any(lease.poll() is not None for lease in leases):
                raise RuntimeError("A device lease ended during benchmarking")
            time.sleep(min(2, limit(end)))
        return process.returncode
    finally:
        close_process(process, "AISBench", log)


def run_group(config, group, run_id, logs, end, leases):
    plan = make_plan(config, group)
    (logs / "launch.json").write_text(json.dumps([
        {"host": s.host, "container": s.container, "command": s.command, "env": s.environment} for s in plan
    ], indent=2) + "\n")
    status = {}
    with running_services(plan, config["startup_timeout"], logs, stop_at=end) as processes:
        for concurrency in (*CONCURRENCY, None):
            label, command = bench_command(config, plan[2], run_id, group, concurrency)
            print(f"{group} {label} started", flush=True)
            status[label] = run_benchmark(plan[2], command, logs / f"{label}.log", end, processes, leases)
            (logs / "benchmark-exits.json").write_text(json.dumps(status, indent=2) + "\n")
            print(f"{group} {label} exit={status[label]}", flush=True)
        for endpoint in plan[:2]:
            with (logs / f"{endpoint.role}-metrics.txt").open("wb") as file:
                subprocess.run(in_container(plan[2], "curl", "--noproxy", "*", "-fsS", "--max-time", "3",
                                            endpoint.url + "/metrics"), stdout=file, timeout=12, check=False)
    return status


def terminate(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--group", choices=("both", "control", "experiment"), default="both")
    parser.add_argument("--window-start", type=datetime.fromisoformat)
    parser.add_argument("--window-end", type=datetime.fromisoformat)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--coordinator-python")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    with args.config.open("rb") as file:
        config = tomllib.load(file)
    groups = ("control", "experiment") if args.group == "both" else (args.group,)
    if args.dry_run:
        for group in groups:
            plan = make_plan(config, group)
            for service in plan:
                print(group, service.role, service.host, shlex.join(service.command))
            for concurrency in (*CONCURRENCY, None):
                label, command = bench_command(config, plan[2], "dry-run", group, concurrency)
                print(group, label, shlex.join(command))
        return 0
    if not all((args.window_start, args.window_end, args.output, args.coordinator_python)):
        parser.error("Provide the reservation start/end, output directory and coordinator Python")
    start, end = args.window_start.timestamp(), args.window_end.timestamp()
    if not start <= time.time() < end - 90:
        parser.error("Current WSL time is outside the reservation or cleanup interval")
    deadline = end - 90
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGALRM, terminate)
    signal.setitimer(signal.ITIMER_REAL, limit(deadline))
    logs = args.output.resolve()
    logs.mkdir(parents=True)
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    (logs / "run-id").write_text(run_id + "\n")
    (logs / "config.toml").write_bytes(args.config.read_bytes())
    plan = make_plan(config, groups[0])
    authority = host_authority(args.coordinator_python)
    failures = False
    try:
        with ExitStack() as stack:
            leases = [stack.enter_context(reserve(s, config, authority, run_id, end, logs)) for s in plan[:2]]
            for index, group in enumerate(groups):
                group_end = (time.time() + deadline) / 2 if index == 0 and len(groups) == 2 else deadline
                directory = logs / group
                directory.mkdir()
                try:
                    result = run_group(config, group, run_id, directory, group_end, leases)
                    failures |= any(result.values())
                except CleanupError:
                    raise
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    failures = True
                    (directory / "error.txt").write_text(str(error) + "\n")
                    print(f"{group} {error}", file=sys.stderr, flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        remote = Path(config["decode"]["home"]) / ARTIFACTS / "results"
        if any((logs / group / "perf-c01.log").is_file() for group in groups):
            with (logs / "aisbench-results.tar.gz").open("wb") as archive:
                copy = subprocess.run(in_container(plan[2], "tar", "-C", str(remote), "-czf", "-", run_id),
                                      stdout=archive, timeout=240, check=False)
            if copy.returncode:
                print(f"AISBench archive incomplete. Originals: {remote / run_id}", file=sys.stderr)
                failures = True
    return int(failures)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
