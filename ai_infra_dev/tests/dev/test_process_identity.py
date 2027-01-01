import json
import os
from pathlib import Path
import subprocess
import sys


def test_service_and_controller_ownership_through_process_exit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from ai_infra_dev.experiment import service_state
    from ai_infra_dev.experiment.orchestration.deadline import controller_state
    from ai_infra_dev.dev.serve import running

    monkeypatch.setattr(service_state, "_STATE_DIR", tmp_path)
    child = r"""
from pathlib import Path
import sys
comm = Path('/proc/self/comm')
comm.write_bytes(b'worker')
start = Path('/proc/self/stat').read_bytes().split()[21]
comm.write_bytes(b'a ) b ) \xff')
print(start.decode('ascii'), flush=True)
sys.stdin.read(1)
"""
    with subprocess.Popen(
        [sys.executable, "-c", child], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as process:
        start = process.stdout.readline().strip()
        assert start.isdecimal()

        def write_records(stamp):
            owner = {"pid": process.pid, "start_time": stamp, "identity": "service"}
            service_state._marker(0).write_text(json.dumps(owner))
            (tmp_path / "return-time.json").write_text(json.dumps({**owner, "status": "running"}))
            return {"pid": process.pid, "identity": stamp}

        stale = write_records(str(int(start) - 1))
        assert not running(stale)
        assert controller_state(tmp_path) == "interrupted"
        assert service_state._owner(0) is None

        live = write_records(start)
        assert running(live)
        assert controller_state(tmp_path) == "running"
        assert service_state._owner(0)["identity"] == "service"

        process.stdin.close()
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
        assert not running(live)
        assert controller_state(tmp_path) == "interrupted"
        assert service_state._owner(0)["start_time"] == start

    assert service_state._owner(0) is None
