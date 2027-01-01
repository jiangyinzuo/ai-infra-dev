import argparse
import json
import select
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

DEV = Path(__file__).resolve().parents[2]


def _at(seconds):
    return datetime.fromtimestamp(seconds, UTC)


@pytest.fixture
def deadlines(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import deadline

    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(deadline, "time", SimpleNamespace(time=lambda: clock.now))
    return deadline, clock, tmp_path


def test_extend_then_shorten_running_experiment(deadlines, capsys):
    deadline, clock, directory = deadlines
    current = deadline.ReturnDeadline(directory, _at(1400))
    deadline.return_time(directory, _at(1700))
    clock.now = 1041  # The original cutoff was 1040.
    current.check()
    assert "归还时间已更新" in capsys.readouterr().out

    deadline.return_time(directory, _at(1500))
    clock.now = 1139
    current.check()
    clock.now = 1140  # The new cutoff is 1140, before the extended one at 1340.
    with pytest.raises(deadline.ReturnTimeReached):
        current.check()
    with pytest.raises(ValueError, match="不能修改"):
        deadline.return_time(directory, _at(1700))
    current.finish()
    state = json.loads((directory / "return-time.json").read_text())
    assert state["status"] == "stopped"
    assert state["return_at"] == _at(1500).isoformat()


def test_first_deadline_can_be_set_online_and_applies_immediately(deadlines):
    deadline, clock, directory = deadlines
    current = deadline.ReturnDeadline(directory, None)
    with pytest.raises(ValueError, match="必须在将来"):
        deadline.return_time(directory, _at(clock.now))
    from ai_infra_dev.experiment import cli

    parser = argparse.ArgumentParser()
    cli.add_arguments(parser)
    args = parser.parse_args(["return-time", str(directory), "--at", _at(clock.now + 10).isoformat()])
    assert cli.execute(args, parser) == 0
    with pytest.raises(deadline.ReturnTimeReached):
        current.check()


def test_expired_deadline_cannot_be_extended_before_next_check(deadlines):
    deadline, clock, directory = deadlines
    deadline.ReturnDeadline(directory, _at(1400))
    clock.now = 1040
    with pytest.raises(ValueError, match="不能修改"):
        deadline.return_time(directory, _at(1700))


def test_legacy_run_and_naive_timestamp_are_reported(deadlines):
    deadline, _, directory = deadlines
    with pytest.raises(ValueError, match="须用新版 run 启动"):
        deadline.return_time(directory, _at(1700))
    with pytest.raises(argparse.ArgumentTypeError, match="带时区"):
        deadline.parse_return_at("2026-12-06T18:00:00")


def test_deadline_releases_running_child(deadlines, monkeypatch):
    deadline, clock, directory = deadlines
    from ai_infra_dev.experiment import remote_process

    current = deadline.ReturnDeadline(directory, _at(1400))
    real_popen = subprocess.Popen
    started = []

    def popen(*args, **kwargs):
        child = real_popen(*args, stdout=subprocess.PIPE, **kwargs)
        started.append(child)
        assert child.stdout is not None
        with child.stdout:
            if not select.select([child.stdout], [], [], 3)[0] or child.stdout.readline() != b"ready\n":
                child.terminate()
                child.wait(timeout=3)
                pytest.fail("child did not install its shutdown handler")
        return child

    def check():
        if started:
            clock.now = 1040
        current.check()

    monkeypatch.setattr(remote_process.subprocess, "Popen", popen)
    child_script = """\
import signal
import sys
signal.signal(signal.SIGTERM, lambda *_: sys.exit(130))
print('ready', flush=True)
while True:
    signal.pause()
"""
    with pytest.raises(deadline.ReturnTimeReached):
        remote_process.run_script([sys.executable, "-c", child_script], active=(), check=check)
    assert len(started) == 1 and started[0].returncode == 130
