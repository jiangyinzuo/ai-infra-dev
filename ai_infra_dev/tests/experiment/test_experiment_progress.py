"""Offline coordination tests. Peers rendezvous instead of relying on wall-clock speed."""

import io
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2]


@pytest.fixture
def parallel(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import parallel
    return parallel


_RENDEZVOUS = """
import sys, time
from pathlib import Path
root, role = Path(sys.argv[1]), sys.argv[2]
if role == "coordinator":
    assert all((root / (name + ".done")).is_file() for name in ("prefill", "decode"))
else:
    other = "prefill" if role == "decode" else "decode"
    (root / role).touch()
    deadline = time.monotonic() + 4
    while not (root / other).exists():
        assert time.monotonic() < deadline, "No concurrent peer"
        time.sleep(0.02)
    (root / (role + ".done")).touch()
print(role + " private stdout", flush=True)
print(role + " private stderr", file=sys.stderr)
"""


def test_containers_start_together_after_host_checks(parallel, monkeypatch, tmp_path, capsys):
    import json

    monkeypatch.syspath_prepend(str(DEV.parents[1] / "ssh"))
    from ai_infra_dev.experiment.orchestration import host_prepare

    config = {role: dict(host=role, container="box", image="test:image") for role in ("prefill", "decode")}

    def ansible(command, log, **kwargs):
        assert not any((tmp_path / role).exists() for role in config)
        plans = Path(json.loads(command[-1])["pd_plan_directory"])
        for role in config:
            (plans / f"{role}.json").write_text('{"action":"create","pull_min_free_bytes":123}')
        return 0

    def transport(host, *args):
        assert json.loads(args[-1])["image_pull_min_free_bytes"] == 123
        return [sys.executable, "-c", _RENDEZVOUS, str(tmp_path), host]

    monkeypatch.setattr(host_prepare.shutil, "which", lambda _: "ansible-double")
    monkeypatch.setattr(host_prepare, "_run_logged", ansible)
    monkeypatch.setattr(host_prepare, "on_host", transport)
    host_prepare.prepare_hosts(config, tmp_path)
    output = capsys.readouterr().out
    assert "private" not in output and "\x1b" not in output
    for role in config:
        log = tmp_path / f"{role}-container-prepare.log"
        assert str(log) in output and f"{role} 容器准备通过" in output
        assert log.read_text() == f"{role} private stdout\n{role} private stderr\n"


@pytest.mark.parametrize("prepare", [True, False])
def test_runtime_waits_for_both_backends_before_coordinator(parallel, tmp_path, monkeypatch, prepare):
    monkeypatch.syspath_prepend(str(DEV / "experiment/vllm-ascend"))
    import deploy

    nodes = [deploy.Service(role, host, "c", "127.0.0.1", 1234, [], {}, tmp_path,
                            coordinator=name if role == "proxy" else None, preflight=(name,))
             for role, name, host in (("prefill", "prefill", "p"), ("decode", "decode", "d"),
                                      ("proxy", "coordinator", "d"))]

    def transport(host, box, *args):
        return [sys.executable, "-c", _RENDEZVOUS, str(tmp_path), args[-1].split()[-1]]

    monkeypatch.setattr(deploy, "in_container", transport)
    deploy._preflight(nodes, tmp_path, prepare=prepare)
    suffix = "prepare" if prepare else "preflight"
    for node in nodes:
        assert (tmp_path / f"{node.name}-{suffix}.log").read_text().splitlines() == [
            f"{node.name} private stdout", f"{node.name} private stderr",
        ]


def test_only_failed_tail_is_printed(parallel, tmp_path, capsys):
    log = tmp_path / "prefill.log"
    commands = [
        parallel.Command("prefill", "p", log, [sys.executable, "-c",
                          "for i in range(100): print('detail-%02d' % i)\nraise SystemExit(17)"]),
        parallel.Command("decode", "d", tmp_path / "decode.log", ["echo", "other node details"]),
    ]
    with pytest.raises(RuntimeError, match="prefill 容器准备失败（17）"):
        parallel.run_commands("容器准备", commands)
    output = capsys.readouterr().out
    assert "other node details" not in output and str(log) in output
    assert [line for line in output.splitlines() if line.startswith("detail-")] == log.read_text().splitlines()[-30:]
    assert len(log.read_text().splitlines()) == 100


def test_timeout_reaps_command(parallel, tmp_path, capsys):
    command = parallel.Command("server", "s", tmp_path / "server.log", ["sh", "-c", "echo waiting; exec sleep 10"])
    with pytest.raises(TimeoutError, match="server 预检超时"):
        parallel.run_commands("预检", [command], timeout=0.2)
    assert "waiting" in capsys.readouterr().out


@pytest.mark.parametrize(("height", "visible"), [(60, 25), (32, 11), (24, 7), (11, 1), (5, 0)])
def test_rich_displays_each_log_in_its_own_window(parallel, monkeypatch, tmp_path, height, visible):
    pytest.importorskip("rich")
    terminal = io.StringIO()
    monkeypatch.setattr(terminal, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", terminal)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("LINES", str(height))
    p, d = tmp_path / "p.log", tmp_path / "d.log"
    p.write_text("previous run\n")
    start = p.stat().st_size
    with p.open("a") as output:
        output.writelines(f"P-line-{i}\n" for i in range(40))
    d.write_text("D-only-line\n")
    monkeypatch.setenv("COLUMNS", str(max(120, len(str(p.absolute())) + 8)))
    view = parallel.LogWindows("容器准备", [("prefill", "host-p", p), ("decode", "host-d", d)])
    view.display.auto_refresh = False
    with view:
        view.start("prefill", start_byte=start)
        view.start("decode")
        terminal.seek(0)
        terminal.truncate()
        view.display.refresh()
        frame = terminal.getvalue()
        view.finish("prefill")
        view.finish("decode")
    assert "host-p" in frame and "host-d" in frame and "容器准备" in frame
    assert str(p.absolute()) in frame and str(d.absolute()) in frame
    assert "previous run" not in frame
    assert frame.count("P-line-") == visible
    if visible:
        assert frame.index("host-p") < frame.index("P-line-39") < frame.index("host-d") < frame.index("D-only-line")
    else:
        assert "D-only-line" not in frame


def test_plain_fallback_if_rich_unavailable(parallel, tmp_path, monkeypatch):
    terminal = io.StringIO()
    monkeypatch.setattr(terminal, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", terminal)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setitem(sys.modules, "rich.live", None)
    with parallel.LogWindows("准备", [("server", "host", tmp_path / "server.log")]) as view:
        view.start("server")
        view.finish("server")
    assert "server 准备通过" in terminal.getvalue() and "\x1b" not in terminal.getvalue()
