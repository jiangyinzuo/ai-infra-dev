import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import shlex
import shutil
import subprocess
import time
import uuid

import pytest


def test_exit_pager_detaches_only_log_transport(monkeypatch, tmp_path):
    dev = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.syspath_prepend(str(dev))
    monkeypatch.syspath_prepend(str(dev.parents[1]))
    monkeypatch.syspath_prepend(str(dev.parents[1] / "ssh"))
    import log_view
    spec = importlib.util.spec_from_file_location("serve_cli", dev / "__main__.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    ssh = tmp_path / "ssh2"
    ssh.write_text(
        "#!"
        + sys.executable
        + '''
import os, shlex, sys, time
from pathlib import Path
words = shlex.split(sys.argv[-1])
if "--print-log" in words[-1]:
    Path(os.environ["QUERY_CAPTURE"]).write_text(words[-1])
    print(os.environ["REMOTE_LOG"])
else:
    print(Path(words[-1]).read_text(), flush=True)
    time.sleep(120)
'''
    )
    ssh.chmod(0o755)
    pager = tmp_path / "less"
    pager.write_text(
        '#!/bin/sh\n[ "$LESSCHARSET" = utf-8 ] || exit 2\n'
        'IFS= read -r line\nprintf "%s" "$line" > "$PAGER_CAPTURE"\n'
    )
    pager.chmod(0o755)
    monkeypatch.setattr(log_view, "SSH_DIR", tmp_path)
    monkeypatch.setattr(log_view, "checked_command", lambda host, command: command)
    monkeypatch.setattr(log_view.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    output = []
    monkeypatch.setattr(
        log_view.sys,
        "stdout",
        type(
            "TTY",
            (),
            {
                "isatty": lambda self: True,
                "write": lambda self, text: output.append(text),
                "flush": lambda self: None,
            },
        )(),
    )
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    monkeypatch.setenv("LESSCHARSET", "ascii")
    monkeypatch.setenv("PAGER_CAPTURE", str(tmp_path / "captured"))
    monkeypatch.setenv("QUERY_CAPTURE", str(tmp_path / "query"))
    log = tmp_path / "service log"
    log.write_text("live service log")
    monkeypatch.setenv("REMOTE_LOG", str(log))
    runtime_dir = "~/some team's runtime"
    recipe = tmp_path / "service recipe.pkl"
    recipe.write_text('''runtime_dir = "~/some team's runtime"
serve: Dynamic = new { `tensor-parallel-size` = 1 }
env: Mapping<String, String> = new {}
''')
    monkeypatch.setattr(cli, "is_wsl", lambda: True)
    monkeypatch.setattr(cli, "checked_command", lambda host, command: command)

    def start(host, command, **kwargs):
        args, _ = cli.parse_args(shlex.split(shlex.split(command)[-1])[3:])
        assert args.config is None and args.rendered_config["runtime_dir"] == runtime_dir
        recipe.unlink()  # Attaching the pager must reuse the recipe sent at launch.
        return 0

    monkeypatch.setattr(cli, "ssh_command", start)
    assert cli.main(["vllm-ascend", "serve", "--config", str(recipe),
                     "--host", "suzhou-one", "--container", "dev1", "--no-hints"]) == 0
    query, _ = cli.parse_args(shlex.split((tmp_path / "query").read_text())[3:])
    assert query.print_log and query.config is None and query.rendered_config["runtime_dir"] == runtime_dir
    assert (tmp_path / "captured").read_text() == "live service log"
    assert " | less -R +F\n" in "".join(output)


@pytest.mark.parametrize("count", [1, 3, 4])
def test_tmux_groups_logs_and_follows_new_lines(monkeypatch, tmp_path, count):
    """单日志、奇数和双卡日志均独立跟随，每窗口最多两个 pane。"""
    tmux = shutil.which("tmux")
    if not tmux or not shutil.which("tail"):
        pytest.skip("requires tmux and tail")
    dev = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(dev))
    monkeypatch.syspath_prepend(str(dev.parents[1] / "ssh"))
    import log_view

    server = "dev-log-test-" + uuid.uuid4().hex
    command = [tmux, "-L", server, "-f", "/dev/null"]
    wrapper = tmp_path / "tmux"
    wrapper.write_text('#!/bin/sh\nexec ' + shlex.join(command) + ' "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("TMUX_PANE", raising=False)
    monkeypatch.setattr(log_view.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(log_view.sys.stdout, "isatty", lambda: True)
    run = subprocess.run

    def inspect_viewer(args, **kwargs):
        if args[1] != "attach-session":
            return run(args, **kwargs)
        session = args[-1]
        result = run(
            [*command, "list-panes", "-s", "-t", session,
             "-F", "#{window_id} #{pane_id} #{pane_title}"],
            capture_output=True, text=True, check=True,
        )
        rows = [line.split() for line in result.stdout.splitlines()]
        assert len(rows) == count
        windows = {window for window, _, _ in rows}
        assert len(windows) == (count + 1) // 2
        assert all(sum(row[0] == window for row in rows) <= 2 for window in windows)
        for _, pane, title in rows:
            path = tmp_path / f"{title} log 'quoted'.txt"
            with path.open("a") as output:
                output.write(f"new-line-{title}\n")
            deadline = time.monotonic() + 3
            while True:
                visible = run(
                    [*command, "capture-pane", "-p", "-t", pane],
                    capture_output=True, text=True, check=True,
                ).stdout
                if f"new-line-{title}" in visible:
                    break
                assert time.monotonic() < deadline, visible
                time.sleep(0.02)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(log_view.subprocess, "run", inspect_viewer)
    logs = []
    for index in range(count):
        name = f"log{index}"
        path = tmp_path / f"{name} log 'quoted'.txt"
        path.write_text("initial-line\n")
        logs.append((name, str(path)))
    try:
        assert log_view.show_logs(logs, "vllm") == 0
    finally:
        run([*command, "kill-server"], stderr=subprocess.DEVNULL, check=False)
