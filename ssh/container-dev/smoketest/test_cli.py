from argparse import Namespace
import json
import subprocess
from types import SimpleNamespace

import pytest

import container_cli as cli
from workflow import checkhealth, hints


@pytest.mark.parametrize("diagnostic", ["远程仓库 commit 不一致\n请先更新仓库\n", None])
def test_subprocess_failure_reports_diagnostic_not_shell_payload(
    monkeypatch, capsys, diagnostic
):
    def fail(args):
        raise subprocess.CalledProcessError(
            2, ["/path/ssh2", "private-shell-payload"], stderr=diagnostic
        )

    monkeypatch.setattr(
        cli, "build_parser", lambda: Namespace(parse_args=lambda: Namespace(handler=fail))
    )
    assert cli.main() == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "private-shell-payload" not in captured.err
    if diagnostic:
        assert captured.err == diagnostic
    else:
        assert "ssh2" in captured.err and "2" in captured.err


def test_help_on_empty_parser_behavior(capsys):
    for command in ([], ["binaries", "sync"]):
        with pytest.raises(SystemExit) as error:
            cli.build_parser().parse_args(command)
        assert error.value.code == 0
        assert capsys.readouterr().out.startswith("usage:")

    args = cli.build_parser().parse_args(["checkhealth"])
    assert args.command == "checkhealth"
    assert capsys.readouterr().out == ""


def test_host_reused_in_valid_followup_commands(monkeypatch):
    monkeypatch.setattr(hints, "is_wsl", lambda: True)
    args = cli.build_parser().parse_args(["binaries", "sync", "--host", "suzhou-one"])
    for _, command in hints.suggestions(args):
        parsed = cli.build_parser().parse_args(command)
        if command[:2] == ["binaries", "download"]:
            assert parsed.host is None
        else:
            assert parsed.host in ("suzhou-one", ["suzhou-one"])


def test_json_and_disabled_hints_emit_nothing(capsys):
    hints.show(SimpleNamespace(json=True))
    hints.show(SimpleNamespace(no_hints=True))
    assert capsys.readouterr() == ("", "")


def test_plugin_summary_missing_and_empty_directories(tmp_path):
    lock = tmp_path / ".config/nvim/lazy-lock.json"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"one": {}, "two": {}, "wezterm.nvim": {}}))
    for name in [".local/share/nvim/lazy/lazy.nvim", "plugged/one"]:
        path = tmp_path / name
        path.mkdir(parents=True)
        (path / "entry").touch()
    (tmp_path / "plugged/two").mkdir()
    text, ok = checkhealth.plugins(tmp_path)
    assert not ok and text.startswith("2/3 ")
    (tmp_path / "plugged/two/entry").touch()
    assert checkhealth.plugins(tmp_path)[1]


def test_git_tracked_changes_are_reported(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Smoke",
            "-c",
            "user.email=smoke@example.test",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "initial",
        ],
        check=True,
    )
    text, ok = checkhealth.repository(tmp_path)
    assert ok and "干净" in text
    path = tmp_path / "tracked"
    path.write_text("data")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tracked"], check=True)
    text, ok = checkhealth.repository(tmp_path)
    assert ok and "有已跟踪改动" in text
