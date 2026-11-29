from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cli import build_parser
from workflow import hints


def test_host_reused_in_valid_followup_commands(monkeypatch):
    monkeypatch.setattr(hints, "is_wsl", lambda: True)
    args = build_parser().parse_args(["binaries", "sync", "--host", "suzhou-one"])
    for _, command in hints.suggestions(args):
        parsed = build_parser().parse_args(command)
        if command[:2] == ["binaries", "download"]:
            assert parsed.host is None
        else:
            assert parsed.host in ("suzhou-one", ["suzhou-one"])


def test_json_and_disabled_hints_emit_nothing(capsys):
    hints.show(SimpleNamespace(json=True))
    hints.show(SimpleNamespace(no_hints=True))
    assert capsys.readouterr() == ("", "")


def test_server_does_not_suggest_wsl_only_fetch(monkeypatch):
    monkeypatch.setattr(hints, "is_wsl", lambda: False)
    args = build_parser().parse_args(["models", "discovery"])
    commands = [command for _, command in hints.suggestions(args)]
    assert ["models", "discovery"] in commands
    assert not any(command[:2] == ["models", "fetch"] for command in commands)


def test_internet_access_host_suggestions_skip_sync(monkeypatch):
    monkeypatch.setattr(hints, "is_wsl", lambda: True)
    args = build_parser().parse_args(["binaries", "download", "--host", "hidevlab-1"])
    commands = [command for _, command in hints.suggestions(args)]
    assert ["binaries", "download", "--host", "hidevlab-1"] in commands
    assert ["binaries", "extract", "--host", "hidevlab-1"] in commands
    assert not any(command[:2] == ["binaries", "sync"] for command in commands)
    assert ["sync-all", "--host", "hidevlab-1"] in commands


def test_dev_hints_only_for_containers_and_use_created_name(monkeypatch, capsys):
    monkeypatch.setattr(hints, "is_wsl", lambda: True)
    dev = Path(__file__).resolve().parents[3] / "code/dev"
    hints.show(
        build_parser().parse_args(["models", "discovery", "--host", "suzhou-one"])
    )
    assert f"python3 {dev}" not in capsys.readouterr().err
    hints.show(
        build_parser().parse_args(
            ["containers", "create", "--host", "suzhou-one", "--name", "my-container"]
        )
    )
    output = capsys.readouterr().err
    assert f"python3 {dev} vllm-ascend install --host suzhou-one" in output
    assert f"python3 {dev} vllm-ascend install --compile-ops" in output
    assert f"python3 {dev} vllm-ascend serve --script qwen3.5-0.8b.py" in output
    assert f"python3 {dev} vllm-ascend serve stop" in output
    assert f"python3 {dev} vllm-dev install" in output
    assert " vllm install" not in output
    assert " vllm serve" not in output
    assert "--container my-container" in output
    assert "<CONTAINER>" not in output
    hints.show(
        build_parser().parse_args(
            [
                "containers",
                "delete",
                "--host",
                "suzhou-one",
                "--name",
                "deleted-container",
            ]
        )
    )
    assert "--container deleted-container" not in capsys.readouterr().err


def test_dev_serve_hints_preserve_explicit_resource(monkeypatch, capsys):
    monkeypatch.setattr(hints, "is_wsl", lambda: False)
    dev = Path(__file__).resolve().parents[3] / "code/dev"
    for resource in ("vllm", "vllm-ascend"):
        hints.show_dev(SimpleNamespace(resource=resource, host="localhost"))
        output = capsys.readouterr().err
        assert f"python3 {dev} {resource} serve --script qwen3.5-0.8b.py" in output
        assert f"python3 {dev} {resource} serve stop" in output
        other = "vllm-ascend" if resource == "vllm" else "vllm"
        assert f"python3 {dev} {other} serve" not in output
        assert f"python3 {dev} {resource} install" in output
        assert f"python3 {dev} {other} install" not in output
        assert ("--compile-ops" in output) == (resource == "vllm-ascend")
        assert f"python3 {dev} {resource} serve status" in output
        assert "--host" not in output
        assert "--container" not in output


def test_ssh_workflow_always_uses_ascend_dev_hints(monkeypatch, capsys):
    monkeypatch.setattr(hints, "is_wsl", lambda: False)
    args = build_parser().parse_args(["containers", "ls"])
    args.resource = "vllm"
    hints.show(args)
    output = capsys.readouterr().err
    assert "vLLM Ascend Dev" in output
    assert " vllm-ascend install" in output
    assert " vllm-ascend serve status" in output
    assert "vLLM GPU Dev" not in output
    assert " vllm install" not in output
    assert " vllm serve" not in output
