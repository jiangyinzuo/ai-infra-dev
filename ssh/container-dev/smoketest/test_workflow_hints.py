from pathlib import Path
import shlex
from types import SimpleNamespace

from container_cli import build_parser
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


def test_dev_hints_only_for_containers_and_use_created_name(monkeypatch, capsys):
    monkeypatch.setattr(hints, "is_wsl", lambda: True)
    dev = Path(__file__).resolve().parents[3] / "code/dev"
    hints.show(
        build_parser().parse_args(["models", "discovery", "--host", "suzhou-one"])
    )
    assert f"python3 {dev}" not in capsys.readouterr().err
    created = build_parser().parse_args(["containers", "create", "--host", "suzhou-one"])
    created.created_container = "my-container"
    hints.show(created)
    output = capsys.readouterr().err
    sync = f"python3 {dev} repo-update vllm-ascend-worktree --host suzhou-one"
    assert f"{sync} --worktree '<NAME>'\n" in output
    assert f"python3 {dev} vllm-ascend install --host suzhou-one" in output
    assert f"python3 {dev} vllm-ascend install --compile-ops" in output
    config = dev / "configs/vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl"
    assert f"python3 {dev} vllm-ascend serve --config {config} --host suzhou-one" in output
    assert f"python3 {dev} vllm-ascend serve stop" in output
    assert f"python3 {dev} vllm-dev install" in output
    assert " vllm install" not in output
    assert " vllm serve" not in output
    assert "--container my-container" in output
    assert "<CONTAINER>" not in output
    assert (
        "docker exec -e DEVTOOLS_HTTP_PROXY= -e http_proxy -e https_proxy"
        + " -e all_proxy= -e HTTP_PROXY -e HTTPS_PROXY -e ALL_PROXY="
        + " -it my-container bash"
    ) in output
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
    delete_output = capsys.readouterr().err
    assert "--container deleted-container" not in delete_output
    assert (
        "docker exec -e DEVTOOLS_HTTP_PROXY= -e http_proxy -e https_proxy"
        + " -e all_proxy= -e HTTP_PROXY -e HTTPS_PROXY -e ALL_PROXY="
        + " -it <container> bash"
    ) in delete_output


def test_dev_serve_hints_preserve_explicit_resource(monkeypatch, capsys):
    monkeypatch.setattr(hints, "is_wsl", lambda: False)
    dev = Path(__file__).resolve().parents[3] / "code/dev"
    for resource in ("vllm", "vllm-ascend"):
        hints.show_dev(SimpleNamespace(resource=resource, host="localhost"))
        output = capsys.readouterr().err
        default_name = "deepseek-v3.2-hisparse.pkl" if resource == "vllm" else "glm53-w4a4c8-mxfp4-tp8.pkl"
        config = dev / "configs" / resource / "single" / default_name
        assert f"python3 {dev} {resource} serve --config {config}" in output
        assert f"python3 {dev} {resource} serve stop" in output
        other = "vllm-ascend" if resource == "vllm" else "vllm"
        assert f"python3 {dev} {other} serve" not in output
        assert f"python3 {dev} {resource} install" in output
        assert f"python3 {dev} {other} install" not in output
        assert ("--compile-ops" in output) == (resource == "vllm-ascend")
        assert f"python3 {dev} {resource} serve status" in output
        assert "--host" not in output
        assert "--container" not in output


def test_serve_followups_preserve_config_path(monkeypatch, capsys):
    monkeypatch.setattr(hints, "is_wsl", lambda: True)
    config = Path("my team's recipes/tiny model.pkl")
    hints.show_dev(SimpleNamespace(resource="vllm-ascend", host="suzhou-one", container="dev1", config=config))
    serve_commands = []
    for line in capsys.readouterr().err.splitlines():
        if "python3 " not in line:
            continue
        command = shlex.split(line[line.index("python3 "):])
        if "serve" in command:
            serve_commands.append(command[command.index("serve") + 1:])
        else:
            assert "--config" not in command
    target = ["--config", str(config), "--host", "suzhou-one", "--container", "dev1"]
    assert serve_commands == [target, ["status", *target], ["show-log", *target], ["stop", *target]]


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
