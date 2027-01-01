"""Tests for bmc and proxy-test subcommands."""

import base64

import pytest

from ai_infra_dev.cli import build_parser, main as cli_main
from ai_infra_dev.common.remote import SCRIPTS_DIR
from ai_infra_dev.ops import bmc, proxy_test


def test_bmc_resolve_target_and_ssh_probe(tmp_path, monkeypatch):
    monkeypatch.delenv("BMC_PASSWORD", raising=False)
    config = tmp_path / "config"
    config.write_text(
        "\n".join(
            [
                "Host srv-1",
                "    HostName 10.0.0.1",
                "    BMCHost bmc-srv-1",
                "Host bmc-srv-1",
                "    HostName 10.0.1.1",
                "    User Admin2",
                '    Password "s#cret"',
                "Host plain-1",
                "    HostName 10.0.0.2",
            ]
        ),
        encoding="utf-8",
    )
    assert bmc.resolve_target("srv-1", None, None, config) == (
        "10.0.1.1",
        "Admin2",
        "s#cret",
        "srv-1",
    )
    assert bmc.resolve_target("bmc-srv-1", "Override", None, config) == (
        "10.0.1.1",
        "Override",
        "s#cret",
        None,
    )
    assert bmc.resolve_target("10.0.9.9", None, "pw", config) == (
        "10.0.9.9",
        bmc.DEFAULT_USER,
        "pw",
        None,
    )
    with pytest.raises(RuntimeError, match="no BMCHost"):
        bmc.resolve_target("plain-1", None, "pw", config)

    default_cmd = bmc._ssh_probe_command("srv-1", "uptime", None)
    assert default_cmd[0] == str(SCRIPTS_DIR / "ssh2")
    assert default_cmd[-1] == "uptime"
    assert bmc._ssh_probe_command("srv-1", "uptime", "/usr/bin/ssh") == [
        "/usr/bin/ssh",
        "srv-1",
        "uptime",
    ]

    parsed = build_parser().parse_args(["bmc", "srv-1", "status"])
    assert parsed.command == "bmc"
    assert parsed.bmc_action == "status"


def test_bmc_client_uses_httpx_auth_retry_and_endpoints(tmp_path):
    import httpx

    attempts = {"power": 0}
    seen_auth = set()

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.add(request.headers.get("Authorization"))
        if request.url.path == "/redfish/v1/Systems/1":
            return httpx.Response(
                200,
                json={
                    "PowerState": "On",
                    "Status": {"Health": "OK", "Oem": {"Huawei": {"Severity": "Informational"}}},
                    "Oem": {"Huawei": {"PostState": "FinishedPost"}},
                },
            )
        if request.url.path == "/redfish/v1/Chassis/1/Power":
            attempts["power"] += 1
            if attempts["power"] == 1:
                raise httpx.ReadTimeout("transient")
            return httpx.Response(200, json={"PowerControl": [{"PowerConsumedWatts": 420}]})
        if request.url.path == "/redfish/v1/Systems/1/Actions/ComputerSystem.Reset":
            return httpx.Response(200, json={"Reset": "ok"})
        if request.url.path == "/redfish/v1/Managers/1/DiagnosticService/Actions/DiagnosticService.CaptureScreenShot":
            return httpx.Response(200, json={})
        if request.url.path == "/redfish/v1/Managers/1/Actions/Oem/Huawei/Manager.GeneralDownload":
            return httpx.Response(200, content=b"\xff\xd8JPEG")
        return httpx.Response(404, text="not found")

    client = bmc.BMCClient(
        "10.0.1.1",
        "Admin",
        "pw#1",
        transport=httpx.MockTransport(handler),
    )
    try:
        assert client._client.trust_env is False
        summary = client.system_summary()
        assert summary["PowerState"] == "On"
        assert summary["PowerConsumedWatts"] == 420
        assert attempts["power"] == 2
        assert client.reset("PowerCycle") == {"Reset": "ok"}
        shot = tmp_path / "screen.jpeg"
        assert client.capture_screenshot(shot, wait_seconds=0) == 6
        assert shot.read_bytes() == b"\xff\xd8JPEG"
        with pytest.raises(RuntimeError, match="HTTP 404"):
            client.get_json("/redfish/v1/missing")
    finally:
        client.close()
    assert seen_auth == {
        "Basic " + base64.b64encode(b"Admin:pw#1").decode("ascii")
    }


def test_proxy_test_reuses_http_proxy_parser_and_remote_dispatch(monkeypatch):
    parsed = proxy_test.parse_proxy("http://u:p%231@[::1]:8888")
    assert parsed.host == "::1"
    assert parsed.port == 8888
    assert parsed.authorization == base64.b64encode(b"u:p#1").decode("ascii")

    with pytest.raises(ValueError, match="有效的 HTTP URL"):
        proxy_test.parse_proxy("https://proxy:8080")

    calls = []
    monkeypatch.setenv("DEVTOOLS_HTTP_PROXY", "http://secret:pw@proxy:8080")
    monkeypatch.setattr(
        proxy_test,
        "run_remote_cli",
        lambda host, args: calls.append((host, args)) or 0,
    )
    assert (
        cli_main(
            [
                "proxy-test",
                "--host",
                "suzhou-1",
                "--target",
                "github.com:443",
                "--timeout",
                "3",
            ]
        )
        == 0
    )
    # Must NOT forward DEVTOOLS_HTTP_PROXY in remote argv; ssh2 injects it via env.
    assert calls == [
        ("suzhou-1", ["proxy-test", "--target", "github.com:443", "--timeout", "3.0"])
    ]
