import json
import subprocess
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("mode", "addresses", "error", "system_ip"), [
    ("host", ["192.0.2.21"], None, True),
    ("host", ["192.0.2.21"], None, False),
    ("host", [], "候选地址：无", True),
    ("host", ["192.0.2.21", "192.0.2.22"], "候选地址：192.0.2.21, 192.0.2.22", True),
    ("bridge", ["192.0.2.21"], "网络模式为 bridge", True),
])
def test_discover_service_address_from_the_selected_host_interface(tmp_path, monkeypatch, mode, addresses, error, system_ip):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment import network

    monkeypatch.setattr(network, "on_host", lambda _host, *command: command)
    docker = tmp_path / "docker"
    docker.write_text(f"#!/bin/sh\n[ \"$6\" = test-container ] || exit 3\necho {mode}\n")
    docker.chmod(0o755)
    system_bin = tmp_path / "usr" / "sbin"
    system_bin.mkdir(parents=True)
    monkeypatch.setattr(network, "_SYSTEM_IP_PATH", str(system_bin))
    ip = tmp_path / "ip"
    if system_ip:
        ip.write_text('#!/bin/sh\necho "ip: libbpf.so.0 not found" >&2\nexit 127\n')
        ip.chmod(0o755)
        ip = system_bin / "ip"
    response = json.dumps([{"addr_info": [{}, *({"local": address} for address in addresses)]}])
    ip.write_text(
        '#!/bin/sh\n[ "${LD_LIBRARY_PATH+x}" != x ] || exit 5\n'
        "[ \"$*\" = '-j -4 address show dev data0.172 scope global' ] || exit 4\n"
        f"printf '%s\\n' '{response}'\n"
    )
    ip.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path / "custom-libs"))
    config = {
        "env": {"HCCL_SOCKET_IFNAME": "unused"},
        "decode": {"host": "site-node", "container": "test-container", "env": {"HCCL_SOCKET_IFNAME": "data0.172"}},
    }
    if error is None:
        assert network.service_network(config, "decode").address == "192.0.2.21"
    else:
        with pytest.raises(ValueError, match=error):
            network.service_network(config, "decode")


@pytest.mark.parametrize(("candidates", "expected", "error"), [
    ([("data0.172", "192.0.2.21")], "data0.172", None),
    ([("data0", "192.0.2.21")], "data0", None),
    ([], None, "候选：无"),
    ([("data0.172", "192.0.2.21"), ("data0.3001", "192.0.2.22")], None,
     "data0.172=192.0.2.21, data0.3001=192.0.2.22"),
    ([("data0.172", "192.0.2.21"), ("data0.172", "192.0.2.22")], None,
     "data0.172=192.0.2.21, data0.172=192.0.2.22"),
])
def test_discover_unconfigured_data_interface(monkeypatch, candidates, expected, error):
    monkeypatch.syspath_prepend(str(DEV))
    from experiment import network

    def query(command, **kwargs):
        assert command[-3:] == ("test-container", network._SYSTEM_IP_PATH, "up")
        addresses = {"enp161s0f0": [{"local": "198.51.100.21"}], "data0.10": []}
        for name, address in candidates:
            addresses.setdefault(name, []).append({"local": address})
        output = [{"ifname": name, "addr_info": entries} for name, entries in addresses.items()]
        return subprocess.CompletedProcess(command, 0, json.dumps(output), "")

    monkeypatch.setattr(network, "on_host", lambda _host, *command: command)
    monkeypatch.setattr(network.subprocess, "run", query)
    config = {
        "env": {"GLOO_SOCKET_IFNAME": "control0"},
        "decode": {"host": "site-node", "container": "test-container"},
    }
    if error is not None:
        with pytest.raises(ValueError) as failure:
            network.service_network(config, "decode")
        assert error in str(failure.value)
    else:
        binding = network.service_network(config, "decode")
        assert binding.address == "192.0.2.21"
        assert binding.env == {"HCCL_SOCKET_IFNAME": expected, "TP_SOCKET_IFNAME": expected}
