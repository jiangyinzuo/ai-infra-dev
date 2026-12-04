import json
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("mode", "addresses", "error"), [
    ("host", ["192.0.2.21"], None),
    ("host", [], "候选地址：无"),
    ("host", ["192.0.2.21", "192.0.2.22"], "候选地址：192.0.2.21, 192.0.2.22"),
    ("bridge", ["192.0.2.21"], "网络模式为 bridge"),
])
def test_discover_service_address_from_the_selected_host_interface(tmp_path, monkeypatch, mode, addresses, error):
    monkeypatch.syspath_prepend(str(DEV))
    from multi_machine_pd_experiment import network

    monkeypatch.setattr(network, "on_host", lambda _host, *command: command)
    docker = tmp_path / "docker"
    docker.write_text(f"#!/bin/sh\n[ \"$6\" = test-container ] || exit 3\necho {mode}\n")
    docker.chmod(0o755)
    ip = tmp_path / "ip"
    response = json.dumps([{"addr_info": [{}, *({"local": address} for address in addresses)]}])
    ip.write_text(
        "#!/bin/sh\n[ \"$*\" = '-j -4 address show dev data0.172 scope global' ] || exit 4\n"
        f"printf '%s\\n' '{response}'\n"
    )
    ip.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    config = {
        "env": {"HCCL_SOCKET_IFNAME": "unused"},
        "decode": {"host": "site-node", "container": "test-container", "env": {"HCCL_SOCKET_IFNAME": "data0.172"}},
    }
    if error is None:
        assert network.service_address(config, "decode") == "192.0.2.21"
    else:
        with pytest.raises(ValueError, match=error):
            network.service_address(config, "decode")
