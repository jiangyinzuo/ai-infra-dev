"""Resolve service IPs from the Linux interface shared with each container."""

import json
import re
import subprocess
from ipaddress import IPv4Address
from typing import NamedTuple

from .remote_process import on_host
from .topology import backend_roles

_SYSTEM_IP_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
_DATA_INTERFACE = re.compile(r"data0(?:\.[0-9]+)?")
_SOCKET_IFNAMES = ("HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME")
_DISCOVER = """\
mode=$(docker inspect --type container --format '{{.HostConfig.NetworkMode}}' "$1") || exit
if [[ "$mode" != host ]]; then
    printf '%s 的网络模式为 %s，自动发现地址需要 host 网络\\n' "$1" "$mode" >&2
    exit 1
fi
# 地址探测使用宿主机的系统工具和库，避免被登录环境中的自装版本覆盖。
unset LD_LIBRARY_PATH
export PATH="$2${PATH:+:$PATH}"
shift 2
exec ip -j -4 address show "$@" scope global
"""


class ServiceNetwork(NamedTuple):
    address: str
    env: dict[str, str]


def _query_addresses(host: str, container: str, subject: str, *ip_args: str) -> list[dict]:
    command = on_host(host, "bash", "-c", _DISCOVER, "pd-address", container, _SYSTEM_IP_PATH, *ip_args)
    endpoint = f"{host}/{container} {subject}"
    try:
        output = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=15, check=True).stdout
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or f"退出码 {error.returncode}"
        raise ValueError(f"{endpoint} 查询 IPv4 失败：{detail}") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"{endpoint} 查询 IPv4 超时") from error
    try:
        return json.loads(output)
    except json.JSONDecodeError as error:
        raise ValueError(f"{endpoint} 未返回有效的 ip -j 输出") from error


def _ipv4_addresses(interface: dict) -> set[str]:
    return {entry["local"] for entry in interface.get("addr_info", []) if "local" in entry}


def _interface_address(host: str, container: str, interface: str) -> str:
    interfaces = _query_addresses(host, container, f"网卡 {interface}", "dev", interface)
    # iproute2 may leave empty entries for addresses excluded by the scope filter.
    addresses = sorted({address for nic in interfaces for address in _ipv4_addresses(nic)})
    if len(addresses) != 1:
        candidates = ", ".join(addresses) or "无"
        raise ValueError(f"{host}/{container} 网卡 {interface} 需要唯一的全局 IPv4，候选地址：{candidates}。可显式指定 address。")
    return addresses[0]


def _discover_data_interface(host: str, container: str) -> tuple[str, str]:
    interfaces = _query_addresses(host, container, "数据网卡", "up")
    candidates = sorted({
        (nic["ifname"], address)
        for nic in interfaces if _DATA_INTERFACE.fullmatch(nic["ifname"])
        for address in _ipv4_addresses(nic)
    })
    if len(candidates) != 1:
        found = ", ".join(f"{interface}={address}" for interface, address in candidates) or "无"
        raise ValueError(f"{host}/{container} 需要唯一启用且有全局 IPv4 的 data0 或 data0.<VLAN>，"
                         f"候选：{found}。可显式指定 HCCL_SOCKET_IFNAME。")
    return candidates[0]


def service_network(config: dict, role: str, *, preview: bool = False) -> ServiceNetwork:
    node = config[role]
    address = node.get("address")
    env = {}
    if address is None and role == "server":
        address = "127.0.0.1"
    if address is None:
        shared_env = config.get("env", {})
        node_env = node.get("env", {})
        interface = node_env.get("HCCL_SOCKET_IFNAME", shared_env.get("HCCL_SOCKET_IFNAME"))
        if interface is not None and (
            not isinstance(interface, str) or not interface or any(char.isspace() for char in interface)
        ):
            raise ValueError(f"{role} 请设置单一网卡名 HCCL_SOCKET_IFNAME 或显式指定 address")
        if preview:
            return ServiceNetwork(f"<{role} IPv4 on {interface or 'auto-detected data interface'}>", env)
        if interface is None:
            interface, address = _discover_data_interface(node["host"], node["container"])
            env = {name: interface for name in _SOCKET_IFNAMES if name not in node_env and name not in shared_env}
        else:
            address = _interface_address(node["host"], node["container"], interface)
    ip = IPv4Address(address)
    if ip.is_unspecified or ip.is_multicast or (ip.is_loopback and role != "server"):
        requirement = "能绑定具体单播地址" if role == "server" else "可供 P/D 节点互访"
        raise ValueError(f"{role} 的 IPv4 地址 {ip} 必须{requirement}")
    return ServiceNetwork(str(ip), env)


def deployment_networks(config: dict, *, preview: bool = False) -> tuple[ServiceNetwork, ...]:
    roles = backend_roles(config)
    if len(roles) == 1:
        return (service_network(config, roles[0], preview=preview),)
    if config["prefill"]["host"] == config["decode"]["host"]:
        raise ValueError("P 和 D 需要不同的 SSH 别名")
    prefill = service_network(config, "prefill", preview=preview)
    decode = service_network(config, "decode", preview=preview)
    if prefill.address == decode.address:
        raise ValueError(f"P 和 D 的 IPv4 地址相同：{prefill.address}")
    return prefill, decode
