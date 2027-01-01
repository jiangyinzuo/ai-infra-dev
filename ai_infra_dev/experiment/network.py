"""Resolve service IPs from the Linux interface shared with each container."""

import json
import re
import subprocess
from ipaddress import IPv4Address
from typing import NamedTuple

from .parallel import parallel_map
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
exec ip -j -4 "$@"
"""


class ServiceNetwork(NamedTuple):
    address: str
    env: dict[str, str]


def _query_host(host: str, subject: str, *args: str) -> str:
    command = on_host(host, *args)
    endpoint = f"{host} {subject}"
    try:
        return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=15, check=True).stdout
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or f"退出码 {error.returncode}"
        raise ValueError(f"{endpoint} 查询 IPv4 失败：{detail}") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"{endpoint} 查询 IPv4 超时") from error


def _query_ip(host: str, container: str, subject: str, *args: str) -> list[dict]:
    endpoint = f"{host}/{container} {subject}"
    output = _query_host(host, f"{container} {subject}", "bash", "-c", _DISCOVER, "pd-address",
                         container, _SYSTEM_IP_PATH, *args)
    try:
        entries = json.loads(output)
    except json.JSONDecodeError as error:
        raise ValueError(f"{endpoint} 未返回有效的 ip -j 输出") from error
    if isinstance(entries, list):
        return [entry for entry in entries if isinstance(entry, dict)]
    raise ValueError(f"{endpoint} 的 ip -j 输出应为列表")


def _ipv4_addresses(interface: dict) -> set[str]:
    entries = interface.get("addr_info")
    if not isinstance(entries, list):
        return set()
    return {
        entry["local"]
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("local"), str)
    }


def _interface_address(host: str, container: str, interface: str) -> str:
    interfaces = _query_ip(host, container, f"网卡 {interface}", "address", "show", "dev", interface, "scope", "global")
    # iproute2 may leave empty entries for addresses excluded by the scope filter.
    addresses = sorted({address for nic in interfaces for address in _ipv4_addresses(nic)})
    if len(addresses) != 1:
        candidates = ", ".join(addresses) or "无"
        raise ValueError(f"{host}/{container} 网卡 {interface} 需要唯一的全局 IPv4，候选地址：{candidates}。可显式指定 address。")
    return addresses[0]


def _discover_data_interface(host: str, container: str) -> tuple[str, str] | None:
    interfaces = _query_ip(host, container, "数据网卡", "address", "show", "up", "scope", "global")
    candidates = set()
    for nic in interfaces:
        name = nic.get("ifname")
        if not isinstance(name, str) or not _DATA_INTERFACE.fullmatch(name):
            continue
        candidates.update((name, address) for address in _ipv4_addresses(nic))
    candidates = sorted(candidates)
    if len(candidates) > 1:
        found = ", ".join(f"{interface}={address}" for interface, address in candidates)
        raise ValueError(f"{host}/{container} 有多个 data0 或 data0.<VLAN> IPv4 候选：{found}。"
                         "请显式指定 HCCL_SOCKET_IFNAME 或 address。")
    return candidates[0] if candidates else None


def _preferred_network(config: dict, role: str, *, preview: bool) -> ServiceNetwork | None:
    node = config[role]
    address = node.get("address")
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
            return ServiceNetwork(f"<{role} IPv4 on {interface or 'auto-detected data interface'}>", {})
        if interface is None:
            detected = _discover_data_interface(node["host"], node["container"])
            return _automatic_network(config, role, *detected) if detected else None
        address = _interface_address(node["host"], node["container"], interface)
    return ServiceNetwork(_validate_address(role, address), {})


def _validate_address(role: str, address: str) -> str:
    ip = IPv4Address(address)
    if ip.is_unspecified or ip.is_multicast or (ip.is_loopback and role != "server"):
        requirement = "能绑定具体单播地址" if role == "server" else "可供 P/D 节点互访"
        raise ValueError(f"{role} 的 IPv4 地址 {ip} 必须{requirement}")
    return str(ip)


def _automatic_network(config: dict, role: str, interface: str, address: str) -> ServiceNetwork:
    shared_env, node_env = config.get("env", {}), config[role].get("env", {})
    env = {name: interface for name in _SOCKET_IFNAMES if name not in node_env and name not in shared_env}
    return ServiceNetwork(_validate_address(role, address), env)


def _route_network(config: dict, role: str, target: str) -> ServiceNetwork:
    node = config[role]
    routes = _query_ip(node["host"], node["container"], f"到 {target} 的路由", "route", "get", target)
    if len(routes) == 1:
        route = routes[0]
        if route.get("dev") and route["dev"] != "lo" and route.get("prefsrc"):
            return _automatic_network(config, role, route["dev"], route["prefsrc"])
    raise ValueError(f"{node['host']}/{node['container']} 到 {target} 的路由未返回可用的出口网卡和源 IPv4。"
                     "请显式指定 HCCL_SOCKET_IFNAME 或 address。")


def _ssh_address(host: str) -> str:
    # 对端 SSH 别名可能只在控制机上存在。第三个字段是 SSH 服务端实际接受连接的地址。
    connection = _query_host(host, "SSH 登录地址", "printenv", "SSH_CONNECTION")
    try:
        _, _, address, _ = connection.split()
        return str(IPv4Address(address))
    except ValueError as error:
        raise ValueError(f"{host} 未返回 IPv4 SSH 登录地址。请显式指定 HCCL_SOCKET_IFNAME 或 address。") from error


def _pair_routes(
    config: dict, prefill: ServiceNetwork | None, decode: ServiceNetwork | None,
) -> tuple[ServiceNetwork, ServiceNetwork]:
    # 两端都没有专用 data0 时，先用 D 的登录地址，再让 D 查询到 P 实际源地址的路由。
    if prefill is None:
        target = decode.address if decode is not None else _ssh_address(config["decode"]["host"])
        prefill = _route_network(config, "prefill", target)
    if decode is None:
        decode = _route_network(config, "decode", prefill.address)
    return prefill, decode


def service_network(config: dict, role: str, *, preview: bool = False) -> ServiceNetwork:
    if network := _preferred_network(config, role, preview=preview):
        return network
    peer_role = "decode" if role == "prefill" else "prefill"
    if peer_role not in config:
        raise ValueError(f"{role} 的 data0/data0.<VLAN> IPv4 候选：无，且未指定对端。"
                         "请显式指定 HCCL_SOCKET_IFNAME 或 address。")
    peer = _preferred_network(config, peer_role, preview=False)
    if role == "prefill":
        return _pair_routes(config, None, peer)[0]
    return _pair_routes(config, peer, None)[1]


def deployment_networks(config: dict, *, preview: bool = False) -> tuple[ServiceNetwork, ...]:
    roles = backend_roles(config)
    if len(roles) == 1:
        return (service_network(config, roles[0], preview=preview),)
    if config["prefill"]["host"] == config["decode"]["host"]:
        raise ValueError("P 和 D 需要不同的 SSH 别名")
    prefill, decode = parallel_map(lambda role: _preferred_network(config, role, preview=preview), roles)
    prefill, decode = _pair_routes(config, prefill, decode)
    if prefill.address == decode.address:
        raise ValueError(f"P 和 D 的 IPv4 地址相同：{prefill.address}")
    return prefill, decode
