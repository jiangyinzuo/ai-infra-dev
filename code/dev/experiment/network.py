"""Resolve service IPs from the Linux interface shared with each container."""

import json
import subprocess
from ipaddress import IPv4Address

from .remote_process import on_host
from .topology import backend_roles

_SYSTEM_IP_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
_DISCOVER = """\
mode=$(docker inspect --type container --format '{{.HostConfig.NetworkMode}}' "$1") || exit
if [[ "$mode" != host ]]; then
    printf '%s 的网络模式为 %s，自动发现地址需要 host 网络\\n' "$1" "$mode" >&2
    exit 1
fi
# 地址探测使用宿主机的系统工具和库，避免被登录环境中的自装版本覆盖。
unset LD_LIBRARY_PATH
export PATH="$3${PATH:+:$PATH}"
exec ip -j -4 address show dev "$2" scope global
"""


def _interface_address(host: str, container: str, interface: str) -> str:
    command = on_host(host, "bash", "-c", _DISCOVER, "pd-address", container, interface, _SYSTEM_IP_PATH)
    endpoint = f"{host}/{container} 网卡 {interface}"
    try:
        output = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=15, check=True).stdout
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or f"退出码 {error.returncode}"
        raise ValueError(f"{endpoint} 查询 IPv4 失败：{detail}") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"{endpoint} 查询 IPv4 超时") from error
    try:
        interfaces = json.loads(output)
    except json.JSONDecodeError as error:
        raise ValueError(f"{endpoint} 未返回有效的 ip -j 输出") from error
    # iproute2 may leave empty entries for addresses excluded by the scope filter.
    addresses = sorted({entry["local"] for nic in interfaces for entry in nic.get("addr_info", []) if "local" in entry})
    if len(addresses) != 1:
        candidates = ", ".join(addresses) or "无"
        raise ValueError(f"{endpoint} 需要唯一的全局 IPv4，候选地址：{candidates}。可显式指定 address。")
    return addresses[0]


def service_address(config: dict, role: str, *, preview: bool = False) -> str:
    node = config[role]
    address = node.get("address")
    if address is None and role == "server":
        address = "127.0.0.1"
    if address is None:
        interface = node.get("env", {}).get("HCCL_SOCKET_IFNAME", config.get("env", {}).get("HCCL_SOCKET_IFNAME"))
        if not isinstance(interface, str) or not interface or any(char.isspace() for char in interface):
            raise ValueError(f"{role} 请设置单一网卡名 HCCL_SOCKET_IFNAME 或显式指定 address")
        if preview:
            return f"<{role} IPv4 on {interface}>"
        address = _interface_address(node["host"], node["container"], interface)
    ip = IPv4Address(address)
    if ip.is_unspecified or ip.is_multicast or (ip.is_loopback and role != "server"):
        requirement = "能绑定具体单播地址" if role == "server" else "可供 P/D 节点互访"
        raise ValueError(f"{role} 的 IPv4 地址 {ip} 必须{requirement}")
    return str(ip)


def deployment_addresses(config: dict, *, preview: bool = False) -> tuple[str, ...]:
    roles = backend_roles(config)
    if len(roles) == 1:
        return (service_address(config, roles[0], preview=preview),)
    if config["prefill"]["host"] == config["decode"]["host"]:
        raise ValueError("P 和 D 需要不同的 SSH 别名")
    prefill = service_address(config, "prefill", preview=preview)
    decode = service_address(config, "decode", preview=preview)
    if prefill == decode:
        raise ValueError(f"P 和 D 的 IPv4 地址相同：{prefill}")
    return prefill, decode
