部署双机PD分离需要的网络：
- TCP/IP网络
- ETH Optical参数面

# 查看Linux选择哪块接口

在两台宿主机上执行了 ip route get，看发往对端 IP 的路由选了哪个网卡和源地址。

```bash
# 在 172.27.5.151 那台机器上
ip -4 route get 172.27.5.152

# 在 172.27.5.152 那台机器上
ip -4 route get 172.27.5.151
```
当时的输出分别是：

```
172.27.5.152 dev data0.172 src 172.27.5.151 ...
172.27.5.151 dev data0.172 src 172.27.5.152 ...
```

# 双机 P/D 的 firewalld 排查和放行

本例使用 `data0.172` 上的两个 IPv4 地址。容器使用 host 网络，防火墙命令在**宿主机**执行。分别打开两个 Bash 终端，在各自终端设置下面的变量。换实验时按运行目录下的 `deployment.yaml` 和实际监听端口调整。

| 宿主机 | 本机地址 | 接收对端连接的 TCP 端口 |
| --- | --- | --- |
| P · `hidevlab-3-51` | `172.27.5.151` | `18301` vLLM、`36001` Mooncake、`9024` MemFabric |
| D · `hidevlab-4-52` | `172.27.5.152` | `18302` vLLM，供 P 反向检查 |

```bash
# P 宿主机，在仓库根目录用 scripts/ssh2 jiangyinzuo@hidevlab-3-51 登录
local_ip=172.27.5.151
peer_ip=172.27.5.152
local_api=18301
peer_api=18302
ports=(18301 36001 9024)
```

```bash
# D 宿主机，在仓库根目录用 scripts/ssh2 jiangyinzuo@hidevlab-4-52 登录
local_ip=172.27.5.152
peer_ip=172.27.5.151
local_api=18302
peer_api=18301
ports=(18302)
```

两个终端都执行以下设置。先确认 `zone` 输出为本例的 `public`，再使用 `pair` 限定来源和目的地址。只需要永久放行时，可直接跳到下方的[永久放行](#永久放行双机之间的所有-tcp-端口)。

```bash
zone=$(sudo firewall-cmd --get-zone-of-interface=data0.172)
echo "${zone:?}"
pair="rule family=\"ipv4\" source address=\"${peer_ip:?}/32\" destination address=\"${local_ip:?}/32\""
```

## 定位阻塞位置

两端各执行一次。确认路由的 `dev` 和 `src`，检查服务是否监听实验 IP，再比较本机和跨机的 HTTP 状态码。将 `container` 换成本次实验的容器名。

```bash
container=jiangyinzuo-bindfs-a5-oe-261214-r306-06e388-v1
ip route get "$peer_ip"
docker inspect --format '{{.HostConfig.NetworkMode}}' "$container"
sudo ss -lntp | grep -E ':(18300|18301|18302|36001|9024)[[:space:]]'
docker exec "$container" curl --noproxy '*' -sS --max-time 2 -o /dev/null \
  -w 'local  HTTP %{http_code}\n' "http://$local_ip:$local_api/health"
docker exec "$container" curl --noproxy '*' -sS --max-time 2 -o /dev/null \
  -w 'peer   HTTP %{http_code}\n' "http://$peer_ip:$peer_api/health"
```

本机 200、跨机 000 表示跨机请求没收到 HTTP 响应。检查**接收端**接口所属的区域、当前规则、永久配置与实际生效的 nftables 规则。这里两端的区域都是 `public`。

```bash
systemctl is-active firewalld
systemctl is-enabled firewalld
sudo firewall-cmd --get-active-zones
sudo firewall-cmd --zone="${zone:?}" --list-all
sudo firewall-cmd --permanent --zone="$zone" --list-all
sudo nft list chain inet firewalld filter_INPUT_ZONES
sudo nft list chain inet firewalld "filter_IN_${zone}"
sudo nft list chain inet firewalld "filter_IN_${zone}_allow"
```

<details>
<summary>连接立即失败时，区分路由错误和对端拒绝</summary>

在发起连接的容器里读取 Linux 返回的 ICMP 错误。下面只连接对端的 vLLM 端口。

```bash
docker exec -i "$container" python3 - "$peer_ip" "$peer_api" <<'PY'
import socket
import struct
import sys

with socket.socket() as sock:
    sock.settimeout(2)
    recverr = getattr(socket, "IP_RECVERR", 11)
    sock.setsockopt(socket.IPPROTO_IP, recverr, 1)
    try:
        sock.connect((sys.argv[1], int(sys.argv[2])))
        print("TCP connected")
    except OSError as exc:
        print(exc)
        sock.setblocking(False)
        try:
            _, messages, _, _ = sock.recvmsg(1, 256, socket.MSG_ERRQUEUE)
        except BlockingIOError:
            messages = []
        for level, kind, data in messages:
            if (level, kind) == (socket.IPPROTO_IP, recverr) and len(data) >= 24:
                _, origin, typ, code = struct.unpack_from("=IBBB", data)
                if origin == 2:
                    print("ICMP", typ, code, "from", socket.inet_ntoa(data[20:24]))
PY
```

这次两端路由正确，均收到对端发回的 `ICMP 3 13`（管理策略禁止通信）。`data0.172` 进入 `public` 区域，允许列表里只有 TCP 22，随后命中 `reject with icmpx admin-prohibited`。单看 ping 或 `No route to host` 无法确定原因。

</details>

## 临时放行本次实验的端口

先查看两端已有的规则，记下本次新增的端口，方便提前撤销。然后在两端分别添加运行时规则。每条自添加起一小时后自动失效，重启或重新加载防火墙也会清除这些临时规则。仅排查就绪问题时，在 P 上设 `ports=(18301)` 即可验证 D 到 P 的探测。

```bash
sudo firewall-cmd --zone="${zone:?}" --list-rich-rules
for port in "${ports[@]}"; do
    rule="${pair:?} port port=\"$port\" protocol=\"tcp\" accept"
    sudo firewall-cmd --zone="${zone:?}" --add-rich-rule="$rule" --timeout=3600
    sudo firewall-cmd --zone="$zone" --query-rich-rule="$rule"
done
```

放行后重复两端的 `curl`，预期均为 200。正在等待的脚本会自动重试。在 D 上检查 coordinator 注册情况，`p_instances_num` 和 `d_instances_num` 应各为 1。此处从 D 本机访问 `18300`，无需为此向外放行。

```bash
docker exec "$container" curl --noproxy '*' -fsS --max-time 3 \
  http://172.27.5.152:18300/v1/models
```

## 复查 KV 传输

本次 P 的 `kv_port` 配置为 `36000`，Mooncake 实际监听 `36001`，MemFabric 的 AccLink 监听 `9024`。两者可能随运行变化。可在控制端的实验组目录中查日志。

```bash
grep -nE 'listening on tcp|Acc listener|Handshake|link (CONNECTING|EXCHANGING)|POST /v1/' \
  prefill.log decode.log mindie-motor-coord.log | tail -n 30
```

实际推理期间在 D 宿主机确认到 P 的连接。

```bash
ss -nt dst 172.27.5.151 | grep -E ':(36001|9024)[[:space:]]'
```

如果 P 返回 200、两条 TCP 连接都达到 `ESTAB`，但 coordinator 的生成请求仍然超时，回到控制端实验组目录核对双方的传输日志。

```bash
grep -nE 'HcommChannelGetStatus wait TIMEOUT|hybm_transport_connect failed|No transport connected' \
  prefill.log decode.log
```

本次两端在等待 Hcomm 通道约 100 秒后都报 `hybm_transport_connect failed: -7`。已确认的 TCP 握手只覆盖上述端口。此时应继续检查 MemFabric 的 `DEVICE_URMA` 建链，不能据此判定扩大 TCP 放行范围就能恢复推理。

## 永久放行双机之间的所有 TCP 端口

在两台宿主机分别使用上面设置的 `zone` 和 `pair`。这会让对端访问本机实验 IP 上现在和以后监听的所有 TCP 服务，包括与实验无关的服务。规则只匹配这一对 IPv4 地址，UDP 和其他来源的策略保持原样。[firewalld rich rule 语法](https://firewalld.org/documentation/man-pages/firewalld.richlanguage.html)

两端各执行一次。先检查是否已有相同的规则，记下新增前的状态。查询返回 `no` 时退出码为 1，表示该规则尚未添加。

```bash
all_tcp="${pair:?} protocol value=\"tcp\" accept"
sudo firewall-cmd --zone="${zone:?}" --query-rich-rule="$all_tcp"
sudo firewall-cmd --permanent --zone="$zone" --query-rich-rule="$all_tcp"
```

对返回 `no` 的配置分别执行对应的添加命令。运行时规则立即生效，永久配置在重启后保留。两者分别写入即可，运行中的实验无需执行 `--reload`。再次查询，两条都应返回 `yes`。[firewall-cmd 运行时、永久配置和超时选项](https://firewalld.org/documentation/man-pages/firewall-cmd.html)

```bash
sudo firewall-cmd --zone="${zone:?}" --add-rich-rule="${all_tcp:?}"
sudo firewall-cmd --permanent --zone="$zone" --add-rich-rule="$all_tcp"
sudo firewall-cmd --zone="$zone" --query-rich-rule="$all_tcp"
sudo firewall-cmd --permanent --zone="$zone" --query-rich-rule="$all_tcp"
```

## 撤销

只删除本次新增的规则。提前撤销临时放行时，在各自终端把 `ports` 限定到本次新增且仍有效的端口。

```bash
for port in "${ports[@]}"; do
    rule="${pair:?} port port=\"$port\" protocol=\"tcp\" accept"
    sudo firewall-cmd --zone="${zone:?}" --remove-rich-rule="$rule"
done
```

如果还添加了全部 TCP 端口的规则，在两端分别撤销相应的运行时和永久配置。全端口规则与临时的单端口规则彼此独立。

```bash
sudo firewall-cmd --zone="${zone:?}" --remove-rich-rule="${all_tcp:?}"
sudo firewall-cmd --permanent --zone="$zone" --remove-rich-rule="$all_tcp"
sudo firewall-cmd --zone="$zone" --list-rich-rules
sudo firewall-cmd --permanent --zone="$zone" --list-rich-rules
```
