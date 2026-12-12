# L3 网络层：多平面（Rail）IP 规划、路由与 Host 控制面防火墙

网络层同时涉及两部分：NPU 参数面的多平面三层路由，以及 Host 控制面（`data0.172`）的连通与防火墙策略。

## 核心概念

### 多平面（Rail-Optimized）IP 规划

两台机器的 UBoE 网段按奇偶卡拆成两个子网：

- 偶数卡（NPU 0 / 2 / 4 / 6）：`20.0.244.0/24`（网关 `20.0.244.1`）
- 奇数卡（NPU 1 / 3 / 5 / 7）：`20.0.246.0/24`（网关 `20.0.246.1`）

这是 AI 集群常见的轨道优化（Rail-Optimized）组网：同号平面（同子网）的卡优先在同组 Leaf 交换机内一跳直达，减少跨 Spine 流量。但在 PD 分离场景下，Prefill 的 NPU 0 可能与 Decode 的 NPU 1 互传 KV Cache，属于跨子网通信（`20.0.244.x ↔ 20.0.246.x`），因此网关可达与跨网段三层路由同样必须调通。

### `/etc/hccn.conf` 与策略路由

NPU 侧配置持久化在 `/etc/hccn.conf`。驱动启动脚本 `/usr/local/Ascend/driver/tools/network.sh` 会自动执行：

```bash
nohup "${1}"/driver/tools/hccn_tool -s -cfg_recovery -i ${3} > /dev/null 2>&1 &
```

将静态 IP、掩码、网关、PFC、Priority-TC 和 QoS-DSCP 恢复到每张 NPU。每张 NPU 内部独立维护自己的路由表（`local`、`main`、`default`）和 `ip rule`，与宿主机 Linux 的 `ip route` 互不干扰。

### Host 控制面与管理面

在双机 PD 分离实验中（参见 [network.py](file:///root/ai-infra-dev/code/dev/experiment/network.py#L81-L94)），编排脚本自动发现 `data0.<VLAN>` 网卡（本环境为 200G 的 `data0.172@enp42s0f0`）作为 Host 数据/控制面，承载 `/health` 探活、Proxy 入口、vLLM DP RPC 以及 MemFabric 的 `tcp://` 配置建链。

## `/etc/hccn.conf` 与双机 8 卡 IP 规划

`hidevlab-3-51` 上的完整 `/etc/hccn.conf`：

```ini
address_0=20.0.244.31
netmask_0=255.255.255.0
address_1=20.0.246.31
netmask_1=255.255.255.0
address_2=20.0.244.32
netmask_2=255.255.255.0
address_3=20.0.246.32
netmask_3=255.255.255.0
address_4=20.0.244.33
netmask_4=255.255.255.0
address_5=20.0.246.33
netmask_5=255.255.255.0
address_6=20.0.244.34
netmask_6=255.255.255.0
address_7=20.0.246.34
netmask_7=255.255.255.0
bitmap_0=0,0,0,0,1,0,0,0
prio_tc_0=0,3,3,2,2,1,1,1
qos_dscp_0=4:33
bitmap_1=0,0,0,0,1,0,0,0
prio_tc_1=0,3,3,2,2,1,1,1
qos_dscp_1=4:33
bitmap_2=0,0,0,0,1,0,0,0
gateway_2=20.0.244.1
prio_tc_2=0,3,3,2,2,1,1,1
qos_dscp_2=4:33
bitmap_3=0,0,0,0,1,0,0,0
gateway_3=20.0.246.1
prio_tc_3=0,3,3,2,2,1,1,1
qos_dscp_3=4:33
bitmap_4=0,0,0,0,1,0,0,0
gateway_4=20.0.244.1
prio_tc_4=0,3,3,2,2,1,1,1
qos_dscp_4=4:33
bitmap_5=0,0,0,0,1,0,0,0
gateway_5=20.0.246.1
prio_tc_5=0,3,3,2,2,1,1,1
qos_dscp_5=4:33
bitmap_6=0,0,0,0,1,0,0,0
gateway_6=20.0.244.1
prio_tc_6=0,3,3,2,2,1,1,1
qos_dscp_6=4:33
bitmap_7=0,0,0,0,1,0,0,0
gateway_7=20.0.246.1
prio_tc_7=0,3,3,2,2,1,1,1
qos_dscp_7=4:33
gateway_0=20.0.244.1
gateway_1=20.0.246.1
```

两机 8 卡地址对照：

| NPU | 逻辑网口 | `hidevlab-3-51` IP | `hidevlab-4-52` IP | 网关 |
|---|---|---|---|---|
| 0 | `bond0` | `20.0.244.31/24` | `20.0.244.41/24` | `20.0.244.1` |
| 1 | `bond1` | `20.0.246.31/24` | `20.0.246.41/24` | `20.0.246.1` |
| 2 | `bond2` | `20.0.244.32/24` | `20.0.244.42/24` | `20.0.244.1` |
| 3 | `bond3` | `20.0.246.32/24` | `20.0.246.42/24` | `20.0.246.1` |
| 4 | `bond4` | `20.0.244.33/24` | `20.0.244.43/24` | `20.0.244.1` |
| 5 | `bond5` | `20.0.246.33/24` | `20.0.246.43/24` | `20.0.246.1` |
| 6 | `bond6` | `20.0.244.34/24` | `20.0.244.44/24` | `20.0.244.1` |
| 7 | `bond7` | `20.0.246.34/24` | `20.0.246.44/24` | `20.0.246.1` |

## NPU 侧 IP、路由与策略规则（`-ip` / `-gateway` / `-ip_route` / `-ip_rule`）

在 `hidevlab-3-51` NPU 0 查询：

```bash
hccn_tool -g -ip -i 0 -d bond0
hccn_tool -g -gateway -i 0 -d bond0
hccn_tool -g -cfg_recovery -i 0
hccn_tool -g -ip_route -i 0 -d bond0
hccn_tool -g -ip_rule -i 0 -d bond0
```

```text
ipaddr:20.0.244.31
netmask:255.255.255.0
default gateway:20.0.244.1
config status:SUCCESS

default via 20.0.244.1 dev bond0 linkdown
20.0.244.0/24 dev bond0 proto kernel scope link src 20.0.244.31 linkdown
127.0.0.1 dev lo scope link

+-----+---------+----------+----------+--------+---------+
| NPU | net_dev | priority | selector | action | table   |
+-----+---------+----------+----------+--------+---------+
| 0   | bond0   | 0        | from all | lookup | local   |
| 0   | bond0   | 32766    | from all | lookup | main    |
| 0   | bond0   | 32767    | from all | lookup | default |
+-----+---------+----------+----------+--------+---------+
```

路由条目末尾的 `linkdown` 表示底层 `bond0` 物理链路未 UP，路由尚未激活。

## NPU 侧跨机 Ping 与 Traceroute（`-t -ping` / `-t -traceroute`）

在 `hidevlab-3-51` 上测试（当前基线因 L1 DOWN 超时）：

```bash
# 测本网段网关
hccn_tool -t -ping -i 0 -src_address 20.0.244.31 -dst_address 20.0.244.1

# 同网段跨机 ping（3-51 NPU0 -> 4-52 NPU0）
hccn_tool -t -ping -i 0 -src_address 20.0.244.31 -dst_address 20.0.244.41

# 跨网段跨机 ping（验证 244 <-> 246 三层互通）
hccn_tool -t -ping -i 0 -src_address 20.0.244.31 -dst_address 20.0.246.41

# 不通时定位卡在哪一跳
hccn_tool -t -traceroute -i 0 -d bond0 -sip 20.0.244.31 -dip 20.0.244.41
```

```text
Other_Error: Please collect logs and contact Huawei engineers.
device 0 dev  PING 20.0.244.31 to 20.0.244.1
recv time out seq:0
recv time out seq:1
recv time out seq:2
3 packets transmitted, 0 received, 100.00% packet loss
```

## Host 控制面与防火墙排查（`ip` / `firewalld`）

在 `hidevlab-4-52` 查看宿主机网卡与路由：

```bash
ip -br addr
ip route
```

```text
lo               UNKNOWN        127.0.0.1/8 ::1/128
enp42s0f0        UP             fe80::ad0b:d4a9:141c:8109/64
enp161s0f0       UP             195.161.4.52/18 fe80::d688:66ff:fe7a:6178/64
data0.172@enp42s0f0 UP          172.27.5.152/18 fe80::288d:4642:d537:4fd2/64

default via 195.161.0.1 dev enp161s0f0 proto static metric 100
172.17.0.0/16 dev docker0 proto kernel scope link src 172.17.0.1 linkdown
172.27.0.0/18 dev data0.172 proto kernel scope link src 172.27.5.152 metric 400
192.168.122.0/24 dev virbr0 proto kernel scope link src 192.168.122.1 linkdown
195.161.0.0/18 dev enp161s0f0 proto kernel scope link src 195.161.4.52 metric 100
```

从 `hidevlab-4-52` 访问 `hidevlab-3-51` 时：
- 管理面 `ping 195.161.3.51` 100% 丢包（网关隔离）。
- 数据面 `ping 172.27.5.151` 0% 丢包（~0.38ms），但 `curl --noproxy '*' http://172.27.5.151:18301/health` 立即报 `No route to host`（`ICMP admin-prohibited`）。

查看 `firewalld` 规则（两机一致）：

```bash
firewall-cmd --zone=public --list-all
```

```text
public (active)
  target: default
  icmp-block-inversion: no
  interfaces: data0.172 enp161s0f0 enp42s0f0
  sources:
  services: dhcpv6-client mdns ssh
  ports:
```

`data0.172` 位于 `public` zone，除 `ssh/mdns/dhcpv6-client` 外的所有 TCP 端口均被拒绝。在两机上将 `data0.172` 移入 `trusted` zone 即可放通控制面：

```bash
# 临时放通（重启失效）
firewall-cmd --zone=trusted --change-interface=data0.172

# 永久放通
firewall-cmd --permanent --zone=trusted --change-interface=data0.172 && firewall-cmd --reload
```
