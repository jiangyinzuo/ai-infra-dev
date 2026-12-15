# 通过实测命令学习 Ascend A5（950DT）集群组网

本目录基于双机 Ascend 950DT（`hidevlab-3-51` Prefill 与 `hidevlab-4-52` Decode，驱动 `26.3.0.b070`）的第一手命令输出，按 L1 物理层 → L2 数据链路层 → L3 网络层 → L4 URMA 传输层串联组网知识点。

NPU 参数面网口（`bond0~7`、UB 电口/光口、`udmac*`）位于 NPU 芯片侧，宿主机 Linux 的 `ip addr`、`ethtool`、`ping` 不可见，需通过 `hccn_tool`、`npu-smi`、`ubctl`、`urma_admin` 查询和测试。

## 双机四网平面（2026-12-15 实测状态）

| 网络平面 | 归属侧与接口 | `hidevlab-3-51` | `hidevlab-4-52` | 实测状态 | PD 分离承载流量 |
|---|---|---|---|---|---|
| 管理面 | Host `enp161s0f0`（25G） | `195.161.3.51/18` | `195.161.4.52/18` | 各自可达控制机，两机间网关隔离不通 | SSH 登录运维 |
| Host 数据/控制面 | Host `data0.172@enp42s0f0`（200G） | `172.27.5.151/18` | `172.27.5.152/18` | ICMP 通（~0.38ms），TCP 默认被 `firewalld` `public` zone 拦截 | `/health` 探活、Proxy、DP RPC、MemFabric `tcp://` 建链、NFS |
| 机内参数面 | NPU `UDie 1 p0~p7` + `UDie 0 p0`（400G UB 电口） | 128 位 EID（`udmac0d1e5`） | 128 位 EID（`udmac0d1e5`） | 全 `UP`，同机跨卡 `ub_ping` ~0.31ms | 单机 8 卡 TP/EP、CPU-NPU 通信 |
| 跨机参数面 | NPU `UDie 1 p8~p9`（`bond0~7` UBoE 光口）/ `UDie 0 p1~p8`（UB 光口） | 偶卡 `20.0.244.31~34/24`<br/>奇卡 `20.0.246.31~34/24` | 偶卡 `20.0.244.41~44/24`<br/>奇卡 `20.0.246.41~44/24` | 两机 8 卡 UBoE `p9` 全 `UP`（200G，跨机 `ping` ~0.07–0.17ms）；`p8` 与 UB 光口 `DOWN` | 跨机 KV Cache 传输（MemFabric `uboe:device`）、跨机 HCCL |

## `hccn_tool` 语法与配置流向

A5 采用 `-mode -cmd -i <dev_id> [选项]` 三段式语法，必须显式指定 `-g` / `-s` / `-t`：

```text
hccn_tool -g -<cmd> -i <dev_id> [选项]   # GET：只读查询端口、光功率、LACP、LLDP、路由、统计
hccn_tool -s -<cmd> -i <dev_id> [选项]   # SET：下发配置到 NPU 并同步写入 /etc/hccn.conf
hccn_tool -t -<cmd> -i <dev_id> [选项]   # TEST：从 NPU 发起 ping、traceroute、ub_ping、urma_perftest
```

驱动启动脚本 `/usr/local/Ascend/driver/tools/network.sh` 会在后台执行 `hccn_tool -s -cfg_recovery -i <dev_id>`，把 `/etc/hccn.conf` 中的静态 IP、网关、PFC、QoS 刷入芯片；光模块寄存器读取、误码计数、LLDP/ARP 与 `ping` 则直接访问硬件或固件。日常排查只用 `-g` 及只读 `-t`（`-ping`、`-traceroute`、`-ub_ping`）。

## 目录

1. [01-physical-layer.md](./01-physical-layer.md)：单卡 19 口光电布局、机内 8 卡 `npu-smi` 拓扑与 CPU 亲和、光模块通道拆分与光功率、PHY/RS-FEC 误码
2. [02-data-link-layer.md](./02-data-link-layer.md)：`bond0` 单/双从口速率与巨帧 MTU、802.3ad LACP、LLDP 交换机一分二端口识别、代理 ARP、PFC/DSCP/TC 无损流控链
3. [03-network-layer.md](./03-network-layer.md)：`/etc/hccn.conf` 奇偶卡双平面 IP、NPU 独立路由表、跨机同网段与跨网段 `ping`/`traceroute`、Host `data0.172` 与 `firewalld`
4. [04-transport-rdma-ub.md](./04-transport-rdma-ub.md)：URMA 设备与 128 位 EID 编码、原生 UB `ub_ping`、`SEG/JETTY` 队列资源、UB Credit、UDP `spray`、vLLM PD 分离映射
5. [05-troubleshooting-and-lab.md](./05-troubleshooting-and-lab.md)：双机 PD 分离三阶段排障实录（含光模块未初始化对比）、负载实时观测、ASCII 表格解析与命令速查表
