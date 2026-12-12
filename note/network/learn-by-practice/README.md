# 通过 `hccn_tool` 学习 Ascend A5（950DT）AI 集群组网

本目录基于双机 Ascend 950DT（A5）PD 分离实验环境（`hidevlab-3-51` 与 `hidevlab-4-52`）的实测输出，按 **L1 物理层 → L2 数据链路层 → L3 网络层 → L4 传输与 RDMA/URMA** 梳理组网概念与对应的 `hccn_tool`、`npu-smi`、`ubctl`、`urma_admin` 及 Linux 网络命令。

NPU 参数面网口（如 `bond0` `20.0.244.31`、UB 光/电口、UDMA 设备）位于 NPU 芯片侧，宿主机 Linux 的 `ip addr`、`ethtool`、`ping` 看不到也无法管理，需要通过 `hccn_tool` 观测和操作。

## 实验基线环境

所有命令输出采自 2026-12-12。采集时跨机 UBoE 与 UB 光口均处于 `DOWN` 状态，可作为后续链路打通前后的对比基线。

| 项目 | `hidevlab-3-51`（Prefill） | `hidevlab-4-52`（Decode） |
|---|---|---|
| Product / Chip | Ascend 950DT（`IT23HMDB_D52`） | Ascend 950DT（`IT23HMDB_D52`） |
| 驱动版本 / OS | `26.3.0.b070` / openEuler 24.03 (aarch64) | `26.3.0.b070` / openEuler 24.03 (aarch64) |
| 超节点信息（`spod-info`） | `Super Pod ID: 0`, `Size: 768`, `Server Index: 50` | `Super Pod ID: 0`, `Size: 768`, `Server Index: 51` |
| 管理面（`enp161s0f0`, 25G） | `195.161.3.51/18` | `195.161.4.52/18` |
| Host 数据/控制面（`data0.172`, 200G） | `172.27.5.151/18` | `172.27.5.152/18` |
| NPU UBoE 偶数卡（NPU 0/2/4/6） | `20.0.244.31 ~ .34/24`（gw `20.0.244.1`） | `20.0.244.41 ~ .44/24`（gw `20.0.244.1`） |
| NPU UBoE 奇数卡（NPU 1/3/5/7） | `20.0.246.31 ~ .34/24`（gw `20.0.246.1`） | `20.0.246.41 ~ .44/24`（gw `20.0.246.1`） |

## 四网分离架构

在双机 PD 分离场景（vLLM-Ascend + MooncakeConnectorV2 + MemFabric）下，两台服务器之间存在四个独立的网络平面：

```mermaid
flowchart LR
  subgraph Host351["hidevlab-3-51 (Prefill)"]
    M351["enp161s0f0 25G<br/>195.161.3.51"]
    H351["data0.172 200G<br/>172.27.5.151"]
    NPU351["8x NPU 950DT<br/>UDie1 p0-p7 电口 400G UB<br/>UDie1 p8-p9 光口 2x200G UBoE<br/>UDie0 p1-p8 光口 8x400G UB"]
  end

  subgraph Host452["hidevlab-4-52 (Decode + Proxy)"]
    M452["enp161s0f0 25G<br/>195.161.4.52"]
    H452["data0.172 200G<br/>172.27.5.152"]
    NPU452["8x NPU 950DT<br/>UDie1 p0-p7 电口 400G UB<br/>UDie1 p8-p9 光口 2x200G UBoE<br/>UDie0 p1-p8 光口 8x400G UB"]
  end

  M351 <-->|"管理面: SSH / 运维<br/>当前网关隔离不通"| M452
  H351 <-->|"Host 控制与数据面: HTTP /health, Proxy,<br/>DP RPC, MemFabric TCP 建链, NFS"| H452
  NPU351 <-->|"跨机参数面 (UBoE): 20.0.244.x / 20.0.246.x<br/>跨机 KV Transfer (MemFabric) / HCCL"| NPU452
  NPU351 -.->|"跨机超节点参数面 (UB 光口)<br/>当前光模块未插 (module absent)"| NPU452
```

| 平面 | 所属侧 | 物理介质与带宽 | 实测状态 | 承载流量（以 PD 分离为例） |
|---|---|---|---|---|
| 管理面 | Host Linux (`enp161s0f0`) | 25G 光口以太网 | 各自可达控制机，两机间 ping 不通 | SSH 登录、运维管理 |
| Host 数据/控制面 | Host Linux (`data0.172@enp42s0f0`) | 200G 光口（VLAN `data0.172`） | ICMP 通（~0.36ms），TCP 被 `firewalld` `public` zone 拦截 | vLLM `/health`、API `/v1/chat/completions`、Proxy 转发、DP RPC、MemFabric `tcp://` 建链 |
| 机内参数面 | NPU 侧（`UDie 1 p0~p7`, `UDie 0 p0`） | 400G UB 电口（`Electrical`） | 全 `UP`，同机跨卡 `ub_ping` ~0.31ms | 单机内 TP/EP 集合通信、CPU-NPU 通信、机内 KV 传输 |
| 跨机参数面 | NPU 侧（`UDie 1 p8~p9` UBoE / `UDie 0 p1~p8` UB） | 2×200G ETH 光口 / 8×400G UB 光口 | 全 `DOWN`（UBoE 模块在位但未初始化；UB 光模块缺失） | 跨机 PD KV Cache 拉取（MemFabric `device_urma` / `uboe:device`）、跨机 HCCL |

## `hccn_tool` 定位与语法

`hccn_tool` 是宿主机下发指令到 NPU 网络驱动/固件的工具，作用相当于 NPU 侧的 `ip + ethtool + ping + ibv_perftest`：

- 用 `hccn_tool -s` 修改 IP、网关、PFC 等参数时，配置立即在 NPU 生效，同时写入 `/etc/hccn.conf`。
- 驱动启动脚本 `/usr/local/Ascend/driver/tools/network.sh` 会后台执行 `hccn_tool -s -cfg_recovery -i <dev_id>`，将 `/etc/hccn.conf` 重新刷入 NPU。
- 光模块 I2C 读取、端口状态与误码统计、LLDP/ARP 查询、NPU 内部发起 `ping` / `ub_ping` / `urma_perftest` 等均直接与硬件或驱动交互，不依赖 `/etc/hccn.conf`。

A5 采用 `-mode -cmd -npu_info [-options]` 三段式语法，必须显式带 `-g` / `-s` / `-t`：

```text
hccn_tool -g -<cmd> -i <dev_id> [选项]   # GET：只读查询状态、光功率、统计、配置
hccn_tool -s -<cmd> -i <dev_id> [选项]   # SET：修改配置（IP、路由、PFC、link up/down 等）
hccn_tool -t -<cmd> -i <dev_id> [选项]   # TEST：主动探测与压测（ping、ub_ping、urma_perftest 等）
```

日常学习与排查只用 `-g` 以及只读 `-t`（`-ping`、`-ub_ping`、`-traceroute`）。`-s`、`-t -optical` 和 `-s -diagnostic` 会改动光口或网口状态，不要在共享或生产环境随意执行。

## 目录

1. [01-physical-layer.md](./01-physical-layer.md)：UB 电口与光口、机内与跨机端口区分、UDie/Port 布局、SerDes/Lane/RS-FEC 误码、CMIS 光模块状态排障
2. [02-data-link-layer.md](./02-data-link-layer.md)：802.3ad LACP 链路聚合（`bond0`）、Jumbo Frame（MTU 4454）、LLDP/ARP、无损以太网（`QoS → DSCP → TC → PFC`）
3. [03-network-layer.md](./03-network-layer.md)：多平面 IP 规划（`20.0.244.x` / `20.0.246.x`）、`/etc/hccn.conf`、策略路由、`ping`/`traceroute`、Host `data0.172` 与 `firewalld`
4. [04-transport-rdma-ub.md](./04-transport-rdma-ub.md)：Scale-Up（UB）与 Scale-Out（UBoE）、128 位 EID 编码、URMA 队列资源（`SEG/JFS/JFR/JFC/JETTY`）、UB Credit、UDP `spray`、vLLM PD 分离映射
5. [05-troubleshooting-and-lab.md](./05-troubleshooting-and-lab.md)：双机 PD 分离排障复盘、UBoE `DOWN → UP` `diff` 实验、负载实时观测、`hccn_tool` 脚本解析与命令速查表
