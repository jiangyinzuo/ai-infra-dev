# L2 数据链路层：LACP 聚合、LLDP/ARP 与无损以太网（PFC/QoS）

数据链路层主要关注三件事：两条 200G 物理口如何聚合成 400G `bondN`、二层邻居发现（LLDP/MAC/ARP），以及无损以太网流控链（`DSCP → Priority → TC → PFC`）。

## 核心概念

### `802.3ad` LACP 链路聚合与巨帧

每张 A5 卡的 `UDie 1 Port 8`（`ethc0d1e3`）和 `Port 9`（`ethc0d1e4`）各为 200G ETH 口，通过 IEEE 802.3ad（LACP fast）绑定为逻辑口 `bondN`（NPU 0 为 `bond0`，NPU 1 为 `bond1`）：

- `Transmit Hash Policy: layer3+4`：按五元组哈希将流量分摊到两个物理口，兼顾带宽聚合与单口冗余。
- `MTU: 4454`：使用巨帧（Jumbo Frame）减少 RDMA/UBoE 大块传输的分片开销。

### 无损以太网流控链

RDMA/URMA 对丢包敏感，NPU 与交换机之间通过无损队列和 PFC（Priority Flow Control）避免拥塞丢包：

```mermaid
flowchart LR
  App["AI 通信流量 (QoS 4)"] -->|"qos_to_dscp"| DSCP["IP 报文头 DSCP = 33"]
  DSCP -->|"dscp_to_tc (33 -> 2)"| TC["硬件流量队列 TC = 2"]
  Prio["优先级 Priority = 4"] -->|"prio_tc (4 -> 2)"| TC
  Prio -->|"pfc bitmap (0,0,0,0,1,0,0,0)"| PFC["仅对 Priority 4 开启 PFC 暂停帧"]
```

- `Priority 4` 开启 PFC（`bitmap=0,0,0,0,1,0,0,0`）：接收缓冲接近水线时仅对 `Priority 4` 发送 PAUSE 帧反压，不影响其它优先级流量。
- `QoS 4 → DSCP 33 → TC 2`：`qos_to_dscp` 打标 DSCP 33，`dscp_to_tc` 与 `prio_tc` 均映射到 `TC 2`。NPU 侧与交换机侧的 DSCP/PFC 映射必须一致。

## 网口状态、MTU 与 MAC（`-status` / `-mtu` / `-mac`）

以下输出均采自 `hidevlab-3-51` NPU 0：

```bash
hccn_tool -g -status -i 0 -d bond0
hccn_tool -g -mtu -i 0 -d bond0
hccn_tool -g -mac -i 0 -d bond0
```

```text
Netdev status:
Settings for bond0:
	...
	Speed: Unknown!
	Link detected: no

Settings for ethc0d1e3:
	Supported ports: [ Backplane ]
	Supported link modes:   200000baseKR2/Full
	Supported pause frame use: Symmetric
	Supports auto-negotiation: No
	Supported FEC modes: RS
	Speed: Unknown!
	Lanes: 2
	Link detected: no

Settings for ethc0d1e4:
	...
	Link detected: no

mtu:4454
mac addr: 88:67:dc:f4:67:07
```

## LACP 聚合状态（`-bond_attr`）

```bash
hccn_tool -g -bond_attr -i 0 -d bond0
```

```text
bond attr:
Ethernet Channel Bonding Driver: v6.6.0-72.0.0.76.h21510.2245.eulerosv2r15.ascend.aarch64

Bonding Mode: IEEE 802.3ad Dynamic link aggregation
Transmit Hash Policy: layer3+4 (1)
MII Status: down
MII Polling Interval (ms): 100
Up Delay (ms): 0
Down Delay (ms): 0
Peer Notification Delay (ms): 0

802.3ad info
LACP active: on
LACP rate: fast
Min links: 0
Aggregator selection policy (ad_select): stable

Slave Interface: ethc0d1e3
MII Status: down
Speed: Unknown
Duplex: Unknown
Link Failure Count: 0
Permanent HW addr: 88:67:dc:f4:67:07
Slave queue ID: 0
Aggregator ID: 1
Actor Churn State: churned
Partner Churn State: churned
Actor Churned Count: 1
Partner Churned Count: 1

Slave Interface: ethc0d1e4
MII Status: down
Speed: Unknown
Duplex: Unknown
Link Failure Count: 0
Permanent HW addr: 88:67:dc:f4:67:08
Slave queue ID: 0
Aggregator ID: 2
Actor Churn State: churned
Partner Churn State: churned
Actor Churned Count: 1
Partner Churned Count: 1
```

链路 UP 后重点核对两项：两个从口的 `Aggregator ID` 是否合并为同一编号，以及 `Actor/Partner Churn State` 是否退出 `churned`。若物理口 UP 但 `Aggregator ID` 不同，通常是交换机侧 LACP 聚合组未配或两端模式不匹配。

## LLDP 邻居与 ARP 表（`-lldp` / `-arp`）

```bash
hccn_tool -g -lldp -i 0 -d bond0
hccn_tool -g -arp -i 0 -d bond0
```

```text
[dev_name:ethc0d1e3] LLDP neighbor info:

[dev_name:ethc0d1e4] LLDP neighbor info:

arp table:
(20.0.244.1) at 00:00:00:00:00:00 [ether]  on bond0
(20.0.244.41) at 00:00:00:00:00:00 [ether]  on bond0
```

链路 UP 后 `-lldp` 会直接返回对端交换机名与接口名，便于排查光纤错连；ARP 表中 `00:00:00:00:00:00` 表示 ARP 请求未收到应答。

## 无损以太网与队列统计（`-pfc` / `-prio_tc` / `-qos_to_dscp` / `-dscp_to_tc` / `-tc_stat`）

```bash
hccn_tool -g -pfc -i 0 -d bond0
hccn_tool -g -prio_tc -i 0 -d bond0
hccn_tool -g -qos_to_dscp -i 0
hccn_tool -g -dscp_to_tc -i 0 -d bond0 -dscp 33
hccn_tool -g -tc_stat -i 0 -d bond0
```

```text
PFC configuration:
[dev_name:ethc0d1e3]
priority   0 1 2 3 4 5 6 7
enabled    0 0 0 0 1 0 0 0
[dev_name:ethc0d1e4]
priority   0 1 2 3 4 5 6 7
enabled    0 0 0 0 1 0 0 0

Priority mapping:
[dev_name:ethc0d1e3]
priority   0 1 2 3 4 5 6 7
TC         0 3 3 2 2 1 1 1
[dev_name:ethc0d1e4]
priority   0 1 2 3 4 5 6 7
TC         0 3 3 2 2 1 1 1

qos	dscp
0	-
...
4	33
...

[dev_name:ethc0d1e3]
dscp	tc
33	2
[dev_name:ethc0d1e4]
dscp	tc
33	2

tc packet statistics:
tc_id: 0
[dev_name: ethc0d1e3]
tc_tx_pkt_num: 0
tc_rx_pkt_num: 0
[dev_name: ethc0d1e4]
tc_tx_pkt_num: 0
tc_rx_pkt_num: 0
```

在 `bond0` 处于 `DOWN` 状态时，`hccn_tool -g -pfc_stat -i 0 -d bond0` 和 `hccn_tool -g -tc_cfg -i 0 -d bond0` 会返回 `Other_Error`；待链路 UP 后可用 `-pfc_stat` 观察各优先级暂停时长，排查拥塞反压。
