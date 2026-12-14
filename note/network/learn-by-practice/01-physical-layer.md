# L1 物理层：光电介质、UDie/Port、SerDes/FEC 与光模块

物理层决定比特流能否在铜线或光纤上稳定传输。L1 未 `UP` 时，上层 L2/L3/URMA 均无法工作。

## 核心概念

### UB 电口与光口

UB（UnifiedBus，灵衢）是互联协议，底层物理介质按距离选用：

- UB 电口（`Electrical`）：走机内 PCB、铜缆或背板，无光电转换、延迟最低（`ub_ping` RTT ~0.31ms），用于机内 8 卡互连及 NPU-CPU 互连（部分超节点柜内相邻节点也可走电背板）。
- UB 光口（`Optical`）：经光模块与光纤连 UB 交换机，用于跨机/跨柜 Scale-Up 超节点互连。
- ETH 光口（`Optical`，即 UBoE）：跑 UB over Ethernet，经 400G 光模块连以太网交换机，用于跨机 Scale-Out。

### 单卡 UDie 与端口布局

每张 950DT 包含 `UDie 0` 和 `UDie 1` 两个互联 Die，共 19 个物理口：

| UDie | Port ID | 速率与通道 | 协议类型 | 介质 | 用途 |
|---|---|---|---|---|---|
| `1` | `0 ~ 7` | 400G (`4×100G X4`) | `UB` | `Electrical` | 机内 8 卡互连 |
| `0` | `0` | 400G (`4×100G X4`) | `UB` | `Electrical` | NPU 连接本机 CPU 侧 UB 控制器 |
| `1` | `8 ~ 9` | 200G (`2×100G X2`) | `ETH` | `Optical` | 跨机 UBoE（两口聚合为 400G `bondN`） |
| `0` | `1 ~ 8` | 400G (`4×100G X4`) | `UB` | `Optical` | 跨机灵衢 UB 光口（对应 4 个 800G 槽位） |

区分机内口与跨机口可交叉核对三项证据：
1. `hccn_tool -g -optical -i 0` 列出的 5 个外部光模块槽位（`Optical_9/11/13/15` 与 `FLEX1_Optical_1`）对应出机箱接交换机的跨机口。
2. `npu-smi info -t topo` 显示机内 8 卡全 `UB` 互连；`UDie 1 Port 8~9` 配置了三层 IP `20.0.244.x` 与 LACP，属于跨机口。
3. 同机卡间 `ub_ping` 通而跨机 `ub_ping` 不通，说明当前 `UP` 的电口仅覆盖机内（见 [04-transport-rdma-ub.md](./04-transport-rdma-ub.md)）。

### SerDes、FEC 与 CMIS 光模块

- SerDes 与 Lane：400G 口由 4 条 112G/106.25G Lane（`X4`）组成；200G ETH 口由 2 条 100G Lane（`X2`）组成。
- FEC（前向纠错）：高速 SerDes 存在少量原始比特翻转，由 `RS-FEC` 自动纠错。`st_fec_err_bit_num` 非零属正常现象，关键看 `st_fec_decoding_fail_num`（纠错失败块数）是否为 `0`。
- CMIS 光模块状态：400G/800G 光模块在低功耗模式（`High_power: disable`）下激光器不工作（`Bias=0`、`TxPower=0`）；切入高功耗并打开 `tx_signal` 后才会发光，收到对端光信号后 `RxLos` 恢复 `Normal`。

## 端口总览与 8 卡巡检（`-dev_info`）

在 `hidevlab-3-51` 查看 NPU 0 的物理口状态表：

```bash
hccn_tool -g -dev_info -i 0
```

```text
+---------+---------+---------------------+-----------+-------------+------------+
| UDie ID | Port ID | Speed Ability(Gbps) | Port Type | Link Status | Media Type |
+---------+---------+---------------------+-----------+-------------+------------+
| 1       | 0       | 400                 | UB        | UP          | Electrical |
| 1       | 1       | 400                 | UB        | UP          | Electrical |
| 1       | 2       | 400                 | UB        | UP          | Electrical |
| 1       | 3       | 400                 | UB        | UP          | Electrical |
| 1       | 4       | 400                 | UB        | UP          | Electrical |
| 1       | 5       | 400                 | UB        | UP          | Electrical |
| 1       | 6       | 400                 | UB        | UP          | Electrical |
| 1       | 7       | 400                 | UB        | UP          | Electrical |
| 1       | 8       | 200                 | ETH       | DOWN        | Optical    |
| 1       | 9       | 200                 | ETH       | DOWN        | Optical    |
| 0       | 0       | 400                 | UB        | UP          | Electrical |
| 0       | 1       | 400                 | UB        | DOWN        | Optical    |
| 0       | 2       | 400                 | UB        | DOWN        | Optical    |
| 0       | 3       | 400                 | UB        | DOWN        | Optical    |
| 0       | 4       | 400                 | UB        | DOWN        | Optical    |
| 0       | 5       | 400                 | UB        | DOWN        | Optical    |
| 0       | 6       | 400                 | UB        | DOWN        | Optical    |
| 0       | 7       | 400                 | UB        | DOWN        | Optical    |
| 0       | 8       | 400                 | UB        | DOWN        | Optical    |
+---------+---------+---------------------+-----------+-------------+------------+
```

> [!IMPORTANT]
- ETH口DOWN：没连参数面。
- UB口DOWN：没连超平面。

批量巡检全机 8 张卡的 UBoE 端口：

```bash
for i in {0..7}; do
  echo -n "NPU$i: "
  hccn_tool -g -dev_info -i $i | grep -E 'ETH' | awk '{printf "p%s=%s ", $4, $10}'
  echo
done
```

```text
NPU0: p8=DOWN p9=DOWN
NPU1: p8=DOWN p9=DOWN
NPU2: p8=DOWN p9=DOWN
NPU3: p8=DOWN p9=DOWN
NPU4: p8=DOWN p9=DOWN
NPU5: p8=DOWN p9=DOWN
NPU6: p8=DOWN p9=DOWN
NPU7: p8=DOWN p9=DOWN
```

## 三类端口对比（`-port_info`）

### 正常 UP 的机内电口 UB（`UDie 1, Port 0`，`hidevlab-4-52`）

```bash
hccn_tool -g -port_info -i 0 -u 1 -p 0
```

```text
port_id: 0x0

======================= UB PORT LINK INFO =======================
target_speed: LANE_400G_X4
speed_ability: 400Gbps
lane_num: X4
fec: FEC RS
sds_rate: unset
port_usage: used
port_enable: on
port_link: link
driver_type: TYPE_NONE
port_mode: PORT_MODE_SHARED
link_down_err: 0x0
link_state: 0x0003 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000

======================== UB DLPHY INFO ==========================
port_cna: 0x6311
clock_freq: 0x4a3
fec: FEC Mode 1 RS (128, 120,T=4)
phy_mode_ctrl: Mode1
sds_rate: 112G
cur_speed: data rate7
cur_tx_lane_num: X4
cur_rx_lane_num: X4
init_succ_tx_lane_num: X4
init_succ_rx_lane_num: X4
port_en: on
port_mode: X4 2port
port_mode_en: on
dl_link: link
phy_link: link
cur_port_type: master
lstm_state: LINK_ACTIVE
decoded_fail_block_num: 0x0
fec_err: 0x2cf5ac92
retry_cnt: 0x0
dl_link_fsm: Initialization succeeded.
media_type: Electrical
```

`dl_link: link`、`phy_link: link`、`lstm_state: LINK_ACTIVE` 表示建链完成；`fec_err` 为累计已纠正比特数，`decoded_fail_block_num: 0x0` 且 `retry_cnt: 0x0` 说明无丢块。

### 未插模块的跨机光口 UB（`UDie 0, Port 1`，`hidevlab-4-52`）

```bash
hccn_tool -g -port_info -i 0 -u 0 -p 1
```

```text
port_id: 0x1

======================= UB PORT LINK INFO =======================
target_speed: LANE_400G_X4
speed_ability: 400Gbps
lane_num: X4
fec: FEC RS
sds_rate: unset
port_usage: used
port_enable: off
port_link: no link
driver_type: TYPE_NONE
port_mode: PORT_MODE_SHARED
link_down_err: 0x0
link_state: 0x0000 0x5002 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000 0x0000

======================== UB DLPHY INFO ==========================
port_cna: 0x6302
clock_freq: 0x4a3
fec: No FEC
phy_mode_ctrl: Mode2
sds_rate: 106.25G
cur_speed: data rate8
cur_tx_lane_num: X4
cur_rx_lane_num: X4
init_succ_tx_lane_num: unset
init_succ_rx_lane_num: unset
port_en: off
port_mode: X4 2port
port_mode_en: on
dl_link: no link
phy_link: no link
cur_port_type: master
lstm_state: LINK_IDLE
decoded_fail_block_num: 0x0
fec_err: 0x0
retry_cnt: 0x0
dl_link_fsm: Waiting for startup initialization (controlled by 0x400).
media_type: ODSP Optical
```

### 已配置但未通的 UBoE 光口（`UDie 1, Port 8`，`hidevlab-3-51`）

```bash
hccn_tool -g -port_info -i 0 -u 1 -p 8
```

```text
port_id: 0x8

======================= ETH PORT LINK INFO =======================
target_speed: LANE_200G_X2
speed_ability: 200Gbps
lane_num: X2
fec: FEC RS
sds_rate: 100G
port_usage: used
port_enable: on
port_link: no link
driver_type: NA
port_mode: PORT_MODE_EXCLUSIVE
link_down_err: LINK_DOWN_ERR_UNKNOW

======================== ETH DLPHY INFO ==========================
clock_freq: 0x4a3
fec: RSFEC (544, 514)
phy_mode_ctrl: Ethernet Mode
sds_rate: 100G
cur_tx_lane_num: X2
cur_rx_lane_num: X2
port_en: disable
port_mode: X2 2port
sds_lpbk_en_lane0: off
sds_lpbk_en_lane1: off
phy_link: no link
mac_lstm: RXMAC_LINK_DOWN, RXPCS_LINK_DOWN
decoded_fail_block_num: 0x0
fec_err: 0x0
media_type: ODSP Optical
```

用 `-adapt_status` 可查看端口协商状态机：

```bash
hccn_tool -g -adapt_status -i 0 -u 1 -p 8
```

```text
print the adapt status table:
+-----+------+------+-------+--------------------------+---------------------------+
| NPU | UDie | Port | Index | Time_Stamp               | Adapt status: UBOE        |
+-----+------+------+-------+--------------------------+---------------------------+
| 0   | 1    | 8    | 0     | Fri Dec 11 16:24:22 2026 | L0:link_proc|L1:start_eth |
...
```

## 光模块状态与光功率（`-optical`）

列出 NPU 0 的光模块槽位（`hidevlab-4-52`）：

```bash
hccn_tool -g -optical -i 0
```

```text
+---------+-------------------------+------------+-------+----------+
| Slot ID | Optical silk screen num | Optical id | Speed | Used for |
+---------+-------------------------+------------+-------+----------+
| 1       | Optical_9               | 0          | 800G  | UB       |
| 1       | Optical_11              | 1          | 800G  | UB       |
| 1       | Optical_13              | 2          | 800G  | UB       |
| 1       | Optical_15              | 3          | 800G  | UB       |
| 1       | FLEX1_Optical_1         | 4          | 400G  | UBOE     |
+---------+-------------------------+------------+-------+----------+
```

槽位 `0~3`（UB 光模块）未插模块：

```bash
hccn_tool -g -optical -i 0 -optical_id 0 -cfg_status
```

```text
optical_id 0: module absent, query not supported.
```

槽位 `4`（400G UBoE 光模块）在位，但处于低功耗与关光状态（`hidevlab-3-51`）：

```bash
hccn_tool -g -optical -i 0 -optical_id 4 -cfg_status
hccn_tool -g -optical -i 0 -optical_id 4
```

```text
+-----+---------+------------------+------------------+
| NPU | Optical | loopback status  | tx signal status |
+-----+---------+------------------+------------------+
| 0   | 4       | no loopback mode | disable          |
+-----+---------+------------------+------------------+

+-----+---------+---------+------------+----------------+----------+----------+----------+
| NPU | Optical | Present | High_power | Identifier     | Wave_len | Phy_code | Revision |
+-----+---------+---------+------------+----------------+----------+----------+----------+
| 0   | 4       | present | disable    | QSFP+ or later | 850 nm   | 34160219 | 01       |
+-----+---------+---------+------------+----------------+----------+----------+----------+
+-----+---------+------------------+------------------+------------------+---------------+---------------+
| NPU | Optical | Name             | Part_number      | Serial_number    | Org_unique_id | Manufact_date |
+-----+---------+------------------+------------------+------------------+---------------+---------------+
| 0   | 4       | SOURCEPHOTONICS  | SPQ4E44SQCEHW1   | P7N2005078       | 00-1F-22      | 250622        |
+-----+---------+------------------+------------------+------------------+---------------+---------------+
+-----+---------+--------------+----------+----------+----------+----------+
| NPU | Optical | Items        | Lane0    | Lane1    | Lane2    | Lane3    |
+-----+---------+--------------+----------+----------+----------+----------+
| 0   | 4       | TxFault Flag | Normal   | Normal   | Normal   | Normal   |
| 0   | 4       | TxLos Flag   | Normal   | Normal   | Normal   | Normal   |
| 0   | 4       | RxLos Flag   | Abnormal | Abnormal | Abnormal | Abnormal |
| 0   | 4       | TxLol Flag   | Normal   | Normal   | Normal   | Normal   |
| 0   | 4       | RxLol Flag   | Normal   | Normal   | Normal   | Normal   |
+-----+---------+--------------+----------+----------+----------+----------+
+-----+---------+--------------------+--------+-----------+----------+---------+----------+----------+-----------------------+
| NPU | Optical | Items              | Value  | HighAlarm | HighWarn | LowWarn | LowAlarm | Status   | Used_by               |
+-----+---------+--------------------+--------+-----------+----------+---------+----------+----------+-----------------------+
| 0   | 4       | Temperature(C)     | 23     | 80        | 70       | 15      | 5        | Normal   | -                     |
| 0   | 4       | Voltage(V)         | 3.3093 | 3.6300    | 3.4650   | 3.1350  | 2.9700   | Normal   | -                     |
| 0   | 4       | Bias Lane0(mA)     | 0.0000 | 15.0000   | 14.0000  | 2.0000  | 1.0000   | Abnormal | npu0_die1_port8_lane0 |
| 0   | 4       | Bias Lane1(mA)     | 0.0000 | 15.0000   | 14.0000  | 2.0000  | 1.0000   | Abnormal | npu0_die1_port8_lane1 |
| 0   | 4       | Bias Lane2(mA)     | 0.0000 | 15.0000   | 14.0000  | 2.0000  | 1.0000   | Abnormal | npu1_die1_port8_lane0 |
| 0   | 4       | Bias Lane3(mA)     | 0.0000 | 15.0000   | 14.0000  | 2.0000  | 1.0000   | Abnormal | npu1_die1_port8_lane1 |
| 0   | 4       | TxPower Lane0(dBm) | 0.0000 | 7.0000    | 5.5000   | -4.6005 | -7.5995  | Abnormal | -                     |
| ... | ...     | ...                | ...    | ...       | ...      | ...     | ...      | ...      | ...                   |
| 0   | 4       | RxPower Lane0(dBm) | 0.0000 | 7.0000    | 5.5000   | -6.3004 | -9.2996  | Abnormal | -                     |
+-----+---------+--------------------+--------+-----------+----------+---------+----------+----------+-----------------------+
```

从 `Used_by` 列可以看到，单个 400G `FLEX1_Optical_1` 模块的 4 条 100G Lane 由相邻两张 NPU 共用（Lane 0/1 对应 `npu0_die1_port8`，Lane 2/3 对应 `npu1_die1_port8`）。

## 误码与机内硬件拓扑

查看链路误码统计：

```bash
hccn_tool -g -bit_err -i 0 -u 1 -p 0
```

```text
-------------------------- dl-bit_err --------------------------
port_id: 0x0
st_fec_decoding_fail_num: 0x0
st_fec_err_bit_num: 0x82fa3114
st_fec_pre_ber: NA
```

配合 `npu-smi` 与 `ubctl` 查看超节点归属、机内 8 卡拓扑和 CPU 侧 UB 端口：

```bash
npu-smi info -t spod-info -i 0
npu-smi info -t topo
ubctl ls
```

```text
# npu-smi info -t spod-info -i 0（hidevlab-3-51 为 50，hidevlab-4-52 为 51）
	Super Pod Size                 : 768
	Super Pod ID                   : 0
	Server Index                   : 50
	Super Pod Type                 : 0

# npu-smi info -t topo
	   NPU0       NPU1       NPU2       NPU3       NPU4       NPU5       NPU6       NPU7       CPU Affinity
NPU0       X          UB         UB         UB         UB         UB         UB         UB         288-383
...
NPU4       UB         UB         UB         UB         X          UB         UB         UB         96-191

# ubctl ls（每颗 CPU ubctl 8 个 UP 口连向本机 8 张 NPU）
ubctl_id: 0
	chip_id: 1  die_id: 1  port_count: 9
		port_id: 0x0 ~ 0x7  link_status: up
		port_id: 0x8        link_status: down
```
