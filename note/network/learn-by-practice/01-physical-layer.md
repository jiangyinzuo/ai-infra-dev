# L1 物理层：光电端口布局、机内拓扑、光模块与 FEC 误码

## 单卡 19 个物理口与光电介质（`hccn_tool -g -dev_info`）

UB（UnifiedBus，灵衢）是互联协议，底层物理介质按距离选用：机内短距走电口（`Electrical`，PCB/铜线/背板直连），出机箱跨机走光口（`Optical`，经光模块连交换机）。每张 950DT 含两个互联 Die 共 19 个物理口：

- `UDie 1 Port 0~7`：8×400G `UB` 电口，机内 8 卡互连
- `UDie 0 Port 0`：1×400G `UB` 电口，NPU 连接本机 CPU 侧 UB 控制器
- `UDie 1 Port 8~9`：2×200G `ETH` 光口，跨机 UBoE（绑定为 `bondN`，当前 `Port 9` 已 `UP`）
- `UDie 0 Port 1~8`：8×400G `UB` 光口，跨机原生 UB 超节点互连（当前未插光模块）

在 `hidevlab-3-51` 查询 NPU 0（首张物理端口表）并批量巡检两机 8 卡的 `ETH` 口：

> [!IMPORTANT] ETH + Optical是参数面，UB + Optical是超平面

```text
[jiangyinzuo@localhost ~]$ hccn_tool -g -dev_info -i 0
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
| 1       | 9       | 200                 | ETH       | UP          | Optical    |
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

```bash
for i in {0..7}; do
  echo -n "NPU$i: "
  hccn_tool -g -dev_info -i $i | grep ETH | awk '{printf "p%s=%s ", $4, $10}'
  echo
done
```

```text
NPU0: p8=DOWN p9=UP 
NPU1: p8=DOWN p9=UP 
NPU2: p8=DOWN p9=UP 
NPU3: p8=DOWN p9=UP 
NPU4: p8=DOWN p9=UP 
NPU5: p8=DOWN p9=UP 
NPU6: p8=DOWN p9=UP 
NPU7: p8=DOWN p9=UP 
```

## 机内 8 卡 UB 拓扑、CPU 亲和与超节点归属（`npu-smi` / `ubctl`）

机内 8 张卡两两通过 `UB` 电口全互连，NPU 0~3 与 NPU 4~7 分别亲和两个 CPU NUMA 区间；两颗 CPU 上的 `ubctl` 各有 8 个 `up` 的 UB 口对应本机 8 张 NPU；`hidevlab-3-51` 与 `hidevlab-4-52` 同属 `Super Pod ID: 0`，`Server Index` 分别为 `50` 和 `51`。

```text
[jiangyinzuo@localhost ~]$ npu-smi info -t topo
           NPU0       NPU1       NPU2       NPU3       NPU4       NPU5       NPU6       NPU7       CPU Affinity
NPU0       X          UB         UB         UB         UB         UB         UB         UB         288-383
NPU1       UB         X          UB         UB         UB         UB         UB         UB         288-383
NPU2       UB         UB         X          UB         UB         UB         UB         UB         288-383
NPU3       UB         UB         UB         X          UB         UB         UB         UB         288-383
NPU4       UB         UB         UB         UB         X          UB         UB         UB         96-191
NPU5       UB         UB         UB         UB         UB         X          UB         UB         96-191
NPU6       UB         UB         UB         UB         UB         UB         X          UB         96-191
NPU7       UB         UB         UB         UB         UB         UB         UB         X          96-191

Legend:

  X    = Self
  SYS  = Path traversing PCIe and NUMA nodes. Nodes are connected through SMP, such as QPI, UPI.
  PHB  = Path traversing PCIe and the PCIe host bridge of a CPU.
  PIX  = Path traversing a single PCIe switch.
  PXB  = Path traversing multiple PCIe switches.
  SIO  = Path traversing the SIO bus.
  UB   = Connection traversing UB.
  NA   = Unknown relationship.
```

```text
[jiangyinzuo@localhost ~]$ npu-smi info -t spod-info -i 0
	Super Pod Size                 : 768
	Super Pod ID                   : 0
	Server Index                   : 50
	Super Pod Type                 : 0
```

```text
[jiangyinzuo@localhost ~]$ ubctl ls
ubctl_id: 0
	chip_id: 1
	die_id: 1
	port_count: 9
		port_id: 0x0
		port_type: ub
		link_status: up
		...
		port_id: 0x7
		port_type: ub
		link_status: up
		port_id: 0x8
		port_type: ub
		link_status: down
ubctl_id: 1
	chip_id: 0
	die_id: 1
	port_count: 9
		port_id: 0x0
		port_type: ub
		link_status: up
		...
		port_id: 0x7
		port_type: ub
		link_status: up
		port_id: 0x8
		port_type: ub
		link_status: down

total ubctl count: 2
```

## 光模块槽位、双卡通道拆分与光功率（`hccn_tool -g -optical`）

单卡对应 5 个外部光模块槽位：`0~3` 为 4 个 800G UB 槽位（`module absent`），`4` 为 400G UBoE 槽位（`FLEX1_Optical_1`）。从 `Used_by` 列可直接看出单个 400G 光模块的 4 条 100G Lane 由相邻两张卡对半分用（NPU 0 和 NPU 1 各用 2 条 Lane 即 200G，对应 `Port 9` `UP`、`Port 8` 闲置 `DOWN`）。正常建链时 `High_power: enable`、`tx signal status: enable`，4 条 Lane 的 `Bias`、`TxPower`、`RxPower` 与 `RxLos Flag` 全部 `Normal`。

```bash
hccn_tool -g -optical -i 0
hccn_tool -g -optical -i 0 -optical_id 0 -cfg_status
hccn_tool -g -optical -i 0 -optical_id 4 -cfg_status
hccn_tool -g -optical -i 0 -optical_id 4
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

optical_id 0: module absent, query not supported.

+-----+---------+------------------+------------------+
| NPU | Optical | loopback status  | tx signal status |
+-----+---------+------------------+------------------+
| 0   | 4       | no loopback mode | enable           |
+-----+---------+------------------+------------------+

+-----+---------+---------+------------+----------------+----------+----------+----------+
| NPU | Optical | Present | High_power | Identifier     | Wave_len | Phy_code | Revision |
+-----+---------+---------+------------+----------------+----------+----------+----------+
| 0   | 4       | present | enable     | QSFP+ or later | 850 nm   | 34160219 | 01       |
+-----+---------+---------+------------+----------------+----------+----------+----------+
+-----+---------+------------------+------------------+------------------+---------------+---------------+
| NPU | Optical | Name             | Part_number      | Serial_number    | Org_unique_id | Manufact_date |
+-----+---------+------------------+------------------+------------------+---------------+---------------+
| 0   | 4       | WTD              | RTXM600-308      | MH252510110254   | 00-1C-AD      | 250627        |
+-----+---------+------------------+------------------+------------------+---------------+---------------+
+-----+---------+--------------+--------+--------+--------+--------+
| NPU | Optical | Items        | Lane0  | Lane1  | Lane2  | Lane3  |
+-----+---------+--------------+--------+--------+--------+--------+
| 0   | 4       | TxFault Flag | Normal | Normal | Normal | Normal |
| 0   | 4       | TxLos Flag   | Normal | Normal | Normal | Normal |
| 0   | 4       | RxLos Flag   | Normal | Normal | Normal | Normal |
| 0   | 4       | TxLol Flag   | Normal | Normal | Normal | Normal |
| 0   | 4       | RxLol Flag   | Normal | Normal | Normal | Normal |
+-----+---------+--------------+--------+--------+--------+--------+
+-----+---------+--------------------+----------+-----------+----------+---------+----------+--------+-----------------------+
| NPU | Optical | Items              | Value    | HighAlarm | HighWarn | LowWarn | LowAlarm | Status | Used_by               |
+-----+---------+--------------------+----------+-----------+----------+---------+----------+--------+-----------------------+
| 0   | 4       | Temperature(C)     | 45       | 80        | 70       | 15      | 5        | Normal | -                     |
| 0   | 4       | Voltage(V)         | 3.3376   | 3.6300    | 3.4650   | 3.1350  | 2.9700   | Normal | -                     |
| 0   | 4       | Bias Lane0(mA)     | 9.0000   | 13.0000   | 11.0000  | 5.0000  | 3.0000   | Normal | npu0_die1_port8_lane0 |
| 0   | 4       | Bias Lane1(mA)     | 9.0000   | 13.0000   | 11.0000  | 5.0000  | 3.0000   | Normal | npu0_die1_port8_lane1 |
| 0   | 4       | Bias Lane2(mA)     | 9.0000   | 13.0000   | 11.0000  | 5.0000  | 3.0000   | Normal | npu1_die1_port8_lane0 |
| 0   | 4       | Bias Lane3(mA)     | 9.0000   | 13.0000   | 11.0000  | 5.0000  | 3.0000   | Normal | npu1_die1_port8_lane1 |
| 0   | 4       | TxPower Lane0(dBm) | 1.9005   | 7.0000    | 5.5000   | -4.6005 | -7.5995  | Normal | -                     |
| 0   | 4       | TxPower Lane1(dBm) | 2.0205   | 7.0000    | 5.5000   | -4.6005 | -7.5995  | Normal | -                     |
| 0   | 4       | TxPower Lane2(dBm) | 2.1606   | 7.0000    | 5.5000   | -4.6005 | -7.5995  | Normal | -                     |
| 0   | 4       | TxPower Lane3(dBm) | 2.0806   | 7.0000    | 5.5000   | -4.6005 | -7.5995  | Normal | -                     |
| 0   | 4       | RxPower Lane0(dBm) | 2.2832   | 7.0000    | 5.5000   | -6.3004 | -9.2996  | Normal | -                     |
| 0   | 4       | RxPower Lane1(dBm) | 1.8435   | 7.0000    | 5.5000   | -6.3004 | -9.2996  | Normal | -                     |
| 0   | 4       | RxPower Lane2(dBm) | 2.2603   | 7.0000    | 5.5000   | -6.3004 | -9.2996  | Normal | -                     |
| 0   | 4       | RxPower Lane3(dBm) | 2.0238   | 7.0000    | 5.5000   | -6.3004 | -9.2996  | Normal | -                     |
+-----+---------+--------------------+----------+-----------+----------+---------+----------+--------+-----------------------+
```

## 端口 SerDes/PHY 状态与 RS-FEC 误码（`-port_info` / `-bit_err`）

400G UB 口由 4 条 112G Lane（`X4`）组成，200G UBoE 口由 2 条 100G Lane（`X2`）组成。对比已建链的 UBoE `u1 p9`、闲置未用的 UBoE `u1 p8` 与机内电口 `u1 p0`：高速链路上出现累计已纠正比特（`fec_err` / `st_fec_err_bit_num` 非零）属正常物理现象，只要 RS-FEC 纠错失败块数 `decoded_fail_block_num` 和 `st_fec_decoding_fail_num` 为 `0x0` 即无丢块。

```bash
hccn_tool -g -port_info -i 0 -u 1 -p 9
hccn_tool -g -port_info -i 0 -u 1 -p 8
```

```text
port_id: 0x9

======================= ETH PORT LINK INFO =======================
target_speed: LANE_200G_X2
speed_ability: 200Gbps
lane_num: X2
fec: FEC RS
sds_rate: 100G
port_usage: used
port_enable: on
port_link: link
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
port_en: enable
port_mode: X2 2port
sds_lpbk_en_lane0: off
sds_lpbk_en_lane1: off
phy_link: link
mac_lstm: RXMAC_LINK_UP, RXPCS_LINK_UP
decoded_fail_block_num: 0x0
fec_err: 0x0
media_type: ODSP Optical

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
link_down_err: NA

======================== ETH DLPHY INFO ==========================
clock_freq: 0x4a3
fec: RSFEC (544, 514)
phy_mode_ctrl: Ethernet Mode
sds_rate: 100G
cur_tx_lane_num: unset
cur_rx_lane_num: unset
port_en: disable
port_mode: X2 2port
sds_lpbk_en_lane0: off
sds_lpbk_en_lane1: off
phy_link: no link
mac_lstm: RXMAC_LINK_DOWN, RXPCS_LINK_UP
decoded_fail_block_num: 0x0
fec_err: 0x0
media_type: ODSP Optical
```

机内电口 UB（`u1 p0`）的 PHY 详情与误码统计：

```bash
hccn_tool -g -port_info -i 0 -u 1 -p 0
hccn_tool -g -bit_err -i 0 -u 1 -p 0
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

-------------------------- dl-bit_err --------------------------
port_id: 0x0
st_fec_decoding_fail_num: 0x0
st_fec_err_bit_num: 0x82fa3114
st_fec_pre_ber: NA
```
