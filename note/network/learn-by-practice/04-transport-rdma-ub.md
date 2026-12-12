# L4 传输与 RDMA/URMA：EID、队列资源、Credit 流控与 PD 分离映射

这一层直接承接大模型推理通信（vLLM-Ascend 的 PD 分离 KV Cache 传输与 HCCL 集合通信）。在 Ascend 950（A5）上，传统的 RoCE / InfiniBand 体系对应为 UB（灵衢）+ URMA（Unified Remote Memory Access）。

## 核心概念

### Scale-Up（原生 UB）与 Scale-Out（UBoE）

| 维度 | 原生灵衢 UB（Scale-Up） | UBoE / UB over Ethernet（Scale-Out） |
|---|---|---|
| 物理通道 | `UDie 1 p0~p7`（电口）、`UDie 0 p1~p8`（光口） | `UDie 1 p8~p9`（200G×2 ETH 光口，`bondN`） |
| 底层协议 | 原生 UB 传输 + 信用流控（Credit） | UB 封装进 UDP/IPv4 以太网帧 + PFC 无损流控 |
| 寻址标识 | 128 位 EID（如 `udmac0d1e5` / `udmac0d0e3`） | IPv4 并映射为 EID（`udmac0d1e3`） |
| 典型场景 | 机内 8 卡 TP/EP、超节点高速直连 | 跨以太网交换机的双机/多机 PD 分离、HCCL |

### 128 位 EID 与 UDMA 设备

`dev_info` 表 3 中的 `udmac*` 为各平面的 URMA 设备：

- `udmac0d1e3`（UBoE 设备）：其 EID 将 `bondN` 的 IPv4 编码在末尾。
  - `hidevlab-3-51` NPU 0（`20.0.244.31`）：`0000:0000:00ff:14c0:0000:0000:00f4:1f00`（`0x14=20`，`0xf4=244`，`0x1f=31`）
  - `hidevlab-3-51` NPU 1（`20.0.246.31`）：`0000:0000:00ff:14c0:0000:0000:00f6:1f00`（`0xf6=246`）
  - `hidevlab-4-52` NPU 0（`20.0.244.41`）：`0000:0000:00ff:14c0:0000:0000:00f4:2900`（`0x29=41`）
- `udmac0d1e5`（机内电口 UB 设备）：7 个单通道 EID（`41~47`）+ 1 个聚合 EID（`7f`，索引 1）。
- `udmac0d0e3`（跨机光口 UB 设备）：8 个单通道 EID（`1~8`）+ 1 个聚合 EID（`3f`，索引 1）。

### URMA 资源与传统 RDMA 对照

| URMA 资源 | 作用 | InfiniBand / RoCE 对应概念 |
|---|---|---|
| `SEG` | 注册用于远端直接访问的内存段 | Memory Region (`MR`) |
| `JFS` | 发送队列（Jetty For Send） | Send Queue (`SQ`) |
| `JFR` | 接收队列（Jetty For Receive） | Receive Queue (`RQ`) |
| `JFC` | 完成队列（Jetty For Completion） | Completion Queue (`CQ`) |
| `JETTY` | 通信端点（组合 JFS/JFR） | Queue Pair (`QP`) |
| `RC` | 可靠连接通道 | Reliable Connection (`RC`) |

### 流控与多路径喷洒（UB Credit 与 UDP Spray）

- UB Credit（信用流控）：原生 UB 在发包前检查对端剩余缓冲信用（`link_alloc_vl_pri_credit` / `link_cur_used_pri_credit`），信用不足不发包，从链路层保证零丢包。
- UBoE UDP 源端口喷洒（`spray` 与 `global`）：UBoE 报文封装在 UDP 中经交换机转发。单一 UDP 源端口容易在 ECMP 上产生哈希极化；开启 `spray` 模式后会在指定范围内动态打散 UDP 源端口，充分利用多条等价链路。

### 与 vLLM-Ascend PD 分离的映射

在 [memfabric_transfer_engine.py](file:///root/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py#L23) 中，A5 的配置关系如下：

1. `kv_connector = "MooncakeConnectorV2"`，`transfer_backend = "memfabric"`，`memfabric_transfer_protocol = "device_urma"`（见 [tiny-glm53/common.pkl](file:///root/ai-infra-dev/code/dev/serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/common.pkl#L19-L25)）。
2. 跨机走 UBoE 时，通过环境变量指定协议描述符（见 [deployment-a5-perf-hidevlab-3-51-4-52.pkl](file:///root/ai-infra-dev/code/dev/experiment/deployment-a5-perf-hidevlab-3-51-4-52.pkl#L6)）：
   ```text
   ASCEND_GLOBAL_RESOURCE_CONFIG={"comm_resource_config.protocol_desc":["uboe:device"]}
   ```
3. 启动时 Prefill 与 Decode 先通过 Host 数据面（`data0.172`）的 `store_url=tcp://<address>` 交换元数据并注册 KV 显存（`Registered Mooncake KV caches`）；处理推理请求时，Decode 通过 URMA `batch_transfer_sync_read` 直接从 Prefill 显存读取 KV Cache。

## NPU 侧与 Host 侧 URMA 设备（`-dev_info` 与 `urma_admin`）

在 `hidevlab-3-51` 查看 NPU 0 的逻辑网口与 EID（表 2、表 3）及 Host CPU 侧的 URMA 实体：

```bash
hccn_tool -g -dev_info -i 0
urma_admin show
```

```text
+-----------------+--------------------------------------------+--------------------------------------------+-----------+-----------------+
| Interface Name  | IP Address                                 | Netmask                                    | Bond Mode | Slaves          |
+-----------------+--------------------------------------------+--------------------------------------------+-----------+-----------------+
| bond0           | 20.0.244.31                                | 255.255.255.0                              | 802.3ad   | ethc0d1e3       |
|                 |                                            |                                            |           | ethc0d1e4       |
+-----------------+--------------------------------------------+--------------------------------------------+-----------+-----------------+
| ipourma0        | ::200:10:0:df62:102                        | ffff:ffff:ffff:ffff::                      | NA        | NA              |
...
+-----------------+-----------+-----------------------------------------+
| Name            | EID Index | EID                                     |
+-----------------+-----------+-----------------------------------------+
| udmac0d0e2      | 0         | 0000:0000:0000:0200:0010:0000:df62:0102 |
+-----------------+-----------+-----------------------------------------+
| udmac0d0e3      | 0         | 0000:0000:0001:0300:0010:0000:df62:0202 |
|                 | 1         | 0000:0000:003f:0300:0010:0000:df62:0b02 |
|                 | ...       | ...                                     |
+-----------------+-----------+-----------------------------------------+
| udmac0d1e2      | 0         | 0000:0000:0040:0200:0010:0000:df62:1102 |
+-----------------+-----------+-----------------------------------------+
| udmac0d1e3      | 0         | 0000:0000:00ff:14c0:0000:0000:00f4:1f00 |
+-----------------+-----------+-----------------------------------------+
| udmac0d1e5      | 0         | 0000:0000:0041:0500:0010:0000:df62:1200 |
|                 | 1         | 0000:0000:007f:0500:0010:0000:df62:1b00 |
|                 | ...       | ...                                     |
+-----------------+-----------+-----------------------------------------+

# urma_admin show（Host CPU 侧）
num  ubep_dev            tp_type     eid                                             link
---  ----------------    --------    --------------------------------------------    --------
0    udmac0d1e2          UB          eid0 0000:0000:003f:0200:0010:0000:df68:4b02    ACTIVE
...
5    udmac0d1e6          UB          eid1 0000:0000:003f:0600:0010:0000:df68:4b02    ACTIVE
...
18   udmac1d1e6          UB          eid1 0000:0000:007f:0600:0010:0000:df6a:4b02    ACTIVE
```

## 机内与跨机 `ub_ping` 对照（`-t -ub_ping`）

在 `hidevlab-4-52` 上分别测试机内同 Socket、机内跨 Socket 与跨机 EID 连通性：

```bash
# 1) 机内同 Socket：4-52 NPU 0 -> NPU 1（udmac0d1e5, 41:500）
hccn_tool -t -ub_ping -i 0 -src_eid 0000:0000:0041:0500:0010:0000:df63:1200 -dst_eid 0000:0000:0041:0500:0010:0000:df63:3201 -cnt 2 -interval 300

# 2) 机内跨 Socket：4-52 NPU 0 -> NPU 4（udmac0d1e5 聚合 EID 7f:500）
hccn_tool -t -ub_ping -i 0 -src_eid 0000:0000:007f:0500:0010:0000:df63:1b00 -dst_eid 0000:0000:007f:0500:0010:0000:df63:9b04 -cnt 2 -interval 300

# 3) 跨机：4-52 NPU 0 -> 3-51 NPU 0（udmac0d1e5 聚合 EID 7f:500）
hccn_tool -t -ub_ping -i 0 -src_eid 0000:0000:007f:0500:0010:0000:df63:1b00 -dst_eid 0000:0000:007f:0500:0010:0000:df62:1b00 -cnt 2 -interval 300
```

```text
# 1) 4-52 NPU 0 -> NPU 1
device 0 EID 0000:0000:0041:0500:0010:0000:df63:1200 to 0000:0000:0041:0500:0010:0000:df63:3201
recv seq:0,time:7.798000ms
recv seq:1,time:0.382000ms
2 packets transmitted, 2 received, 0.00% packet loss

# 2) 4-52 NPU 0 -> NPU 4
device 0 EID 0000:0000:007f:0500:0010:0000:df63:1b00 to 0000:0000:007f:0500:0010:0000:df63:9b04
recv seq:0,time:5.509000ms
recv seq:1,time:0.310000ms
2 packets transmitted, 2 received, 0.00% packet loss

# 3) 4-52 NPU 0 -> 3-51 NPU 0
device 0 EID 0000:0000:007f:0500:0010:0000:df63:1b00 to 0000:0000:007f:0500:0010:0000:df62:1b00
recv time out seq:0
recv time out seq:1
2 packets transmitted, 0 received, 100.00% packet loss
```

## 队列资源、UB Credit 与 UDP 喷洒模式（`-show_list` / `-credit` / `-udp`）

在 `hidevlab-3-51` 上查看运行着 Prefill 进程（已完成 MemFabric 初始化）的 NPU 0：

```bash
hccn_tool -g -show_list -i 0 -d udmac0d1e5
hccn_tool -g -credit -i 0 -u 1 -p 0
hccn_tool -g -udp -i 0 -d udmac0d1e3
```

```text
**********RES_DEV_TA**********
----------SEG----------
seg_cnt             :20
----------JFS----------
jfs_cnt             :0
----------JFR----------
jfr_cnt             :2
----------JFC----------
jfc_cnt             :4
---------JETTY---------
jetty_cnt             :2
------JETTY_GROUP------
jetty_group_cnt     :0
----------RC-----------
rc_cnt              :0
**********RES_DEV_TA**********

link_alloc_port_share_credit:314
link_cur_used_port_share_credit:0
link_alloc_vl_pri_credit(0):28
link_cur_used_pri_credit(0):0
...

mode  : not configured
sport : not configured
```

MemFabric 初始化后已注册 `20` 个 `SEG` 内存段与 `2` 个 `JETTY`/`JFR`、`4` 个 `JFC`；因尚未发生跨机 KV 拉取，`RC` 和 `JFS` 为 `0`。

## 实时带宽、包统计与 `urma_perftest`

查看机内 UB 口实时带宽与累计包统计（`hidevlab-3-51`）：

```bash
hccn_tool -g -bandwidth -i 0 -u 1 -p 0 -time 200
hccn_tool -g -stat -i 0 -u 1 -p 0
```

```text
Bandwidth TX:       0.00 MB/sec
Bandwidth RX:       0.00 MB/sec

packet statistics:
port_id: 0
is_uboe_port: 0
...
ub_mem_pkt_cnt_rx: 604408719
ubmem_bypass_nl_cnt_rx: 2007822908
...
route_err_cnt_rx: 0
out_err_cnt_rx: 0
length_err_cnt_rx: 0
rx_busi_flit_num: 813646768142
rx_send_ack_flit: 898089344193
```

`route_err_cnt_rx`、`out_err_cnt_rx`、`length_err_cnt_rx` 全为 `0`，`ub_mem_pkt_cnt_rx` 累计超过 6 亿，表明机内 UB 内存通道无错包。

待跨机 UBoE 链路 UP 后，可用 `urma_perftest` 测真实的跨机 URMA 读写带宽与时延：

```bash
# 1) Server 端（hidevlab-3-51 NPU 0）启动 read_bw 服务（模拟 Decode 从 Prefill 拉取 KV）
hccn_tool -t -urma_perftest -i 0 -d udmac0d1e3 -type read_bw --eid_idx 0 -P 21115 --bind_ip 20.0.244.31

# 2) Client 端（hidevlab-4-52 NPU 0）发起压测（-type 可换为 write_bw / read_lat / write_lat，加 -B 测双向）
hccn_tool -t -urma_perftest -i 0 -d udmac0d1e3 -type read_bw --eid_idx 0 -P 21115 -S 20.0.244.31 --sip 20.0.244.41 --dip 20.0.244.31

# 3) 清理异常残留的压测进程
hccn_tool -t -urma_perftest -i 0 -d udmac0d1e3 -type reset
```
