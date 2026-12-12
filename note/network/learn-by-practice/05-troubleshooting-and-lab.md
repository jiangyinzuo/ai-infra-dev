# 实战排障案例、动手实验与 `hccn_tool` 速查手册

本篇汇总 `hidevlab-3-51` + `4-52` 双机 PD 分离的排障过程、两个动手实验、脚本解析方法与命令速查表。

## 实战案例复盘：双机 PD 分离启动失败

### 应用层到控制面定位

执行 `python3 code/dev/ experiment status` 显示 `startup_status: "starting"`，请求 `hidevlab-4-52` 的 Proxy 端口 `172.27.5.152:18300` 报错：

```text
curl: (7) Failed to connect to 172.27.5.152 port 18300 after 0 ms: Couldn't connect to server
```

核对日志与 Host 网络：
1. `prefill.log` 和 `decode.log` 均已输出 `Application startup complete.`；`decode.log` 已收到 `GET /health HTTP/1.1" 200 OK`，而 `prefill.log` 没有任何 `/health` 记录，目录中未生成 `proxy.log` 和 `startup.json`。按 [deploy.py](file:///root/ai-infra-dev/code/dev/experiment/vllm-ascend/deploy.py#L366-L401) 逻辑，编排脚本从 Decode 容器同时探活两端成功后才启动 Proxy，卡点在 `4-52` 到 `3-51` 的控制面。
2. 从 `4-52` 测试 `ping 172.27.5.151`（`data0.172`）0% 丢包（~0.38ms），但 `curl --noproxy '*' http://172.27.5.151:18301/health` 返回 `No route to host`。
3. `firewall-cmd --zone=public --list-all` 显示两机的 `data0.172` 均在 `public` zone，`ports` 为空，非 `ssh/mdns/dhcpv6-client` 的 TCP 端口全被拒绝。

### 参数面 `hccn_tool` 排障

1. 第一轮基线（2026-12-11）：`hccn_tool -g -dev_info -i 0` 显示仅机内电口 UB（`UDie 1 p0~p7`、`UDie 0 p0`）为 `UP`，跨机 UB 光口与 UBoE 光口全 `DOWN`；`optical_id 0..4` 全部 `module absent`，`/etc/hccn.conf` 为空。
2. 第二轮复测（2026-12-12）：UBoE 模块已插上并配好 `/etc/hccn.conf`（`20.0.244.x` / `20.0.246.x`），`udmac0d1e3` 已生成 EID，但 8 卡 `p8/p9` 仍全 `DOWN`，`hccn_tool -t -ping` 100% 丢包。
3. 光模块状态：`hccn_tool -g -optical -i 0 -optical_id 4` 显示 `SOURCEPHOTONICS SPQ4E44SQCEHW1` 已 `present`（23~24°C），但 `High_power: disable`、`tx signal status: disable`、`Bias/TxPower/RxPower = 0.0000`、`RxLos = Abnormal`。
4. 试探拉起（注意 `-t -optical` 带不换行的交互确认 `Are you sure you want to continue?(y/n)`，非交互执行需加 `echo y |` 与 `ssh -n`）：`hccn_tool -s -link -i 0 -d bond0 -up` 成功但仍无 LLDP 邻居；开启诊断模式后执行 `-high_power enable` 报错：

```text
Environment error: The target object is uninitialized. Please try again later.
```

对应 `/var/log/hccn_tool/hccn_test.log` 错误码 `ret=0x1f0e`。原因在于热插光模块后驱动/硬件尚未完成初始化，需由运维重启或复位模块并核对交换机侧 200G×2 LACP 端口，同时在两机 `firewalld` 放通 `data0.172`。

## 动手实验

### 实验 1：UBoE `DOWN → UP` 全栈 `diff`

在 UBoE `DOWN` 时保存一份基线快照；待链路调通后再采集一次，用 `diff -u` 直接对比 L1 → L3 各层状态变化：

```bash
collect_uboe_snapshot() {
  for cmd in \
    "-dev_info -i 0" \
    "-optical -i 0 -optical_id 4 -cfg_status" \
    "-optical -i 0 -optical_id 4" \
    "-port_info -i 0 -u 1 -p 8" \
    "-status -i 0 -d bond0" \
    "-bond_attr -i 0 -d bond0" \
    "-lldp -i 0 -d bond0" \
    "-arp -i 0 -d bond0" \
    "-ip_route -i 0 -d bond0"; do
    echo "=== hccn_tool -g $cmd ==="
    hccn_tool -g $cmd 2>&1
  done
}

collect_uboe_snapshot > /tmp/uboe_down.txt

# 链路拉通后：
# collect_uboe_snapshot > /tmp/uboe_up.txt
# diff -u /tmp/uboe_down.txt /tmp/uboe_up.txt | less
```

重点观察：
- L1：`High_power: disable → enable`、`TxPower / RxPower` 恢复正常 dBm、`RxLos: Abnormal → Normal`、`phy_link: no link → link`
- L2：两从口 `Aggregator ID` 合并、`Actor/Partner Churn State` 退出 `churned`、`-lldp` 出现交换机端口、`-arp` 学到真实 MAC
- L3：`ip_route` 中的 `linkdown` 消失

### 实验 2：负载运行时的实时观测

跑机内多卡推理、跨机 `urma_perftest` 或 PD 分离请求时，在另一终端轮询带宽与 URMA 队列计数：

```bash
watch -n 1 '
  echo "--- NPU0 UB (u1 p0) BW ---"
  hccn_tool -g -bandwidth -i 0 -u 1 -p 0 -time 200
  echo "--- NPU0 UBoE (u1 p8) BW ---"
  hccn_tool -g -bandwidth -i 0 -u 1 -p 8 -time 200
  echo "--- URMA Resources (udmac0d1e5 / udmac0d1e3) ---"
  hccn_tool -g -show_list -i 0 -d udmac0d1e5 | grep -E "cnt"
  hccn_tool -g -show_list -i 0 -d udmac0d1e3 | grep -E "cnt"
'
```

业务发包时可看到 `SEG`、`JETTY`、`RC` 计数增长及对应端口的 MB/sec 带宽峰值；UBoE UP 后还可结合 `hccn_tool -g -pfc_stat -i 0 -d bond0` 检查是否发生拥塞反压。

## 脚本解析 `hccn_tool` 输出

A5 当前版本的 `hccn_tool` 没有 `--json` 或 `--csv` 选项，自动化脚本可按场景选择：

1. 优先调单项 `key: value` 查询（如 `-g -link`、`-g -ip`、`-g -gateway`、`-g -net_health`），避免解析大表。
2. 读静态 IP/网关直接解析 `/etc/hccn.conf`（标准 `key=value`，注意不反映实时 UP/DOWN）。
3. 解析 `-dev_info` / `-optical` 的 ASCII 表格时，注意多值续行首列为空（如 `bond0` 第二条 slave、`udmac0d1e5` 后续 EID），且相邻表列数不同、可能无空行分隔：

```python
def parse_hccn_tables(text: str) -> list[list[dict[str, str]]]:
    tables, headers, rows, last_key = [], None, [], ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if headers is None or len(cells) != len(headers):
                if headers is not None and rows:
                    tables.append(rows)
                headers, rows, last_key = cells, [], ""
            else:
                if cells[0]:
                    last_key = cells[0]
                else:
                    cells[0] = last_key  # 继承续行主键
                rows.append(dict(zip(headers, cells)))
        elif not line.startswith("+") and headers is not None:
            if rows:
                tables.append(rows)
            headers, rows, last_key = None, [], ""
    if headers is not None and rows:
        tables.append(rows)
    return tables
```

解析宿主机网卡（如 `data0.172`）直接使用 `ip -j addr` 的原生 JSON。

## 常用命令速查表

| 排查目标 | 命令 | 健康状态特征 |
|---|---|---|
| 单卡全部端口与 EID | `hccn_tool -g -dev_info -i 0` | 目标口 `UP`，`udmac*` 有 EID |
| 扫 8 卡 UBoE 物理口 | `for i in {0..7}; do echo -n "NPU$i: "; hccn_tool -g -dev_info -i $i \| grep ETH \| awk '{printf "p%s=%s ",$4,$10}'; echo; done` | 全部 `p8=UP p9=UP` |
| 单口物理层详情 | `hccn_tool -g -port_info -i 0 -u 1 -p 8` | `dl_link: link`, `phy_link: link` |
| 光模块在位与光功率 | `hccn_tool -g -optical -i 0 -optical_id 4` | `present`, `High_power: enable`, `RxLos: Normal` |
| 光模块发光开关 | `hccn_tool -g -optical -i 0 -optical_id 4 -cfg_status` | `tx signal status: enable` |
| 链路误码 | `hccn_tool -g -bit_err -i 0 -u 1 -p 0` | `st_fec_decoding_fail_num: 0x0` |
| LACP 聚合 | `hccn_tool -g -bond_attr -i 0 -d bond0` | `MII Status: up`，两从口 `Aggregator ID` 一致 |
| 交换机邻居 | `hccn_tool -g -lldp -i 0 -d bond0` | 返回对端交换机名称和端口 |
| ARP 表 | `hccn_tool -g -arp -i 0 -d bond0` | 非全零 MAC |
| 无损流控映射 | `hccn_tool -g -pfc / -prio_tc / -qos_to_dscp / -dscp_to_tc` | 两端与交换机配置一致 |
| IP / 网关 / 路由 | `hccn_tool -g -ip / -gateway / -ip_route -i 0 -d bond0` | 无 `linkdown` 标记 |
| UBoE IP 跨机互通 | `hccn_tool -t -ping -i 0 -src_address <SRC> -dst_address <DST>` | `0.00% packet loss`（含跨网段） |
| 灵衢 UB EID 互通 | `hccn_tool -t -ub_ping -i 0 -src_eid <SRC> -dst_eid <DST> -cnt 3` | `0.00% packet loss` |
| URMA 读写带宽 | `hccn_tool -t -urma_perftest -i 0 -d udmac0d1e3 -type read_bw ...` | 跑通且无超时 |
| URMA 队列资源 | `hccn_tool -g -show_list -i 0 -d udmac0d1e5` | 业务期间可见活跃 `SEG/JETTY/RC` |
| 实时带宽与包计数 | `hccn_tool -g -bandwidth / -stat -i 0 -u 1 -p 0` | `route_err/out_err/length_err` 为 `0` |
| 超节点与机内拓扑 | `npu-smi info -t spod-info -i 0` / `npu-smi info -t topo` | `Super Pod ID` 与拓扑符合预期 |
| Host 防火墙 | `firewall-cmd --zone=public --list-all` | `data0.172` 已移至 `trusted` 或放通端口 |
