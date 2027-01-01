# 可观测性

本仓库将**实时时序监控**与**历史实验结果分析**解耦：

- **Prometheus + Grafana（实时态）**：仅采集正在运行中的 vLLM、MemCache、AISBench 实时进度与 NPU/宿主机指标。实验结束后不再把静态 CSV / `.tar.gz` 历史批处理结果反复灌进时序库。
- **DuckDB（历史态）**：本机 WSL 侧通过 `python3 ~/ai-infra-dev experiment results` 从本地实验目录增量构建可重建的 `~/ai-infra-dev-runtime-data/experiments.duckdb`（包含 `runs`、`run_groups`、`perf_results`、`accuracy_results` 四张表），支持跨实验对比与只读 SQL 查询。

依赖 Docker Engine 和 Docker Compose。WSL 用 `docker compose`，Hidevlab 用独立版 `docker-compose` v2.40.3。两端直接挂载仓库里的 Prometheus 配置、抓取目标和 Grafana 仪表盘。

## 本机 WSL

```bash
cd ~/ai-infra-dev/observability
docker compose up -d
```

访问 Prometheus `http://127.0.0.1:9090`，Grafana `http://127.0.0.1:3000`。WSL 无法路由到的远端目标会显示为不可达。

常驻实时指标采集与动态发现网关已收编为统一 CLI 子命令（向 `$OBSERVABILITY_STATE_DIR` 写入 Prometheus `file_sd` 目标并暴露 HTTP exporter，仅追踪运行中的实验和 `--npu` 宿主机）：

```bash
python3 ~/ai-infra-dev experiment collect --bind <WSL_DOCKER_BRIDGE_IP>
```

历史实验结果汇总与 SQL 查询（纯离线，不连 SSH）：

```bash
python3 ~/ai-infra-dev experiment results
python3 ~/ai-infra-dev experiment results sql "SELECT run_id, group_name, concurrency, ttft_median_ms, output_throughput_tok_s FROM perf_results WHERE complete ORDER BY run_id DESC LIMIT 20"
```

## Hidevlab 远端

SSH 登录后，在两台机器上都先执行

```bash
cd ~/ai-infra-dev/observability
export COMPOSE_FILE=compose.yaml:compose.host.yaml
```

Prefill 机 `hidevlab-3-51` 只启动 node_exporter。

```bash
export NODE_EXPORTER_ADDR=172.27.5.151:9100
docker-compose up -d node-exporter
```

Decode 机 `hidevlab-4-52` 同时启动 node_exporter、Prometheus 和 Grafana。

```bash
export NODE_EXPORTER_ADDR=172.27.5.152:9100
docker-compose up -d
```

在本机运行 `ssh -L 13000:127.0.0.1:13000 hidevlab-4-52`，打开 `http://127.0.0.1:13000`。

## 接入服务器组

将 vLLM 和 node_exporter 地址分别追加到 `targets/vllm.json` 和 `targets/node.json`，填写 `site`、`instance`、`role`。每台机器的 `NODE_EXPORTER_ADDR` 要与对应的抓取地址一致。

新监控主机首次启动前，先创建数据目录。Hidevlab 已完成这一步。

```bash
data_dir=${OBSERVABILITY_STATE_DIR:-$HOME/ai-infra-dev-runtime-data/observability}
mkdir -p "$data_dir/textfile"
sudo install -d -o 65534 -g 65534 "$data_dir/prometheus-data"
sudo install -d -o 472 -g 0 "$data_dir/grafana-data"
```

`node_exporter` 默认开启网卡、CPU/负载、内存、`vmstat`、文件系统、NFS、TCP 统计及 `textfile`（目录为 `$data_dir/textfile`）采集器；如需扩展自定义指标，将 `.prom` 文件原子写入 `textfile/` 目录即可。

网卡速率包含接口上的其它流量，不能代表精确的 P→D KV payload 速率。HiSparse `host_to_device_bytes` 表示 Decode 从主机内存恢复 KV 到 NPU 的流量。
