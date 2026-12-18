# 监控

Prometheus 配置、Grafana 仪表盘和抓取目标统一放在本目录。WSL 与远端共用这套配置。

依赖 Docker Engine 和 Docker Compose V2，可用 `docker --version`、`docker compose version` 检查。

## 本机 WSL

```bash
cd ~/ai-infra-dev/observability
docker compose up -d prometheus grafana
```

访问 Prometheus `http://127.0.0.1:9090`，Grafana `http://127.0.0.1:3000`。WSL 无法路由到的远端目标会显示为不可达。

## Hidevlab 远端

SSH 登录对应服务器，在仓库目录直接运行脚本：

```bash
cd ~/ai-infra-dev/observability

# Prefill 机 hidevlab-3-51
bash bin/start-node-exporter.sh 172.27.5.151:9100

# Decode 机 hidevlab-4-52
bash bin/start-node-exporter.sh 172.27.5.152:9100
bash bin/start-remote-stack.sh
```

Prometheus 和 Grafana 直接挂载仓库中的配置。`~/ai-infra-dev-runtime-data/observability/` 只保存指标数据和实验运行时生成的抓取目标。

Grafana 通过 SSH 隧道访问：`ssh -L 13000:127.0.0.1:13000 hidevlab-4-52`，然后打开 `http://127.0.0.1:13000`。

## 接入服务器组

把 vLLM 和 node_exporter 地址追加到 `targets/vllm.json`、`targets/node.json`，并填写统一的 `site`、`instance`、`role` 标签。无需新增 Grafana 配置或仪表盘。

网卡速率包含接口上的其它流量，不能代表精确的 P→D KV payload 速率。HiSparse `host_to_device_bytes` 表示 Decode 从主机内存恢复 KV 到 NPU 的流量。
