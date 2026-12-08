关闭 FlashInfer autotune，可能降低推理性能。

## DeepSeek-V3.2 P/D + HiSparse

- tiny random model（模型名tiny-dsa）
- NIXL

```bash
uv pip install --python vllm-workspace/vllm/.venv/bin/python 'nixl==1.5.2' 'nixl-cu13==1.5.2'
vllm-workspace/vllm/.venv/bin/python dev vllm serve \
  --script deepseek-v3.2-hisparse-pd.py \
  --devices "${P_GPU_UUID:?请设置P卡完整UUID},${D_GPU_UUID:?请设置D卡完整UUID}"
```

## GLM-5.3 单机 8 卡

完整的 `GLM-5.3-w4a4c8-mxfp4` 权重，适用于 8 张 96 GB Ascend950DT，配置为 DP1/TP8 与专家并行。模型服务监听 `127.0.0.1:8000`，服务名为 `glm`。[vLLM-Ascend 单机部署配方](../../vllm-ascend-workspace/vllm-ascend/docs/source/tutorials/models/GLM5.2.md#glm52-53-5-1-1-950dt)

在部署容器内的仓库根目录运行。Pkl 配方复用直接挂载 NFS 的模型加载设置，`GLM53_MODEL_DIR` 指向容器可见的完整权重目录。省略 `--model` 时会从发现的目录中交互选择。

```bash
python3 code/dev vllm-ascend serve \
  --config code/dev/serve_config_v2/vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl \
  --model "${GLM53_MODEL_DIR:?请设置 GLM-5.3 MXFP4 权重目录}" \
  --devices 0,1,2,3,4,5,6,7
```

## Ascend A5 单机四卡教学示例：tiny-random GLM-5.3 P/D

| 角色 | NPU | 配置与职责 |
| --- | --- | --- |
| Prefill | 0、1 | TP2、DCP2，计算 prompt，将 KV 分片保存在两条 TP rank 上。 |
| Decode | 2、3 | TP2、DCP1，Mooncake 从 P 拉取 KV，HiSparse 管理 Host Source 与设备上的热 KV。 |
| Proxy | CPU | 把一个请求依次交给 P 和 D，从同一 HTTP 入口返回生成结果。 |

两端使用相同的六层 GLM-5.3 配置、BF16 随机权重和 FP8 KV。`--model` 指向本地 GLM-5.3 的模型配置和 tokenizer 目录，dummy 加载器负责初始化权重。随机模型适合观察请求如何跨越 P 和 D。[教学配方入口](../serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl) · [模型尺寸](../tinyrandom_model/glm-5.3.json) · [Prefill](../serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/prefill.pkl) · [Decode](../serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/decode.pkl)

在 NPU 服务器上已加载 CANN 环境、安装 Pkl CLI 和匹配版本 vLLM-Ascend 的环境中，从 `ai-infra-dev` 根目录执行。`pd.pkl` 中的 `proxy.script` 指向本机 vLLM-Ascend 源码里的官方 pull 代理脚本。HTTP 服务绑定本机回环地址。

```bash
python3 code/dev vllm-ascend serve \
  --config code/dev/serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl \
  --model "${GLM53_MODEL_DIR:?请设置本机 GLM-5.3 模型目录}" \
  --devices 0,1,2,3
python3 code/dev vllm-ascend serve status
```

等 P、D 和 Proxy 的 API 就绪后，在同一容器内向 Proxy 发一个短请求。`show-log` 可以查看各角色的日志，`stop` 会停止整组进程。

```bash
curl --noproxy '*' http://127.0.0.1:8192/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny-glm-5.3","prompt":"The sky is","max_tokens":8,"temperature":0}'
python3 code/dev vllm-ascend serve show-log
python3 code/dev vllm-ascend serve stop
```

## GLM-5.3 P/D

tiny random BF16，模型名 `tiny-glm-5.3`；两张 SM120 GPU，设备顺序 P、D。

| 配方 | NIXL | HiSparse | 状态 |
| --- | --- | --- | --- |
| `glm-5.3-nixl-pd-pull.py` | pull | 关 | 可运行 |
| `glm-5.3-nixl-pd-push.py` | push | 关 | 可运行 |
| `glm-5.3-hisparse-pd.py` | pull | 开 | 可运行 |
| `glm-5.3-hisparse-pd-push.py` | push | 开 | 保留失败复现 |

在 `code/` 下运行，替换 `SCRIPT` 切换配方；共用端口，不能同时启动：

```bash
SCRIPT=glm-5.3-nixl-pd-pull.py
vllm-workspace/vllm/.venv/bin/python dev vllm serve \
  --script "$SCRIPT" \
  --devices "${P_GPU_UUID:?请设置P卡完整UUID},${D_GPU_UUID:?请设置D卡完整UUID}"
```

P/D HTTP：8100/8200；NIXL side-channel：5600/5601；请求入口：`http://127.0.0.1:8192/v1/completions`。
日志：`dev/serve_config/runtime/hisparse-pd-*/{prefill,decode,proxy}.log`；状态：

```bash
vllm-workspace/vllm/.venv/bin/python dev vllm serve status
vllm-workspace/vllm/.venv/bin/python dev vllm serve stop
```

pull 由 D 发起 NIXL READ；push 由 P 发起 NIXL WRITE，代理并发提交 P/D 请求。
纯 NIXL 两套使用相同模型、KV dtype、block size、容量和 seed，仅切换传输模式及配套代理。
现有代理带 tracing；用于路径学习，不能直接用请求耗时评价传输性能。

HiSparse + push 在 Decode 启动阶段保留框架原始错误，监管脚本随后停止整组服务：

```text
NotImplementedError: NixlPushConnector does not support mixed-memory KV caches
```

## GLM-5.3 P/D + Mooncake 池 + HiSparse

P：NIXL + Mooncake Store；D：NIXL + HiSparse，不写回池。单机 TCP 功能验证，非 RDMA 性能测试。
在 `code/` 下运行；master、client 分别保持前台运行，再启动 P/D：

```bash
uv pip install --python vllm-workspace/vllm/.venv/bin/python 'mooncake-transfer-engine-cuda13==0.3.14'
vllm-workspace/vllm/.venv/bin/mooncake_master --rpc_address=127.0.0.1 --rpc_port=50051 --metrics_host=127.0.0.1 --metrics_port=9003 --logtostderr
vllm-workspace/vllm/.venv/bin/mooncake_client --host=127.0.0.1 --port=50052 --master_server_address=127.0.0.1:50051 --metadata_server=P2PHANDSHAKE --protocol=tcp --global_segment_size=512MB --local_buffer_size=16MB --logtostderr
MOONCAKE_CONFIG_PATH="$PWD/dev/serve_config/mooncake-pd.json" vllm-workspace/vllm/.venv/bin/python dev vllm serve --script glm-5.3-hisparse-pd-mooncake.py --devices "${P_GPU_UUID:?},${D_GPU_UUID:?}"
```

`serve stop` 只停止 P/D 与代理；master/provider 单独 Ctrl-C。保留 provider 可跨 P/D 重启复用池，停止 provider 会丢失内存 KV。

## DeepSeek-V3.2 DP=2, EP=1

两张卡各运行一个 DP rank；MoE 专家不跨 DP rank 切分（不启用 `--enable-expert-parallel`）。

```bash
vllm-workspace/vllm/.venv/bin/python dev vllm serve \
  --script deepseek-v3.2-dp2-ep1.py \
  --devices "${GPU0_UUID:?设置 GPU0 完整 UUID},${GPU1_UUID:?设置 GPU1 完整 UUID}"
```
