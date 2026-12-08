# vLLM 服务配方

`--config` 接受发起端上的 Pkl 文件路径。NVIDIA GPU 使用 `vllm/` 下的配方，Ascend NPU 使用同级目录 `vllm-ascend/` 下的配方。发起命令的环境需要安装 Pkl CLI。

配方顶层的 `devices = 4` 表示按可见顺序自动选择 4 张空闲卡，`devices = List(3, 1, 2, 0)` 表示按给定顺序使用这 4 个设备 ID。两种写法的卡数都应符合并行配置。Ascend 使用 `Runtime` 编号，NVIDIA 使用 `index`。单机 P/D 按顺序先分给 Prefill，再分给 Decode。

命令行 `--devices` 优先于配方。`--devices 4` 选择 ID 为 4 的设备，`--devices auto` 按并行配置自动选卡。两处都省略时，终端提示输入空闲设备编号，可用逗号或空格分隔。

## 单机配方

| 模型与用途 | NVIDIA GPU | Ascend NPU |
| --- | --- | --- |
| Qwen3.5-0.8B，单卡 | [单卡配方](vllm/single/qwen3.5-0.8b.pkl) | [单卡配方](vllm-ascend/single/qwen3.5-0.8b.pkl) |
| DeepSeek-V3.2，SM120 HiSparse 随机权重 | [单卡](vllm/single/deepseek-v3.2-hisparse.pkl) · [双卡 DP2/EP1](vllm/single/deepseek-v3.2-dp2-ep1.pkl) | — |
| Qwen3-Next，Full Attention 与 GDN 的 KV 分组 | [单卡学习配方](vllm/single/qwen3-next-kv-groups.pkl) | — |
| GLM-5.3，完整 MXFP4 权重 | — | [八卡 TP8](vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl) |

从仓库根目录执行与设备匹配的命令。两份 Qwen3.5 配方共用 TP1、最大模型长度 5000、每批最多 16384 token、显存利用率 0.8 和 eager 模式。用 `--model` 传入目标机器上 Qwen3.5-0.8B 的权重目录，省略时交互选择本地模型。

```bash
python3 code/dev vllm serve --config code/dev/serve_config_v2/vllm/single/qwen3.5-0.8b.pkl
python3 code/dev vllm-ascend serve --config code/dev/serve_config_v2/vllm-ascend/single/qwen3.5-0.8b.pkl
```

Qwen3-Next 学习配方默认读取目标机仓库自带的 `config.json`，使用随机权重并跳过 tokenizer 初始化，可以完全离线运行。向 `tiny-qwen3-next-kv-groups` 发请求时，使用 `/v1/completions` 的 `prompt` 传入 token ID 数组。

DeepSeek-V3.2 单机学习配方关闭 FlashInfer autotune，可能降低推理性能。

## DeepSeek-V3.2 P/D + HiSparse

在 `code/` 下运行。控制端需安装 Pkl CLI，目标 vLLM 环境需安装 NIXL。两张 SM120 GPU 按 `--devices` 的顺序分别用于 Prefill 和 Decode。配方默认使用 `deepseek-ai/DeepSeek-V3.2` 的 tokenizer 与配置，以 BF16 随机权重启动，对外模型名为 `tiny-dsa`。

```bash
uv pip install --python vllm-workspace/vllm/.venv/bin/python 'nixl==1.5.2' 'nixl-cu13==1.5.2'
vllm-workspace/vllm/.venv/bin/python dev vllm serve \
  --config dev/serve_config_v2/vllm/pd/deepseek-v3.2-hisparse-pd.pkl \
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

### Ascend 服务的状态与日志目录

轻量 `serve` 从入口 Pkl 的顶层字段 `runtime_dir` 读取目标机器上的父目录。上面的 TP8 配方使用以下设置。

```pkl
runtime_dir = "/tmp/glm53-tp8"
```

工具会创建目录，并把这组服务的状态、锁和启动日志保存在 `/tmp/glm53-tp8/vllm-ascend-dev-<uid>-<hostname>/`。省略 `runtime_dir` 时，Ascend 服务默认使用 `/tmp/vllm-ascend-dev-<uid>-<hostname>/`，GPU 服务默认使用 `/tmp/vllm-dev-<uid>-<hostname>/`。多组服务同时运行时，为各组分别配置目录、设备和端口。

查询状态、查看日志和停止服务时，传入启动用的同一个 `--config`。

```bash
python3 code/dev vllm-ascend serve status --config code/dev/serve_config_v2/vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl
python3 code/dev vllm-ascend serve show-log --config code/dev/serve_config_v2/vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl
python3 code/dev vllm-ascend serve stop --config code/dev/serve_config_v2/vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl
```

从 WSL 发起时，为每条命令加上相同的 `--host` 和 `--container`。WSL 上的 Pkl CLI 解析本地 `--config` 文件。`runtime_dir` 也可以写成 `"~/vllm runs/glm53"`，目标容器会按自己的 `HOME` 展开 `~/`。

## Ascend A5 单机四卡教学示例：tiny-random GLM-5.3 P/D

| 角色 | NPU | 配置与职责 |
| --- | --- | --- |
| Prefill | 0、1 | TP2、DCP2，计算 prompt，将 KV 分片保存在两条 TP rank 上。 |
| Decode | 2、3 | TP2、DCP1，Mooncake 从 P 拉取 KV，HiSparse 管理 Host Source 与设备上的热 KV。 |
| Proxy | CPU | 把一个请求依次交给 P 和 D，从同一 HTTP 入口返回生成结果。 |

两端使用相同的六层 GLM-5.3 配置、BF16 随机权重和 FP8 KV。`--model` 指向本地 GLM-5.3 的模型配置和 tokenizer 目录，dummy 加载器负责初始化权重。随机模型适合观察请求如何跨越 P 和 D。[教学配方入口](vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl) · [模型尺寸](../tinyrandom_model/glm-5.3.json) · [Prefill](vllm-ascend/pd-hisparse/tiny-glm53/prefill.pkl) · [Decode](vllm-ascend/pd-hisparse/tiny-glm53/decode.pkl)

在 NPU 服务器上已加载 CANN 环境、安装 Pkl CLI 和匹配版本 vLLM-Ascend 的环境中，从 `ai-infra-dev` 根目录执行。`pd.pkl` 中的 `proxy.script` 指向本机 vLLM-Ascend 源码里的官方 pull 代理脚本。HTTP 服务绑定本机回环地址。

```bash
python3 code/dev vllm-ascend serve \
  --config code/dev/serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl \
  --model "${GLM53_MODEL_DIR:?请设置本机 GLM-5.3 模型目录}" \
  --devices 0,1,2,3
python3 code/dev vllm-ascend serve status --config code/dev/serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl
```

`xiaoqiaoling-a5-125` 使用同目录的 `pd-single-machine-xiaoqiaoling-a5-125.pkl`。它从 `/mnt/weight/GLM-5.3-BF16` 读取模型配置和 tokenizer，自动选择 4 张空闲 NPU，前两张用于 P、后两张用于 D。启动时可省略 `--model` 和 `--devices`。

该配方使用 `runtime_dir = "/tmp/tiny-glm53-pd"`，各角色的日志位于 `/tmp/tiny-glm53-pd/vllm-ascend-dev-<uid>-<hostname>/`。等 P、D 和 Proxy 的 API 就绪后，在同一容器内向 Proxy 发一个短请求。`show-log` 可以查看各角色的日志，`stop` 会停止整组进程。

```bash
curl --noproxy '*' http://127.0.0.1:8192/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny-glm-5.3","prompt":"The sky is","max_tokens":8,"temperature":0}'
python3 code/dev vllm-ascend serve show-log --config code/dev/serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl
python3 code/dev vllm-ascend serve stop --config code/dev/serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd.pkl
```

## Ascend A3 单机四卡 tiny-random GLM-5.3 P/D

小桥岭 25 的 P 使用 DCP2，D 使用 HiSparse，P、D 通过 SDMA 传输 KV。配方从 `/mnt/weight/GLM-5.3-BF16` 读取配置和 tokenizer，自动选择四张空闲设备。用同一个 `--config` 查询状态、查看日志或停止服务。

```bash
python3 code/dev vllm-ascend serve \
  --config code/dev/serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd-single-machine-xiaoqiaoling-a3-25.pkl \
  --host xiaoqiaoling-a3-25 --container jiangyinzuo-bindfs-dev1
```

## GLM-5.3 P/D

tiny random BF16，模型名 `tiny-glm-5.3`；两张 SM120 GPU，设备顺序 P、D。

| 配方 | NIXL | HiSparse | 状态 |
| --- | --- | --- | --- |
| `glm-5.3-nixl-pd-pull.pkl` | pull | 关 | 可运行 |
| `glm-5.3-nixl-pd-push.pkl` | push | 关 | 可运行 |
| `glm-5.3-hisparse-pd.pkl` | pull | 开 | 可运行 |
| `glm-5.3-hisparse-pd-push.pkl` | push | 开 | 保留失败复现 |

在 `code/` 下运行，替换 `RECIPE` 切换配方。配方共用端口，每次启动一组。模型配置与 tokenizer 默认来自 `zai-org/GLM-5.3`，也可以用 `--model` 指定目标机上的模型目录。

```bash
RECIPE=dev/serve_config_v2/vllm/pd/glm-5.3-nixl-pd-pull.pkl
vllm-workspace/vllm/.venv/bin/python dev vllm serve \
  --config "$RECIPE" \
  --devices "${P_GPU_UUID:?请设置P卡完整UUID},${D_GPU_UUID:?请设置D卡完整UUID}"
```

P/D 的 HTTP 端口为 8100、8200，NIXL side-channel 端口为 5600、5601，请求入口为 `http://127.0.0.1:8192/v1/completions`。

`status` 显示角色的地址和日志。默认运行目录为 `/tmp/vllm-dev-<uid>-<hostname>/`，每次启动产生 `serve-<id>-{prefill,decode,proxy}.log`，代理追踪文件使用同目录的 `serve-<id>-proxy-trace` 前缀。

```bash
vllm-workspace/vllm/.venv/bin/python dev vllm serve status --config "$RECIPE"
vllm-workspace/vllm/.venv/bin/python dev vllm serve show-log --config "$RECIPE"
vllm-workspace/vllm/.venv/bin/python dev vllm serve stop --config "$RECIPE"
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
MOONCAKE_CONFIG_PATH="$PWD/dev/serve_config_v2/vllm/pd/mooncake-pd.json" \
  vllm-workspace/vllm/.venv/bin/python dev vllm serve \
    --config dev/serve_config_v2/vllm/pd/glm-5.3-hisparse-pd-mooncake.pkl \
    --devices "${P_GPU_UUID:?},${D_GPU_UUID:?}"
```

`serve stop` 只停止 P/D 与代理；master/provider 单独 Ctrl-C。保留 provider 可跨 P/D 重启复用池，停止 provider 会丢失内存 KV。

## DeepSeek-V3.2 DP=2, EP=1

在 `code/` 下运行。两张 GPU 各运行一个 DP rank，每个 rank 保留完整的 MoE 专家。

```bash
vllm-workspace/vllm/.venv/bin/python dev vllm serve \
  --config dev/serve_config_v2/vllm/single/deepseek-v3.2-dp2-ep1.pkl \
  --devices "${GPU0_UUID:?设置 GPU0 完整 UUID},${GPU1_UUID:?设置 GPU1 完整 UUID}"
```
