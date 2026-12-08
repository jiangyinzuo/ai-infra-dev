<!-- 这是任务模板，按需填写 -->

# 任务

## 背景

<描述>

## 任务列表

### AISBench精度测试

参数配置gpqa, temperature=1, top_p=0.95, 输出64K

AISBench命令示例
```python
ais_bench \
  --models vllm_api_stream_chat \
  --datasets gpqa_gen_0_shot_cot_chat_prompt \
  --mode all --dump-eval-details \
  --host-ip 127.0.0.1 --host-port 8000 \
  --model-name glm --path "$GLM53_MODEL_DIR" \
  --batch-size 4 \
  --max-out-len 65536 \
  --generation-kwargs '{"temperature":1,"top_p":0.95,"ignore_eos":false}' \
  --work-dir ./outputs/glm53-gpqa
```

### AISBench性能测试

解释
```
--tokenid-config-request-size 输入
--tokenid-config-prefix-len 0 把所有合成输入的公共前缀长度设为 0
--max-out-len 输出
--request-count 64 让 AISBench 生成 64 条合成样本
--batch-size 最多同时有多少条请求在途
--num-prompts 一轮正式测评跑多少条请求
--request-rate 0 时，有请求完成、空出位置，就继续发下一条。

没有显式设置的参数
--num-warmups 预热请求
```

取值示例
```python
ais_bench --mode perf \
  --models vllm_api_stream_chat \
  --datasets synthetic_gen_tokenid \
  --host-ip "$PD_HOST" --host-port "$PD_PORT" \
  --model-name "$SERVED_MODEL" --path "$GLM53_MODEL_DIR" \
  --tokenid-config-request-size 32768 \
  --tokenid-config-prefix-len 0 \
  --max-out-len 1024 \
  --generation-kwargs '{"ignore_eos":true}' \
  --request-count 64 \
  --batch-size  1 8 16 32 48 64 \
  --num-prompts 1 8 16 32 48 64 \
  --request-rate 0
```

## 时间

凌晨2点~4点 （以WSL上的当地时间为准）

## 机器和Docker容器名

机器, 容器
hidevlab-2, jiangyinzuo-bindfs-dev2

备注：可以提前通过以下命令查看镜像，创建容器
```bash
python3 ssh/container-dev/devtools/ images ls --host <机器>
```

## vLLM-Ascend部署方式

单机 8 卡部署示例。在仓库根目录运行。
```bash
python3 code/dev vllm-ascend serve \
  --config code/dev/serve_config_v2/vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl \
  --model "${GLM53_MODEL_DIR:?请设置 GLM-5.3 MXFP4 权重目录}" \
  --devices 0,1,2,3,4,5,6,7
```

- 代码分支: main
- 机器: hidevlab-2
- 模型: /mnt/share/weights/GLM-5.3-w4a4c8-mxfp4

| 容量项 | 单卡 | 8 卡合计 |
|---|---:|---:|
| 标称 HBM | 96 GiB | 768 GiB |
| 104 个主权重分片，按 8 卡均摊 | 48.73 GiB | 389.81 GiB |
| `--gpu-memory-utilization 0.9` 下总容量 | 86.40 GiB | 691.20 GiB |
| 扣除权重估算后的余量 | 37.67 GiB | 301.39 GiB |


这 37.67 GiB/卡 还要分给 HCCL、激活、算子工作区、 KV cache等。

备注：可以通过以下命令启发式查找一台远程服务器下的模型目录
```bash
python3 ssh/container-dev/devtools/ models discovery --host <机器>
```

