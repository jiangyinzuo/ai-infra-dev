https://github.com/AISBench/benchmark

验证功能：tinyrandom模型
端到端验证精度：完整模型

## 使用AISBench精度测试和性能测试

vLLM Ascend的官方镜像中，自带[ais_bench](https://github.com/AISBench/benchmark)工具。


AISBench安装
```bash
uv venv --python 3.12
source .venv/bin/activate
pip install  -e ./ --use-pep517 -i https://repo.huaweicloud.com/repository/pypi/simple
ais_bench -h
```

### 精度测评（Accuracy Evaluation）

https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/base_tutorials/scenes_intro/home.html#id2

AISBench 的 `gpqa_gen_0_shot_cot_chat_prompt` 用的是 GPQA Diamond。
[GPQA](https://arxiv.org/html/2311.12022v1#S2.SS3) 主集有 448 道研究生级物理、化学和生物四选一题，Diamond 筛出其中 198 道，要求领域专家认可标准答案，同时多数非本领域的验证者即使能查资料也答错。
题目有足够难度让强模型做多步推理，判分仍然简单：AISBench 提取 Answer: C 这样的最终选项，与标准答案比对。
这适合测同一个模型换了推理引擎后，端到端答题正确率有没有变化。

[AISBench GPQA 配置](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/gpqa/gpqa_gen_0_shot_cot_chat_prompt.py)

我们采用以下配置：
```
gpqa, temperature=1, top_p=0.95, 输出64K
```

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

> temperature=0 会启用贪心解码

### 性能测评

PD分离下，D节点可能运行时捕获图模式。正式 benchmark 应等待图模式捕获完成，再把请求耗时计入结果。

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
