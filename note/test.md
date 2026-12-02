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

> temperature=0 会启用贪心解码

### 性能测评
