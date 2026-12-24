# PCP / DCP

参考资料：
- https://pisceskkk.github.io/CP-Viz/va-onboarding/#slide=3
- https://docs.vllm.ai/projects/ascend/en/main/developer_guide/Design_Documents/context_parallel.html
- vllm并行策略之DCP(Decode Context Parallel) - 梦初的文章 - 知乎 https://zhuanlan.zhihu.com/p/2020086868914499979

PCP(Prefill Context Parallel): 切输入序列（切算力）, 降低TTFT
- 由于masked attention的计算是下三角，所以是第一个token和最后一个token放同一个rank。（首尾拼接）

DCP(Decode Context Parallel): 切KVCache（切显存）, 降低TPOT
- 交错（Interleave）的形式切分KVCache
- Slot Mapping:  token 的逻辑位置转换为KV Cache物理位置的映射，属于KVCache管理模块
- Virtual Block
    - Block interleave size太小的时候，block内存利用率不足，本来16个token可以放在同一个物理block的，但却被放到了4个物理block。

## DCP场景部署形态

### PD分离场景，P节点开DCP，D节点DCP=1

单纯为了P节点省显存

### DCP的全部合法取值

依据上游 `vllm/config/parallel.py` 与 `docs/source/user_guide/feature_guide/context_parallel.md`：


| 场景 | `DCP` 可以等于什么 | 例子 |
| :--- | :--- | :--- |
| **`PCP > 1`** | 只能是 `1`、`PCP`、`PCP×TP` 三选一 | `TP=2, PCP=4` → `DCP` 只能取 `1 / 4 / 8`（不能取 `2`） |
| **`PCP = 1`（Standalone）** | `TP` 的任意约数（`TP % DCP == 0`） | `TP=8` → `DCP` 可取 `1 / 2 / 4 / 8`（注：SFA 稀疏模型要求 `DCP == TP`） |


所以开启 `PCP > 1` 且 `DCP > 1` 时，没有别的取值，`DCP` 要么只跨 PCP 切（`DCP = PCP`），要么跨整块 PCP × TP 全切（`DCP = PCP × TP`）。

### 2. 实际生产里的典型用法（最佳实践）

1. **长上下文常规部署（单机够用）：`PCP = 1, DCP = TP`**（如 `TP8 × DCP8`）
   - MLA 原本在 TP 内每卡都存一份重复 KV，开满 `DCP = TP` 把冗余全换成长上下文显存，且不引入 PCP 调度复杂度。
2. **超长上下文 Prefill（需要 PCP 降 TTFT）+ KV Pool**：
   - **能 `TP=1` 时**（如 EP/DP 场景）：最常见 **`TP=1, PCP = DCP`**（例如 `PCP8/DCP8`、`PP4/PCP16/TP1/DCP16`），此时两种形式重合。
   - **权重放不下必须 `TP > 1` 时**，两种都常用，按瓶颈二选一：
     - **`DCP = PCP × TP`**：KV 显存压缩最大化（省 `PCP × TP` 倍），代价是 Decode gather 通信域更大、池化逻辑 block 变粗（`block_size × PCP × TP`，前缀命中率略降）；
     - **`DCP = PCP`**：显存已经够用、更在意控制通信开销和更细的前缀命中粒度（只按 `PCP` 放大 block）。
   - **生产避坑**：开了 `PCP > 1` + KV Pool 时，**不建议把 `DCP` 留成 `1`**（每张 PCP 卡都存全量 KV 副本，浪费显存且把池化查表放大 `PCP` 倍，见 [vllm-ascend#24825](https://github.com/vllm-project/vllm-ascend/issues/24825)）。
