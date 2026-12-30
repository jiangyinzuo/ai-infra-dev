## 池化写入(PUT)的原子性
一个写任务被并行拆分为多个子任务后，必须保证所有子任务写完成，才能提交。
否则另一个读任务可能读到不完整的KVCache

## put_step的含义

put_step：TP切分上，一个KV可能同时被复制到put_step个NPU Rank
```python
class BaseKVPoolWorker(ABC):
    def _init_key_head_config(self, model_config) -> None:
        self.current_layer = 0

        if self.use_mla:
            self.num_kv_head = 1
        else:
            self.num_kv_head = model_config.get_total_num_kv_heads()

        if self.num_kv_head < self.tp_size:
            self.put_step = self.tp_size // self.num_kv_head
        else:
            self.put_step = 1
        if self.use_kvpp:
            # Every owner saves all blocks of its layer shard, including its MTP replica.
            self.put_step = 1
```

## 共享大 GVA

好处：把元数据、Key 数量、Scheduler 查表和淘汰粒度都缩减成原来的 1 / N
- MetaService 元数据与 Key 数量减为 1 / N
- Scheduler 查表开销更低
- 淘汰（Eviction）天然“整块进出”，没有僵尸碎片

演进过程：
1. [#16208](https://github.com/vllm-project/vllm-ascend/pull/16208)：最早引入“共享大 GVA + 偏移写入”机制本身（_global_group_alloc_size），当时最初是为了让 PP 多个 stage 往同一个大 GVA 的不同 pp_layer_offset
  偏移里写。
2. [#16498](https://github.com/vllm-project/vllm-ascend/pull/16498)：紧接着叠在 #16208 之上，引入了 DCP 的共享大 GVA（按 2MB 对齐的 shard_stride * dcp_size 分配，每个 dcp_rank 写到 dcp_rank * shard_stride）。
3. [#20856](https://github.com/vllm-project/vllm-ascend/pull/20856)：因为 PP 已经改用独立的 @pp{rank} Key，去掉了 PP 的大区域偏移，于是只剩下 DCP 这一路还在用共享大 GVA。
4. [#27555](https://github.com/vllm-project/vllm-ascend/pull/27555)：把这段布局逻辑从 BaseKVPoolWorker._global_group_alloc_size 重构迁入了 gva.py:81-111 的 GvaDataPlane.group_object_layout。

Standalone (PCP=1) DCP 共享大GVA 元数据缩小为原来的 1 / dcp_size

### 一、具体会命中“共享大 GVA”的场景

触发条件在 `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/gva.py`（`GvaDataPlane.group_object_layout`）这一行：

```python
if worker.pcp_size == 1 and worker.put_step > 1 and worker.dcp_size > 1:
```

必须同时满足：`backend="memcache"`、`use_layerwise=True`、`pcp_size == 1`、`dcp_size > 1`、`put_step > 1`（即 `num_kv_head < tp_size` 且未开 `use_kvpp`；因为 GQA DCP 已移除，现实里就是 **MLA / SFA 模型且 `TP > 1`**）。`PP=1` 和 `PP>1` 都会命中。

展开到真实模型场景，具体是这两类：

1. **纯 MLA / SFA 模型，开 Standalone DCP（`PCP=1, TP>1, DCP>1, PP>=1`）**
   - 典型如 DeepSeek-V2/V3/R1、GLM-5.2/5.3（`TP4×DCP2`、`TP8×DCP8`、`PP2×TP8×DCP8`）。
   - 同一 `(head=0, pp_rank)` 下的 `dcp_size` 个分片共享 **1 个 Key / 1 个大 GVA**，第 `d` 个分片写到 `d * stride`。
2. **MLA/SFA + 线性注意力/Mamba/KDA 混合模型，开 Standalone DCP（`PCP=1, TP>1, DCP>1, PP>=1`）**
   - 典型如 Kimi-K3（MLA + KDA）、GLM-5.3-Flash、DeepSeek-V4/V4.1-Flash（例如 PR #27686 测的 `TP4×DCP4, PCP=1`）。
   - **容易忽略的现状细节**：这里面的 **MLA/SFA group** 是真的多卡共享 1 个 Key；但 **KDA/Mamba group** 本身是每卡独立 Key，只因为 `group_object_layout(group_id)` 目前只看 worker 级的 `worker.put_step > 1`、没按 group 区分，导致它也顺带按 `dcp_size` 倍分配了大 GVA（每张卡只写了其中 `1 / dcp_size` 段，其余段实际空着——PR #27686 里 Kimi-K3 KDA 测出来的每个 Key `24 MiB → 18.63 MiB` 也是因此按 `4 × stride` 算的）。

### 二、全场景对照表（哪些走 / 哪些不走）

| 场景 | 是否走共享大 GVA | 原因 / 布局 |
| :--- | :---: | :--- |
| **MemCache Layerwise + `PCP=1, DCP>1, TP>1`（MLA/SFA 及含它们的混合模型，`PP>=1`）** | **✅ 是（唯一剩余）** | 共享大 GVA，偏移 `dcp_rank * stride` |
| MemCache Layerwise + Stacked PCP+DCP（`PCP>1, DCP>1`） | ❌ 否（**PR #27202 隔离**） | 一分片一 Key（`memcache-cp-v3`），单分片偏移 `0` |
| MemCache Layerwise + `DCP=1`（含纯 TP、纯 PCP、PP） | ❌ 否 | 无 DCP 分片，偏移 `0` |
| MemCache Layerwise + `put_step == 1`（`TP=1` 或 `use_kvpp=True`） | ❌ 否 | 每张卡独立 Key，偏移 `0` |
| MemCache 非 Layerwise（`use_layerwise=False`） | ❌ 否 | 走 bulk 路径，不经 `GvaDataPlane` |
| Mooncake / Yuanrong 任意配置 | ❌ 否 | 一分片一 Key（`BlockKeyDataPlane` / bulk） |

*(注：这里说的“共享大 GVA”指**多卡共享同一对象按偏移分片**；同卡 L 层合并进 1 个 GVA 对象依然是所有 MemCache Layerwise 场景的常规基础行为。)*


### `put_step`代表什么：有`put_step`张TP卡共用同一个KVHead

`put_step > 1` 本意并不是代表 `TP > 1`，而是代表“有多张 TP 卡共用同一个 `head_or_tp_rank`（也就是撞在同一个 MemCache Key 上）”。

只是因为现在 GQA 的 DCP 已经被移除，能开 DCP 的只剩 `num_kv_head = 1` 的 MLA/SFA，结果上才恰好退化成和 `TP > 1`（且未开 KVPP）一致。

### 1. `put_step` 到底在算什么？

看 `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py`（`_init_key_head_config`）的定义：

```python
num_kv_head = 1 if use_mla else model_config.get_total_num_kv_heads()
put_step = tp_size // num_kv_head if num_kv_head < tp_size else 1
if use_kvpp:
    put_step = 1

head_or_tp_rank = tp_rank // put_step   # 这个值会编进 MemCache Key
```

它直接决定了**多张 TP 卡会不会撞到同一个 Key**：

| 情况 | `put_step` | `head_or_tp_rank` | 是否撞 Key / 需要共享大 GVA |
| :--- | :---: | :--- | :--- |
| GQA 且 `num_kv_head >= tp_size`（例如 8 头、TP=8） | `1` | `0, 1, ..., 7`（每卡唯一） | **不撞 Key**，每卡独立对象，偏移 `0` |
| 开启 `use_kvpp=True` | `1` | 每卡唯一 | **不撞 Key**，偏移 `0` |
| **MLA/SFA（`num_kv_head=1`）且 `TP > 1`** | `tp_size > 1` | 全都是 `0`（多卡共用） | **撞在同一个 Key 上**，必须划偏移 |
| GQA 且 `num_kv_head < tp_size`（例如 2 头、TP=8） | `4 > 1` | 每 4 张卡共用 1 个 | **撞在同一个 Key 上**，必须划偏移 |


### 2. 为什么它现在“看起来等价于 `TP > 1`”？

- **写代码时的历史原因**：PR #16498 当初支持 DCP 时，GQA DCP 还在，所以不能用 `tp_size > 1`（否则 `GQA 8 头 + TP8` 这种本来每卡独立 Key 的场景也会被错扩成 8 倍大 GVA），必须精确判 `put_step > 1`。
- **今天的现状**：后来 GQA DCP 被移除了（RFC #21305），能开 DCP 的模型只剩 MLA/SFA（`num_kv_head == 1`），所以只要没开 `use_kvpp`，公式里 `put_step == tp_size`，于是 `put_step > 1` 在实际部署里就刚好等价于 `TP > 1`。

顺便也能反过来印证前面提到的 **KDA/Mamba 过分配问题**：因为 `put_step` 是按主注意力（MLA `num_kv_head=1`）算出来的 **worker 级字段**，即使某个混合模型里的 KDA/Mamba group 实际是每张 TP 卡用独立 Key（按理说对该 group 等效于 `put_step=1`），`group_object_layout(group_id)` 依然因为看了 `worker.put_step > 1` 而给它也分配了 `dcp_size` 倍空间。
