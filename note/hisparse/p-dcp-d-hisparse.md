# 修改点

1. `class _HiSparsePullThread(MooncakePullRecvingThread)` 负责D节点从P节点pull MLA主KV和Indexer KV，需要修改。

_HiSparsePDWorker 持有并启动 _HiSparsePullThread

- _HiSparsePDWorker 准备传输缓冲区。 register_kv_caches()
- _HiSparsePullThread 执行请求级 Pull

> MooncakePullRecvingThread基类、_MemFabricPullWorker基类

## 跨节点传输KVCache，P节点和D节点KVCache 布局不同

PD分离模式下，P和D节点可能由于并行策略不同、KVCache结构和生命周期不同，导致两边KVCacche布局不同。

P和D不仅要交换KVCache，还要交换关于KVCache布局的元数据。

可能的布局不同：
- 张量维度顺序（LBNHC）
    - 跨层连续性
- DCP交错排布
- TP, PP...
- 不同的数据类型：即使Indexer Cache一个用int8，一个用fp8，也会因为关联的缩放因子（用于恢复精度）不同，导致KVCache布局不同。
- 不同的block_size
- 物理页和逻辑视图差异
- ...

在P节点DCP + D节点HiSparse中，
- P节点的DCP交错排布

```
 ┌───────────────────────────────┬────────────────────┬─────────────┐
 │ 全局 token 位置（从 0 开始）  │ P 源位置           │ D Host 目标 │
 ├───────────────────────────────┼────────────────────┼─────────────┤
 │ 0–127                         │ rank 0，block_id=1 │ block_id=1  │
 ├───────────────────────────────┼────────────────────┼─────────────┤
 │ 128–255                       │ rank 1，block_id=1 │ block_id=2  │
 ├───────────────────────────────┼────────────────────┼─────────────┤
 │ 256（tail block只含一个有效 token） │ rank 0，block_id=2 │ block_id=3  │
 └───────────────────────────────┴────────────────────┴─────────────┘
```

- P和D的layer 顺序可能不同（pull_worker.py）

```
 ┌──────────────┬────────────┬────────────┬────────────┐
 │ 缓存名       │ D 层表下标 │ P 层表下标 │ 得到的层对 │
 ├──────────────┼────────────┼────────────┼────────────┤
 │ layer.0.main │          0 │          3 │ (0, 3)     │
 ├──────────────┼────────────┼────────────┼────────────┤
 │ layer.1.main │          1 │          2 │ (1, 2)     │
 ├──────────────┼────────────┼────────────┼────────────┤
 │ layer.2.main │          2 │          1 │ (2, 1)     │
 ├──────────────┼────────────┼────────────┼────────────┤
 │ indexer      │          3 │          0 │ (3, 0)     │
 └──────────────┴────────────┴────────────┴────────────┘
```

vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:375-388
```python
    def _build_remote_transfer_layout(
        self,
        remote_metadata: MooncakeTransferMetadataGroups,
    ) -> tuple[
        dict[int, dict[tuple[int, int], list[list[int]]]],
        dict[int, list[tuple[int, int]]],
    ]:
        """Build per-PP layer matches and producer PCP/TP candidates.

        Candidate ranks are TP-major/PCP-minor flattened worker ranks. Groups
        use the same layout as ``remote_tp_rank_groups``:
        one outer entry per required remote head/TP piece and one inner list of
        replica candidates (DCP=1) or participating DCP shards (DCP>1).
        """
```


# 测试要点

- GLM IndexShare: 1/3/6 份主 KV + 1 份 Indexer K

# 设计文档

## 变量名说明

Host Source page 指 D 端 Host 整页，Host Source 有固定的 Token-major 行格式要求。

> 因为Host Source是在host 和device memory之间换入换出，所以采用了操作系统“Page”的命名。

kernel block 指 P 端/Mooncake 传输块。

### remote_layer_block_size的“layer”的含义

这里的 layer 就是指 模型里的某一个具体网络层（按层粒度，per-layer），用来和全局的 block_size 区分开。

对照 vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/metadata.py:114-119 和 vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py:677-684 就能看清：

- pp_metadata.block_size：整个引擎统一的全局 --block-size（只有一个 int）；
- pp_metadata.layer_names：所有参与传输的层列表（如 layer.0.main、layer.0.indexer、layer.1.swa...）；
- `pp_metadata.layer_block_sizes[remote_index]`：第 remote_index 这一层自己的调度器块大小。

## PD分离 + HiSparse设计背景

PD分离流程 ../pd-disaggreation/vllm-ascend/mooncake-pull.md

MooncakePullRecvingThread, 拉模式。

Decode节点会从Prefill节点拉取以下KVCache:
- 主MLA -> Host Source
- SFA Indexer

Decode节点内部Host -> Device (H2D):
- Host Source -> Resident
- Hot?

### P -> D格式转换


| 场景 | P 端排布 | D 端排布 | 需要重排吗？ |
| --- | --- | --- | --- |
| **普通 PD（无 HiSparse）的主 MLA** | NoPE / RoPE 分离（或同为打包） | 与 P 端一致 | **不需要**（NoPE→NoPE，RoPE→RoPE 直拷） |
| **SFA Indexer（含 HiSparse PD）** | K 平面 +（可选）Scale 平面 | 与 P 端一致（即便是 C8 打包页，也按 K/Scale 两个分量暴露地址，见 `base_worker.py`） | **不需要**（D2D 按分量直拷，NPU 上没有重排） |
| **HiSparse PD 的主 MLA（C8 量化 / FlashMLA 打包）** | 单组件 Token-major（每行 `[NoPE \| RoPE \| Scale]`） | Host Source 也是 Token-major | **不需要**（D2H 整页直拷，`_reorder_host_pages` 不触发） |
| **HiSparse PD 的主 MLA（BF16 等 NoPE/RoPE 分离布局）** | Component-major（`[All NoPE]`, `[All RoPE]`） | Host Source 要求 Token-major（每行 `[NoPE_i \| RoPE_i]`） | **需要**（因为目标在 Host CPU 内存里，所以拉完后在 CPU 侧原地 `_reorder_host_pages`） |


## 修改点1：block校验

Paged Attention逻辑块 --通过查找block table-> Paged Attention物理块（即调度器Scheduler Block） --1:scale映射--> kernel block（核函数实际处理的数据块粒度）

具体的注意力后端决定了核函数实际处理的kernel block大小。

Scheduler block可以被进一步切分为多个kernel block，所以scale >= 1。

### scale >= 1 的例子一：Kimi K3.1 SFA/MLA + KDA混合模型

Kimi K3.1 同时有 KDA（类似 Mamba 的固定大小 recurrent state）层 和 MLA/SFA Attention 层，它们共享同一个 KV 显存块池。
池中每一块字节数都是一样的。

一个 KDA state 页占的字节数比较大，而 MLA 开启 FP8/INT8 量化后单个 token 的字节数很小。

因此，调度器块的size是两者的最小公倍数，此时
- 调度器块大小!=SFA NPU算子支持的`kernel_block_size`
- KDA那边仍然是一个slot占一个recurrent state。

### scale >= 1的例子二：DCP + SFA, SFA indexer的scale = dcp_size > 1

(主KV仍然是scale=1)

假设--block-size=128, P节点开启DCP=2，输入256个token。

Scheduler对DCP的规则（虚拟块）：1块包含`block_size * dcp_size`个token。
`virtual_block_size = block_size * dcp_size = 256`

每来256个token，DCP只分配1个块号。这一个块号（例如`block_id=5`）下发给多个DCP rank。

Rank 0 存前128个token，占一个block。
Rank 1 存后128个token，占一个block。单卡张量形状=`[num_blocks,128,...]`

但是，**常规**SFA的Indexer要存全量token，保证单卡做topk选块时看见所有历史token。`enable_sfa_dcp_sharded_indexer=false`
Indexer 在 Rank 0 和 Rank 1 上都是全量复制（replicated）的。

出于对齐考虑，Scheduler 侧对于这 256 个 token的index cache，仍然只分配 1 个块号，但block-size却等于128，
因此需要把单卡 Indexer Tensor 分配成 `[num_blocks * 2, 128, ...]`，用两个相邻的128-token kernel block来存储Indexer Tensor。

此时，scale = 2

vllm_ascend/attention/indexer.py:335

---

查block table的时机：
- Triton 算子 `_compute_slot_mappings_kernel`写KV（计算 slot_mapping）
- 读 KV（Attention 计算），算子的输入包含block_table
    - 如果scale > 1: 传给算子前，通过AttentionGroup.map_to_kernel_block_table()把表里的物理块号展开成 kernel block 号
- PD分离 + P节点开DCP场景，Mooncake KV 传输：MooncakePullRecvingThread._compute_group_block_ids()， 在 CPU 侧直接查表并展开成 kernel block ID

### HiSparse的Host Source池，local_scale恒为1

#### 1. 架构上的根本原因：HiSparse Host Source 本身就不该有 `local_scale > 1`

回顾产生 `scale > 1` 的两种场景：

1. **NPU 混合模型共享显存池**（如 Kimi K3.1 / Qwen4，为了对齐 NPU 上较大的 Mamba/KDA state 页，把 Attention 调度器块放大，再在 NPU 上拆成多个小 kernel block）；
2. **DCP 下的全量复制 SFA Indexer**（`sfa_dcp_replicated_indexer_size = dcp_size > 1`）。

再看 **D 端的 HiSparse Host Source**：

- 它在 **CPU 上有自己独立的 Host 内存池**（`hisparse_host_num_blocks`，由 `host_pool_gib` 单独管理，不和 NPU 侧的 Mamba/Indexer 共用显存块池，见 `vllm_ascend/hisparse/binding.py`）；
- 它不是 Replicated Indexer，且 D 端本身是 `DCP = 1`；
- 它**不直接喂给 NPU Attention 算子**（NPU 算子读的是 Hot/Resident，Host Source 只是 CPU 侧按页存放、按行 gather 的冷存储，见 `vllm_ascend/hisparse/cache_ops.py`）。

因此，**Host Source 在架构上根本不存在“1 个逻辑 Host Page 拆成多个 NPU kernel block”的需求**，它的 `local_scale` 天生恒等于 `1`。

#### 2. 工程上的原因：为什么`_append_host_layer_reads` 和 `_host_pull_components`不顺手写成 `spec.block_size // local_scale`？

1. **只改这里会制造“假支持”，掩盖下游未验证的风险**：
   就算把 `_append_host_layer_reads` 和 `_host_pull_components` 里的 `spec.block_size` 改成 `local_block_size // local_scale`，整个 HiSparse 下游（Host 池页管理、`_restore_pages` 按逻辑 Host Page 做 H→D 恢复、tail block边界恢复等）全都是围绕“1 个调度器块 = 1 个 Host Source Page”设计的，并没有为 `local_scale > 1` 做过适配和验证。
   对于当前架构根本不支持的模式，**在入口显式 `local_scale != 1` 直接 fail-fast 报错，比在传输函数里静默兼容更安全**。
2. **历史实现简洁性**：
   `_HiSparsePullThread` 最初在 `#22109` 合入时就是基于“Host Source 恒为 1 块 = 1 页”编写的，直接用 `spec.block_size` 最简洁（不需要在每次热路径上反复做除法，也不会改变已有单测 `test_hisparse_pd.py` 对 mock 字段的最小依赖）。


### 待测试项

- 标准 SFA（本 PR 常规场景）：D 端 page_tokens = 128，P 端 remote_scale = 1 → page_tokens * remote_scale = 128，要求 P 端 layer_block_size == 128；
- 混合模型（P 端因对齐 Mamba/KDA 放大调度器块）：D 端 page_tokens = 128，P 端 remote_scale = 4 → page_tokens * remote_scale = 512，与 P 端 layer_block_size = 512 匹配。

## 修改点2： DCP + Hisparse场景下，tail block拉取

假设 block_size = 128，P 端 DCP = 2，来了 prompt_tokens = 257（= 2 * 128 + 1）：

- Page 0（token 0..127）在 P rank 0
- Page 1（token 128..255）在 P rank 1
- Page 2（token 256，只有 1 个 token 的tail block） 在 P rank 0

## DCP路径对tail block拉取的优化

PD分离实现细节：vLLM v1中，prompt中的最后一个token需要在D节点重算 ../pd-disaggreation/last_prompt_token.md

在普通的 PD 分离（无 HiSparse）中，D 节点拉完 KV 后，第一步 Decode 会重算最后一个 prompt token（用来产 logits / 续推），
所以普通 NPU KV Pull 刻意不把最后这 1 个 token 算进需要拉取的范围——反正 D 节点自己会立刻算出来覆盖写入 NPU KV Cache。

## 非DCP路径，以及常规Replicated Indexer路径，没有忽略拉取"只有一个token的tail block"

非 DCP 和 Replicated Indexer 的 P/D 块列表是 1:1 顺序对齐的，根本不需要按 token 坐标重算映射，直接对两端 Scheduler 实际分配出来的块列表取 min(len)即可。
就算特意在非 DCP / Replicated Indexer 里人为裁掉tail block，也只有 prompt_tokens % block_size == 1（1/128 的概率）才能省下 1 个块，收益几乎为零，反而会破坏 HiSparse 这类需要tail block的场景，因此完全没必要加。

## HiSparse的约束

- Decode 启动前，HiSparse 的 Host 导入/恢复流程会按完整的请求页（含tail block）恢复到 Host Source / Resident，之后 Decode 才会重放最后一个 token 并把新算的 KV 镜像写回 Host；
- 如果跳过tail block，不但 Host Source tail block里留下未初始化的脏数据，而且和同请求里走了非 DCP 分支的 NPU Indexer（拉了 3 页）在页范围上也不一致（如 prompt_tokens=1 或前缀命中只剩tail block时主 KV 甚至为空）。


---

Decode Node想拉的token区间：[start_token, end_token)
remote_num_prompt_tokens（P 端实际算完 KV 的 prompt 长度）
  - 常规模型（MooncakeBaseConnectorScheduler.need_truncate=False）：P 端不截断，remote_num_prompt_tokens == local_num_prompt_tokens == N
  - 线性注意力 / SWA / 压缩缓存（need_truncate=True）：P 端在 Prefill 前截掉了最后 1 个 token，remote_num_prompt_tokens == N - 1（比 local_num_prompt_tokens 少 1）；
local_num_prompt_tokens（D 端本地的 prompt 长度）


前提：
def _compute_group_block_ids(...):

DCP (if is_dcp_transfer) + HiSparse Host Resident (include_prompt_tail_block)

block_size = 128，本地无 Prefix Cache 命中（num_computed_tokens = 0）
原始请求长度：local_num_prompt_tokens = 257

P端场景：
- need_truncate=False，**约束：最后一个token可拉可不拉，出于性能优先不拉**
  - 常规SFA的主MLA和Indexer
  - remote_num_prompt_tokens = 256
- need_truncate=True，只为N-1=256个token分配2块block **约束：永远不拉最后一个token**
  - 线性注意力/PoolPDScheduler/NixlConnector
  - remote_num_prompt_tokens = 257

need_truncate=True：块表本身已经不包含第N个token了。所以必须拉取所有块，不能再少拉任何一块
host_source=True: HiSparse要求拉取所有块。不能少拉任何一块

D端场景：
- HiSparse Host Source（host_source = True）：不是“强行拉 P 没算的块”，而是“D 端不再额外 - 1，允许拉到 P 端实际算出的最远位置”——最终 min(N, N - 1) = N - 1，以 P 端为准

后续如果支持P端混合注意力，D端HiSparse，
need_truncate=True 且host_source = True
- remote_num_prompt_tokens = N - 1，P实际只算了N-1个token
  - N=257,实际只分/算了2块256token，D拉取2块
  - N=258,实际分/算了3块237token, D拉取3块

不走DCP：不论是否为host_source，全拉（含tail block）

特例：DCP场景，need_truncate=False,host_source=False,少拉1token tail block。

end_token = min(local_num_prompt_tokens, remote_num_prompt_tokens)

  • need_truncate = True → remote_num_prompt_tokens = N - 1 → end_token = N - 1（不拉最后 1 个 token）；
  • need_truncate = False → remote_num_prompt_tokens = N → end_token = N（普通 NPU 和 HiSparse Host 都全拉，和非 DCP 路径一模一样）。


一个hack的优化，当最后一个block只包含1个token时，由于vLLM PD分离重算最后一个prompt token的机制，可以省掉对tail
  block的传输。然而，以下两种情况下不能采用这种优化：1）P端已经主动截断了最后一个token（线性注意力场景），剩下token都是有用的，必须全部拉取；2）HiSparse等必须要求拉取所有P节点的场景。

                           │ host_resident = False（普通 NPU）                                │ host_resident = True（HiSparse Host）
  ───────────────────────┼──────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
   need_truncate = True  │ 全拉已分配块（P/D 已截到前 N - 1 个 token，每块都含必用 token）  │ 全拉已分配块（P/D 已截到前 N - 1 个 token，每块都含必用 token；且 HiSparse 通过 include_prompt_tail_block=True
                         │                                                                  │ 要求将已分配块全部拉齐进 Host Source）
   need_truncate = False │ 唯一能少拉 1 块的特例（- 1 跳过仅含第 N 个 token 的 tail block） │ 全拉已分配块（HiSparse 通过 include_prompt_tail_block=True 要求将已分配块全部拉齐进 Host Source）
