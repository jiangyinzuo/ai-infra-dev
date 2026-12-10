## PD分离的实现细节：prompt中的最后一个token

### vLLM V1接口设计

vLLM V1 的 KVConnectorBase_V1 接口追求极简：只传 KV Cache，不传 Sampler 状态、不传 Hidden States、也不强制改写请求里的 prompt_token_ids。

在 vLLM 里，从 P 拉取 KV 在调度器眼里等价于一次外部 Prefix Cache 命中（get_num_new_matched_tokens）。而 vLLM 的 Prefix Caching 有一条基本前提：

> 缓存命中最多到 num_tokens - 1，永远至少留最后 1 个 token 给本地模型跑一次前向，这样才能自然走完 ModelForward → LM Head → Sampler（以及 MTP 投机解码取 last hidden state）的统一闭环。

如果 Proxy 发给 P 跑完 max_tokens=1 后，只把 kv_transfer_params 透传给 D（原样发送长度为 N 的 prompt，不把 P 采样的首 token 接管进来），D 节点就必须重算第 N 个 prompt token（下标 N - 1）来衔接本地前向并产出首个输出 token。

#### 官方RFC讨论

- vLLM RFC #31064：[RFC]: Optional Hidden States Transfer in KVConnectorBase_V1 to Eliminate Decoder Prefix-Prefill in P/D Disaggregation
    - 直接点明了 vLLM V1 当前是靠“Decoder 侧重算最后 1 个 prompt token（decoder prefix-prefill）”作为 workaround 来获得首 token 的 hidden states；
    - 同时也分析了它的代价：在部分异构/DP Decode 场景下，往纯 Decode batch 里塞进 prefix-prefill 会造成明显的延迟毛刺和冗余计算。
- 本仓库内文档：vllm_ascend/distributed/kv_transfer/pd_pool/README.md:85-89 也明确写出了 prompt_length - 1 异步分配与单 token tail block跳过的契约。
- 此外，上游围绕这条边界也出过不少经典 bug（如 #65550 滑动窗口重算最后 token 读到 null block、#63693 repetition penalty 边界问题等），全都是这个 - 1 接棒机制的衍生问题。

#### 问题：普通Attention是幂等的，可以重算KV；线性注意力/滑窗注意力是历史状态累加，不能重算，不具备幂等性。如何保障正确性？

##### 线性注意力下的计算流程

- **从传输通道看**，线性注意力计算仍然只走同一套 `KVConnector` / `kv_caches` 通道（不传 `hidden_states` 或采样器状态）
- **从传输内容看**，线性注意力传的不只传统 K/V 了——vLLM V1 把线性注意力（Mamba1 / Mamba2 / GDN / KDA）的 **Conv State + Recurrent State（隐状态矩阵 $S$）** 统一抽象成 `MambaSpec` 塞进了 `kv_caches` 池里，PD 分离时由 Mooncake 连同 Attention KV 一起传过去。
    - 见 `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py` 中的 `_append_mamba_transfer_addresses`）

###### 如何解决“D 端重算最后 1 个 token”与“线性注意力不能叠算”的矛盾？

vLLM-Ascend 的做法是：不改 D 端重算第 $N$ 个 token 的机制，而是让 P 端少算 1 个 token，把“重算”变成“接力算”。

1. **P 端提前截断 1 个 token（`need_truncate=True`）**：
   `MooncakeBaseConnectorScheduler.on_new_request()`（`base_scheduler.py`）把 P 端收到的 prompt 直接 pop 掉最后一个 token（$N \to N-1$）。
   于是 P 端只算前 $N - 1$ 个 token，线性注意力的隐状态精确停在 **$S_{N-1}$**（而不是 $S_N$）。
2. **PD 传状态槽位（只拷 1 个状态块 $S_{N-1}$）**：
   `MooncakePullRecvingThread._compute_group_block_ids()`（`pull_worker.py`）直接把 P 端最后一个状态块（$S_{N-1}$）通过 RDMA 拉进 D 端对应的状态槽（若 P/D TP 数不同，还在 `_append_mamba_transfer_addresses` 里按 head/projection 维度切分对齐）。
3. **D 端把第 $N$ 个 token 接力算完**：
   D 端拿到 $S_{N-1}$ 后，第一步前向执行第 $N$ 个 token，线性注意力从 $S_{N-1}$ 正常推进 1 步到 $S_N$ 并产出首输出 token。

这样一来，对线性注意力来说，**第 $N$ 个 token 从头到尾只在 D 端算了 1 次（根本没被重算）**，既完全兼容了 vLLM V1 “只传 `kv_caches` + D 端算最后 1 个 token”的框架，又保证了数学上的严格等价。

##### 常规注意力的prefill可以只算N-1个token吗

数学上说，常规注意力如果 P 端也截断成 N - 1、D 端算第 N 个，结果也是对的。

vLLM看起来能只算N-1个token的理由：
- PD分离下，vLLM的首token是decode产生的，sglang的首token是prefill产生的。 --> vLLMP端不产生首token，少算一个没事。
- vLLM的前缀匹配：块粒度hash匹配、只有在block填满的时候才会算hash，前缀复用。如果没填满，没有机会前缀匹配。 --> token数是block_size * k + 2就行了
    - vLLM的缓存命中上限公式：(len - 1) // block_size * block_size。因为它要让一个未命中的token去跑模型前向。算出logits来采样第一个输出token。所以是"+2"

vLLM实际上仍然选择算N个token的理由：
- 减少代码侵入式修改，truncate的细节比较hack。
    - 反观 vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/utils.py:41-68 的 truncate_request_for_prefill，它要原地修改 Request 的 prompt_token_ids / _all_token_ids / prompt_embeds / block_hashes，还要打 _p_side_truncated 标记防抢占重入二次截断、处理 lookahead 和 num_tokens == 1 边界（光 tests/ut/kv_offload/mooncake_v2/test_pull_scheduler.py:1095-1170 就专门给它写了一堆防回归测试）
    - 常规注意力幂等可重算、根本不需要这个 hack
- 和下游消费者的约定
    - HiSparse Host Source 要求在 D 端重放最后 token 之前导入完整的 tail block（包括 N = k * block_size + 1 时第 N 个 token 所在的尾块）；如果 P 端把 N 截成 N - 1，P 端根本不会算第 N 个 token、连这个尾块都不会分配，D端无块可拉
- 对外接口语义兼容性（不只服务示例 Proxy）
    - 虽然仓库自带的 load_balance_proxy_server_example.py 丢弃了 P 端输出，但 MooncakeConnectorV2 作为通用引擎接口，不能破坏 P 端 max_tokens=1 返回正确首 token（以及kv_transfer_params["last_token_id"]）的契约——一旦对常规模型默认截断，所有直接消费 P 端首 token 或 last_token_id 的外部编排器/离线脚本都会直接拿到错误 token。

##### 整体考虑线性注意力 + 普通注意力

请求的生命周期：P 端 → D 端调度 → D 端拉取 → D 端首步前向

线性注意力与普通注意力共用同一套代码，根据 `need_truncate` 和 `include_prompt_tail_block` 走不同分支。

> 注：`Scheduler` 指 `vllm.v1.core.sched.scheduler.Scheduler`（及其异步/Ascend 子类，如 `AsyncScheduler`、`BalanceScheduler` 等）；`MooncakePullConnectorScheduler`（继承自 `MooncakeBaseConnectorScheduler`）挂载在 `Scheduler.connector` 上由其回调。

###### Step 1：Prefill Node根据`need_truncate`，判断Prefill只算前N-1还是N个token

`MooncakeBaseConnectorScheduler` & `MooncakePullConnectorScheduler`

- 请求进入 P 节点 `Scheduler` 时，触发 [`MooncakeBaseConnectorScheduler.on_new_request()`](`vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py`)：
  - 由统一开关 `self.need_truncate` 判断模型是否包含不可叠算/不可早驱逐的状态层（线性注意力 `MambaSpec`、滑窗 `SlidingWindowSpec`、压缩缓存）：
    - **`need_truncate=True`**：截掉最后 1 个 prompt token，P 端只算前 `N - 1` 个 token（线性注意力隐状态精确停在 $S_{N-1}$，SWA 保留第 $N$ 个 token 所需的窗口页）；
    - **`need_truncate=False`**：不截断，算完完整 `N` 个 token（普通 Attention 每 token 独立槽位，后续 D 端重算第 $N$ 个 token 原地覆写是幂等的）。
- Prefill 结束后，[`MooncakePullConnectorScheduler.request_finished()`](vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py) 把实际计算长度 `remote_num_prompt_tokens`（`N - 1` 或 `N`）及对应的 `remote_block_ids` 发给 D 端。

###### Step 2：Decode Node异步分配块表

`Scheduler` + `KVCacheManager` + `MooncakeBaseConnectorScheduler` / `MooncakePullConnectorScheduler`

- 请求带着原始长度 `N` 进入 D 节点 `Scheduler`，先调用 `MooncakeBaseConnectorScheduler.get_num_new_matched_tokens()`：
  - 用同一个 `self.need_truncate` 计算可匹配长度 `actual = N - 1 if self.need_truncate else N`，返回 `num_external_tokens = max(actual - num_computed_tokens, 0)`。
- `Scheduler` 调用 `KVCacheManager.allocate_slots()` 为这 `actual` 个 token 分配本地块：
  - 当 $N = k \cdot \text{BS} + 1$ 时，`need_truncate=True` 不会分配单 token 的 tail block，`need_truncate=False` 会分配出 tail block。
- 随后 `MooncakePullConnectorScheduler.update_state_after_alloc()` 与 `build_connector_meta()` 把 `local_block_ids`、`local_full_block_ids`、`local_num_prompt_tokens = N`、`remote_block_ids`、`remote_num_prompt_tokens` 打包为 `ReqMeta`，随 `SchedulerOutput` 下发给各卡 Worker。

###### Step 3：Decode Node Worker 计算拉取块范围

`MooncakePullRecvingThread._compute_group_block_ids()`（HiSparse 子类为 `_HiSparsePullThread`）

同一个请求里可能混有多种层，`_compute_group_block_ids()`（`vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py`）统一按层类型与是否走 DCP 分流：

**非DCP和DCP都要求区分Prefill算了N还是N-1个token，只是具体实现逻辑不同**

1. **线性注意力层（`MambaSpec`）**：
   直接把 P 端最后一个有效状态块（$S_{N-1}$）拷入 D 端对应状态槽，不涉及 tail block。
2. **非 DCP Attention & Replicated Indexer**：
   P/D 块顺序 1:1 对齐，直接按 `scale` 展开后取 `min(len(local), len(remote))`——天然跟随 Step 1/2 的分配结果（`need_truncate=True` 时自动不含 tail block，`need_truncate=False` 时自动包含 tail block），既不会越界也无需手算 token 上界。
3. **DCP Attention（`is_dcp_transfer=True`）**：
   因 P/D 块按 DCP 打散，必须按 token 坐标遍历查 `local_full_group_block_ids[local_page]`，由两行统一决定上界：
   ```python
   local_end = local_num_prompt_tokens if include_prompt_tail_block else local_num_prompt_tokens - 1
   end_token = min(local_end, remote_num_prompt_tokens)
   ```
   - **普通 NPU 组（`host_resident=False`）**：`local_end = N - 1`。
     - 当模型 `need_truncate=True`（例如混合了线性注意力的 Kimi K3.1）时，Step 2 只分到了 `N - 1` 的块，止于 `N - 1` **防止查 `local_full_group_block_ids` 越界**；
     - 当模型 `need_truncate=False`（纯 Attention/SFA）时，即便 Step 2 已经分配了单 token 的 tail block，跳过它也无害，因为 Step 4 会在 NPU 上直接写出 `slot[N-1]`。
   - **HiSparse Host Source 组（`host_resident=True`）**：`include_prompt_tail_block=True` → `local_end = N`。
     - 因为 Step 4 重算第 $N$ 个 token **之前**，`AscendHiSparseConnectorWorker` 会先从 Host Source 恢复 tail block 到 Resident，必须拉取有效 tail block（且避免 $N=1$ 或前缀命中只剩尾 token 时主 MLA 漏传）；
     - 同时 `min(local_end, remote_num_prompt_tokens)` 依然受 P 端长度兜底，若未来与 `need_truncate=True` 组合也不会越界。

###### Step 4：D 端首步 Decode 闭环 — `Scheduler` + `NPUModelRunner`

拉取完成后，D 端 `Scheduler` 调度该请求在 `NPUModelRunner` 上重算第 $N$ 个 prompt token（若 Step 2 未分配 tail block，此时由 `KVCacheManager` 补分配）：
- 线性注意力精准从 $S_{N-1}$ 推进到 $S_N$（无叠算）；
- 普通 Attention / SFA 将新算 KV 幂等覆写进 `slot[N-1]`（HiSparse 同步通过 eager host mirror 写回 Host Source），产出首输出 token 并进入正常 Decode。

#### 混合注意力（Kimi K3.1）要求只算N-1个token，HiSparse要求拉取所有block，怎么办

两者其实**并不矛盾**，而且现有代码里的 `end_token = min(local_end, remote_num_prompt_tokens)` 已经天然把这个问题解干净了。

核心在于理清 **HiSparse 到底要求拉什么**：
> HiSparse 并不是要求“永远必须拉下标 `N - 1` 所在的块”，而是要求：**D 端在异步拉取阶段分配了哪些 Host Source 页（覆盖 `num_external_tokens` 的范围），PullWorker 就必须把这些页全部拉完整，不能留空/脏页。**

代入具体数字验证（假设 Kimi K3.1 混合模型 `need_truncate=True`，`block_size=128`）

关键代码（`vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py`）：
```python
local_end = local_num_prompt_tokens if include_prompt_tail_block else local_num_prompt_tokens - 1
end_token = min(local_end, remote_num_prompt_tokens)
```

##### 情况 1：`prompt_tokens = 257`（`N = 257`，截断后 `N - 1 = 256` 刚好整页）

1. **P 端**：截断为 `256` token，算完 Page 0 (`0..127`)、Page 1 (`128..255`) 和 KDA 状态 $S_{256}$，发给 D：`remote_num_prompt_tokens = 256`（2 页）；
2. **D 端异步分配**：`get_num_new_matched_tokens` 因为 `need_truncate=True` 只返回 `256`，所以 D 端 Host Source **只分配了 2 页（Page 0、Page 1）**——**此时根本没有分配 Page 2**；
3. **D 端 Pull**：`local_end = 257`，`end_token = min(257, 256) = 256` → 正好拉完 Page 0、Page 1（与 D 端已分配的 2 页 100% 匹配，无越界、无脏页）；
4. **D 端首步 Decode（算第 257 个 token）**：此时 `KVCacheManager` 才为第 257 个 token **全新分配 Page 2**（它不属于需要从 Host restore 的历史页），KDA 精准从 $S_{256} \to S_{257}$，MLA 算出第 257 个 token 写入 Resident 并镜像到新分配的 Host Page 2。

##### 情况 2：`prompt_tokens = 258`（`N = 258`，截断后 `N - 1 = 257`，尾页里有 1 个 P 算好的 token `256`）

1. **P 端**：截断为 `257` token，算完 Page 0、Page 1、**Page 2（含 token `256`）** 和 KDA 状态 $S_{257}$，发给 D：`remote_num_prompt_tokens = 257`（3 页）；
2. **D 端异步分配**：`get_num_new_matched_tokens` 返回 `257`，D 端 Host Source 分配了 **3 页（Page 0、1、2）**；
3. **D 端 Pull**：`local_end = 258`，`end_token = min(258, 257) = 257` → `range(0, 257, 128)` 覆盖 `0, 128, 256`，**把包含 token `256` 的 Page 2 完整拉回 Host Source**；
4. **D 端首步 Decode（算第 258 个 token）**：HiSparse 先把带 token `256` 的 Page 2 从 Host Source 恢复到 Resident，然后执行第 258 个 token（下标 `257`），KDA 精准 $S_{257} \to S_{258}$，MLA 写入 `slot[257]`。

##### 现状说明（如果未来适配 Kimi K3.1 + HiSparse，卡点在哪）

- **在 `end_token` 这块没有矛盾**：`min(local_num_prompt_tokens, remote_num_prompt_tokens)` 对 `need_truncate=False`（取到 `N`）和 `need_truncate=True`（自动卡在 `N - 1`）两边都严丝合缝。
- 当前真正拦着“混合模型 + HiSparse”的不是这里，而是 `vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py` 中的 `validate_hisparse_pd_config`（目前硬限定了 Decode 端只能有 Host Source + NPU Indexer 这 2 个传输组，还不允许带第 3 组 Mamba/KDA 状态组）。

### 其它方案


| 路线 | 核心做法 | 代表系统 / 方案 | 优点 | 代价 / 限制 |
| --- | --- | --- | --- | --- |
| **路线 1：D 端重算最后 1 个 prompt token** | P 只传 KV；D 按 `N - 1` 命中外部缓存，本地重算第 `N` 个 prompt token 并自己采样 | **vLLM V1**（默认 `NixlConnector` / `MooncakeConnectorV2`） | **架构最简单、解耦彻底**：完全复用 Prefix Caching，天然兼容所有采样参数 / Grammar / MTP；甚至允许无 LM Head 的纯 Prefill 节点 | D 端多跑 1 个 token 的全层前向（TTFT 略增，DP Decode 下易有毛刺）；Mamba/KDA/SWA 必须做 P 端 `N - 1` 截断防叠算 |
| **路线 2：P 端直接移交首个输出 token（First-Token Handoff）** | P 算完完整 `0..N-1` 后直接采样出第 1 个输出 token $y_1$，立即流式返回给用户，同时把 `KV(0..N-1)` + $y_1$ 交给 D；D 直接拿 $y_1$ 当输入生成 $y_2$ | **SGLang PD 分离**、**DistServe**、**TensorRT-LLM Disagg**（以及改写 prompt 拼接 $y_1$ 的 Proxy） | **零重算、TTFT 最优**（$y_1$ 产出即可吐给用户，与 KV 传输并行）；Mamba/KDA 不必在 P 端截断 | **状态同步复杂**：logprobs、repetition penalty、Guided Decoding（FSM 状态）、MTP/EAGLE 所需的 hidden states/draft tokens 都要跨节点传递 |
| **路线 3：P 端传 KV + 最后 1 个 token 的 Hidden States** | P 算完 `0..N-1` 后，额外把最后 1 个 token 的 `hidden_state`（仅 `[1, hidden_dim]`，几 KB）传给 D；D 跳过全部 Transformer 层，直接过 LM Head + Sampler / MTP | **vLLM RFC #31064** | 消除 D 端 Transformer 重算，同时把采样器/Grammar/MTP 留在 D 端，无需同步采样器状态 | 需扩展 `KVConnectorBase_V1` 接口，增加 TP Gather / DP Broadcast 逻辑 |


- hidden_states: 最后一层 Transformer 输出的隐向量，维度是 hidden_dim（如 DeepSeek 为 7168）
- logits: hidden_states乘完 LM Head 词表矩阵后的结果，维度是 vocab_size（如 129,280）

路线3传 hidden_states 而不直接传 logits的原因：
1. 传输量小一个数量级：以 BF16 为例，1 个 token 的 hidden_states 约 14 KB（7168 × 2B），而 logits 约 258 KB（129280 × 2B），差了近 20 倍；
2. 兼容 MTP / EAGLE 投机解码：MTP / EAGLE 的 draft 层需要的是目标模型的 hidden_states 作为输入，光传 logits 起不动 MTP；
3. P 节点可以跳过 LM Head 计算：把 LM Head + Sampler 统一留在 D 端执行。

