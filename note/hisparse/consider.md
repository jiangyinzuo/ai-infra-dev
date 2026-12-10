# vLLM-Ascend PD 分离（MooncakeConnectorV2）KV 拉取约束与正确性对照

本文包含两张表：
- **表一（精简小表）**：聚焦本 PR（**P 节点 DCP + D 节点 HiSparse**）及核心关注场景的正确性机制，末尾附「我们还需要考虑的因素」；
- **表二（全景大表）**：覆盖 MooncakeConnectorV2 PD 分离下全部注意力/缓存类型、并行策略、传输模式与布局约束。

---

## 表一：本 PR（P 节点 DCP + D 节点 HiSparse）核心正确性对照小表

| 场景 | 传输对象与方向 | 块路由与 Scale 约束 | Tail Block 规则（`need_truncate` & `end_token`） | 布局重排与并发安全 | 核心代码与校验落点 |
| --- | --- | --- | --- | --- | --- |
| **非 HiSparse + 非 DCP**（纯 SFA / MLA） | 主 MLA (**D2D**), Indexer (**D2D**) | 1:1 顺序块表，按 `scale` 展开；要求 `local_kernel_BS == remote_kernel_BS` | `need_truncate=False`；按 `min(len(local), len(remote))` 自动跟随 Scheduler（**含 tail block**），D 端重算第 `N` token 幂等覆写 | 两端布局一致，**无重排** | `pull_worker.py` (`_compute_group_block_ids` 非 DCP 分支) |
| **非 HiSparse + DCP**（普通 NPU 主 MLA / Full） | 主 MLA / Full (**D2D**) | 走 `is_dcp_transfer` 按 token stripe 路由；要求 `interleave` 整除 `page_size` 且为 `kernel_BS` 整数倍 | `end_token = min(N - 1, remote_prompt)`：**不拉单 token tail block**（防 `N-1` 分配越界；NPU 重算第 `N` token 直接覆写无害） | 逐 kernel block 直拷，**无重排** | `pull_worker.py` (`is_dcp_transfer`) |
| **非 HiSparse + DCP**（SFA Replicated Indexer） | NPU Indexer (**D2D**) | `is_replicated_sfa_indexer=True`，**降级走非 DCP 路径**；P 端 `layer_BS = BS * dcp_size, scale = dcp_size` | 走非 DCP 分支，按 `min(len)` 自动跟随（纯 SFA **含 tail block**）；仅从单个 P rank 拉全量 | K / Scale 按分量暴露地址直拷，**无重排** | `pull_worker.py` (`_get_attention_dcp_sizes` / `is_replicated_sfa_indexer`)、`base_worker.py` |
| **非 HiSparse + 线性注意力**（Mamba / GDN / KDA，含 Kimi K3.1 混合 DCP） | Conv + Recurrent State (**D2D**) | 不按 DCP 分片；只传最后一个有效状态块 `local[-num_spec-1] ← remote[-1]`；不等 TP 按投影维度切片 | **强制 `need_truncate=True`**：P 端截断只算 `N - 1`（停在 $S_{N-1}$），D 端拉 $S_{N-1}$ 后接力算第 `N` token 推进 $S_{N-1} \to S_N$（**绝不叠算**） | 不等 TP 按 projection width 切片，**无 CPU 重排** | `base_scheduler.py` (`_needs_prefill_token_truncation`)、`mooncake/utils.py` (`truncate_request_for_prefill`)、`base_worker.py` (`_append_mamba_transfer_addresses`) |
| **D 端 HiSparse + 非 DCP**（Pull） | 主 MLA → Host Source (**D2H**), Indexer → NPU (**D2D**) | `D PCP=1`；D 端恰有 2 个传输组（Host Source + NPU Indexer）；Hot / Resident 不参与 PD 传输 | `need_truncate=False`；主 MLA 与 Indexer 均走非 DCP `min(len)`，**均含 tail block** | Shared Host 仅 **D TP0** 拉 Host Source；P 分离 NoPE/RoPE 时 READ 后做 **CPU 原地 `_reorder_host_pages`**；C8 直拷免重排 | `hisparse_pd.py` (`_HiSparsePullThread` / `validate_hisparse_pd_config`) |
| **D 端 HiSparse + P DCP > 1, D DCP = 1**（**本 PR**，Pull） | 主 MLA → Host Source (**D2H**), Replicated Indexer → NPU (**D2D**) | `D PCP=1, D DCP=1`；Host Source 新增 `_check_p_dcp_d_hisparse_constraint`：**`local_scale == 1`** 且 **`remote_layer_block_size == host_source_page_size * remote_scale`**；Indexer 走父类非 DCP 路径 | 主 MLA 开启 **`include_prompt_tail_block=group.host_resident`** → `end_token = min(N, remote_prompt)`，**拉取完整 tail block**（保证 Host 导入先恢复尾页再重放最后 token，且与 Indexer 一致） | 整页 1:1 映射保证每个 Host page 仅归属单一 P DCP rank，并发桶 READ 完成后原地 `_reorder_host_pages` 无竞态、不会静默算错行宽 | `hisparse_pd.py` (`_build_remote_transfer_layout` / `_check_p_dcp_d_hisparse_constraint`)、`pull_worker.py` (`include_prompt_tail_block`) |
| **D 端 HiSparse + 混合线性注意力（如 Kimi K3.1）**（暂不支持对照） | Host Source + NPU Indexer + Mamba State | 目前被 `validate_hisparse_pd_config`（仅允许 2 个传输组）拦住 | 若未来放开：`need_truncate=True` 下 `end_token = min(N, N-1) = N-1` 天然与 D 端分配对齐（`257` 不分配第 3 页，`258` 拉含 token `256` 的第 3 页），**无边界矛盾** | 需先扩展 `validate_hisparse_pd_config` 允许 Mamba/KDA 状态组走父类 `ordinary` 路径 | `hisparse_pd.py` (`validate_hisparse_pd_config`) |


### 我们还需要考虑的因素

1. **Prompt 长度与 Prefix Cache 组合边界**
   - **`N = 1`（单 token prompt）**：`N - 1 = 0`，若无 `include_prompt_tail_block=True`，主 MLA 直接 `return []` 漏传；
   - **`N = k * BS + 1`（单 token tail block）**：含前缀命中前 `k * BS` 个 token 后只剩尾块 1 个 token 的场景（如 `dcp3-prefix-leaves-only-tail`）；
   - **短 prompt 存在空闲 P DCP rank**：例如 `DCP = 3` 但 prompt 只有 2 页，P rank 2 无传输任务，桶调度与完成聚合不能卡死或漏报；
   - **多轮 stripe 回绕 + 对齐前缀命中**：前缀命中后首个未命中页可能落在非 rank 0 的 P DCP rank 上。
2. **多 P rank 并发读与故障语义**
   - **单 P rank READ 失败**：同一个请求的页面分散在多个 P DCP rank，当其中 1 个 rank 读失败而其他 rank 成功时，`failed_recving` / `finished_recving` 必须准确聚合上报，避免部分写入被当作成功继续 Decode（`request` 和 `batch` 两种 pull mode 均需验证）；
   - **Shared Host Pool 跨 TP 同步**：共享 Host 模式下只有 D 端 TP rank 0 拉取 Host Source 并做 `_reorder_host_pages`，其余 rank 只拉自己的 NPU Indexer；Decode 首次读取 Host Source 及后续写回同步必须确保 TP0 完成。
3. **KV 布局与量化格式组合**
   - **主 MLA 布局**：P 端分离 NoPE/RoPE（2 components）、flat 打包单槽位（1 flat component 拆两段）、以及 Token-major / C8 行打包（直拷 + 连续页 coalesce 免重排）；
   - **SFA Indexer 布局**：`unquantized`（BF16）、`split-to-packed C8`（P 分离 K/Scale → D 打包 C8）、`packed-to-packed C8`（P/D 均打包 C8），且需验证 `hisparse_block_stride > 1` 时的切片地址；
   - **P 端 Sharded Indexer 特例**：如 `kimi_linear / kimi_k31` 的 Indexer 不走全量复制而是走 DCP 分片，未来若与 HiSparse 结合需确认其 tail block 与 `include_prompt_tail_block` 行为（因为 Indexer 的 `host_resident=False`）。
4. **并行拓扑与块配置校验**
   - **不等 TP / 多 PP stage**：P 端 `PP > 1` 时不同 PP stage 的 `layer_pairs` 都要过 `_check_p_dcp_d_hisparse_constraint`；P 端 `TP != D TP` 且 `P DCP > 1` 时的候选副本组划分；
   - **P 端 `PCP > 1` + `DCP > 1`**：目前文档仅覆盖独立 SFA DCP（`P PCP=1, DCP=TP`），若组合 `P PCP > 1` 需实机端到端验证 worker rank 到 DCP rank 映射与副本选择；
   - **非法 `scale` / `block_size` 防御**：`local_scale != 1`、`remote_scale <= 0`、`remote_layer_block_size` 不可被 `remote_scale` 整除或商不等于 `host_source_page_size`，以及 `cp_kv_cache_interleave_size` 非法配置。
5. **传输模式、运行器与部署运维约束**
   - **Pull vs Layerwise Push**：当前仅 Pull 模式（`use_layerwise=false`）支持 P DCP + D HiSparse，需搭配 `load_balance_proxy_server_example.py`（P-first）；Layerwise Push 仍硬性要求 `PP=PCP=DCP=1`；
   - **Connector 顺序与配置互斥**：Decode 端必须使用 Model Runner V2、开启 `eager_host_mirror: true`、`MultiConnector` 中 `HiSparseConnector` 必须排在 `MooncakeConnectorV2` 之前、不能与 `sparse_kv_offload_config.enabled` 共存；
   - **硬件与内存池**：A2/A3 仅 INT8 C8、950PR&950DT 支持 BF16 / E4M3FN C8（不支持 C4 / TurboQuant）；同机多实例并发初始化 MemFabric Host Pool 可能争抢连续大页导致 `offload.initialize()` 失败；
   - **MTP / Speculative Decoding**：与 HiSparse + P DCP 叠加时需确认 Draft 组配置、尾块恢复与 rank-0 Host 写回重叠的实机精度。

---

## 表二：MooncakeConnectorV2 PD 分离 KV 传输全场景约束大表

| # | D 端模式 | 传输模式 | 并行模式（DCP / PCP） | 注意力 / 缓存组类型 | 支持状态 | 传输路径 & 内存方向 | 拓扑与副本约束（TP / PP / PCP / DCP / KVPP） | 块粒度 / Scale / Interleave 约束 | `need_truncate` & Tail Block / Prefix 规则 | 布局 / 重排 / 量化 / 特殊约束 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | **非 HiSparse**（纯 NPU） | Pull | **非 DCP**（P=1, D=1） | Full Attn (GQA/MHA) / MLA / SFA 主 MLA | ✅ 支持 | 父类 Pull 常规路径；**D2D** | 支持等/不等 TP（KV head 区间需整除对齐）、PP、PCP、KVPP | `local_kernel_BS == remote_kernel_BS`；允许 `scale >= 1`（按 `_expand_block_ids` 展开） | `need_truncate=False`（纯模型）；按 `min(len(local), len(remote))` 自动跟随 Scheduler（含 tail block），按 `num_computed_tokens // kernel_BS` 跳过本地前缀命中 | P/D `block_len` 需一致，**无重排**；GQA HND 支持按 head 切分，单 head NHD 等价为 HND |
| **2** | **非 HiSparse**（纯 NPU） | Pull | **非 DCP**（P=1, D=1） | SFA Indexer | ✅ 支持 | 父类 `transfer_whole_block`；**D2D** | 单 head 全量副本，按请求轮询选 1 个 P TP rank | `local_kernel_BS == remote_kernel_BS`；支持 `scale >= 1` | 同 #1，按 `min(len)` 自动跟随并跳过本地前缀命中 | K / Scale 永远按组件分别暴露地址（即使本地 C8 打包），**直拷无重排** |
| **3** | **非 HiSparse**（纯 NPU） | Pull | **DCP**（P>1 或 D>1，含不等 DCP / PCP+DCP） | Full Attn / MLA / SFA 主 MLA | ✅ 支持 | 父类 `is_dcp_transfer` 按 token stripe 路由；**D2D** | 候选 TP rank 数需为 `remote_dcp_size` 整数倍；支持不等 DCP 与 PCP+DCP（按 vLLM DCP rank 序映射） | 两端 `kernel_BS` 相等；两端有效 `interleave` 必须 > 0、为 `kernel_BS` 正整数倍且整除各自调度器 `page_size` | `end_token = min(N - 1, remote_prompt)`：**不拉单 token tail block**（防 `N-1` 分配查表越界，NPU 首步重算覆写无害）；从 `num_computed // kernel_BS * kernel_BS` 开始 | 逐 kernel block 直拷，**无重排**；Kimi K3.1 FP8 允许 `interleave < block_size`；独立 GQA/MQA 注意上游 DCP 限制 |
| **4** | **非 HiSparse**（纯 NPU） | Pull | **DCP**（P>1 或 D>1） | SFA **Replicated** Indexer（DeepSeek / GLM-5） | ✅ 支持 | `_get_attention_dcp_sizes` 将开启侧有效 DCP 降为 1，走**非 DCP 路径**；**D2D** | 任意选 1 个 P 副本 rank 拉全量 Indexer | 开启 DCP 侧 `layer_BS = BS * dcp_size, scale = dcp_size`，`kernel_BS = layer_BS // scale` 两端仍相等 | 走非 DCP `min(len)` 路径，自动跟随 Scheduler（纯 SFA 含 tail block） | K / Scale 按分量直拷，支持 `unquantized / split C8 / packed C8`，**无重排** |
| **5** | **非 HiSparse**（纯 NPU） | Pull | **DCP**（P>1 或 D>1） | SFA **Sharded** Indexer（Kimi K3.1 / kimi_linear） | ✅ 支持 | `replication_size == 1`，走 **`is_dcp_transfer` 路径**；**D2D** | 同 #3，按 DCP rank 分片从对应 P rank 拉取 | 同 #3，按 `interleave` 和 `kernel_BS` 路由（非 `scale` 倍数） | 同 #3，止于 `min(N - 1, remote_prompt)`（且 Kimi K3.1 含 KDA 开启 `need_truncate=True`） | 直拷，**无重排**；DCP 侧内部推理靠 `distributed_topk` 跨卡归并 TopK |
| **6** | **非 HiSparse**（纯 NPU） | Pull | **非 DCP / 混合模型开 DCP** | **线性注意力**（Mamba1 / Mamba2 / GDN / KDA，`MambaSpec`） | ✅ 支持 | 父类 `_append_mamba_transfer_addresses`；**D2D** | **不按 DCP 分片**；非 `tp_replicated` 时 `max(local_pcp*tp, remote_pcp*tp)` 必须整除 `min(...)` | 不按 token 展开，只传 **1 个状态块**：`local[-num_spec_blocks - 1] ← remote[-1]`（剔除 speculative blocks） | **强制 `need_truncate=True`**：P 端 `on_new_request` 截断为 `N - 1`（停在 $S_{N-1}$），D 端拉 $S_{N-1}$ 后首步推进 $S_{N-1} \to S_N$ 防叠算 | 等 TP 整块拷；不等 TP 时 conv state 按 `Mamba1/2/GDN` 的 projection width 切片重组，temporal state 按 TP ratio 切片 |
| **7** | **非 HiSparse**（纯 NPU） | Pull | **非 DCP / 混合模型开 DCP** | **滑窗注意力**（SWA，`SlidingWindowSpec`） | ✅ 支持 | 父类 `SlidingWindowSpec` 独立分支；**D2D** | **不按 DCP 分片**（`dcp_sharded=False`） | 强要求 **`local_block_size == remote_block_size`** | **强制 `need_truncate=True`**（防 P 推进到第 `N` token 时淘汰窗口左边缘页）；P 仅发布窗口后缀，D 与本地未命中块求交集 | 支持不同窗口大小在 uniform group 内对齐起始逻辑块号 |
| **8** | **非 HiSparse**（纯 NPU） | Pull | **非 DCP / 混合模型开 DCP** | **环形缓存**（`CircularBufferSpec` / KPoolTail） | ✅ 支持 | 父类 `is_circular_kv_cache_spec` 整块直拷；**D2D** | `_get_attention_dcp_sizes` 强制返回 `(1, 1)` | 每请求必须恰有 **1 块**（`len == 1`），且展开后两端物理 kernel block 数相等 | 整块状态直拷；若属压缩缓存模型会同时触发 `need_truncate=True` | 强要求两端 `block_shape` 与 `block_len` 完全一致 |
| **9** | **D 端 HiSparse** | Pull（`use_layerwise=false`） | **非 DCP**（P=1, D=1） | **SFA 主 MLA**（Host Source）+ **NPU Indexer** | ✅ 支持 | 主 MLA 走 `_HiSparsePullThread` (**D2H**)；Indexer 走父类 `ordinary` (**D2D**) | **强要求 `D PCP = 1`**；支持 P/D 不等 TP；P 必须为普通 KV（`hisparse_host_num_blocks is None`）；D 必须恰有 **2** 个传输组（`[0]` Host Source，`[1]` NPU Indexer） | Host Source 要求 1 个本地 Host 缓冲 + 1 或 2 个 P 组件，`sum(sizes) == page_bytes` 且各分量整除 `block_size`；Indexer 按 `hisparse_block_stride` 切片 | `need_truncate=False`；主 MLA 与 Indexer 均走非 DCP `min(len)`，**均含 tail block** | MemFabric 后端；Shared Host 下仅 **D TP0** 拉 Host Source（整块注册 MR），其余 rank 只拉 Indexer；P 分离 NoPE/RoPE 时 READ 后执行 **CPU 原地 `_reorder_host_pages`**；Token-major/C8 免重排并支持连续页 coalesce（含降序块）；Hot / Resident 不参与 PD 传输 |
| **10** | **D 端 HiSparse** | Pull（`use_layerwise=false`，**本 PR**） | **P DCP > 1, D DCP = 1** | **SFA 主 MLA**（Host Source）+ **NPU Indexer** | ✅ 支持（本 PR） | 主 MLA 走父类 DCP stripe 路由 + `_HiSparsePullThread` (**D2H**)；Replicated Indexer 走父类非 DCP (**D2D**) | 在 #9 基础上强要求 **`D PCP = 1` 且 `D DCP = 1`**；独立 SFA DCP 时 P 端设 `dcp_size == tp_size`；仅允许 2 个传输组；需 P-first Proxy（`load_balance_proxy_server_example.py`） | 在 #9 基础上，`_check_p_dcp_d_hisparse_constraint` 强要求 Host Source：**`local_scale == 1`** 且 **`remote_scale > 0` 且 `remote_layer_block_size == host_source_page_size * remote_scale`**；P 端 `--block-size` 与 D 一致且 `--cp-kv-cache-interleave-size` 设为该值 | 主 MLA 设 **`include_prompt_tail_block=group.host_resident` (`True`)** → `end_token = min(N, remote_prompt)`，**拉取完整 tail block**（覆盖 `N=1`、`N=k·BS+1`、前缀命中只剩尾块等场景） | 同 #9；1 kernel block == 1 Host Source page 保证每页仅由单一 P DCP rank 写入，避免并发桶 READ 后原地 `_reorder_host_pages` 踩写或静默算错行宽；支持 `request` / `batch` pull mode 与单 rank 失败上报 |
| **11** | **D 端 HiSparse** | Pull | **D DCP > 1**（P=1/P>1, D>1） | SFA + HiSparse | ❌ 不支持 | — | `_build_remote_transfer_layout` 拦截 `remote_dcp > 1 and self.dcp_size != 1`；HiSparse 当前不支持 Decode 侧开启 DCP | — | — | 文档要求 Decode 侧 `PCP = 1, DCP = 1` |
| **12** | **D 端 HiSparse** | Pull | **任意** | **混合模型**（含 Mamba / KDA / SWA）+ HiSparse | ❌ 暂不支持 | — | `validate_hisparse_pd_config` 硬要求 `len(transferable) == 2`（仅 Host Source + NPU Indexer），拒绝第 3 组状态层 | 若未来放开：各组分别满足 #6/#7 和 #10 的约束 | 若未来放开：`need_truncate=True` 时 `end_token = min(N, N-1) = N-1` 自动与 D 端分配对齐，**无边界矛盾** | 需先扩展 `validate_hisparse_pd_config` 与配置校验放开附加状态组 |
| **13** | **D 端 HiSparse** | **Layerwise Push**（`use_layerwise=true`） | **仅 P/D DCP=1** | SFA 主 MLA + NPU Indexer | ⚠️ 受限支持（禁 DCP） | `_MemFabricPushWorker` / `_HiSparsePushWorker` 逐层 Push (**D2H + D2D**) | `_get_remote_metadata` 硬要求 **`P/D DCP=1, D PP=1, D PCP=1`**；需 eager Prefill、等 TP、P/D 传输层集合一致；需 D-first Proxy | Push 侧按 `layer_block_size // scale` 计算页内 token；Indexer 校验 K/Scale 分量长度匹配 spec | `_append_page_writes` 按 `start_token..end_token` 精确裁剪首尾部分页（整页合并连续范围，含降序块） | **不做 CPU 重排**；P 分离 NoPE/RoPE 时在 Push 阶段按行生成描述符直接写入 Token-major Host Source |

### HiSparse 全局硬件与部署硬约束（表二 #9~#13 通用）
- **Model Runner**：P/D 两端均须使用 **Model Runner V2**；
- **硬件与量化格式**：A2/A3 支持 INT8 C8；950PR&950DT 支持 BF16 或原生 E4M3FN C8；**不支持 C4 与 TurboQuant**；P/D 主 KV 与 Indexer KV dtype 需一致；
- **Connector 组装**：Decode 端使用 `MultiConnector`，**`HiSparseConnector` 必须位于 `MooncakeConnectorV2` 之前**；开启 `eager_host_mirror: true`；A3 + HDK 25.5.1 需在 `HiSparseConnector` 子配置中也设 `transfer_backend: "memfabric"`；
- **功能互斥与 TopK**：不可与 `additional_config.sparse_kv_offload_config.enabled` 共存；TopK 需满足 SFA 128 整除要求；同机多实例并发初始化 Host Pool 时注意 MemFabric 连续物理大页争用。
