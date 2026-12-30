
## HiSparse算子依赖表

### 1. HiSparse 核心算子

vLLM core定义的4个HiSparse算子

hisparse/backend.py
```python
_HISPARSE_OP_NAMES = (
    "hisparse_resolve_residency",
    "hisparse_invalidate_written_slots",
    "hisparse_gather_plan",
    "hisparse_gather_compact",
)
```


| 算子名 | 作用 | 定义位置（仓内 / 仓外及来源） | 间接依赖的算子 | 实现方式 |
| --- | --- | --- | --- | --- |
| `hisparse_resolve_residency`（含 `.c8`、`hisparse_resolver_validate_scratch`） | Decode 驻留解析、请求内 Union 去重、LRU 驱逐与 Hot 槽位分配，输出物理索引及 compact swap / C8 refill plan | **vllm-ascend 仓内**（`csrc/attention/hisparse_resolve_residency/`、`csrc/torch_binding.cpp`、`vllm_ascend/hisparse/cache_ops.py`） | A2/A3 `stats` 累加依赖 `torch.sum` + `add_`（`torch_npu`/CANN）；Tiling 依赖 CANN `PlatformAscendC` | **AscendC**（A2/A3 Classic UB，A5 SIMT）+ C++ Adapter |
| `gather_rows_kernel`（封装：`hisparse_gather_compact` / `hisparse_gather_plan`） | 按设备侧映射地址将缺失 KV 行从 Host Source 拷贝至 Device Hot（Decode compact）或 Staging（Prefill mask） | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/hisparse.py`、`vllm_ascend/hisparse/cache_ops.py`） | 前置依赖 Host 映射（CANN `aclrtHostRegister` 或 MemFabric `get_dva`）；A5 URMA Follower 路径会拦截转调 `build_urma_descriptors` + `offload.sparse_copy` | **Triton** |
| `invalidate_written_slots_batched` / `invalidate_kernel` / `pack_written_slot_keys` + `invalidate_written_slots_sorted`（封装：`hisparse_invalidate_written_slots`） | 新写/覆盖 Host 槽位后，失效所有 Index Group Hot Tag 表中对应的旧条目（置 `-1`） | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/hisparse.py`、`vllm_ascend/hisparse/cache_ops.py`） | A5 大写入量排序二分路径依赖 `torch.sort`（`torch_npu`/CANN） | **Triton**（+ `torch.sort`） |
| `swap_blocks_batch` | 批量异步 DMA 拷贝：Resident→Host 镜像写回（D2H）与 Host→Resident 页恢复（H2D） | **仓内封装**（`csrc/torch_binding.cpp`、`vllm_ascend/hisparse/backend.py`），**底层在仓外 CANN ACL Runtime** | CANN `aclrtMemcpyBatchAsync`（8.5+） / `aclrtMemcpyAsync`、`torch_npu` `OpCommand::RunOpApiV2` | **C++ / ACL Runtime** |
| `compute_token_to_req_indices`（`_token_request_mapping_kernel`） | 在设备端计算每个 token 对应的 request ID（Graph 安全），供 Resolver 与 Invalidation 使用 | **仓外 — 上游 vLLM Core**（`vllm/v1/attention/ops/metadata.py`） | 无 | **Triton** |


### 2. HiSparse Ascend 适配算子

| 算子名 | 作用 | 定义位置（仓内 / 仓外及来源） | 间接依赖的算子 | 实现方式 |
| --- | --- | --- | --- | --- |
| `gather_resident_rows_kernel`（封装：`gather_resident_rows` / `gather_device_rows`） | Prefill Staging 时按字节无转换将 Resident 已有 KV 行拷至 Staging（支持显式页步长与负 ID 映射第 0 行） | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/hisparse.py`、`vllm_ascend/hisparse/cache_ops.py`） | 无 | **Triton** |
| `scatter_min_representatives`（`_scatter_min_representatives_kernel`） | Prefill Staging 代表页选择，原地 INT64 `amin` 归约（规避 `torch_npu` `scatter_reduce_` 落 CPU） | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/hisparse.py`、`vllm_ascend/attention/sfa_hisparse.py`） | 同作用域 `_PrefillSourceSelection` 还拦截索引切片改调 `torch.index_select` | **Triton**（`tl.atomic_min`） |
| `_invalidate_recycled_range` / `_invalidate_recycled_groups` / `_invalidate_recycled_flags`（封装：`RecycledGroupInvalidator`） | Host Block 回收时跨多组批量清理 Hot Tag（按连续区间 / 32-ID 桶 / 4096 位图分流，A3/A5） | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/hisparse.py`、`vllm_ascend/hisparse/recycled_invalidate.py`） | 位图路径依赖 pinned 内存异步 `copy_`；不可用时回退上游 `index_select` / `searchsorted` / `index_copy_` | **Triton** |

### 3. HiSparse A5 性能优化与传输算子

| 算子名 | 作用 | 定义位置（仓内 / 仓外及来源） | 间接依赖的算子 | 实现方式 |
| --- | --- | --- | --- | --- |
| `FusedSparseAttentionOverlapC8`（`npu_fused_sparse_attention_overlap.c8`） | **仅 A5**：单 Kernel 融合 Leader 层 mapped Host C8 读取、Hot 原地回写与稀疏 MLA Attention 计算 | **vllm-ascend 仓内**（`csrc/attention/fused_sparse_attention_overlap/arch35/fused_sparse_attention_overlap_c8/`） | 依赖 `hisparse_resolve_residency.c8`（产出 bitmap plan）及 `hisparse_mapped_host_view` | **AscendC**（arch35 Cube+Vector 融合） |
| `hisparse_mapped_host_view` | 将已映射 Host 内存的设备侧地址零拷贝包装成 NPU Tensor 视图，供 Overlap / FlashInfer 算子直读 | **仓内封装**（`csrc/torch_binding.cpp`），**底层依赖仓外 `torch_npu` + CANN ACL / MemFabric** | `at_npu::native::from_blob`（`torch_npu`）；前置映射依赖 `aclrtHostRegister`（CANN）或 `offload.get_dva`（MemFabric） | **C++ / `torch_npu` 视图桥接** |
| `build_urma_descriptors`（`_build_urma_descriptors_kernel`） | **仅 A5**：1+3 层组 FULL 图 Decode 时，设备端生成 3 个 Follower 的 URMA 描述符包（`src/dst/size/count`） | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/hisparse.py`、`vllm_ascend/hisparse/urma_prefetch.py`） | 无（产物交由 `offload.sparse_copy` 执行） | **Triton** |
| `offload.sparse_copy`（及 `get_dva` / `initialize` / `malloc`） | MemFabric 稀疏异步拷贝：A5 AICPU URMA Follower H2D 预取、以及 TP 共享池非 writer 节点的页恢复 | **仓外 — MemFabric（`memfabric_hybrid` SDK）** | A5 URMA 路径依赖 `build_urma_descriptors` 及 NPU Stream/Event 同步 | **MemFabric SDK**（AICPU / MTE 拷贝） |

### 4. 布局桥接算子

| 算子名 | 作用 | 定义位置（仓内 / 仓外及来源） | 间接依赖的算子 | 实现方式 |
| --- | --- | --- | --- | --- |
| `scatter_packed_kv`（`scatter_packed_kv_kernel`） | 将 `[latent, rope]` 或打包 C8 行按显式页步长写入 HiSparse Resident / Hot / Loop Window Cache | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/hisparse.py`、`vllm_ascend/hisparse/cache_ops.py`） | 无 | **Triton** |
| `pack_attention_rows`（`pack_attention_rows_kernel`） | SFA BF16（非 C8）路径按物理 TopK 从打包分页 Cache 收集并拆分为稠密 `latent` 与 `rope` | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/hisparse.py`、`vllm_ascend/hisparse/cache_ops.py`） | 调用前依赖 `torch.sort` + `torch.gather` 将无效 `-1` 移到尾部 | **Triton** |
| `store_indexer_key_scale`（`_store_indexer_key_scale`） | 按显式 HMA 页步长与位保持别名融合写入量化 Indexer Key 和 Scale（INT8+FP16 / FP8+FP32） | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/sfa_indexer_store.py`、`vllm_ascend/hisparse/binding.py`） | 无（替代有非连续页步长问题的 `scatter_nd_update`） | **Triton** |
| `compact_c8_indices` / `map_c8_physical_indices` / `physical_slot_tables` | C8 物理行号跨 HMA 页间隙映射、保序剔除 `-1` 空洞、以及 Loop2 虚拟滑窗表构建 | **vllm-ascend 仓内**（`vllm_ascend/hisparse/c8.py`） | `torch.argsort`、`torch.gather`、`torch.searchsorted`、`torch.where`、`masked_fill`（`torch_npu`/CANN） | **PyTorch 组合**（FP32 位置键排序避开 AiCPU `ArgSort`） |
| `expand_qsa_decode_indices`（`_expand_qsa_decode_indices_kernel`） | QSA（Qwen4-Exp）Decode 将压缩分组索引（组 ID + 残差 token ID）展开为逻辑 token ID 写入 resolver buffer | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/qwen4_exp/qsa_hisparse.py`） | 无 | **Triton** |
| `qsa_store_cache_rows`（`_store_qsa_rows_kernel`） | QSA HiSparse 将拼接的 `[K, V]` 写入带页步长的 Resident Cache | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/qwen4_exp/qsa.py`） | 无 | **Triton** |
| `prepare_qsa_gbsa_inputs`（`_prepare_qsa_gbsa_rows_kernel`） | QSA HiSparse Prefill 构造 CANN GBSA 所需的稀疏索引、有效块数与页表 | **vllm-ascend 仓内**（`vllm_ascend/ops/triton/qwen4_exp/gbsa_input_preparation.py`） | 无 | **Triton** |

### 5. SFA / KV 预处理 / Indexer 计算算子

| 算子名 | 作用 | 定义位置（仓内 / 仓外及来源） | 间接依赖的算子 | 实现方式 |
| --- | --- | --- | --- | --- |
| `npu_kv_quant_sparse_flash_attention_vllm` | SFA C8（INT8 / FP8 E4M3FN）稀疏 MLA Attention（Decode 物理索引 & Resident Paged Prefill） | **vllm-ascend 仓内**（`csrc/attention/kv_quant_sparse_flash_attention_vllm/`、`csrc/torch_binding.cpp`） | 未预映射索引时依赖 `map_c8_physical_indices` + `compact_c8_indices`；`torch.cat` 拼 Query | **AscendC**（`aclnnKvQuantSparseFlashAttentionVllm`） |
| `npu_sparse_flash_attention` | SFA BF16 非量化稀疏 MLA Attention（Decode & Prefill） | **vllm-ascend 仓内**（`csrc/attention/sparse_flash_attention_vllm/`、`csrc/torch_binding.cpp`） | 依赖 `pack_attention_rows`、`torch.sort` + `gather`、`masked_fill` | **AscendC**（`aclnnSparseFlashAttentionVllm`） |
| `npu_mla_prolog_v3` | SFA 融合前处理（QKV 投影、RMSNorm、RoPE、C8 量化并直接写 Resident Cache） | **仓外 — CANN / `torch_npu`** | PCP 模式下配合 HCCL `all_gather` + `scatter_packed_kv` 写全局 Resident Cache | **CANN 内置算子（AscendC）** |
| `npu_kv_rmsnorm_rope_cache` / `npu_rms_norm` + `npu_interleave_rope` + `npu_dynamic_block_quant` | 非 Prolog V3 路径下的 KV 归一化、RoPE 与 C8 分块量化（tile=128，INT8/FP8） | **仓外 — CANN / `torch_npu`** | 后续经 `pack_c8_components`（`torch.cat`）+ `scatter_packed_kv` 写入 HiSparse Cache | **CANN 内置算子（AscendC）** |
| `npu_lightning_indexer` / `npu_quant_lightning_indexer` / `quant_lightning_indexer`（+ `metadata`） | 标准 SFA Indexer 稀疏选页打分与 TopK 生成（BF16 / A3 INT8 / A5 FP8 V2） | **仓外 — CANN**（前两者经 `torch_npu`，V2 来自 `cann_ops_transformer`） | 前置依赖 `npu_dynamic_quant`（`torch_npu`）、`apply_indexer_rope`、Hadamard `matmul`、`store_indexer_key_scale` | **CANN / `cann_ops_transformer`（AscendC）** |
| `key_pool` & `pool_key_indexer` | GLM-5.3-Flash / Pooled KPool 4:1 压缩池化 Indexer 更新与 TopK 选页 | **仓外 — CANN（`cann_ops_transformer`）** | 依赖**仓内 Triton 适配算子**：`build_keypool_metadata` / `build_tail_inputs` / `pack_keypool_indices` / `write_keypool_caches` / `fused_keypool_and_write_caches`（`vllm_ascend/ops/triton/glm5_next_cann_keypool.py`）、`prepare_nonempty_keypool_inputs`（`vllm_ascend/ops/triton/prepare_nonempty_keypool_inputs.py`）、`npu_dynamic_quant` | **CANN ops-transformer（AscendC）** + **仓内 Triton** |

### 6. 模型特化与可选加速算子（GLM-5.4 / QSA）

| 算子名 | 作用 | 定义位置（仓内 / 仓外及来源） | 间接依赖的算子 | 实现方式 |
| --- | --- | --- | --- | --- |
| `npu_attention_update` | GLM-5.4 Loop：将 Loop1（Main HiSparse Bank）与 Loop2（滑窗 Bank）Attention 输出按 LSE 融合 | **仓外 — CANN / `torch_npu`** | `sfa_softmax_lse`（由 max/sum 算 LSE） | **CANN 内置算子（AscendC）** |
| `mixed_qsfa_gather`（`run_full_miss_fused`） / `quant_sparse_flash_attention` / `mixed_quant_sparse_flash_mla` | GLM-5.4 A5 FP8 可选加速：Leader 边拉边算融合 / Decode&Prefill QSFA / Loop1+Loop2 双 Bank 联合计算（QSMLA CSA） | **仓外 — FlashInfer Ascend**（`flashinfer.glm_v5` + `catlass.tla`，封装在 `vllm_ascend/models/glm54/catlass.py`） | `mixed_qsfa_gather` 依赖 `hisparse_resolve_residency.c8` 的 gather plan + `hisparse_mapped_host_view`；其余依赖 `map_c8_physical_indices` 与 TP8 head `F.pad` | **FlashInfer CATLASS DSL** |
| `npu_fused_infer_attention_score` | QSA（Qwen4-Exp）Decode 在已解析物理 KV 行上计算 BNSD Attention | **仓外 — CANN / `torch_npu`** | 前置依赖 `torch.index_select`、`expand_qsa_decode_indices` | **CANN 内置算子（AscendC）** |
| `generic_block_sparse_attention` & `generic_block_sparse_attention_metadata` | QSA（Qwen4-Exp）Prefill 在 staged BF16 KV 上执行块稀疏注意力（GBSA） | **仓外 — CANN（`cann_ops_transformer`）**（metadata 在仓内 `csrc/torch_binding.cpp` 有 C++ 直调封装） | 前置依赖仓内 Triton `prepare_qsa_gbsa_inputs` | **CANN ops-transformer（AscendC）** |
