# TODO

## SM120：P-DCP + D-HiSparse（NIXL Pull）

- [ ] 补齐 DCP 支持，验证 HiSparse，再验证 PD 叠加。
- 复现：TinyRandom DeepSeek-V3.2；P `TP=2/DCP=2`，D `TP=1/DCP=1+HiSparse`；backend `FLASHINFER_MLA_SPARSE_SM120`。
- 环境：双 RTX PRO 2000；2026-11-29，vLLM `87d2ad0e7e80`。

当前 checkout 未找到只换 backend 即可跑通的本机配置；不代表 SM120 硬件无法实现。

| Attention backend | SM120 上的障碍 |
|---|---|
| `FLASHINFER_MLA_SPARSE_SM120` | 未支持 DCP；HiSparse 显式关闭 |
| `TRITON_MLA` | 支持 DCP、允许 SM120，但为 dense MLA，不支持 sparse MLA / HiSparse |
| `FLASHMLA_SPARSE` | 支持 DCP、HiSparse，但只接受 SM90/SM100 |
| `FLASHINFER_MLA_SPARSE` | 支持 DCP、HiSparse，但只接受 SM100 |
| `FLASH_ATTN_MLA_SPARSE`、`FLASHINFER_MLA_SPARSE_SM90` | 只接受 SM90 |
| `FLASH_ATTN_MLA_SPARSE_FA4` | 继承 SM100 限制；prefill 仍依赖 FlashInfer |

- P/D 异构 backend 不能直接替换：NIXL 兼容性 hash 包含 backend 名与 KV dtype；Triton 与 SM120 sparse 的 KV 格式也不同。

- P 拒绝：`DCP not supported`。实现未声明支持；`forward_mqa()` 无 LSE，普通 top-k 路径缺 DCP 分片索引转换，不能只开能力标志。
- D 拒绝：`HiSparse not supported`。`supports_hisparse()` 显式返回 `False`；已有 HiSparse 分支，但关闭原因待确认，mock 单测不等于 GPU 验证。
- 入口：`flashinfer_mla_sparse.py`、`flashinfer_mla_sparse_sm120.py`（`vllm/v1/attention/backends/mla/`）。
- 验收：真实 kernel 正确性、DCP 跨 rank 输出合并、PD 导入与 Resident restore；不可用 `P DCP=1` 替代。
- 证据：`~/vllm-trace-python-log/pd-dcp-hisparse.QXoj6r/`，含日志、初始化 trace、manifest 重放命令；两侧启动失败，未发请求。
- 社区：先确认能力限制的设计意图；Issue/PR 标注 **AI assisted**。
