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
 │ 256（尾页只含一个有效 token） │ rank 0，block_id=2 │ block_id=3  │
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


