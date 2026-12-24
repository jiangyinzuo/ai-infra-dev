## KeyMetadata元数据格式

常规PoolKey：
```python
class PoolKey:
            f"{self.key_metadata.model_name}"
            f"@dcp:{self.key_metadata.dcp_rank}"
            f"@head_or_tp_rank:{self.key_metadata.head_or_tp_rank}"
            f"@pp_rank:{self.key_metadata.pp_rank}"
            f"@group:{self.key_metadata.kv_cache_group_id}"
            f"@cache_role:{self.key_metadata.cache_role}"
            f"@cache_family:{self.key_metadata.cache_family}"
            f"@{self.chunk_hash}"
```

LayerPoolKey：
```python
class LayerPoolKey(PoolKey):
        return (
            f"{self.key_metadata.model_name}"
            f"@dcp:{self.key_metadata.dcp_rank}"
            f"@head_or_tp_rank:{self.key_metadata.head_or_tp_rank}"
            f"@group:{self.key_metadata.kv_cache_group_id}"
            f"@cache_role:{self.key_metadata.cache_role}"
            f"@cache_family:{self.key_metadata.cache_family}"
            f"@layer_id:{self.layer_id}"
            f"@{self.chunk_hash}"
        )
```

- DCP中唯一确定KV内容的，是dcp_rank，而非dcp_group。dcp_rank相同，KV内容相同。
- 没有PCP rank的原因：PCP本质只是切计算，不切存储
- 1 个虚拟 Block : N 个 GVA 对象（MemCache）

## 多张卡拥有“完全相同的 KV 副本”时，派谁去写？（决定谁来写、避免重复写）

只要两张卡的 (pp_rank, head_or_tp_rank, dcp_rank)（对 Mamba 还要看 pcp_rank）完全相同，
它们手里的KV就一模一样。

池化层要做的是：每个唯一数据分片只派 1 张卡去写（既不漏写，也不重复写）。
