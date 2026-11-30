## vLLM Ascend的KVConnector

- 默认 PD Pull调用 mooncake.engine.TransferEngine，初始化协议为 ascend。mooncake-transfer-engine-npu 提供接口，底层走 CANN Ascend Direct（ADXL/HIXL）。
- PD + HiSparse Pull 在 P、D 两端设置 transfer_backend=memfabric，由 vLLM-Ascend 直接初始化 memfabric_hybrid.TransferEngine。
    - 既用memfabric的 TransferEngine 做跨节点 Pull，也用它的 Offload 能力分配 D 端的 Host Source [#22109](https://github.com/vllm-project/vllm-ascend/pull/22109)

> mooncake-transfer-engine-npu是传输库。memfabric_hybrid是内存与传输库。

```vllmclass
  󰌗 MooncakeBaseConnector
    󰌗 MooncakePullConnector
      󰌗 _HiSparseMooncakePullConnector
    󰌗 MooncakePushConnector
    󰌗 MooncakeConnectorV2
```

vllm/vllm-ascend:vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py:322-344
```python
class MooncakeConnectorV2(MooncakeBaseConnector):
    """Select pull by default, or layerwise push via extra configuration."""

    def __new__(
        cls,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> MooncakeBaseConnector:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        return cls._get_connector_cls(transfer)(vllm_config, role, kv_cache_config)

    @staticmethod
    def _get_connector_cls(transfer: KVTransferConfig, *, use_hisparse: bool = False) -> type[MooncakeBaseConnector]:
        extra_config = transfer.kv_connector_extra_config or {}
        if extra_config.get("use_layerwise", False):
            return MooncakePushConnector
        if use_hisparse:
            from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparseMooncakePullConnector

            return _HiSparseMooncakePullConnector
        return MooncakePullConnector
```

### Push模式

[#23495](https://github.com/vllm-project/vllm-ascend/pull/23495)
