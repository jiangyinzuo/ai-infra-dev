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

### vLLM Ascend中，HiSparseConnector必须先于MooncakeConnectorV2

```python
            if "HiSparseConnector" not in names:
                raise ValueError("MemFabric requires Ascend's HiSparseConnector")
            if names.index("HiSparseConnector") > index:
                raise ValueError("Ascend HiSparseConnector must precede MooncakeConnectorV2 in MultiConnector")
```

│                             └─ActiveKVConnector.no_forward 🎯[4] +128474.011ms (/vllm-workspace/vllm/vllm/v1/worker/gpu/kv_connector.py) [caller:1857] samples=69 events=4..82
│                               ├─🔎[4]
│                               │ ├─scheduler_output.num_scheduled_tokens = {}
│                               │ └─scheduler_output.has_sync_kv_loads = True
│                               ├─🔎[26]
│                               │ ├─scheduler_output.num_scheduled_tokens = {}
│                               │ └─scheduler_output.has_sync_kv_loads = True
│                               ├─🔎 另有 4 次变量快照未展示
│                               ├─ActiveKVConnector.pre_forward 🎯[5] +128477.643ms (/vllm-workspace/vllm/vllm/v1/worker/gpu/kv_connector.py) [caller:172] samples=39 events=5..82
│                               │ ├─🔎[5]
│                               │ │ ├─scheduler_output.num_scheduled_tokens = {}
│                               │ │ └─scheduler_output.has_sync_kv_loads = True
│                               │ ├─🔎[27]
│                               │ │ ├─scheduler_output.num_scheduled_tokens = {}
│                               │ │ └─scheduler_output.has_sync_kv_loads = True
│                               │ ├─🔎 另有 4 次变量快照未展示
│                               │ └─ActiveKVConnector._start_load_kv 🎯[6] +128481.114ms (/vllm-workspace/vllm/vllm/v1/worker/gpu/kv_connector.py) [caller:94] samples=33 events=6..82
│                               │   └─MultiConnector.start_load_kv 🎯[7] +128485.029ms (/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py) [caller:127] samples=27 events=7..82
│                               │     ├─HiSparseConnector.start_load_kv 🎯[8] +128486.794ms (/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py) [caller:368] samples=14 events=8..82
│                               │     │ └─HiSparseConnectorWorker.start_step (/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py) [caller:350] samples=8 events=9..82
│                               │     │   └─AscendHiSparseConnectorWorker._restore_pages 🎯[9] +128492.543ms (vllm-ascend/vllm_ascend/hisparse/worker.py) [caller:440] samples=8 events=9..82
│                               │     │     ├─🔎[9]
│                               │     │     │ ├─self.is_host_writer = True
│                               │     │     │ └─transfers = []
│                               │     │     ├─🔎[31]
│                               │     │     │ ├─self.is_host_writer = True
│                               │     │     │ └─transfers = []
│                               │     │     └─🔎 另有 6 次变量快照未展示
│                               │     └─MooncakeBaseConnector.start_load_kv (vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py) [caller:368] samples=7 events=10..76
│                               │       └─MooncakePullConnectorWorker.start_load_kv 🎯[10] +128495.164ms (vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:219] samples=7 events=10..76

## D 侧同时处理 RD2H 和 D2D 的接收线程

```python
class _HiSparsePullThread(MooncakePullRecvingThread):
```

- RD2H 由子类实现。 host_layers "target缓存落在 Host 的层" 走 _append_host_layer_reads()，生成 P 的 MLA 主 KV 地址和 D 的 Host Source 目的地址。
- D2D 复用父类实现。 Indexer KV 走 ordinary 是“走普通 Mooncake Pull 路径的传输项”，由 super()._append_spec_transfer_addresses() 生成 P、D 两侧 NPU Indexer cache的整块传输地址。
