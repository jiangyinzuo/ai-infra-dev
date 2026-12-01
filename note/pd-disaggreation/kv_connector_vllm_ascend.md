
vLLM Ascend中，HiSparseConnector必须先于MooncakeConnectorV2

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
