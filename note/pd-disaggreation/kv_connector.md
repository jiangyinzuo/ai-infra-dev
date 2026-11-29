<!-- vim:set nowrap: -->
<!-- vllmclass -->

# PD分离下，P节点DCP + D节点HiSparse

## NixlPullConnector

Prefill节点和Decode节点都走：`NixlPullConnectorWorker.start_load_kv`。

```python
class NixlPullConnector(NixlBaseConnector):
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self.connector_worker, NixlPullConnectorWorker)
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)
```

P和D的区别在于，
- D节点处理metadata.reqs_to_recv
- P节点处理metadata.reqs_in_batch 和metadata.reqs_to_send

上游的NixlPullConnectorScheduler，
- do_remote_decode=True是P节点
- do_remote_prefill=True是D节点

## Decode节点
```
ActiveKVConnector → MultiConnector
                       ├─ NixlPullConnector
                       └─ HiSparseConnector
```

### Decode节点KVConnector感知Prefill节点开DCP：从不同P节点交错读取KVCache

`NixlPullConnectorWorker._read_blocks`：
能够感知到DCP，从不同P节点（read_spec.remote_rank=0/1）交错读取KVCache

```vllmclass
class NixlBaseConnectorWorker:
    def __init__(self, vllm_config: 'VllmConfig', engine_id: str, kv_cache_config: 'KVCacheConfig'):
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_rank = get_pcp_group(...).rank_in_group if self.pcp_size > 1 else 0
        self.pcp_dcp_sharded = self.pcp_size > 1 and self.dcp_size > 1
        self.transfer_tp_size = self.pcp_size if self.pcp_dcp_sharded else self.world_size
        self.transfer_tp_rank = self.pcp_rank if self.pcp_dcp_sharded else self.tp_rank
        self.dcp_rank = self.transfer_tp_rank % self.dcp_size
```

```
└─NixlPullConnectorWorker._read_blocks 🎯[145] +45227.886ms — 叠加②：观察映射结果：P 各 DCP source rank → D 各目标 region/block (vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py) [caller:494] samples=4 events=145..148
  ├─🔎[145]
  │ ├─request_id = 'cmpl-tiny-dcp-hisparse-d76abb5b-0-a79056f7'
  │ ├─remote_request_id = 'cmpl-tiny-dcp-hisparse-d76abb5b-0-a47fb7eb'
  │ ├─dst_engine_id = 'tiny-dcp-hisparse-prefill'
  │ ├─read_spec.remote_rank = 0
  │ ├─read_spec.local_block_ids = [[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, ...] (length=18), [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, ...] (length=18), [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, ...] (length=18), [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, ...] (length=18), [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, ...] (length=18), [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, ...] (length=18), [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, ...] (length=18), [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, ...] (length=18)]
  │ ├─read_spec.remote_block_ids = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18)]
  │ ├─expected_consumers = 1
  │ ├─awaiting_kvs = True
  │ ├─region_pairs.local = [0, 1, 2, 3, 4, 5, 6, 7]
  │ ├─region_pairs.remote = [0, 1, 2, 3, 4, 5, 6, 7]
  │ ├─region_pairs.group = [0, 1, 0, 1, 0, 1, 0, 1]
  │ └─region_pairs.groups_match = False
  ├─👆[145] caller=NixlPullConnectorWorker._read_blocks_for_req
  │ ├─plan.source_ranks_per_group = ((0, 1), (0, 1))
  │ ├─plan.all_source_ranks = (0, 1)
  │ ├─plan.local_consumers = 1
  │ └─remote_info.remote_dcp_size = 2
  ├─🔎[147]
  │ ├─request_id = 'cmpl-tiny-dcp-hisparse-d76abb5b-0-a79056f7'
  │ ├─remote_request_id = 'cmpl-tiny-dcp-hisparse-d76abb5b-0-a47fb7eb'
  │ ├─dst_engine_id = 'tiny-dcp-hisparse-prefill'
  │ ├─read_spec.remote_rank = 1
  │ ├─read_spec.local_block_ids = [[2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, ...] (length=18), [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, ...] (length=18), [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, ...] (length=18), [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, ...] (length=18), [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, ...] (length=18), [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, ...] (length=18), [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, ...] (length=18), [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, ...] (length=18)]
  │ ├─read_spec.remote_block_ids = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, ...] (length=18)]
  │ ├─expected_consumers = 1
  │ ├─awaiting_kvs = True
  │ ├─region_pairs.local = [0, 1, 2, 3, 4, 5, 6, 7]
  │ ├─region_pairs.remote = [0, 1, 2, 3, 4, 5, 6, 7]
  │ ├─region_pairs.group = [0, 1, 0, 1, 0, 1, 0, 1]
  │ └─region_pairs.groups_match = False
  ├─👆[147] caller=NixlPullConnectorWorker._read_blocks_for_req
  │ ├─plan.source_ranks_per_group = ((0, 1), (0, 1))
  │ ├─plan.all_source_ranks = (0, 1)
  │ ├─plan.local_consumers = 1
  │ └─remote_info.remote_dcp_size = 2
```

### HiSparse

```vllmclass
 ├─ActiveKVConnector.pre_forward 🎯[59] +44862.911ms — P/D：绑定本轮 metadata；sync=True 当场 load，False 延迟到 post (vllm/v1/worker/gpu/kv_connector.py) [caller:190] samples=66 events=59..516
 │ └─ActiveKVConnector._start_load_kv 🎯[60] +44863.908ms — P/D：消费本轮尚未启动的 load 参数，不代表网络传输完成 (vllm/v1/worker/gpu/kv_connector.py) [caller:105] samples=60 events=60..516
 │   └─MultiConnector.start_load_kv 🎯[61] +44864.998ms — D：分派到 NIXL Pull 和 HiSparse 的 Worker 路径 (vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py) [caller:138] samples=54 events=61..516
 │     ├─NixlPullConnector.start_load_kv (vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py) [caller:401] samples=30 events=62..513
 │     └─HiSparseConnector.start_load_kv (vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py) [caller:401] samples=18 events=65..516
 │       └─HiSparseConnectorWorker.start_step 🎯[65] +44871.020ms — D：应用本轮 HiSparse metadata，在 attention 前恢复 Resident 页 (vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py) [caller:353] samples=18 events=65..516
 │         ├─HiSparseConnectorWorker._finish_previous_step (vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py) [caller:426] samples=6 events=66..515
 │         │ └─HiSparseConnectorWorker._submit_transfers (vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py) [caller:976] samples=6 events=66..515
 │         │   └─HiSparseConnectorWorker._enqueue_transfers 🎯[66] +44873.286ms — D：将本地新算 Resident 页镜像到 Host Source (vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py) [caller:824] samples=6 events=66..515
 │         └─HiSparseConnectorWorker._restore_pages 🎯[68] +44875.869ms — D：执行 Host Source→Resident 整页恢复，非 P→D 网络传输 (vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py) [caller:451] samples=6 events=68..516
```

## Prefill节点

P节点没有开HiSparse，所以没走到HiSparseConnector。

