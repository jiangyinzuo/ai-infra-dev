vllm/vllm-ascend:p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:207-212
```python
class MooncakePullRecvingThread(threading.Thread, MooncakeTransferAddressMixin):
    def run(self) -> None:
        """Consume queued requests and invoke the transfer implementation."""
        torch.npu.set_device(self.device)
        self.ready_event.set()
        while True:
            self._process_next()
```

## KVCache Pull完整流程: `_process_next_request`

`self._process_next = self._process_next_request`

vllm/vllm-ascend:p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:101-104
```python
        self._process_next = (
            self._process_next_request if self.pull_transfer_mode == "request" else self._process_next_batch
        )
```

### 获取元数据: `def _get_remote_metadata`

不考虑特殊情况，一个D节点worker只构建一次，后续缓存。

### 异步提交拉取`def _submit_transfer_group` (分桶拉取)

每个Request执行一次
`self.executor.submit(self._execute_tp_transfer_bucket, ...)`

### 实际拉取: `_execute_tp_transfer_bucket` 异步线程池执行函数

vllm/vllm-ascend:p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1361-1361
```python
    def _execute_tp_transfer_bucket(
```

计算地址，注册post_read_action，结果放在：
- src_list：本端（D 端）缓冲区地址块
- dst_list：远端（P 端）缓冲区地址块
- length_list：对应每段的字节长度块

vllm/vllm-ascend:p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1385-1385
```python
            post_read_action = self._append_spec_transfer_addresses(
```

真正拉取KVCache

vllm/vllm-ascend:p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1417-1417
```python
        ret = batch_transfer_sync_read(self.engine, session_id, src_addrs, dst_addrs, lengths)
```

post_read_actions: HiSparse原地重排


```vllmclass
    └─run_pull_request (tests/ut/distributed/kv_transfer/kv_p2p/mooncake/test_kv_sharing.py) [caller:176] samples=19 events=1..19
      └─MooncakePullRecvingThread._process_next_request 🎯[1] +111840.039ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:244] samples=19 events=1..19
        ├─MooncakePullRecvingThread._get_remote_metadata 🎯[2] +111843.475ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:221] samples=3 events=2..4
        │ ├─🔎[2]
        │ │ └─remote_engine_id = 'engine-p'
        │ ├─MooncakePullRecvingThread._validate_remote_metadata 🎯[3] +111847.894ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:1529] samples=1 events=3..3
        │ └─MooncakePullRecvingThread._build_remote_transfer_layout 每个Prefill节点只执行一次 🎯[4] +111851.376ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:1530] samples=1 events=4..4
        │   └─🔎[4]
        │     └─remote_metadata.dcp_size = 2
        ├─MooncakePullRecvingThread._submit_transfer_group 每个request执行一次 🎯[5] +111854.947ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:231] samples=13 events=5..17
        │ ├─MooncakePullRecvingThread._build_transfer_block_buckets 🎯[6] +111858.237ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:700] samples=3 events=6..8
        │ │ ├─🔎[6]
        │ │ │ └─remote_dcp_size = 2
        │ │ └─MooncakePullRecvingThread._compute_group_block_ids 🎯[7] +111861.700ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:811] samples=2 events=7..8
        │ │   ├─🔎[7]
        │ │   │ └─group_index = <unavailable: KeyError>
        │ │   └─🔎[8]
        │ │     └─group_index = <unavailable: KeyError>
        │ └─_sync_submit (/home/jiangyinzuo/ai-infra-dev/trace_python/call_stack_analysis/config/test_literal_golden_p_dcp_to_d_hisparse_bytes.py) [caller:712] samples=9 events=9..17
        │   └─MooncakePullRecvingThread._execute_tp_transfer_bucket 🎯[9] +111869.036ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:21] samples=9 events=9..17
        │     ├─🔎[9] 实际从每个DCP rank拉取KVCache
        │     │ ├─remote_tp_rank = 0
        │     │ └─remote_dcp_size = 2
        │     ├─🔎[14]
        │     │ ├─remote_tp_rank = 1
        │     │ └─remote_dcp_size = 2
        │     ├─_HiSparsePullThread._append_spec_transfer_addresses 🎯[10] +111873.233ms (vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py) [caller:1385] samples=5 events=10..16
        │     │ ├─🔎[10]
        │     │ │ ├─spec_index = 0
        │     │ │ ├─remote_tp_rank = 0
        │     │ │ └─remote_dcp_size = 2
        │     │ ├─🔎[12]
        │     │ │ ├─spec_index = 1
        │     │ │ ├─remote_tp_rank = 0
        │     │ │ └─remote_dcp_size = 2
        │     │ ├─🔎 另有 1 次变量快照未展示
        │     │ └─_HiSparsePullThread._append_host_layer_reads 🎯[11] +111876.916ms (vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py) [caller:121] samples=2 events=11..16
        │     │   ├─🔎[11]
        │     │   │ ├─local_index = 0
        │     │   │ └─remote_index = 1
        │     │   └─🔎[16]
        │     │     ├─local_index = 0
        │     │     └─remote_index = 1
        │     └─batch_transfer_sync_read 真正拉取KVCache (vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py) [caller:1417] samples=2 events=13..17
        │       └─_batch_transfer_sync (vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py) [caller:60] samples=2 events=13..17
        │         └─_TestDCPToHiSparsePullEngine.batch_transfer_sync_read 🎯[13] +111885.117ms (tests/ut/kv_offload/mooncake_v2/test_p_dcp_d_hisparse.py) [caller:38] samples=2 events=13..17
        │           ├─🔎[13]
        │           │ └─session_id = '127.0.0.1:9000'
        │           └─🔎[17]
        │             └─session_id = '127.0.0.1:9001'
        └─MooncakePullRecvingThread._track_request 🎯[18] +111904.311ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:235] samples=2 events=18..19
          ├─🔎[18]
          │ └─request_id = 'request-d'
          └─MooncakePullRecvingThread._track_request.<locals>.finish_if_ready (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:362] samples=1 events=19..19
            └─MooncakePullRecvingThread._finish_request 🎯[19] +111907.617ms (vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) [caller:332] samples=1 events=19..19
              └─🔎[19]
                ├─request_id = 'request-d'
                └─failed = False
```
