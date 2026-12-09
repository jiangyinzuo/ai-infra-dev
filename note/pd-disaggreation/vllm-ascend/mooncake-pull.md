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

计算地址，注册post_read_action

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
