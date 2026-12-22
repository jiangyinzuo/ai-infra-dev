## 池化写入(PUT)的原子性
一个写任务被并行拆分为多个子任务后，必须保证所有子任务写完成，才能提交。
否则另一个读任务可能读到不完整的KVCache

## put_step的含义

put_step：TP切分上，一个KV可能同时被复制到put_step个NPU Rank
```python
class BaseKVPoolWorker(ABC):
    def _init_key_head_config(self, model_config) -> None:
        self.current_layer = 0

        if self.use_mla:
            self.num_kv_head = 1
        else:
            self.num_kv_head = model_config.get_total_num_kv_heads()

        if self.num_kv_head < self.tp_size:
            self.put_step = self.tp_size // self.num_kv_head
        else:
            self.put_step = 1
        if self.use_kvpp:
            # Every owner saves all blocks of its layer shard, including its MTP replica.
            self.put_step = 1
```
