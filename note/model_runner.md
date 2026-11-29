# GPUModelRunner

`execute_model()`: 模型forward

`sample_tokens()`: 把模型 forward 的 hidden states 转成下一步生成的 token。
- 计算 logits，并按 sampling 参数采样 token。
- 更新请求状态，构造输出。
- 调用 kv_connector.post_forward()，收集 KV 传输完成状态。
- 若启用 speculative decoding，还会触发 draft，并完成延迟的 connector 收尾。

## execute_model

### 调用ActiveKVConnector

如果没有开启PD分离等特性，kv_connector就是`NO_OP_KV_CONNECTOR`。
`NO_OP_KV_CONNECTOR` 不代表没有 KV cache：
本地 KV 的分配、写入、attention 读取仍正常进行；
只是没有额外 connector 的传输或分层驻留生命周期。

调用过程：
- 有计算的步骤: pre_forward → attention → finish_forward；
- 等待远端 KV 的零计算步骤: no_forward；
- 正常步骤的完成结果 sample_tokens → post_forward

vllm/vllm:vllm/v1/worker/gpu/model_runner.py:377-378
```python
        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR
```

vllm/vllm:vllm/v1/worker/gpu/model_runner.py:2171-2180
```python
        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
...
        self.kv_connector.finish_forward()
```

### Pull模式

- P 的 post_forward() 推进“供 D 读取”的生命周期；
- D 的 pre_forward() 发起拉取及本地恢复，post_forward() 检查接收完成。
