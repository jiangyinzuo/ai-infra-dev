```mermaid
sequenceDiagram
    participant PW as P Worker（多个 DCP rank）
    participant PS as P Scheduler
    participant PX as Proxy
    participant DS as D Scheduler
    participant DW as D Worker（Mooncake + HiSparse）

    rect rgb(235, 241, 249)
        Note over PW,PS: 启动时注册 KV Cache
        PW->>PW: MooncakeBaseConnectorWorker.register_kv_caches()
        PW->>PS: MooncakeBaseConnectorWorker.get_handshake_metadata()<br/>每个 rank 上报 MooncakeTransferMetadata
        PS->>PS: MooncakeMetadataThread._merge_metadata_by_pp_rank()<br/>汇总为 MooncakeTransferMetadataGroups（PP → PCP → TP）
        DW->>DW: _HiSparseDestinationCaches.register_kv_caches()<br/>注册 Host Source 和 NPU Indexer
    end

    PX->>PS: send_request_to_service() 经 API 提交 Prefill 请求
    PS-->>PX: MooncakePullConnectorScheduler.request_finished()<br/>生成 API 响应中的 kv_transfer_params
    PX->>DS: assign_instances() 写入 kv_transfer_params<br/>stream_service_response() 经 API 发往 D
    DS->>DS: KVCacheManager.allocate_slots()<br/>MooncakePullConnectorScheduler.update_state_after_alloc()<br/>分配目标块，进入 WAITING_FOR_REMOTE_KVS

    DS->>DW: MultiConnector.build_connector_meta()<br/>下发 MultiKVConnectorMetadata
    DW->>DW: HiSparseConnector.start_load_kv()<br/>应用 HiSparseConnectorMetadata 中的页迁移和驻留更新
    DW->>DW: MooncakePullConnectorWorker.start_load_kv()<br/>从 MooncakeConnectorMetadata 取出 ReqMeta 并入队

    opt 尚未缓存该 P engine 的布局
        DW->>PS: MooncakePullRecvingThread._get_remote_metadata()<br/>发送 GET_META_MSG
        PS-->>DW: MooncakeSchedulerSendingThread._run_busy_loop()<br/>返回 MooncakeTransferMetadataGroups
    end

    DW->>DW: MooncakePullRecvingThread._compute_group_block_ids()<br/>按请求块表和握手布局选择 P rank、配对 P/D 块 ID<br/>_HiSparsePullThread._append_spec_transfer_addresses() 生成 READ 地址
    DW->>PW: MooncakePullRecvingThread._execute_tp_transfer_bucket()<br/>调用 batch_transfer_sync_read()
    PW-->>DW: 主 KV → Host Source，Indexer KV → NPU Indexer
    DW->>DW: _HiSparsePullThread._reorder_host_pages()<br/>如 P 分开存 NoPE / RoPE，按 token 重排 Host 页
    DW-->>DS: MooncakePullConnectorWorker.get_transfer_results()<br/>经 KVConnectorOutput 回报接收结果，可附 HiSparseConnectorWorkerMetadata

    par D 本地恢复调度
        DS->>DS: HiSparseCoordinator.finish_host_import()<br/>结束本地 Host 导入
        DS->>DW: Scheduler._handle_blocked_waiting_request()<br/>解除等待后，后续调度步继续 Decode
    and 异步通知 P
        DS->>PS: MooncakeSchedulerRecvingThread._send_done_recving()<br/>发送 DONE_RECVING_MSG（P request ID）
        PS-->>DS: MooncakeSchedulerSendingThread._run_busy_loop() 返回 ACK
        PS->>PS: Scheduler._update_from_kv_xfer_finished()<br/>通过 Scheduler._free_blocks() 回收源块
    end
```

## Request.kv_transfer_params: PD分离下KV传输的元数据

```vllmclass
# vllm.v1.request.Request
class Request:
    def __init__(self, request_id: str, prompt_token_ids: list[int] | np.ndarray | None, sampling_params: SamplingParams | None, pooling_params: PoolingParams | None, client_index: int=0, arrival_time: float | None=None, prompt_embeds: torch.Tensor | None=None, prompt_is_token_ids: list[bool] | None=None, mm_features: list[MultiModalFeatureSpec] | None=None, lora_request: 'LoRARequest | None'=None, cache_salt: str | None=None, priority: int=0, trace_headers: Mapping[str, str] | None=None, block_hasher: Callable[['Request'], list['BlockHash']] | None=None, resumable: bool=False, session_id: str | None=None, reasoning_ended: bool | None=None, reasoning_parser_kwargs: dict[str, Any] | None=None, abort_immediately: bool=False, kv_hints: KvHintsEnvelope | None=None, block_hashes: list['BlockHash'] | None=None) -> None:
        self.request_id = request_id
        self.client_index = client_index
        self.priority = priority
        self.sampling_params = sampling_params
        self.pooling_params = pooling_params
        self.lora_request = lora_request
        self.structured_output_request = StructuredOutputRequest.from_sampling_params(...)
        self.arrival_time = arrival_time if arrival_time is not None else time.time(...)
        self.status = RequestStatus.WAITING
        self.events: list[EngineCoreEvent] = []
        self.stop_reason: int | str | None = None
        # P/D: Connector-specific KV transfer parameters.
        self.kv_transfer_params: dict[str, Any] | None = None
```

## Metadata逻辑

以当前代码里 `MooncakeConnectorV2` 默认的 **Pull** 模式为例，D 先拿到**这个请求的源块 ID**和 **P 的 KV 内存布局**，再由 D 发起 READ，把 KV Cache 从 P 拉到 D。[V2 模式选择](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py:345)

```mermaid
sequenceDiagram
    participant P as Prefill
    participant X as Proxy
    participant D as Decode
    P->>X: Prefill 完成，返回 kv_transfer_params
    X->>D: 转发请求和源块 ID、P 的地址
    D->>D: 预分配本地 KV 块
    opt 未缓存 P 的内存布局
        D->>P: GET_META_MSG
        P-->>D: KV 内存基地址、块布局、传输端口
    end
    D->>P: 发起批量 READ
    P-->>D: KV Cache 数据
    D-->>P: 通知接收完成，P 可释放源块
    D->>D: 继续 Decode
```

`kv_transfer_params` 是**每个请求**的元数据。`GET_META_MSG` 获取的内存布局按远端 engine 缓存，可以跨请求复用。实际搬运 KV 字节的是 `batch_transfer_sync_read()`，数据直接在 P 和 D 之间传输。[请求元数据](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:689) · [布局缓存](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1501) · [批量 READ](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1416)

开启 `use_layerwise=true` 后，发起方变成 P。D 先分配目标块并把元数据经 Proxy 交给 P，P 拿到 D 的内存布局后，在 Prefill 过程中逐层 WRITE。[Layerwise Push 流程](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md:93)

按上图的 **`MooncakeConnectorV2` 默认 Pull 路径**，每一条箭头对应的源码如下。P 是 Prefill，D 是 Decode。

| 图中步骤 | 代码位置 |
|---|---|
| **1. P → Proxy，返回 `kv_transfer_params`** | P 的 `request_finished()` 延迟释放源 KV 块，并构造 `remote_block_ids`、`remote_host`、`remote_port` 等字段。上游 Chat API 把这些字段放进响应。 [构造元数据](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:674) · [写入 API 响应](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm/vllm/entrypoints/openai/chat_completion/serving.py:1157) |
| **2. Proxy → D，转发请求和元数据** | `assign_instances()` 把 P 响应里的 `kv_transfer_params` 放进 `req_data`，随后 `stream_service_response()` 用这个请求体 POST 到 D。 [复制元数据](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py:1114) · [发往 D](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py:1210) |
| **3. D 预分配本地 KV 块** | 上游 `Scheduler.schedule()` 调用 `allocate_slots()`，随后 Ascend 的 `update_state_after_alloc()` 记录本地块 ID。请求进入 `WAITING_FOR_REMOTE_KVS`。 [分配块](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm/vllm/v1/core/sched/scheduler.py:1466) · [记录块 ID](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:562) · [进入等待状态](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm/vllm/v1/core/sched/scheduler.py:1545) |
| **4. D → P，发送 `GET_META_MSG`** | D Worker 的 `_get_remote_metadata()` 先查远端 engine 的布局缓存，缓存未命中才通过 ZMQ 发请求。 [查询与发送](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1501) |
| **5. P → D，返回 KV 内存布局** | P Scheduler 的控制线程收到 `GET_META_MSG` 后返回 `encoded_metadata`。D 解码、校验并缓存。 [P 回复](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:187) · [D 解码并缓存](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1527) |
| **6. D 发起 READ，KV 字节从 P 到 D** | 图里这两条箭头对应同一次 `batch_transfer_sync_read()`。D Worker 根据块 ID 和布局算出地址与长度，交给传输引擎搬运。 [计算地址](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1061) · [发起 READ](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1416) |
| **7. D → P，通知接收完成** | D Scheduler 汇总 Worker 的完成结果，异步发送 `DONE_RECVING_MSG`。P 收到后标记 `finished_sending`，上游 Scheduler 据此释放源块。 [D 汇总](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:702) · [发送 DONE](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:355) · [P 处理 DONE](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:189) · [释放源块](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm/vllm/v1/core/sched/scheduler.py:3677) |
| **8. D 恢复 Decode 调度** | D Scheduler 将请求记入 `finished_recving_kv_req_ids`。下一轮调度时，`_handle_blocked_waiting_request()` 据此解除 `WAITING_FOR_REMOTE_KVS`，让请求继续参与调度。 [记录本地接收完成](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm/vllm/v1/core/sched/scheduler.py:3666) · [解除等待](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm/vllm/v1/core/sched/scheduler.py:3615) |

图里还有一条隐含的 **D Scheduler → D Worker** 调用链。`build_connector_meta()` 把本地块 ID 和远端参数打包，`start_load_kv()` 将任务投递到接收线程，接收线程再执行上面的第 4–6 步。 [打包任务](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:585) · [Worker 入队](/home/j00958433/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1607)
