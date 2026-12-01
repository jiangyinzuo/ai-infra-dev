"""Ascend PD + HiSparse 入口采集，适用于 MooncakeConnectorV2 MemFabric Pull。

P 使用普通 KV，D 的 MultiConnector 依次配置 HiSparseConnector 和
MooncakeConnectorV2。用 Python 3.12+ 分别启动两侧采集，服务就绪后发送请求。
TRACE_VLLM_ASCEND_SERVE_ARGS 传入原命令中 vllm serve 之后的参数，
TRACE_PROCESS_LABEL 分别设为 P 和 D。每次启动在 /tmp 下各自创建 Triton
缓存，已配置的 Prometheus 多进程目录也会隔离。ACL Graph 重放内部和
NPU kernel 不产生 Python 入口事件。
"""

import os
import shlex
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from trace_python.call_stack_analysis import Target, TraceConfig

ROOT = Path(__file__).resolve().parents[3] / "code/vllm-ascend-workspace"
ASCEND = "vllm-ascend/vllm_ascend"
CORE = "vllm/vllm"
TRANSFER = f"{ASCEND}/distributed/kv_transfer"
P2P = f"{TRANSFER}/kv_p2p"
MOONCAKE = f"{P2P}/mooncake"
PD = f"{P2P}/hisparse_pd.py"
PULL_SCHED = f"{MOONCAKE}/pull_scheduler.py"
PULL_WORKER = f"{MOONCAKE}/pull_worker.py"
CORE_CONNECTORS = f"{CORE}/distributed/kv_transfer/kv_connector/v1"
SCHED = f"{CORE}/v1/core/sched/scheduler.py"
COORDINATOR = f"{CORE}/v1/hisparse/coordinator.py"
ACTIVE = f"{CORE}/v1/worker/gpu/kv_connector.py"

REQUEST = ("request.request_id", "request.status.name", "request.num_computed_tokens")
ROLE = ("self.kv_transfer_config.engine_id", "self.kv_transfer_config.kv_role")
BATCH = ("scheduler_output.num_scheduled_tokens", "scheduler_output.has_sync_kv_loads")


def run(start) -> None:
    from trace_python.call_stack_analysis.config.startup_common import run_traced_service

    serve_args = shlex.split(os.environ.get("TRACE_VLLM_ASCEND_SERVE_ARGS", ""))
    if not serve_args:
        raise ValueError("请用 TRACE_VLLM_ASCEND_SERVE_ARGS 指定 vllm serve 之后的参数")
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", *serve_args]
    env = os.environ.copy()
    # Keep generated Triton binaries off bindfs-mounted HOME and metrics instance-local.
    with TemporaryDirectory(prefix="vllm-ascend-pd-trace-", dir="/tmp") as runtime_dir:
        cache = Path(runtime_dir) / "triton"
        cache.mkdir()
        env["TRITON_CACHE_DIR"] = str(cache)
        if "PROMETHEUS_MULTIPROC_DIR" in env:
            metrics = cache.with_name("prometheus")
            metrics.mkdir()
            env["PROMETHEUS_MULTIPROC_DIR"] = str(metrics)
        run_traced_service(
            start, command, "ascend-pd-hisparse", Path(__file__),
            cwd=ROOT / "vllm", env=env,
        )


config = TraceConfig(
    root=ROOT,
    run=run,
    process_label=os.environ.get("TRACE_PROCESS_LABEL"),
    targets=(
        # 初始化时选择子 Connector，并注册 D 的 Host Source 和 NPU Indexer。
        Target(f"{TRANSFER}/ascend_multi_connector.py",
               "AscendMultiConnector._get_connector_classes_and_configs", (), 2),
        Target(f"{MOONCAKE}/connector.py", "MooncakeConnectorV2._get_connector_cls",
               ("transfer.kv_role", "transfer.kv_connector_extra_config", "use_hisparse"), 4),
        Target(PD, "_HiSparsePDWorker.register_kv_caches",
               ROLE + ("self.tp_rank", "self.kv_cache_config.transfer_group_ids",
                       "self.kv_cache_config.host_group_ids", "self.kv_cache_config.hisparse_shared_host_pool"), 2),
        # P 保留源 blocks 并发布远端参数，D 匹配和分配外部 KV 后生成 Worker metadata。
        Target(SCHED, "Scheduler.add_request",
               REQUEST + ("request.num_prompt_tokens",), 12),
        Target(PULL_SCHED, "MooncakePullConnectorScheduler.request_finished",
               ROLE + REQUEST + ("block_ids",), 12),
        Target(f"{MOONCAKE}/base_scheduler.py", "MooncakeBaseConnectorScheduler.get_num_new_matched_tokens",
               ROLE + REQUEST + ("num_computed_tokens",), 12),
        Target(PULL_SCHED, "MooncakePullConnectorScheduler.update_state_after_alloc",
               ROLE + REQUEST + ("num_external_tokens",), 12),
        Target(COORDINATOR, "HiSparseCoordinator.record_pending_host_import",
               ("request_id", "num_tokens"), 12),
        Target(f"{MOONCAKE}/metadata.py", "MooncakeConnectorMetadata.add_new_req",
               ("request_id", "num_external_tokens", "local_block_ids", "kv_transfer_params"), 12),
        # 无模型 forward 的 KV 步仍执行 pre_forward → finish_forward → post_forward。
        Target(ACTIVE, "ActiveKVConnector.no_forward", BATCH, 6),
        Target(ACTIVE, "ActiveKVConnector.pre_forward", BATCH, 6),
        Target(ACTIVE, "ActiveKVConnector._start_load_kv", (), 6),
        Target(ACTIVE, "ActiveKVConnector.finish_forward", (), 6),
        Target(ACTIVE, "ActiveKVConnector.post_forward", ("finished_req_ids", "defer_finalize"), 6),
        Target(f"{CORE_CONNECTORS}/multi_connector.py", "MultiConnector.start_load_kv", (), 6),
        Target(f"{CORE_CONNECTORS}/hisparse/connector.py", "HiSparseConnector.start_load_kv", (), 6),
        # Mooncake 按远端 engine 把 Pull 请求交给接收线程。
        Target(PULL_WORKER, "MooncakePullConnectorWorker.start_load_kv",
               ROLE + ("metadata.requests",), 6),
        Target(PULL_WORKER, "MooncakePullRecvingThread.add_requests",
               ("self.tp_rank", "remote_engine_id", "requests"), 12),
        Target(PULL_WORKER, "MooncakePullRecvingThread._execute_tp_transfer_bucket",
               ("self.tp_rank", "remote_pp_rank", "remote_pcp_rank", "remote_tp_rank",
                "transfer_entries_by_spec"), 12),
        # D Host Source 使用专用地址计算，NPU Indexer 复用普通 Pull 的地址计算。
        Target(PD, "_HiSparsePullThread._append_spec_transfer_addresses",
               ("spec_index", "remote_pcp_size", "remote_tp_size", "remote_dcp_size",
                "transfer_entries_by_layer"), 12),
        Target(PD, "_HiSparsePullThread._append_host_layer_reads",
               ("local_index", "remote_index", "spec.block_size", "entries"), 12),
        Target(PD, "_HiSparsePullThread._reorder_host_pages", (), 4),
        # Worker 完成按请求汇总。D 发布可读的 Host 页，向 P 确认以释放源 blocks。
        Target(PULL_WORKER, "MooncakePullRecvingThread._finish_request",
               ("self.tp_rank", "request_id", "request.remote_request_id", "failed"), 12),
        Target(f"{CORE_CONNECTORS}/multi_connector.py", "MultiConnector.get_transfer_results",
               ("finished_req_ids",), 6),
        Target(PULL_WORKER, "MooncakePullRecvingThread.get_and_clear_finished_requests",
               ("self.tp_rank",), 6),
        Target(SCHED, "Scheduler._update_from_kv_xfer_finished", (), 0),
        Target(PULL_SCHED, "MooncakeSchedulerRecvingThread._send_done_recving",
               ("request_id",), 12),
        Target(COORDINATOR, "HiSparseCoordinator.finish_host_import",
               ("request_id", "failed", "restore"), 12),
        Target(COORDINATOR, "HiSparseCoordinator.complete_host_import",
               ("request_id", "num_computed_tokens", "restore"), 12),
        Target(SCHED, "Scheduler._update_waiting_for_remote_kv", REQUEST, 12),
        # 导入后规划 Host → Resident。DMA 描述符入口记录批量提交。
        Target(COORDINATOR, "HiSparseCoordinator._plan_page_transfers",
               ("request_id", "page_indices", "budget", "restore"), 16),
        Target(f"{ASCEND}/hisparse/worker.py", "AscendHiSparseConnectorWorker._restore_pages",
               ("self.is_host_writer", "transfers"), 8),
        Target(f"{CORE_CONNECTORS}/hisparse/worker.py", "HiSparseConnectorWorker._submit_dma_descriptors",
               ("descriptor_count", "transfer_ids"), 16),
        # SFA Decode 用 TopK 解析 Resident/Hot。回填入口只采 tensor 元信息。
        Target(f"{ASCEND}/attention/sfa_hisparse.py",
               "AscendHiSparseImpl._execute_sparse_flash_attention_process",
               ("attn_metadata.num_decode_tokens", "attn_metadata.num_prefills", "topk_indices"), 8),
        Target(f"{CORE}/v1/hisparse/runtime.py", "HiSparseRuntime.swap_in",
               ("block_size", "self.is_group_leader", "logical_topk_indices"), 8),
        Target(f"{ASCEND}/hisparse/cache_ops.py", "HiSparseNPUOps.hisparse_resolve_residency",
               ("global_indices", "source_block_size", "resident_block_size"), 4),
        Target(f"{ASCEND}/hisparse/cache_ops.py", "HiSparseNPUOps.hisparse_gather_compact",
               ("host_cache", "hot_cache", "miss_counts"), 4),
    ),
)
