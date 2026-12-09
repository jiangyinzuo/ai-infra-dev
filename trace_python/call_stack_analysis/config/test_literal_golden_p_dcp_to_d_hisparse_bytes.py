"""CPU UT 调用栈采集配置：P DCP -> D HiSparse Pull（同步化线程池执行）。"""

import os
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from trace_python.call_stack_analysis import Target, TraceConfig

ROOT = Path(__file__).resolve().parents[3] / "code/vllm-ascend-workspace/vllm-ascend-p-dcp-d-hisparse-v2"
PULL_WORKER = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py"
HISPARSE_PD = "vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py"
UT_FILE = "tests/ut/kv_offload/mooncake_v2/test_p_dcp_d_hisparse.py"
DEFAULT_K = "test_literal_golden_p_dcp_to_d_hisparse_bytes and prefix-miss"


def _sync_submit(self, fn, /, *args, **kwargs):
    fut: Future = Future()
    try:
        fut.set_result(fn(*args, **kwargs))
    except BaseException as exc:
        fut.set_exception(exc)
    return fut


def run(start) -> None:
    # __main__.py 仅 chdir 和更新 env，不改 sys.path；必须把 worktree 置顶以覆盖镜像内 vllm_ascend。
    sys.path.insert(0, str(ROOT))
    import pytest

    expr = os.environ.get("TRACE_PYTEST_K", DEFAULT_K)
    start()
    with patch.object(ThreadPoolExecutor, "submit", _sync_submit):
        rc = pytest.main(["-q", UT_FILE, "-k", expr])
    if rc != 0:
        raise RuntimeError(f"pytest exited with {rc}")


config = TraceConfig(
    root=ROOT,
    run=run,
    env={"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    process_label="ut-hisparse",
    targets=(
        Target(PULL_WORKER, "MooncakePullRecvingThread._process_next_request", limit=20),
        Target(PULL_WORKER, "MooncakePullRecvingThread._get_remote_metadata", ("remote_engine_id",), limit=20),
        Target(PULL_WORKER, "MooncakePullRecvingThread._validate_remote_metadata", limit=20),
        Target(
            PULL_WORKER,
            "MooncakePullRecvingThread._build_remote_transfer_layout",
            ("remote_metadata.dcp_size",),
            limit=20,
        ),
        Target(PULL_WORKER, "MooncakePullRecvingThread._submit_transfer_group", limit=20),
        Target(
            PULL_WORKER,
            "MooncakePullRecvingThread._build_transfer_block_buckets",
            ("remote_dcp_size",),
            limit=20,
        ),
        Target(PULL_WORKER, "MooncakePullRecvingThread._compute_group_block_ids", ("group_index",), limit=20),
        Target(
            PULL_WORKER,
            "MooncakePullRecvingThread._execute_tp_transfer_bucket",
            ("remote_tp_rank", "remote_dcp_size"),
            limit=20,
        ),
        Target(
            HISPARSE_PD,
            "_HiSparsePullThread._append_spec_transfer_addresses",
            ("spec_index", "remote_tp_rank", "remote_dcp_size"),
            limit=20,
        ),
        Target(
            HISPARSE_PD,
            "_HiSparsePullThread._append_host_layer_reads",
            ("local_index", "remote_index"),
            limit=20,
        ),
        Target(HISPARSE_PD, "_HiSparsePullThread._reorder_host_pages", limit=20),
        Target(UT_FILE, "_TestDCPToHiSparsePullEngine.batch_transfer_sync_read", ("session_id",), limit=20),
        Target(PULL_WORKER, "MooncakePullRecvingThread._track_request", ("request_id",), limit=20),
        Target(PULL_WORKER, "MooncakePullRecvingThread._finish_request", ("request_id", "failed"), limit=20),
    ),
)
