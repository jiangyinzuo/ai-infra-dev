import shlex
import subprocess
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2]
SCHEMA = DEV / "configs/aisbench/plan-schema.pkl"
MANIFEST = DEV / "configs/experiment/manifests/a5-lianqiuhu/hisparse-128-129.pkl"


def preview(plan, *extra):
    return subprocess.run(
        [sys.executable, "-B", str(DEV.parent), "aisbench", "run", "--plan", str(plan),
         "--host-port", "8000", "--model-name", "sample", "--path", "tokenizer",
         "--output", str(plan.parent / "results"), "--dry-run", *extra],
        capture_output=True, text=True, timeout=10, check=False,
    )


def deployment_for(plan, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.deployment import load_deployment

    manifest = plan.parent / "deployment.pkl"
    manifest.write_text(
        f'amends "{MANIFEST.as_uri()}"\nimage_tag = "test-plan"\n'
        f'benchmark {{ tasks = import("{plan.as_uri()}").tasks }}\n'
    )
    return load_deployment(manifest)


def test_plan_preserves_order_and_request_counts_across_entry_points(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import stages

    base = tmp_path / "base.pkl"
    base.write_text(f'amends "{SCHEMA.as_uri()}"\n' + '''tasks {
  new { name = "short"; config = "short.py"; aisbench_args { "-m"; "perf"; "--batch-size=4"; "--num-prompts"; "9" } }
  new { name = "gpqa"; config = "gpqa.py"; aisbench_args { "--mode"; "all"; "--dump-eval-details" } }
  new { name = "long"; config = "long.py"; aisbench_args { "--mode=perf"; "--batch-size"; "4"; "--num-prompts"; "23" } }
  new { name = "math"; config = "math with spaces.py"; aisbench_args { "--summarizer"; "name with spaces"; "--debug" } }
}
''')
    plan = tmp_path / "override.pkl"
    plan.write_text('''amends "base.pkl"
tasks { [0] { aisbench_args { [4] = "17" } } }
''')
    expected = [
        ("perf-short-c04", "short.py", 4, 17), ("accuracy-gpqa", "gpqa.py", None, None),
        ("perf-long-c04", "long.py", 4, 23), ("accuracy-math", "math with spaces.py", None, None),
    ]
    jobs = stages(deployment_for(plan, monkeypatch)["benchmark"])
    assert [(s.id, s.config, s.batch_size, s.num_prompts) for s in jobs] == expected

    result = preview(plan)
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert [Path(cmd[cmd.index("--work-dir") + 1]).name for cmd in commands] == [row[0] for row in expected]
    for cmd, job in zip(commands, jobs, strict=True):
        assert cmd[-1] == str(tmp_path / job.config)
        assert tuple(cmd[1:1 + len(job.args)]) == job.args
    assert "--mode" not in commands[-1] and "--dump-eval-details" not in commands[-1]


def test_task_configs_use_the_repository_without_runtime_copies(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.orchestration import benchmark

    repo_config = DEV / "aisbench/perf/config.py"
    repo_preparer = repo_config.with_name("preparer.py")
    external = tmp_path / "external.py"
    external.write_text("datasets = []\n")
    tasks = [
        {"name": "external", "config": str(external)},
        {"name": "native", "config": str(repo_config), "preparer": str(repo_preparer)},
    ]
    config = {"benchmark": {"tasks": tasks}}
    benchmark.configure_inputs(config, tmp_path, {"accuracy-native"})

    assert tasks[0]["config"] == str(external)
    assert tasks[1]["config"] == "repo:ai_infra_dev/aisbench/perf/config.py"
    assert tasks[1]["preparer"] == "repo:ai_infra_dev/aisbench/perf/preparer.py"
    remote_home = tmp_path / "container"
    assert benchmark._remote_task(tmp_path, tasks[1]["config"], remote_home) == (
        remote_home / "ai-infra-dev/ai_infra_dev/aisbench/perf/config.py"
    )
    with pytest.raises(ValueError, match="必须位于当前 ai-infra-dev 仓库"):
        benchmark.configure_inputs(config, tmp_path, {"accuracy-external"})

def test_empty_plan_allows_deployment_only(tmp_path, monkeypatch):
    plan = tmp_path / "empty.pkl"
    plan.write_text(f'amends "{SCHEMA.as_uri()}"\ntasks = new {{}}\n')
    assert deployment_for(plan, monkeypatch)["benchmark"]["tasks"] == []
    result = preview(plan)
    assert result.returncode == 2 and "至少一个测评任务" in result.stderr


@pytest.mark.parametrize("tasks", [
    '''new { name = "same"; config = "first.py" }
       new { name = "same"; config = "second.py" }''',
    '''new { name = "perf"; config = "p.py"; aisbench_args { "--mode"; "perf"; "--batch-size"; "4" } }
       new { name = "perf"; config = "p.py"; aisbench_args { "--mode=perf"; "--batch-size=4"; "--num-prompts=15" } }''',
])
def test_plan_rejects_duplicate_output_directories(tmp_path, monkeypatch, tasks):
    plan = tmp_path / "duplicate.pkl"
    plan.write_text(f'amends "{SCHEMA.as_uri()}"\ntasks {{\n{tasks}\n}}\n')
    with pytest.raises(ValueError, match="重复"):
        deployment_for(plan, monkeypatch)
    result = preview(plan)
    assert result.returncode == 2 and "重复" in result.stderr
    assert not (tmp_path / "results").exists()


def test_leval_coursera_preparer_and_reset_prefix_cache_flag(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import stages
    from ai_infra_dev.aisbench.prepare import load_preparer
    from ai_infra_dev.experiment.orchestration import benchmark

    preparer = load_preparer(DEV / "aisbench/leval_coursera/preparer.py")
    source = tmp_path / "coursera.jsonl"
    source.write_text('{"input":"long lecture","instructions":["Q1?"],"outputs":["A"]}\n', encoding="utf-8")
    target = tmp_path / "out.jsonl"
    preparer.prepare(source, target)
    assert target.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"input":"missing questions"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="无效的 L-Eval Coursera"):
        preparer.prepare(bad, tmp_path / "bad-out.jsonl")

    plan = tmp_path / "leval.pkl"
    plan.write_text(f'amends "{SCHEMA.as_uri()}"\n' + '''tasks {
  new { name = "warm"; config = "repo:ai_infra_dev/aisbench/leval_coursera/config.py"; aisbench_args { "--mode"; "all" } }
  new { name = "hit"; config = "repo:ai_infra_dev/aisbench/leval_coursera/config.py"; reset_prefix_cache = true; aisbench_args { "--mode"; "all" } }
}
''')
    jobs = stages(deployment_for(plan, monkeypatch)["benchmark"])
    assert [(j.id, j.reset_prefix_cache) for j in jobs] == [("accuracy-warm", False), ("accuracy-hit", True)]

    calls = []
    monkeypatch.setattr(benchmark, "service_network", lambda _cfg, _role: type("Net", (), {"address": "172.27.5.151"})())
    monkeypatch.setattr(benchmark, "in_container", lambda host, box, *cmd: [host, box, *cmd])
    monkeypatch.setattr(benchmark.subprocess, "run", lambda cmd, **_kw: calls.append(cmd))
    benchmark._reset_prefix_cache({
        "prefill": {"host": "p-host", "container": "p-box", "port": 18301},
        "decode": {"host": "d-host", "container": "d-box", "port": 18302},
    })
    assert calls == [[
        "p-host", "p-box", "curl", "--noproxy", "*", "-fsS", "-X", "POST", "--max-time", "30",
        "http://172.27.5.151:18301/reset_prefix_cache?reset_running_requests=false&reset_external=false",
    ]]


def test_multiload_perf_manifest_groups_and_disjoint_slices(monkeypatch):
    import itertools

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import perf_stage_parts, stages
    from ai_infra_dev.aisbench.prepare import load_preparer
    from conftest import load_manifest_offline
    from ai_infra_dev.experiment.orchestration import benchmark

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/perf-multiload.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    groups = config["groups"]

    # Validate DCP=1/2/4 stacked PCP+KVOffload topologies and Push DCP control.
    for name, expected_dcp in (("pcp2-kvoffload", 1), ("pcp2-dcp2-kvoffload", 2), ("pcp2-dcp4-kvoffload", 4)):
        prefill = groups[name]["prefill"]["config"]
        decode = groups[name]["decode"]["config"]
        assert prefill["prefill-context-parallel-size"] == 2
        assert prefill["decode-context-parallel-size"] == expected_dcp
        assert prefill["tensor-parallel-size"] == decode["tensor-parallel-size"] == 2
        assert (prefill["data-parallel-size"], decode["data-parallel-size"]) == (2, 4)
        p_conns = prefill["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
        assert p_conns[0]["kv_connector_extra_config"]["use_layerwise"] is True
        assert p_conns[1]["kv_connector_extra_config"]["layerwise_num_shared_buffers"] == 3

    dcp2_push = groups["dcp2-push"]
    assert dcp2_push["prefill"]["config"]["decode-context-parallel-size"] == 2
    assert dcp2_push["prefill"]["config"].get("prefill-context-parallel-size", 1) == 1
    push_conns = dcp2_push["prefill"]["config"]["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
    assert push_conns[0]["kv_connector_extra_config"]["use_layerwise"] is True
    assert "layerwise_num_shared_buffers" not in push_conns[1]["kv_connector_extra_config"]

    # Decode cluster-wide max-num-seqs budget stays aligned at 80 across DP=4 (20) and dcp-4 DP=2 (40).
    assert list(groups) == [
        "pcp2-dcp4-kvoffload", "pcp2-kvoffload", "pcp2-dcp2-kvoffload", "dcp2-push", "dcp-2", "dcp-4",
    ]
    assert all(group["vllm_worktree"] == "vllm-cd32c411e0" for group in groups.values())
    assert groups["dcp-4"]["decode"]["config"]["max-num-seqs"] == 40
    assert groups["dcp-2"]["decode"]["config"]["max-num-seqs"] == 20

    jobs = stages(config["benchmark"])
    assert len(jobs) == 17
    assert all(job.args[:4] == ("--mode", "perf", "--num-warmups", "0") for job in jobs)
    assert [perf_stage_parts(job.id) for job in jobs] == [
        ("warmup", 1),
        ("cold32k", 1), ("cold32k", 8), ("cold32k", 16), ("cold32k", 32), ("cold32k", 48), ("cold32k", 64),
        ("cold64k", 1), ("cold64k", 4), ("cold64k", 8), ("cold64k", 16), ("cold64k", 32),
        ("prefix24k-warm", 1),
        ("prefix24k-hit", 1), ("prefix24k-hit", 8), ("prefix24k-hit", 16), ("prefix24k-hit", 32),
    ]
    benchmark.configure_inputs(config, manifest.parent, {job.id for job in jobs})
    from ai_infra_dev.aisbench.perf.preparer import WORKLOAD_SLICES

    preparer = load_preparer(DEV / "aisbench/perf/preparer.py")
    assert preparer.input_kind == "tokenizer"
    for name in ("cold32k", "cold64k", "prefix24k"):
        slices = WORKLOAD_SLICES[name]
        assert slices
        # Adjacent slices in each workload must cover disjoint row ranges.
        ranges = sorted((cfg.row_offset, cfg.row_offset + cfg.request_count) for cfg in slices.values())
        for (_, prev_end), (next_start, _) in itertools.pairwise(ranges):
            assert prev_end <= next_start


def test_longctx_perf_manifests_fair_budgets_and_ablation_groups(monkeypatch):
    import itertools

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import perf_stage_parts, stages
    from ai_infra_dev.aisbench.prepare import load_preparer
    from conftest import load_manifest_offline
    from ai_infra_dev.experiment.orchestration import benchmark

    for manifest_name, expected_max_len, expected_groups, expected_stages in (
        (
            "perf-longctx-512k.pkl",
            532480,
            [
                "pcp2-dcp4-kvoffload", "pcp2-dcp2-kvoffload", "pcp2-kvoffload",
                "dcp2-kvoffload", "dcp2-push", "dcp-2", "dcp-4",
            ],
            [
                ("warmup", 16),
                ("cold256k", 1), ("cold256k", 8), ("cold256k", 16),
                ("cold512k", 1), ("cold512k", 4), ("cold512k", 8),
                ("prefix192k-warm", 1),
                ("prefix192k-hit", 1), ("prefix192k-hit", 4), ("prefix192k-hit", 8),
            ],
        ),
        (
            "perf-longctx-1m.pkl",
            1048576,
            ["pcp2-dcp4-kvoffload", "pcp2-dcp2-kvoffload", "pcp2-kvoffload", "dcp2-kvoffload", "dcp-4"],
            [
                ("warmup", 16),
                ("cold768k", 1), ("cold768k", 2),
                ("cold1m", 1), ("cold1m", 2),
                ("prefix768k-warm", 1),
                ("prefix768k-hit", 1), ("prefix768k-hit", 2),
            ],
        ),
    ):
        manifest = DEV / "configs/experiment/manifests/a5-hidevlab" / manifest_name
        config = load_manifest_offline(manifest, monkeypatch)
        groups = config["groups"]
        assert list(groups) == expected_groups
        assert config["env"]["VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"] == "3600"
        assert config["memcache_meta_service"]["mmc-local.conf"]["ock.mmc.local_service.dram.size"] == "23GB"

        for name, group in groups.items():
            assert group["vllm_worktree"] == "vllm-cd32c411e0"
            prefill = group["prefill"]["config"]
            decode = group["decode"]["config"]
            assert prefill["max-model-len"] == decode["max-model-len"] == expected_max_len
            # Decode keeps 8192 batched tokens so profile_run never wastes Decode HBM.
            assert decode["max-num-batched-tokens"] == 8192
            # Cluster-wide Prefill batched tokens stay aligned at 65536 across DP=2 (32768) and DP=4 (16384).
            assert prefill["data-parallel-size"] * prefill["max-num-batched-tokens"] == 65536
            # Cluster-wide Decode HiSparse host pool stays aligned at 384 GiB across DP=4 (96) and DP=2 (192).
            d_hisparse = decode["kv-transfer-config"]["kv_connector_extra_config"]["connectors"][0]
            assert decode["data-parallel-size"] * d_hisparse["kv_connector_extra_config"]["host_pool_gib"] == 384

        # Verify PCP=1 ablation group (dcp2-kvoffload) keeps KVOffload + Push without PCP.
        dcp2_off = groups["dcp2-kvoffload"]["prefill"]["config"]
        assert dcp2_off["prefill-context-parallel-size"] == 1
        assert dcp2_off["decode-context-parallel-size"] == 2
        assert dcp2_off["data-parallel-size"] == 4
        off_conns = dcp2_off["kv-transfer-config"]["kv_connector_extra_config"]["connectors"]
        assert off_conns[0]["kv_connector_extra_config"]["use_layerwise"] is True
        assert off_conns[1]["kv_connector_extra_config"]["layerwise_num_shared_buffers"] == 3

        jobs = stages(config["benchmark"])
        assert [perf_stage_parts(job.id) for job in jobs] == expected_stages
        assert all(job.args[:4] == ("--mode", "perf", "--num-warmups", "0") for job in jobs)
        benchmark.configure_inputs(config, manifest.parent, {job.id for job in jobs})

    from ai_infra_dev.aisbench.perf.preparer import WORKLOAD_SLICES

    preparer = load_preparer(DEV / "aisbench/perf/preparer.py")
    assert preparer.input_kind == "tokenizer"
    for name in ("warmup", "cold256k", "cold512k", "cold768k", "cold1m"):
        seeds = [cfg.seed for cfg in WORKLOAD_SLICES[name].values()]
        assert len(seeds) == len(set(seeds))
    for name in ("prefix192k", "prefix768k"):
        ranges = sorted((cfg.row_offset, cfg.row_offset + cfg.request_count) for cfg in WORKLOAD_SLICES[name].values())
        for (_, prev_end), (next_start, _) in itertools.pairwise(ranges):
            assert prev_end <= next_start


def test_longctx_1m_batch_ablation_manifest(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import perf_stage_parts, stages
    from conftest import load_manifest_offline
    from ai_infra_dev.experiment.orchestration import benchmark

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/perf-longctx-1m-batch.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    expected_tiers = [
        ("b48k", 49152), ("b64k", 65536), ("b72k", 73728),
        ("b80k", 81920), ("b96k", 98304), ("b128k", 131072),
    ]
    assert list(config["groups"]) == [
        f"{prefix}-{tag}"
        for tag, _ in expected_tiers
        for prefix in ("pcp2-dcp4-kvoffload", "pcp2-kvoffload")
    ]
    for tag, tokens in expected_tiers:
        for prefix, expected_dcp in (("pcp2-dcp4-kvoffload", 4), ("pcp2-kvoffload", 1)):
            group = config["groups"][f"{prefix}-{tag}"]
            prefill = group["prefill"]["config"]
            decode = group["decode"]["config"]
            assert prefill["max-model-len"] == decode["max-model-len"] == 1048576
            assert prefill["max-num-batched-tokens"] == tokens
            assert decode["max-num-batched-tokens"] == 8192
            assert prefill["prefill-context-parallel-size"] == 2
            assert prefill["decode-context-parallel-size"] == expected_dcp
    jobs = stages(config["benchmark"])
    assert [perf_stage_parts(job.id) for job in jobs] == [
        ("warmup", 16), ("cold768k", 1), ("cold1m", 1), ("cold1m", 2),
    ]
    benchmark.configure_inputs(config, manifest.parent, {job.id for job in jobs})


def test_longctx_agent_throughput_manifest(monkeypatch):
    import itertools

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import perf_stage_parts, stages
    from ai_infra_dev.aisbench.prepare import load_preparer
    from conftest import load_manifest_offline
    from ai_infra_dev.experiment.orchestration import benchmark

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/perf-longctx-agent-throughput.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    assert list(config["groups"]) == ["pcp2-dcp4-kvoffload", "pcp2-dcp2-kvoffload", "pcp2-kvoffload"]
    for name, expected_dcp in (("pcp2-dcp4-kvoffload", 4), ("pcp2-dcp2-kvoffload", 2), ("pcp2-kvoffload", 1)):
        group = config["groups"][name]
        prefill = group["prefill"]["config"]
        decode = group["decode"]["config"]
        assert prefill["max-model-len"] == decode["max-model-len"] == 1048576
        assert prefill["max-num-batched-tokens"] == 32768
        assert prefill["gpu-memory-utilization"] == 0.8
        assert decode["gpu-memory-utilization"] == 0.9
        assert prefill["decode-context-parallel-size"] == expected_dcp
        d_hisparse = decode["kv-transfer-config"]["kv_connector_extra_config"]["connectors"][0]
        assert decode["data-parallel-size"] * d_hisparse["kv_connector_extra_config"]["host_pool_gib"] == 512

    jobs = stages(config["benchmark"])
    assert [(perf_stage_parts(job.id), job.num_prompts) for job in jobs] == [
        (("warmup", 16), 16),
        (("agent512k-warm", 1), 1),
        (("agent512k-hit", 8), 8),
        (("agent512k-hit", 16), 32),
        (("agent1m-warm", 1), 1),
        (("agent1m-hit", 4), 4),
        (("agent1m-hit", 8), 16),
    ]
    benchmark.configure_inputs(config, manifest.parent, {job.id for job in jobs})

    from ai_infra_dev.aisbench.perf.preparer import WORKLOAD_SLICES

    for name in ("agent512k", "agent1m"):
        slices = WORKLOAD_SLICES[name]
        ranges = sorted((cfg.row_offset, cfg.row_offset + cfg.request_count) for cfg in slices.values())
        for (_, prev_end), (next_start, _) in itertools.pairwise(ranges):
            assert prev_end <= next_start
        for cfg in slices.values():
            assert cfg.prefix_len % 512 == 0
            assert cfg.request_size % 512 == 0


def test_longctx_decode_no_hisparse_manifest(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import perf_stage_parts, stages
    from conftest import load_manifest_offline
    from ai_infra_dev.experiment.orchestration import benchmark

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/perf-longctx-256k-decode-hisparse.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    assert list(config["groups"]) == [
        "pcp2-dcp4-kvoffload-hisparse",
        "pcp2-dcp4-kvoffload-no-hisparse",
        "pcp2-dcp4-kvoffload-no-hisparse-512k",
    ]
    with_hs = config["groups"]["pcp2-dcp4-kvoffload-hisparse"]["decode"]["config"]
    no_hs = config["groups"]["pcp2-dcp4-kvoffload-no-hisparse"]["decode"]["config"]
    assert with_hs["kv-transfer-config"]["kv_connector"] == "MultiConnector"
    assert "hisparse_config" in with_hs["attention-config"]
    assert no_hs["kv-transfer-config"]["kv_connector"] == "MooncakeConnectorV2"
    assert no_hs["kv-transfer-config"]["kv_connector_extra_config"]["use_layerwise"] is True
    assert "hisparse_config" not in no_hs["attention-config"]
    assert no_hs["tensor-parallel-size"] == with_hs["tensor-parallel-size"] == 2
    assert no_hs["data-parallel-size"] == with_hs["data-parallel-size"] == 4
    assert no_hs["decode-context-parallel-size"] == with_hs["decode-context-parallel-size"] == 1
    assert config["groups"]["pcp2-dcp4-kvoffload-no-hisparse-512k"]["decode"]["config"]["max-model-len"] == 532480

    jobs = stages(config["benchmark"])
    assert [perf_stage_parts(job.id) for job in jobs] == [
        ("warmup", 16),
        ("cold256k", 1), ("cold256k", 4), ("cold256k", 8),
        ("prefix192k-warm", 1),
        ("prefix192k-hit", 1), ("prefix192k-hit", 4), ("prefix192k-hit", 8),
    ]
    benchmark.configure_inputs(config, manifest.parent, {job.id for job in jobs})


def test_longctx_decode_hisparse_longgen_manifest(monkeypatch):
    import itertools

    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.aisbench.plan import perf_stage_parts, stages
    from ai_infra_dev.aisbench.prepare import load_preparer
    from conftest import load_manifest_offline
    from ai_infra_dev.experiment.orchestration import benchmark

    manifest = DEV / "configs/experiment/manifests/a5-hidevlab/perf-longctx-256k-decode-hisparse-longgen.pkl"
    config = load_manifest_offline(manifest, monkeypatch)
    assert list(config["groups"]) == [
        "pcp2-dcp4-kvoffload-hisparse",
        "pcp2-dcp4-kvoffload-no-hisparse",
    ]
    with_hs = config["groups"]["pcp2-dcp4-kvoffload-hisparse"]["decode"]["config"]
    no_hs = config["groups"]["pcp2-dcp4-kvoffload-no-hisparse"]["decode"]["config"]
    assert with_hs["max-model-len"] == no_hs["max-model-len"] == 270336
    assert with_hs["kv-transfer-config"]["kv_connector"] == "MultiConnector"
    d_hisparse = with_hs["kv-transfer-config"]["kv_connector_extra_config"]["connectors"][0]
    assert with_hs["data-parallel-size"] * d_hisparse["kv_connector_extra_config"]["host_pool_gib"] == 512
    assert no_hs["kv-transfer-config"]["kv_connector"] == "MooncakeConnectorV2"
    assert "hisparse_config" not in no_hs["attention-config"]

    jobs = stages(config["benchmark"])
    assert [(perf_stage_parts(job.id), job.num_prompts) for job in jobs] == [
        (("warmup", 16), 16),
        (("decode256k-warm", 1), 1),
        (("decode256k-hit", 1), 1),
        (("decode256k-hit", 8), 8),
        (("decode256k-hit", 16), 32),
        (("decode256k-hit", 24), 24),
    ]
    benchmark.configure_inputs(config, manifest.parent, {job.id for job in jobs})

    from ai_infra_dev.aisbench.perf.preparer import WORKLOAD_SLICES

    slices = WORKLOAD_SLICES["decode256k"]
    ranges = sorted((cfg.row_offset, cfg.row_offset + cfg.request_count) for cfg in slices.values())
    for (_, prev_end), (next_start, _) in itertools.pairwise(ranges):
        assert prev_end <= next_start
    for cfg in slices.values():
        assert cfg.prefix_len % 512 == 0
        assert cfg.request_size % 512 == 0
        assert cfg.request_size + 2048 < 270336
