"""Tests for human-friendly `experiment inspect --config` pre-flight summaries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

DEV = Path(__file__).resolve().parents[2]


def test_inspect_pd_manifest_prints_concise_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.inspection import cli

    base = DEV / "configs/experiment/manifests/a5-hidevlab/perf-longctx-512k.pkl"
    manifest = tmp_path / "perf-512k.pkl"
    manifest.write_text(f'amends "{base.as_uri()}"\nimage_tag = "nightly-demo"\n', encoding="utf-8")

    monkeypatch.setattr(
        cli.host_prepare,
        "prepare_hosts",
        lambda *_a, **_kw: {
            "prefill": {"action": "reuse"},
            "decode": {"action": "create", "pull_min_free_bytes": 1024},
        },
    )
    monkeypatch.setattr(cli, "container_home", lambda _node: Path("/home/tester"))

    args = SimpleNamespace(config=manifest, group=["pcp2-dcp4-kvoffload"], worktree="my-wt")
    assert cli.inspect_experiment(args) == 0
    output = capsys.readouterr().out
    lines = output.splitlines()
    assert len(lines) < 45, f"summary too verbose ({len(lines)} lines):\n{output}"
    assert "nightly-demo" in output
    assert "hidevlab-3-51:18301" in output and "已运行，可直接复用" in output
    assert "hidevlab-4-52:18302" in output and "拉取镜像" in output
    assert "meta@prefill" in output and "DRAM=23GB" in output
    assert "worktree=my-wt" in output and "TP2 DP2 PCP2 DCP4" in output
    assert "mindie-motor-coord" in output and "cdp" in output
    assert "Step 1" in output and "cold256k" in output and "c=1, 8, 16" in output
    assert "experiment run --config" in output and "--worktree my-wt" in output


def test_inspect_multigroup_hoists_common_fields_and_folds_perf_tiers(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.inspection import cli

    base = DEV / "configs/experiment/manifests/a5-hidevlab/perf-longctx-512k.pkl"
    manifest = tmp_path / "perf-all.pkl"
    manifest.write_text(f'amends "{base.as_uri()}"\nimage_tag = "nightly-demo"\n', encoding="utf-8")
    monkeypatch.setattr(cli.host_prepare, "prepare_hosts", lambda *_a, **_kw: {})

    args = SimpleNamespace(config=manifest, group=None, worktree="my-wt")
    assert cli.inspect_experiment(args) == 0
    output = capsys.readouterr().out
    assert len(output.splitlines()) < 65
    assert "公共:" in output and "max_len=520K" in output
    assert "每组 11 步，共 77 步" in output
    assert "pcp2-dcp4-kvoffload=Step 1..11" in output
    assert "dcp-4=Step 67..77" in output
    assert "c=1, 8, 16" in output


def test_inspect_standalone_and_reset_prefix_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.inspection import cli

    manifest = DEV / "configs/experiment/manifests/a3/xiaoqiaoling-29-startup.pkl"
    monkeypatch.setattr(cli.host_prepare, "prepare_hosts", lambda *_a, **_kw: {"server": {"action": "reuse"}})
    monkeypatch.setattr(cli, "container_home", lambda _node: Path("/home/tester"))
    monkeypatch.setattr(cli, "deployment_networks", lambda _cfg: [SimpleNamespace(address="192.0.2.29")])

    args = SimpleNamespace(config=manifest, group=None, worktree=None)
    assert cli.inspect_experiment(args) == 0
    output = capsys.readouterr().out
    assert "server" in output and "192.0.2.29" in output
    assert "mindie-motor-coord" not in output

    # Also verify [reset_prefix_cache] is preserved verbatim (never eaten as Rich markup).
    base = DEV / "configs/experiment/manifests/a5-hidevlab/qwen38-leval-pd.pkl"
    leval = tmp_path / "leval.pkl"
    leval.write_text(f'amends "{base.as_uri()}"\nimage_tag = "nightly-demo"\n', encoding="utf-8")
    monkeypatch.setattr(cli.host_prepare, "prepare_hosts", lambda *_a, **_kw: {})
    assert cli.inspect_experiment(SimpleNamespace(config=leval, group=None, worktree="my-wt")) == 0
    leval_out = capsys.readouterr().out
    assert "[reset_prefix_cache]" in leval_out


def test_inspect_falls_back_when_hosts_unreachable(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment import deployment
    from ai_infra_dev.experiment.inspection import cli

    base = DEV / "configs/experiment/manifests/a5-hidevlab/perf.pkl"
    manifest = tmp_path / "perf-offline.pkl"
    manifest.write_text(f'amends "{base.as_uri()}"\nimage_tag = "nightly-demo"\n', encoding="utf-8")

    def load_unresolved(path, **kwargs):
        config = deployment.load_deployment(path, **{k: v for k, v in kwargs.items() if k != "allow_remote_fallback"})
        config["image_selection"] = {
            "mode": "unresolved",
            "reason": "远端宿主机不可达",
            "detail": "ssh: Could not resolve hostname",
            "unreachable_hosts": {"hidevlab-3-51": "ssh: Could not resolve hostname"},
        }
        config["prefill"]["container"] = None
        config["decode"]["container"] = None
        return config

    monkeypatch.setattr(cli, "load_deployment", load_unresolved)
    monkeypatch.setattr(
        cli.host_prepare,
        "prepare_hosts",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should skip Ansible when hosts already unreachable")),
    )

    args = SimpleNamespace(config=manifest, group=["kvoffload"], worktree="wt-offline")
    assert cli.inspect_experiment(args) == 0
    output = capsys.readouterr().out
    assert "auto（远端不可达，离线预览）" in output
    assert "Could not resolve hostname" in output
    assert "mindie-motor-coord" in output
    assert "--worktree wt-offline" in output


def test_inspect_rejects_unknown_group(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    from ai_infra_dev.experiment.inspection import cli

    manifest = DEV / "configs/experiment/manifests/a3/xiaoqiaoling-29-startup.pkl"
    with pytest.raises(ValueError, match="所选实验组不存在"):
        cli.inspect_experiment(SimpleNamespace(config=manifest, group=["no-such-group"], worktree=None))
