"""Offline tests for worktree-based automatic image selection and unified container naming."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import subprocess

import pytest

DEV = Path(__file__).resolve().parents[2]
SSH = DEV.parent / "ssh"
EXPERIMENT = DEV / "experiment"
SWR = "swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend"
HARBOR = "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend"


@pytest.fixture(autouse=True)
def imports(monkeypatch):
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(SSH))


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        env=env,
        stderr=subprocess.PIPE,
    ).strip()


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _commit_files(repo: Path, files: dict[str, str], message: str) -> str:
    _write_files(repo, files)
    _git(repo, "add", *files)
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def _base_files(
    *,
    vllm_commit: str = "1" * 40,
    cann: str = "9.3.0_20261203200000",
    torch_pin: str = "torch==2.13.0",
    csrc_kernel: str = "// kernel v1\n",
    torch_binding: str = "// binding v1\n",
    ruff_line_length: int = 120,
) -> dict[str, str]:
    return {
        ".github/vllm-main-verified.commit": f"{vllm_commit}\n",
        ".gitmodules": '[submodule "csrc/third_party/catlass"]\n\tpath = csrc/third_party/catlass\n',
        "csrc/custom_op.cpp": csrc_kernel,
        "csrc/torch_binding.cpp": torch_binding,
        "Dockerfile.a5.openEuler": (
            f"FROM swr.cn-north-12.myhuaweicloud.com/atlas_inference/cann:{cann}-950-openeuler24.03-py3.12\n"
            "RUN echo a5\n"
        ),
        "Dockerfile.a3.openEuler": (
            f"FROM swr.cn-north-12.myhuaweicloud.com/atlas_inference/cann:{cann}-a3-openeuler24.03-py3.12\n"
            "RUN echo a3\n"
        ),
        "requirements.txt": f"{torch_pin}\ntorch-npu==2.13.0.post1\n",
        "pyproject.toml": (
            "[build-system]\n"
            f'requires = ["{torch_pin}", "torch-npu==2.13.0.post1"]\n'
            "[tool.ruff]\n"
            f"line-length = {ruff_line_length}\n"
        ),
        "vllm_ascend/model.py": "VALUE = 1\n",
    }


def _make_workspace(tmp_path: Path):
    """Create a bare origin + local main checkout + feature worktree."""
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-q", "-b", "main", str(origin)], check=True)
    workspace = tmp_path / "workspace"
    main = workspace / "vllm-ascend"
    subprocess.run(["git", "clone", "-q", str(origin), str(main)], check=True)
    _git(main, "checkout", "-b", "main")
    c1 = _commit_files(main, _base_files(), "base c1")
    _git(main, "push", "-q", "-u", "origin", "main")
    return origin, workspace, main, c1


def _make_build(
    tag: str,
    base_commit: str,
    *,
    run_id: int,
    chip: str = "a5",
    os_name: str = "openeuler",
    amd64_commit: str | None = None,
):
    from ai_infra_dev.common.nightly_images import ArchCommits, NightlyImageBuild

    swr = f"{SWR}:{tag}"
    harbor = f"{HARBOR}:{tag}"
    return NightlyImageBuild(
        chip=chip,
        os_name=os_name,
        branch="main",
        tag=tag,
        swr_image=swr,
        harbor_image=harbor,
        digest=f"sha256:{'a' * 64}",
        run_id=run_id,
        source_commits=ArchCommits(arm64=base_commit, amd64=amd64_commit or base_commit),
        nightly_commits=ArchCommits(arm64=base_commit, amd64=amd64_commit or base_commit),
    )


def _pd_config(
    *,
    worktree: str | None = "feature",
    core_worktree: str | None = None,
    groups: dict | None = None,
    hosts: tuple[str, str] = ("lianqiuhu-a5-128", "lianqiuhu-a5-129"),
    npu_platform: str | None = "a5",
    image_tag: str | None = None,
    bindfs_home: str | None = None,
) -> dict:
    return {
        "npu_platform": npu_platform,
        "image_os": "openeuler",
        "image_tag": image_tag,
        "vllm_ascend_worktree": worktree,
        "vllm_worktree": core_worktree,
        "prefill": {"host": hosts[0], "image_url": None, "image_tag": None, "bindfs_home": bindfs_home},
        "decode": {"host": hosts[1], "image_url": None, "image_tag": None, "bindfs_home": None},
        "groups": groups or {"g1": {}, "g2": {}},
    }


def test_torch_binding_files_stay_in_sync_with_runtime_prepare():
    from ai_infra_dev.experiment import image_selection

    runtime_prepare = runpy.run_path(str(EXPERIMENT / "vllm-ascend/runtime_prepare.py"))
    assert image_selection.TORCH_BINDING_FILES == runtime_prepare["_TORCH_BINDING_FILES"]


def test_host_cache_priority_prefers_fewest_downloads_then_newest_and_stops_early(tmp_path):
    from ai_infra_dev.experiment.image_selection import HostImageCache, resolve_deployment_images
    from ai_infra_dev.common.container import CONTAINER_SPEC_VERSION, container_name

    _, workspace, main, c1 = _make_workspace(tmp_path)
    # c2 仅改 Python 与 ruff 配置，所有硬约束与 c1 完全一致；c3 升级 vLLM Core，不兼容 c1。
    c2 = _commit_files(main, {
        "vllm_ascend/model.py": "VALUE = 2\n",
        "pyproject.toml": _base_files(ruff_line_length=100)["pyproject.toml"],
    }, "python + ruff only")
    c3 = _commit_files(main, {".github/vllm-main-verified.commit": f"{'2' * 40}\n"}, "bump vllm core")
    _git(main, "push", "-q", "origin", "main")

    # feature worktree 基于 c1，仅改 Python 和 torch binding（非自定义 ACLNN 算子）
    feature = workspace / "feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(feature), c1)
    _commit_files(feature, {
        "vllm_ascend/model.py": "VALUE = 99\n",
        "csrc/torch_binding.cpp": "// binding patched\n",
    }, "feature patch")

    tag_incompat = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261212-r290"
    tag_new = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261211-r285"
    tag_cached_both = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261210-r283"
    tag_older_both = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261209-r280"
    builds = [
        _make_build(tag_incompat, c3, run_id=290),
        _make_build(tag_new, c2, run_id=285),
        _make_build(tag_cached_both, c1, run_id=283),
        _make_build(tag_older_both, c1, run_id=280),
    ]

    # 1) 两台宿主机都缓存了不兼容的 r290 以及兼容的 r283、r280 -> 跳过 r290，选 r283（0 下载且比 r280 新），并提前停扫
    scanned = []

    def iter_builds(_chip, _os, _branch):
        for build in builds:
            scanned.append(build.tag)
            yield build

    hosts = ("lianqiuhu-a5-128", "lianqiuhu-a5-129")
    caches = {
        h: HostImageCache(h, "arm64", frozenset({
            f"{HARBOR}:{tag_incompat}", f"{HARBOR}:{tag_cached_both}", f"{HARBOR}:{tag_older_both}",
        }))
        for h in hosts
    }
    cfg = _pd_config(hosts=hosts)
    resolve_deployment_images(
        cfg, tmp_path / "dep.pkl", workspace=workspace,
        host_prober=lambda _: caches, build_iterator=iter_builds,
    )
    assert cfg["prefill"]["image"] == f"{HARBOR}:{tag_cached_both}"
    assert cfg["decode"]["image"] == f"{HARBOR}:{tag_cached_both}"
    assert cfg["prefill"]["container"] == container_name(f"{HARBOR}:{tag_cached_both}", bindfs=True)
    assert cfg["prefill"]["container"].startswith("jiangyinzuo-bindfs-a5-oe-261210-r283-")
    assert cfg["prefill"]["container"].endswith(f"-{CONTAINER_SPEC_VERSION}")
    assert cfg["image_selection"]["downloads_needed"] == 0
    assert scanned == [tag_incompat, tag_new, tag_cached_both]  # r280 未被扫描

    # 2) 仅一台缓存 r283，另一台无缓存 -> r283（1 次下载）胜过 r285（2 次下载）
    partial_caches = {
        hosts[0]: HostImageCache(hosts[0], "arm64", frozenset({f"{HARBOR}:{tag_cached_both}"})),
        hosts[1]: HostImageCache(hosts[1], "arm64", frozenset()),
    }
    cfg2 = _pd_config(hosts=hosts)
    resolve_deployment_images(
        cfg2, tmp_path / "dep.pkl", workspace=workspace,
        host_prober=lambda _: partial_caches, build_iterator=lambda *_: iter(builds),
    )
    assert cfg2["prefill"]["image"] == f"{HARBOR}:{tag_cached_both}"
    assert cfg2["image_selection"]["downloads_needed"] == 1
    assert cfg2["image_selection"]["cached_hosts"] == [hosts[0]]
    assert cfg2["image_selection"]["pull_hosts"] == [hosts[1]]

    # 3) 两台均无缓存 -> 选最新兼容 r285，且扫描到 r285 即刻停止
    scanned.clear()
    empty_caches = {h: HostImageCache(h, "arm64", frozenset()) for h in hosts}
    cfg3 = _pd_config(hosts=hosts)
    resolve_deployment_images(
        cfg3, tmp_path / "dep.pkl", workspace=workspace,
        host_prober=lambda _: empty_caches, build_iterator=iter_builds,
    )
    assert cfg3["prefill"]["image"] == f"{HARBOR}:{tag_new}"
    assert cfg3["image_selection"]["downloads_needed"] == 2
    assert scanned == [tag_incompat, tag_new]


@pytest.mark.parametrize(("mutation", "expected_reason"), [
    ({"Dockerfile.a5.openEuler": _base_files(cann="9.4.0_20261211000000")["Dockerfile.a5.openEuler"]}, "Dockerfile.a5.openEuler"),
    ({"requirements.txt": _base_files(torch_pin="torch==2.14.0")["requirements.txt"]}, "requirements.txt"),
    ({"pyproject.toml": _base_files(torch_pin="torch==2.14.0")["pyproject.toml"]}, "pyproject.toml"),
    ({".github/vllm-main-verified.commit": f"{'9' * 40}\n"}, "vLLM Core"),
    ({"csrc/custom_op.cpp": "// kernel v2\n"}, "ACLNN 算子源码"),
])
def test_every_hard_constraint_rejects_mismatched_image(tmp_path, mutation, expected_reason):
    from ai_infra_dev.experiment.image_selection import HostImageCache, resolve_deployment_images

    _, workspace, main, c1 = _make_workspace(tmp_path)
    c2 = _commit_files(main, mutation, "mutated upstream")
    _git(main, "push", "-q", "origin", "main")
    feature = workspace / "feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(feature), c1)

    tag = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261212-r299"
    caches = {
        "lianqiuhu-a5-128": HostImageCache("lianqiuhu-a5-128", "arm64", frozenset()),
        "lianqiuhu-a5-129": HostImageCache("lianqiuhu-a5-129", "arm64", frozenset()),
    }
    cfg = _pd_config()
    with pytest.raises(ValueError, match=expected_reason):
        resolve_deployment_images(
            cfg, tmp_path / "dep.pkl", workspace=workspace,
            host_prober=lambda _: caches,
            build_iterator=lambda *_: [_make_build(tag, c2, run_id=299)],
        )


def test_explicit_vllm_worktree_relaxes_only_vllm_core_commit(tmp_path):
    from ai_infra_dev.experiment.image_selection import HostImageCache, resolve_deployment_images

    _, workspace, main, c1 = _make_workspace(tmp_path)
    c2 = _commit_files(main, {".github/vllm-main-verified.commit": f"{'9' * 40}\n"}, "bump core")
    _git(main, "push", "-q", "origin", "main")
    feature = workspace / "feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(feature), c1)

    tag = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261212-r299"
    caches = {
        "lianqiuhu-a5-128": HostImageCache("lianqiuhu-a5-128", "arm64", frozenset()),
        "lianqiuhu-a5-129": HostImageCache("lianqiuhu-a5-129", "arm64", frozenset()),
    }
    cfg = _pd_config(core_worktree="vllm")
    resolve_deployment_images(
        cfg, tmp_path / "dep.pkl", workspace=workspace,
        host_prober=lambda _: caches,
        build_iterator=lambda *_: [_make_build(tag, c2, run_id=299)],
    )
    assert cfg["prefill"]["image"] == f"{HARBOR}:{tag}"


def test_worktree_modifying_custom_operator_is_rejected(tmp_path):
    from ai_infra_dev.experiment.image_selection import resolve_deployment_images

    _, workspace, main, c1 = _make_workspace(tmp_path)
    feature = workspace / "feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(feature), c1)
    _commit_files(feature, {"csrc/custom_op.cpp": "// modified op in worktree\n"}, "modify op")

    cfg = _pd_config()
    with pytest.raises(ValueError, match="修改了自定义算子.*暂未考虑"):
        resolve_deployment_images(
            cfg, tmp_path / "dep.pkl", workspace=workspace,
            host_prober=lambda _: pytest.fail("should fail before probing hosts"),
            build_iterator=lambda *_: pytest.fail("should fail before querying OBS"),
        )


def test_multi_group_conflict_explains_incompatible_groups(tmp_path):
    from ai_infra_dev.experiment.image_selection import resolve_deployment_images

    _, workspace, main, c1 = _make_workspace(tmp_path)
    c2 = _commit_files(main, {".github/vllm-main-verified.commit": f"{'2' * 40}\n"}, "new core")
    _git(main, "push", "-q", "origin", "main")
    wt1 = workspace / "wt1"
    wt2 = workspace / "wt2"
    _git(main, "worktree", "add", "-q", "-b", "wt1", str(wt1), c1)
    _git(main, "worktree", "add", "-q", "-b", "wt2", str(wt2), c2)

    cfg = _pd_config(groups={
        "old-group": {"vllm_ascend_worktree": "wt1"},
        "new-group": {"vllm_ascend_worktree": "wt2"},
    })
    with pytest.raises(ValueError, match=r"多部署组强制共用同一镜像.*old-group.*new-group.*vLLM Core"):
        resolve_deployment_images(
            cfg, tmp_path / "dep.pkl", workspace=workspace,
            host_prober=lambda _: pytest.fail("should fail before probing hosts"),
            build_iterator=lambda *_: pytest.fail("should fail before querying OBS"),
        )


def test_null_worktree_requires_explicit_image_tag(tmp_path):
    from ai_infra_dev.experiment.image_selection import resolve_deployment_images

    cfg = _pd_config(worktree=None)
    with pytest.raises(ValueError, match=r"未指定 vllm_ascend_worktree.*--worktree.*必须显式指定 image_tag"):
        resolve_deployment_images(
            cfg, tmp_path / "dep.pkl", workspace=tmp_path,
            host_prober=lambda _: pytest.fail("must not probe"),
            build_iterator=lambda *_: pytest.fail("must not query OBS"),
        )


def test_auto_fetches_missing_remote_commit_and_unshallows_if_needed(tmp_path):
    from ai_infra_dev.experiment.image_selection import HostImageCache, resolve_deployment_images

    origin, workspace, main, c1 = _make_workspace(tmp_path)
    # 另建一个远端推送端，向 origin 推送新提交 c2，本地 main 尚未知晓 c2
    pusher = tmp_path / "pusher"
    subprocess.run(["git", "clone", "-q", str(origin), str(pusher)], check=True)
    c2 = _commit_files(pusher, {"vllm_ascend/model.py": "VALUE = 2\n"}, "upstream c2")
    _git(pusher, "push", "-q", "origin", "main")

    feature = workspace / "feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(feature), c1)
    # 确认本地确实还没有 c2
    assert subprocess.run(["git", "-C", str(main), "cat-file", "-e", f"{c2}^{{commit}}"], check=False).returncode != 0

    tag = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261212-r300"
    caches = {
        "lianqiuhu-a5-128": HostImageCache("lianqiuhu-a5-128", "arm64", frozenset()),
        "lianqiuhu-a5-129": HostImageCache("lianqiuhu-a5-129", "arm64", frozenset()),
    }
    cfg = _pd_config()
    resolve_deployment_images(
        cfg, tmp_path / "dep.pkl", workspace=workspace,
        host_prober=lambda _: caches,
        build_iterator=lambda *_: [_make_build(tag, c2, run_id=300)],
    )
    assert cfg["prefill"]["image"] == f"{HARBOR}:{tag}"
    assert subprocess.run(["git", "-C", str(main), "cat-file", "-e", f"{c2}^{{commit}}"], check=False).returncode == 0


def test_all_checked_in_manifests_evaluate_cleanly_without_container_field():
    from ai_infra_dev.dev.pkl_config import evaluate

    schema = DEV / "configs/experiment/schema.pkl"
    manifests_root = DEV / "configs/experiment/manifests"
    manifests = sorted(manifests_root.rglob("*.pkl"))
    assert manifests
    for manifest in manifests:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.startswith("amends "):
                target = (manifest.parent / line.split('"', 2)[1]).resolve()
                assert not target.is_relative_to(manifests_root.resolve()), (
                    f"{manifest} 不应继承同级叶子清单 {target}"
                )
        data = evaluate(manifest, schema)
        assert data["vllm_ascend_worktree"] is None
        for role in ("server", "prefill", "decode"):
            if data[role] is not None:
                assert "container" not in data[role]
        if manifest.name == "xiaoqiaoling-29-startup.pkl":
            assert data["server"]["image_tag"] == "v0.34.0rc1-a3"
        else:
            assert data["image_tag"] is None
            assert data["npu_platform"] in {"a3", "a5"}


def test_resolve_deployment_images_fallback_on_unreachable_hosts_and_keeps_strict_default(tmp_path, monkeypatch):
    from ai_infra_dev.experiment import image_selection
    from ai_infra_dev.experiment.image_selection import HostImageCache, resolve_deployment_images

    _, workspace, main, c1 = _make_workspace(tmp_path)
    feature = workspace / "feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(feature), c1)

    def fail_probe(_hosts):
        raise RuntimeError(
            "查询远程宿主机 hidevlab-3-51 已有镜像失败：ssh: Could not resolve hostname hidevlab-3-51"
        )

    strict_cfg = _pd_config(hosts=("hidevlab-3-51", "hidevlab-4-52"))
    with pytest.raises(RuntimeError, match="Could not resolve hostname hidevlab-3-51"):
        resolve_deployment_images(
            strict_cfg,
            tmp_path / "dep.pkl",
            workspace=workspace,
            host_prober=fail_probe,
            build_iterator=lambda *_: pytest.fail("must not query OBS after host failure"),
        )

    fallback_cfg = _pd_config(hosts=("hidevlab-3-51", "hidevlab-4-52"))
    resolve_deployment_images(
        fallback_cfg,
        tmp_path / "dep.pkl",
        workspace=workspace,
        host_prober=fail_probe,
        build_iterator=lambda *_: pytest.fail("must not query OBS when hosts are unreachable"),
        allow_remote_fallback=True,
    )
    assert fallback_cfg["image_selection"]["mode"] == "unresolved"
    assert fallback_cfg["image_selection"]["hosts_checked"] is False
    assert set(fallback_cfg["image_selection"]["unreachable_hosts"]) == {"hidevlab-3-51", "hidevlab-4-52"}
    assert fallback_cfg["prefill"]["image"].startswith(f"{SWR}:<不确定（无法连接远程宿主机")
    assert fallback_cfg["prefill"]["container"] == "<不确定（镜像未确定，无法计算容器名）>"

    # Partial reachability via per-host probing: preserve reachable host's arch and mark the other uncertain.
    def partial_probe(host: str) -> HostImageCache:
        if host == "hidevlab-3-51":
            return HostImageCache(host, "arm64", frozenset())
        raise RuntimeError(f"查询远程宿主机 {host} 已有镜像超时")

    monkeypatch.setattr(image_selection, "_probe_one_host", partial_probe)
    partial_cfg = _pd_config(hosts=("hidevlab-3-51", "hidevlab-4-52"))
    resolve_deployment_images(
        partial_cfg,
        tmp_path / "dep.pkl",
        workspace=workspace,
        build_iterator=lambda *_: pytest.fail("must not query OBS when one host is unreachable"),
        allow_remote_fallback=True,
    )
    assert partial_cfg["image_selection"]["mode"] == "unresolved"
    assert partial_cfg["image_selection"]["arch"] == {
        "hidevlab-3-51": "arm64",
        "hidevlab-4-52": "<不确定（无法连接远程宿主机）>",
    }
    assert list(partial_cfg["image_selection"]["unreachable_hosts"]) == ["hidevlab-4-52"]


def test_resolve_deployment_images_fallback_on_obs_or_git_failure_but_raises_on_value_error(tmp_path):
    from ai_infra_dev.experiment.image_selection import HostImageCache, resolve_deployment_images

    _, workspace, main, c1 = _make_workspace(tmp_path)
    feature = workspace / "feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(feature), c1)

    hosts = ("lianqiuhu-a5-128", "lianqiuhu-a5-129")
    caches = {h: HostImageCache(h, "arm64", frozenset()) for h in hosts}

    def fail_obs(*_args):
        raise RuntimeError("请求 build-info 失败（https://example.invalid）：timed out")

    obs_cfg = _pd_config(hosts=hosts)
    resolve_deployment_images(
        obs_cfg,
        tmp_path / "dep.pkl",
        workspace=workspace,
        host_prober=lambda _: caches,
        build_iterator=fail_obs,
        allow_remote_fallback=True,
    )
    assert obs_cfg["image_selection"]["mode"] == "unresolved"
    assert obs_cfg["image_selection"]["hosts_checked"] is True
    assert obs_cfg["image_selection"]["arch"] == "arm64"
    assert obs_cfg["prefill"]["image"] == f"{HARBOR}:<不确定（无法查询 OBS build-info）>"
    assert obs_cfg["prefill"]["container"] == "<不确定（镜像未确定，无法计算容器名）>"

    # Missing commit with broken origin remote -> git fetch fails with RuntimeError -> falls back cleanly.
    _git(main, "remote", "set-url", "origin", str(tmp_path / "deleted-origin.git"))
    missing_commit = "f" * 40
    tag = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261212-r301"
    git_cfg = _pd_config(hosts=hosts)
    resolve_deployment_images(
        git_cfg,
        tmp_path / "dep.pkl",
        workspace=workspace,
        host_prober=lambda _: caches,
        build_iterator=lambda *_: [_make_build(tag, missing_commit, run_id=301)],
        allow_remote_fallback=True,
    )
    assert git_cfg["image_selection"]["mode"] == "unresolved"
    assert git_cfg["prefill"]["image"] == f"{HARBOR}:<不确定（无法拉取 vllm-ascend 远端提交）>"

    # Real compatibility / validation ValueError must NOT be swallowed by remote fallback.
    c2 = _commit_files(main, {".github/vllm-main-verified.commit": f"{'9' * 40}\n"}, "incompatible core")
    incompat_cfg = _pd_config(hosts=hosts)
    with pytest.raises(ValueError, match="vLLM Core"):
        resolve_deployment_images(
            incompat_cfg,
            tmp_path / "dep.pkl",
            workspace=workspace,
            host_prober=lambda _: caches,
            build_iterator=lambda *_: [_make_build(tag, c2, run_id=302)],
            allow_remote_fallback=True,
        )
