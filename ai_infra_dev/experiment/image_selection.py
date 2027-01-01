"""Select compatible vLLM-Ascend nightly images from worktree hard constraints."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tomllib
from typing import Any

# remote_process 将仓库根目录加入 sys.path，兼容 deploy.py 等独立入口调用。
from .remote_process import on_host
from .topology import backend_roles

from ai_infra_dev.common.config import is_internet_access_host
from ai_infra_dev.common.container import container_name
from ai_infra_dev.common.git_repositories import ASCEND
from ai_infra_dev.common.images import HARBOR_IMAGE, SWR_IMAGE
from ai_infra_dev.common.nightly_images import (
    DEFAULT_BRANCH,
    BuildInfoClient,
    NightlyImageBuild,
    iter_nightly_builds,
    normalize_arch,
)
from ai_infra_dev.common.remote import GIT_PROXY_HINT, REPO_ROOT

# 与 vllm_ascend/runtime_prepare.py 保持一致：这些 Python/Torch 绑定文件由顶层 CMake 重建，
# 不属于镜像预编译的 ACLNN 算子源码集合。
TORCH_BINDING_FILES = frozenset({
    "csrc/torch_binding.cpp",
    "csrc/torch_binding_meta.cpp",
    "csrc/aclnn_torch_adapter/op_api_common.h",
    "csrc/mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h",
    "csrc/mla_preprocess/mla_preprocess_torch_adpt.h",
})

_PIN_FILE = ".github/vllm-main-verified.commit"
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_DOCKERFILES = {
    ("a2", "ubuntu"): "Dockerfile",
    ("a2", "openeuler"): "Dockerfile.openEuler",
    ("a3", "ubuntu"): "Dockerfile.a3",
    ("a3", "openeuler"): "Dockerfile.a3.openEuler",
    ("a5", "ubuntu"): "Dockerfile.a5",
    ("a5", "openeuler"): "Dockerfile.a5.openEuler",
    ("310p", "ubuntu"): "Dockerfile.310p",
    ("310p", "openeuler"): "Dockerfile.310p.openEuler",
}
_CANN_FROM_RE = re.compile(
    r"(?m)^FROM\s+\S+/cann:([A-Za-z0-9._-]+?)-(?:910b|950|a3|310p)-"
)
_NIGHTLY_TAG_RE = re.compile(
    r"^nightly-ci-(?P<branch>.+)-(?P<chip>a2|a3|a5|310p)(?:-(?P<os>openeuler|ubuntu))?"
    r"-cann(?P<cann>.+)-(?P<date>\d{8})-(?P<rev>r\d+)$"
)
_HOST_IMAGE_PROBE = (
    "set -e\n"
    "printf '__ARCH__%s\\n' \"$(uname -m)\"\n"
    "docker images --format '{{.Repository}}:{{.Tag}}'\n"
)


@dataclass(frozen=True)
class BuildSignature:
    """Hard-constraint compatibility fingerprint extracted from a vllm-ascend commit."""

    dockerfile_path: str
    dockerfile_blob: str
    cann_version: str | None
    requirements_blob: str
    build_requires: tuple[str, ...]
    vendor_sources: tuple[tuple[str, str], ...]
    vllm_commit: str | None

    def mismatches(self, candidate: BuildSignature) -> list[str]:
        reasons = []
        if self.vendor_sources != candidate.vendor_sources:
            reasons.append("ACLNN 算子源码（csrc/.gitmodules）")
        if self.vllm_commit is not None and self.vllm_commit != candidate.vllm_commit:
            reasons.append(f"vLLM Core（{_PIN_FILE}）")
        if self.dockerfile_blob != candidate.dockerfile_blob:
            reasons.append(self.dockerfile_path)
        if self.requirements_blob != candidate.requirements_blob:
            reasons.append("requirements.txt")
        if self.build_requires != candidate.build_requires:
            reasons.append("pyproject.toml [build-system].requires")
        return reasons


@dataclass(frozen=True)
class HostImageCache:
    """Architecture and locally cached Docker images discovered on one host."""

    host: str
    arch: str
    images: frozenset[str]


@dataclass(frozen=True)
class ImageSelection:
    """Resolved nightly image metadata for audit logs and inspection output."""

    tag: str
    source_commit: str
    obs_run_id: int
    digest: str
    downloads_needed: int
    cached_hosts: tuple[str, ...]
    pull_hosts: tuple[str, ...]
    arch: str
    chip: str
    os_name: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "auto",
            "tag": self.tag,
            "source_commit": self.source_commit,
            "obs_run_id": self.obs_run_id,
            "digest": self.digest,
            "downloads_needed": self.downloads_needed,
            "cached_hosts": list(self.cached_hosts),
            "pull_hosts": list(self.pull_hosts),
            "arch": self.arch,
            "chip": self.chip,
            "os": self.os_name,
            "reason": self.reason,
        }


HostProber = Callable[[Sequence[str]], dict[str, HostImageCache]]
BuildIterator = Callable[[str, str, str], Iterable[NightlyImageBuild]]


def dockerfile_for_variant(chip: str, os_name: str) -> str:
    key = (chip.strip().lower(), os_name.strip().lower())
    path = _DOCKERFILES.get(key)
    if path is None:
        raise ValueError(f"不支持的平台/系统组合：{chip}/{os_name}")
    return path


def _default_workspace() -> Path:
    return REPO_ROOT / ASCEND.path.parent.relative_to("ai-infra-dev")


def _image_url_for_node(node: Mapping[str, Any]) -> str:
    if url := node.get("image_url"):
        return str(url)
    return SWR_IMAGE if is_internet_access_host(node["host"]) else HARBOR_IMAGE


def _group_worktrees(config: Mapping[str, Any], group: str) -> tuple[str | None, str | None]:
    settings = config["groups"][group]
    ascend = settings.get("vllm_ascend_worktree", config.get("vllm_ascend_worktree"))
    core = settings.get("vllm_worktree", config.get("vllm_worktree"))
    return ascend, core


class _GitInspector:
    """Read-only git queries against local vllm-ascend checkouts with automatic fetch."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self._fetched_main = False
        self._unshallowed = False

    def _run(self, *args: str, check: bool = True, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-c", f"safe.directory={self.repo}", "-C", str(self.repo), *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=check,
        )

    def _output(self, *args: str) -> str:
        result = self._run(*args, check=False)
        if result.returncode != 0:
            detail = result.stderr.strip() or f"退出码 {result.returncode}"
            raise ValueError(f"读取本地 Git 失败（git {' '.join(args)}）：{detail}")
        return result.stdout

    def has_commit(self, ref: str) -> bool:
        return self._run("cat-file", "-e", f"{ref}^{{commit}}", check=False).returncode == 0

    def is_shallow(self) -> bool:
        return self._output("rev-parse", "--is-shallow-repository").strip() == "true"

    def _fetch(self, *args: str, description: str) -> None:
        print(f"本地 vllm-ascend {description}，自动从 origin 拉取...", flush=True)
        result = self._run("fetch", "--no-tags", *args, check=False, timeout=180)
        if result.returncode != 0:
            detail = result.stderr.strip() or f"退出码 {result.returncode}"
            raise RuntimeError(
                f"自动拉取 vllm-ascend 失败（git fetch {' '.join(args)}）：{detail}\n{GIT_PROXY_HINT}"
            )

    def ensure_origin_main(self) -> str:
        ref = "refs/remotes/origin/main"
        if not self.has_commit(ref):
            self._fetch("origin", "main", description="缺少 origin/main")
            self._fetched_main = True
        return self._output("rev-parse", "--verify", ref).strip().lower()

    def ensure_commit(self, commit: str) -> bool:
        if self.has_commit(commit):
            return True
        if not self._fetched_main:
            self._fetch("origin", "main", description=f"缺少提交 {commit[:12]}")
            self._fetched_main = True
            if self.has_commit(commit):
                return True
        self._fetch("origin", commit, description=f"缺少提交 {commit[:12]}")
        return self.has_commit(commit)

    def refresh_origin_main(self) -> bool:
        """Fetch latest origin/main at most once per selection pass."""
        if self._fetched_main:
            return False
        self._fetch("origin", "main", description="同步最新 origin/main 以核对算子基线")
        self._fetched_main = True
        return True

    def ensure_merge_base(self, worktree_commit: str) -> str:
        self.ensure_origin_main()
        ref = "refs/remotes/origin/main"
        result = self._run("merge-base", worktree_commit, ref, check=False)
        if result.returncode == 0:
            return result.stdout.strip().lower()
        if not self._fetched_main:
            self._fetch("origin", "main", description="缺少与 origin/main 的共同祖先")
            self._fetched_main = True
            result = self._run("merge-base", worktree_commit, ref, check=False)
            if result.returncode == 0:
                return result.stdout.strip().lower()
        if not self._unshallowed and self.is_shallow():
            self._fetch("--unshallow", "origin", description="仓库为浅克隆，无法计算与 origin/main 的共同祖先")
            self._unshallowed = True
            result = self._run("merge-base", worktree_commit, ref, check=False)
            if result.returncode == 0:
                return result.stdout.strip().lower()
        raise ValueError(
            f"工作树提交 {worktree_commit[:12]} 与 origin/main 没有共同祖先，无法自动判断镜像兼容性；请显式指定 image_tag"
        )

    def vendor_sources(self, commit: str) -> tuple[tuple[str, str], ...]:
        entries = self._output("ls-tree", "-rz", commit, "--", "csrc", ".gitmodules")
        sources = []
        for entry in entries.rstrip("\0").split("\0") if entries else ():
            blob, name = entry.split("\t", 1)
            if name not in TORCH_BINDING_FILES:
                sources.append((name, blob))
        sources.sort()
        return tuple(sources)

    def read_text(self, commit: str, relative_path: str) -> str:
        result = self._run("show", f"{commit}:{relative_path}", check=False)
        if result.returncode != 0:
            raise ValueError(f"提交 {commit[:12]} 缺少文件 {relative_path}")
        return result.stdout

    def blob_sha(self, commit: str, relative_path: str) -> str:
        result = self._run("rev-parse", "--verify", f"{commit}:{relative_path}", check=False)
        if result.returncode != 0:
            raise ValueError(f"提交 {commit[:12]} 缺少文件 {relative_path}")
        return result.stdout.strip().lower()

    def signature(
        self,
        commit: str,
        dockerfile_path: str,
        *,
        require_vllm_commit: bool,
    ) -> BuildSignature:
        dockerfile_text = self.read_text(commit, dockerfile_path)
        dockerfile_blob = self.blob_sha(commit, dockerfile_path)
        cann_match = _CANN_FROM_RE.search(dockerfile_text)
        cann_version = cann_match.group(1) if cann_match else None
        requirements_blob = self.blob_sha(commit, "requirements.txt")
        pyproject = tomllib.loads(self.read_text(commit, "pyproject.toml"))
        raw_requires = (pyproject.get("build-system") or {}).get("requires")
        if not isinstance(raw_requires, list) or not all(isinstance(item, str) for item in raw_requires):
            raise ValueError(f"提交 {commit[:12]} 的 pyproject.toml 缺少有效的 [build-system].requires")
        build_requires = tuple(sorted(raw_requires))
        vendor_sources = self.vendor_sources(commit)
        vllm_commit = None
        if require_vllm_commit:
            pin = self.read_text(commit, _PIN_FILE).strip().lower()
            if not _SHA_RE.fullmatch(pin):
                raise ValueError(f"提交 {commit[:12]} 的 {_PIN_FILE} 不是有效的 40 位 Git SHA：{pin!r}")
            vllm_commit = pin
        return BuildSignature(
            dockerfile_path=dockerfile_path,
            dockerfile_blob=dockerfile_blob,
            cann_version=cann_version,
            requirements_blob=requirements_blob,
            build_requires=build_requires,
            vendor_sources=vendor_sources,
            vllm_commit=vllm_commit,
        )


def _read_worktree_head(worktree: Path, tracked_files: Sequence[str]) -> str:
    if not (worktree / ".git").exists() or worktree.is_symlink():
        raise ValueError(f"未找到本机 vLLM-Ascend 工作树：{worktree}")
    head = subprocess.run(
        ["git", "-c", f"safe.directory={worktree}", "-C", str(worktree), "rev-parse", "--verify", "HEAD"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=False,
    )
    if head.returncode != 0:
        raise ValueError(f"无法读取工作树 {worktree} 的 HEAD：{head.stderr.strip()}")
    dirty = subprocess.run(
        [
            "git", "-c", f"safe.directory={worktree}", "-C", str(worktree),
            "status", "--porcelain", "--untracked-files=no", "--", *tracked_files,
        ],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=False,
    )
    if dirty.returncode == 0 and dirty.stdout.strip():
        changed = ", ".join(line[3:].strip() for line in dirty.stdout.splitlines() if line.strip())
        raise ValueError(f"工作树 {worktree.name} 的镜像依赖相关文件存在未提交改动（{changed}），请先提交或还原")
    return head.stdout.strip().lower()


def _unify_group_requirements(
    config: Mapping[str, Any],
    chip: str,
    os_name: str,
    workspace: Path,
) -> tuple[BuildSignature, _GitInspector, dict[str, tuple[str, str]]]:
    """Validate all groups share one compatible hard-constraint signature."""
    dockerfile_path = dockerfile_for_variant(chip, os_name)
    tracked_files = ("csrc", ".gitmodules", dockerfile_path, "requirements.txt", "pyproject.toml", _PIN_FILE)
    worktree_commits: dict[str, str] = {}
    group_specs: list[tuple[str, str, str, bool]] = []
    for group in config["groups"]:
        ascend_wt, core_wt = _group_worktrees(config, group)
        if ascend_wt is None:
            raise ValueError(
                f"部署组 {group} 未指定 vllm_ascend_worktree：请通过 --worktree 指定工作树"
                "（若要使用镜像内置 vLLM-Ascend，必须显式指定 image_tag）"
            )
        if ascend_wt not in worktree_commits:
            worktree_commits[ascend_wt] = _read_worktree_head(workspace / ascend_wt, tracked_files)
        group_specs.append((group, ascend_wt, worktree_commits[ascend_wt], core_wt is None))

    # 所有 worktree 共享同一 Git 对象库；优先挂在首个工作树上执行只读查询与 fetch。
    inspector = _GitInspector(workspace / group_specs[0][1])
    checked_worktrees: set[str] = set()
    signatures: list[tuple[str, str, BuildSignature]] = []
    for group, ascend_wt, commit, require_vllm in group_specs:
        if ascend_wt not in checked_worktrees:
            merge_base = inspector.ensure_merge_base(commit)
            if inspector.vendor_sources(commit) != inspector.vendor_sources(merge_base):
                if inspector.refresh_origin_main():
                    merge_base = inspector.ensure_merge_base(commit)
            if inspector.vendor_sources(commit) != inspector.vendor_sources(merge_base):
                raise ValueError(
                    f"工作树 {ascend_wt} 相对 origin/main 修改了自定义算子（csrc 或 .gitmodules），"
                    "暂未考虑该场景的自动镜像选择，请显式指定 image_tag"
                )
            checked_worktrees.add(ascend_wt)
        sig = inspector.signature(commit, dockerfile_path, require_vllm_commit=require_vllm)
        signatures.append((group, ascend_wt, sig))

    first_group, first_wt, unified = signatures[0]
    for group, wt, sig in signatures[1:]:
        conflicts = []
        if unified.vendor_sources != sig.vendor_sources:
            conflicts.append("ACLNN 算子源码（csrc/.gitmodules）")
        if unified.dockerfile_blob != sig.dockerfile_blob:
            conflicts.append(dockerfile_path)
        if unified.requirements_blob != sig.requirements_blob:
            conflicts.append("requirements.txt")
        if unified.build_requires != sig.build_requires:
            conflicts.append("pyproject.toml [build-system].requires")
        if unified.vllm_commit is not None and sig.vllm_commit is not None and unified.vllm_commit != sig.vllm_commit:
            conflicts.append(
                f"vLLM Core（{first_group}={unified.vllm_commit[:12]} vs {group}={sig.vllm_commit[:12]}）"
            )
        if conflicts:
            raise ValueError(
                f"多部署组强制共用同一镜像，但组 {first_group}（{first_wt}）与组 {group}（{wt}）不兼容："
                + "、".join(conflicts)
            )
        if unified.vllm_commit is None and sig.vllm_commit is not None:
            unified = BuildSignature(
                dockerfile_path=unified.dockerfile_path,
                dockerfile_blob=unified.dockerfile_blob,
                cann_version=unified.cann_version,
                requirements_blob=unified.requirements_blob,
                build_requires=unified.build_requires,
                vendor_sources=unified.vendor_sources,
                vllm_commit=sig.vllm_commit,
            )

    group_commits = {group: (wt, commit) for group, wt, commit, _ in group_specs}
    return unified, inspector, group_commits


def _probe_one_host(host: str) -> HostImageCache:
    command = on_host(host, "bash", "-c", _HOST_IMAGE_PROBE)
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"查询远程宿主机 {host} 已有镜像超时") from error
    if result.returncode != 0:
        detail = result.stderr.strip() or f"退出码 {result.returncode}"
        raise RuntimeError(f"查询远程宿主机 {host} 已有镜像失败：{detail}")
    arch = None
    images = set()
    for line in result.stdout.splitlines():
        if line.startswith("__ARCH__"):
            arch = normalize_arch(line.removeprefix("__ARCH__"))
        elif line and "<none>" not in line:
            images.add(line.strip())
    if arch is None:
        raise RuntimeError(f"远程宿主机 {host} 未返回 CPU 架构信息")
    return HostImageCache(host=host, arch=arch, images=frozenset(images))


def probe_remote_hosts(hosts: Sequence[str]) -> dict[str, HostImageCache]:
    unique = list(dict.fromkeys(hosts))
    if not unique:
        return {}
    if len(unique) == 1:
        cache = _probe_one_host(unique[0])
        return {cache.host: cache}
    with ThreadPoolExecutor(max_workers=len(unique)) as executor:
        caches = list(executor.map(_probe_one_host, unique))
    return {cache.host: cache for cache in caches}


def _candidate_cached_tags(
    host_caches: Mapping[str, HostImageCache],
    role_urls: Mapping[str, tuple[str, str]],
    chip: str,
    os_name: str,
    cann_version: str | None,
) -> dict[str, set[str]]:
    """Map cached nightly tags that could possibly satisfy the variant/CANN to hosts holding them."""
    host_by_url: dict[str, set[str]] = {}
    for host, url in role_urls.values():
        host_by_url.setdefault(host, set()).add(url)

    cached: dict[str, set[str]] = {}
    for host, cache in host_caches.items():
        prefixes = tuple(f"{url}:" for url in host_by_url.get(host, ()))
        for image in cache.images:
            for prefix in prefixes:
                if not image.startswith(prefix):
                    continue
                tag = image.removeprefix(prefix)
                match = _NIGHTLY_TAG_RE.fullmatch(tag)
                if match is not None:
                    tag_os = match.group("os") or "ubuntu"
                    if match.group("chip") != chip or tag_os != os_name:
                        continue
                    if cann_version is not None and match.group("cann") != cann_version:
                        continue
                cached.setdefault(tag, set()).add(host)
    return cached


def _select_compatible_nightly(
    required: BuildSignature,
    inspector: _GitInspector,
    chip: str,
    os_name: str,
    role_urls: Mapping[str, tuple[str, str]],
    host_caches: Mapping[str, HostImageCache],
    *,
    branch: str = DEFAULT_BRANCH,
    build_iterator: BuildIterator | None = None,
) -> ImageSelection:
    unique_hosts = list(dict.fromkeys(host for host, _ in role_urls.values()))
    url_by_host = {host: url for host, url in role_urls.values()}
    arches = {host_caches[host].arch for host in unique_hosts}
    if len(arches) != 1:
        detail = ", ".join(f"{host}={host_caches[host].arch}" for host in unique_hosts)
        raise ValueError(f"部署节点的 CPU 架构不一致，无法共用同一镜像构建：{detail}")
    arch = next(iter(arches))

    cached_by_tag = _candidate_cached_tags(host_caches, role_urls, chip, os_name, required.cann_version)
    seen_tags: set[str] = set()
    commit_mismatches: dict[str, list[str]] = {}
    latest_diag: tuple[str, str, list[str]] | None = None
    best: tuple[int, NightlyImageBuild, str, tuple[str, ...], tuple[str, ...]] | None = None

    iterator = (
        build_iterator(chip, os_name, branch)
        if build_iterator is not None
        else iter_nightly_builds(chip, os_name, branch=branch, client=BuildInfoClient())
    )

    for build in iterator:
        seen_tags.add(build.tag)
        if build.source_commits is None:
            continue
        image_commit = build.source_commits.for_arch(arch)
        if image_commit not in commit_mismatches:
            if not inspector.ensure_commit(image_commit):
                commit_mismatches[image_commit] = [f"本地无法获取镜像提交 {image_commit[:12]}"]
            else:
                try:
                    candidate_sig = inspector.signature(
                        image_commit,
                        required.dockerfile_path,
                        require_vllm_commit=required.vllm_commit is not None,
                    )
                    commit_mismatches[image_commit] = required.mismatches(candidate_sig)
                except ValueError as error:
                    commit_mismatches[image_commit] = [str(error)]
        mismatches = commit_mismatches[image_commit]
        if latest_diag is None:
            latest_diag = (build.tag, image_commit, mismatches)

        if not mismatches:
            cached_hosts = tuple(
                host
                for host in unique_hosts
                if f"{url_by_host[host]}:{build.tag}" in host_caches[host].images
            )
            pull_hosts = tuple(host for host in unique_hosts if host not in cached_hosts)
            downloads = len(pull_hosts)
            if best is None or downloads < best[0]:
                best = (downloads, build, image_commit, cached_hosts, pull_hosts)

        if best is not None:
            remaining_cached = [
                len(unique_hosts) - len(holders)
                for tag, holders in cached_by_tag.items()
                if tag not in seen_tags
            ]
            min_possible = min(remaining_cached, default=len(unique_hosts))
            if best[0] <= min_possible:
                break

    if best is None:
        details = [f"OBS 分支 {branch}（{chip}/{os_name}）中未找到满足全部硬约束的 nightly 镜像"]
        if required.vllm_commit is not None:
            details.append(f"  要求 vLLM Core：{required.vllm_commit}")
        if required.cann_version is not None:
            details.append(f"  要求 CANN：{required.cann_version}")
        if latest_diag is not None:
            tag, commit, reasons = latest_diag
            details.append(f"  最新镜像 {tag}（{commit[:12]}）不满足：{'、'.join(reasons)}")
        details.append("如需使用非 nightly 或历史镜像，请在清单中显式指定 image_tag。")
        raise ValueError("\n".join(details))

    downloads, chosen, image_commit, cached_hosts, pull_hosts = best
    if downloads == 0:
        reason = "全部目标宿主机已缓存（0 次下载，兼容中最新）"
    elif cached_hosts:
        reason = f"宿主机已有 {len(cached_hosts)}/{len(unique_hosts)}（仅需下载 {downloads} 台，兼容中最新）"
    else:
        reason = "宿主机均无兼容缓存，选择最新兼容 nightly"
    return ImageSelection(
        tag=chosen.tag,
        source_commit=image_commit,
        obs_run_id=chosen.run_id,
        digest=chosen.digest,
        downloads_needed=downloads,
        cached_hosts=cached_hosts,
        pull_hosts=pull_hosts,
        arch=arch,
        chip=chip,
        os_name=os_name,
        reason=reason,
    )


def _probe_hosts(
    hosts: Sequence[str],
    *,
    host_prober: HostProber | None = None,
    allow_remote_fallback: bool = False,
) -> tuple[dict[str, HostImageCache], dict[str, str]]:
    unique = list(dict.fromkeys(hosts))
    if not unique:
        return {}, {}
    if not allow_remote_fallback:
        return (host_prober or probe_remote_hosts)(hosts), {}
    if host_prober is not None:
        try:
            return host_prober(hosts), {}
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            detail = " ".join(str(error).split())
            return {}, {host: detail for host in unique}

    def try_probe(host: str) -> tuple[str, HostImageCache | None, str | None]:
        try:
            return host, _probe_one_host(host), None
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            return host, None, " ".join(str(error).split())

    if len(unique) == 1:
        results = [try_probe(unique[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(unique)) as executor:
            results = list(executor.map(try_probe, unique))
    caches: dict[str, HostImageCache] = {}
    unreachable: dict[str, str] = {}
    for host, cache, error in results:
        if cache is not None:
            caches[host] = cache
        else:
            unreachable[host] = error or f"无法连接远程宿主机 {host}"
    return caches, unreachable


def _apply_unresolved_image_fallback(
    config: dict[str, Any],
    roles: tuple[str, ...],
    role_urls: Mapping[str, tuple[str, str]],
    *,
    chip: str,
    os_name: str,
    reason: str,
    detail: str,
    hosts_checked: bool = False,
    arch: str | dict[str, str] | None = None,
    unreachable_hosts: Mapping[str, str] | None = None,
) -> None:
    clean_reason = " ".join(reason.split())
    for role in roles:
        node = config[role]
        url = role_urls[role][1]
        node.pop("image_url", None)
        node["image"] = f"{url}:<不确定（{clean_reason}）>"
        node["container"] = "<不确定（镜像未确定，无法计算容器名）>"
    selection: dict[str, Any] = {
        "mode": "unresolved",
        "reason": clean_reason,
        "detail": " ".join(detail.split()),
        "chip": chip,
        "os": os_name,
        "hosts_checked": hosts_checked,
    }
    if arch is not None:
        selection["arch"] = arch
    if unreachable_hosts:
        selection["unreachable_hosts"] = dict(unreachable_hosts)
    config["image_selection"] = selection


def _unresolved_arch(
    unique_hosts: Sequence[str],
    host_caches: Mapping[str, HostImageCache],
    unreachable: Mapping[str, str],
) -> str | dict[str, str] | None:
    if not host_caches:
        return None
    if not unreachable:
        arches = {cache.arch for cache in host_caches.values()}
        return next(iter(arches)) if len(arches) == 1 else None
    return {
        host: (host_caches[host].arch if host in host_caches else "<不确定（无法连接远程宿主机）>")
        for host in unique_hosts
    }


def _remote_failure_reason(error: Exception) -> str:
    text = str(error)
    if "build-info" in text:
        return "无法查询 OBS build-info"
    if "git fetch" in text or "自动拉取 vllm-ascend 失败" in text:
        return "无法拉取 vllm-ascend 远端提交"
    return "远端镜像元数据查询失败"


def resolve_deployment_images(
    config: dict[str, Any],
    manifest: Path,
    *,
    workspace: Path | None = None,
    host_prober: HostProber | None = None,
    build_iterator: BuildIterator | None = None,
    allow_remote_fallback: bool = False,
) -> None:
    """Resolve `node['image']` and auto-computed `node['container']` for every backend role."""
    roles = backend_roles(config)
    default_tag = config.pop("image_tag", None)
    chip = config.get("npu_platform")
    os_name = config.get("image_os") or "openeuler"

    explicit_tags: dict[str, str | None] = {}
    for role in roles:
        explicit_tags[role] = config[role].pop("image_tag", None) or default_tag

    has_explicit = [role for role, tag in explicit_tags.items() if tag is not None]
    if has_explicit and len(has_explicit) != len(roles):
        missing = ", ".join(role for role, tag in explicit_tags.items() if tag is None)
        raise ValueError(f"{manifest}：部分节点显式指定了 image_tag，但 {missing} 未指定；请统一显式指定或全部留空自动选择")

    if has_explicit:
        for role in roles:
            node = config[role]
            url = _image_url_for_node(node)
            node.pop("image_url", None)
            node["image"] = f"{url}:{explicit_tags[role]}"
            node["container"] = container_name(
                node["image"],
                bindfs=True,
                home=node.get("bindfs_home"),
            )
        config["image_selection"] = {"mode": "explicit"}
        return

    if not chip:
        raise ValueError(f"{manifest}：未显式指定 image_tag，自动选镜像需要在清单中声明 npu_platform（a2、a3 或 a5）")

    role_urls = {role: (config[role]["host"], _image_url_for_node(config[role])) for role in roles}
    hosts = [host for host, _ in role_urls.values()]
    unique_hosts = list(dict.fromkeys(hosts))

    try:
        required, inspector, _ = _unify_group_requirements(
            config,
            chip,
            os_name,
            workspace or _default_workspace(),
        )
    except (RuntimeError, OSError) as error:
        if not allow_remote_fallback:
            raise
        reason = _remote_failure_reason(error)
        print(f"警告：{reason}，自动镜像选择已回退为离线预览。", flush=True)
        _apply_unresolved_image_fallback(
            config,
            roles,
            role_urls,
            chip=chip,
            os_name=os_name,
            reason=reason,
            detail=str(error),
        )
        return

    host_caches, unreachable = _probe_hosts(
        hosts,
        host_prober=host_prober,
        allow_remote_fallback=allow_remote_fallback,
    )
    if unreachable:
        failed = "、".join(unreachable)
        reason = f"无法连接远程宿主机 {failed}"
        detail = f"无法连接远程宿主机 {failed}，无法查询 CPU 架构与已有镜像缓存"
        print(f"警告：{detail}，自动镜像选择已回退为离线预览。", flush=True)
        _apply_unresolved_image_fallback(
            config,
            roles,
            role_urls,
            chip=chip,
            os_name=os_name,
            reason=reason,
            detail=detail,
            hosts_checked=False,
            arch=_unresolved_arch(unique_hosts, host_caches, unreachable),
            unreachable_hosts=unreachable,
        )
        return

    try:
        selection = _select_compatible_nightly(
            required,
            inspector,
            chip,
            os_name,
            role_urls,
            host_caches,
            build_iterator=build_iterator,
        )
    except (RuntimeError, OSError) as error:
        if not allow_remote_fallback:
            raise
        reason = _remote_failure_reason(error)
        print(f"警告：{reason}，自动镜像选择已回退为离线预览。", flush=True)
        _apply_unresolved_image_fallback(
            config,
            roles,
            role_urls,
            chip=chip,
            os_name=os_name,
            reason=reason,
            detail=str(error),
            hosts_checked=True,
            arch=_unresolved_arch(unique_hosts, host_caches, {}),
        )
        return

    for role in roles:
        node = config[role]
        url = role_urls[role][1]
        node.pop("image_url", None)
        node["image"] = f"{url}:{selection.tag}"
        node["container"] = container_name(
            node["image"],
            bindfs=True,
            home=node.get("bindfs_home"),
        )
    config["image_selection"] = selection.to_dict()
