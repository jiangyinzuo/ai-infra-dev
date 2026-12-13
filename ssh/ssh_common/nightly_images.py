"""查询 vLLM-Ascend 官方 OBS build-info，获取最新日构建镜像及其源码 Git Commit。"""

from __future__ import annotations

from dataclasses import dataclass
from http.client import IncompleteRead
import json
import os
import re
from socket import timeout as SocketTimeout
from ssl import SSLEOFError
from time import sleep
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from .config import is_internet_access_host
from .images import HARBOR_IMAGE, SWR_IMAGE

DEFAULT_BRANCH = "main"
OBS_BUILD_INFO_BASE_URL = (
    "https://vllm-ascend.obs.cn-north-4.myhuaweicloud.com/ci/build-info"
)
NIGHTLY_VARIANTS: Tuple[Tuple[str, str], ...] = tuple(
    (chip, os_name)
    for chip in ("a2", "a3", "a5", "310p")
    for os_name in ("ubuntu", "openeuler")
)

_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-fA-F]{64}$")
_ARCH_ALIASES = {
    "arm64": "arm64",
    "aarch64": "arm64",
    "amd64": "amd64",
    "x86_64": "amd64",
    "x64": "amd64",
}


def normalize_arch(arch: str) -> str:
    """将架构名称归一化为 arm64 或 amd64。"""
    normalized = _ARCH_ALIASES.get(arch.strip().lower())
    if normalized is None:
        raise ValueError(f"不支持的架构：{arch}（支持 arm64/aarch64、amd64/x86_64）")
    return normalized


def harbor_image(swr_image: str) -> str:
    """将 SWR atlas_inference 镜像地址转换为内网 Harbor 镜像地址。"""
    return swr_image.replace(SWR_IMAGE, HARBOR_IMAGE, 1)


def image_for_host(swr_image: str, host: str) -> str:
    """根据主机网络类型选择 SWR 或 Harbor 镜像地址。"""
    if is_internet_access_host(host):
        return swr_image
    return harbor_image(swr_image)


@dataclass(frozen=True)
class ArchCommits:
    """双架构构建各自对应的 vllm-ascend Git Commit SHA。"""

    arm64: str
    amd64: str

    def for_arch(self, arch: str) -> str:
        name = normalize_arch(arch)
        return self.arm64 if name == "arm64" else self.amd64

    @property
    def unique_commit(self) -> Optional[str]:
        return self.arm64 if self.arm64 == self.amd64 else None

    def format_summary(self) -> str:
        if self.unique_commit is not None:
            return self.unique_commit
        return f"arm64={self.arm64} amd64={self.amd64}"

    def to_dict(self) -> Dict[str, str]:
        return {"arm64": self.arm64, "amd64": self.amd64}


@dataclass(frozen=True)
class NightlyImageBuild:
    """单个 (chip, os) 变体的日构建镜像与对应源码提交信息。

    注意：nightly 镜像里的 `/vllm-workspace/vllm-ascend` 来自 base 阶段的
    `COPY . /vllm-workspace/vllm-ascend/`，因此 `source_commits`（base 阶段）
    才是镜像内实际的 vllm-ascend 源码提交；`nightly_commits` 为第二阶段
    Dockerfile.nightly.* checkout 时的提交，构建期间若主干更新两者可能不同。
    """

    chip: str
    os_name: str
    branch: str
    tag: str
    swr_image: str
    harbor_image: str
    digest: str
    run_id: int
    source_commits: Optional[ArchCommits]
    nightly_commits: ArchCommits
    base_tag: Optional[str] = None
    base_digest: Optional[str] = None
    base_run_id: Optional[int] = None

    @property
    def variant(self) -> Tuple[str, str]:
        return (self.chip, self.os_name)

    def commit(self, arch: Optional[str] = None) -> str:
        """返回镜像内 vllm-ascend 源码的 Git Commit SHA。

        指定 arch（支持 arm64/aarch64/amd64/x86_64）时返回该架构的 commit；
        未指定 arch 时要求双架构 commit 一致，否则抛出 ValueError 提示调用方指定架构。
        """
        if self.source_commits is None:
            raise RuntimeError(
                f"镜像 {self.tag} 缺少对应的 base 构建记录，无法确定镜像内 vllm-ascend 源码 commit"
            )
        if arch is not None:
            return self.source_commits.for_arch(arch)
        unique = self.source_commits.unique_commit
        if unique is not None:
            return unique
        raise ValueError(
            f"镜像 {self.tag} 的双架构源码 commit 不一致（{self.source_commits.format_summary()}），请指定 arch 参数"
        )

    def image_for_host(self, host: str) -> str:
        return image_for_host(self.swr_image, host)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chip": self.chip,
            "os": self.os_name,
            "branch": self.branch,
            "tag": self.tag,
            "swr_image": self.swr_image,
            "harbor_image": self.harbor_image,
            "digest": self.digest,
            "run_id": self.run_id,
            "commit": (
                self.source_commits.unique_commit
                if self.source_commits is not None
                else None
            ),
            "source_commits": (
                self.source_commits.to_dict()
                if self.source_commits is not None
                else None
            ),
            "nightly_commits": self.nightly_commits.to_dict(),
            "base_tag": self.base_tag,
            "base_digest": self.base_digest,
            "base_run_id": self.base_run_id,
        }


def _can_bypass_proxy() -> bool:
    has_proxy = any(
        os.environ.get(name)
        for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
    )
    if not has_proxy:
        return False
    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy", "")
    return not any(host.strip() == "*" for host in no_proxy.split(","))


def _validate_branch(branch: str) -> str:
    if (
        not isinstance(branch, str)
        or not branch
        or branch.startswith("/")
        or ".." in branch
        or any(char.isspace() for char in branch)
    ):
        raise ValueError(f"无效的分支名：{branch!r}")
    return branch


def _validate_detail_path(path: Any) -> str:
    if not isinstance(path, str) or not path or path.startswith("/"):
        raise ValueError(f"无效的 build-info 路径：{path!r}")
    parsed = urlsplit(path)
    if parsed.scheme or parsed.netloc or ".." in parsed.path.split("/"):
        raise ValueError(f"非法的 build-info 相对路径：{path!r}")
    return path


def _parse_commits(raw: Any, context: str) -> ArchCommits:
    if not isinstance(raw, dict):
        raise ValueError(f"{context} 缺少 commits 字典")
    parsed: Dict[str, str] = {}
    for arch in ("arm64", "amd64"):
        value = raw.get(arch)
        if not isinstance(value, str) or not _COMMIT_RE.fullmatch(value):
            raise ValueError(f"{context} 的 {arch} commit 无效：{value!r}")
        parsed[arch] = value.lower()
    return ArchCommits(arm64=parsed["arm64"], amd64=parsed["amd64"])


def _parse_image_record(raw: Any, kind: str) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"build-info 中的 {kind} 镜像记录不是对象")
    hardware = raw.get("hardware")
    os_name = raw.get("os")
    tag = raw.get("tag")
    digest = raw.get("digest")
    repositories = raw.get("repositories")
    if not isinstance(hardware, str) or not hardware:
        raise ValueError(f"{kind} 镜像记录缺少 hardware")
    if not isinstance(os_name, str) or not os_name:
        raise ValueError(f"{kind} 镜像记录缺少 os")
    if not isinstance(tag, str) or not tag:
        raise ValueError(f"{kind} 镜像记录缺少 tag")
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        raise ValueError(f"{kind} 镜像 {tag} 的 digest 无效：{digest!r}")
    if not isinstance(repositories, list) or not all(
        isinstance(repo, str) and repo for repo in repositories
    ):
        raise ValueError(f"{kind} 镜像 {tag} 缺少 repositories")
    commits = _parse_commits(raw.get("commits"), f"{kind} 镜像 {tag}")
    return {
        "variant": (hardware.lower(), os_name.lower()),
        "tag": tag,
        "digest": digest.lower(),
        "repositories": tuple(repositories),
        "commits": commits,
    }


def _extract_images(build_info: Dict[str, Any], kind: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    section = build_info.get(kind)
    if section is None:
        return {}
    if not isinstance(section, dict) or not isinstance(section.get("images"), list):
        raise ValueError(f"build-info 中 {kind}.images 格式无效")
    records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in section["images"]:
        record = _parse_image_record(item, kind)
        if kind == "nightly" and SWR_IMAGE not in record["repositories"]:
            continue
        records[record["variant"]] = record
    return records


def _extract_run_id(build_info: Dict[str, Any]) -> int:
    run_id = build_info.get("run_id")
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id < 1:
        raise ValueError(f"build-info 中的 run_id 无效：{run_id!r}")
    return run_id


class BuildInfoClient:
    """从官方公开 OBS 读取 vLLM-Ascend build-info 元数据。"""

    def __init__(
        self,
        base_url: str = OBS_BUILD_INFO_BASE_URL,
        *,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._direct = False
        self._direct_opener = build_opener(ProxyHandler({}))

    def _open(self, request: Request, *, direct: bool):
        if direct:
            return self._direct_opener.open(request, timeout=self.timeout)
        return urlopen(request, timeout=self.timeout)

    def fetch_json(self, relative_path: str) -> Dict[str, Any]:
        path = _validate_detail_path(relative_path)
        url = f"{self.base_url}/{path}"
        request = Request(url, headers={"Accept": "application/json"})
        direct = self._direct
        retry_delays = iter((0.5, 1.0))
        while True:
            try:
                with self._open(request, direct=direct) as response:
                    payload = json.load(response)
            except HTTPError as exc:
                raise RuntimeError(
                    f"读取 build-info 失败（HTTP {exc.code}）：{url}"
                ) from exc
            except (OSError, IncompleteRead) as exc:
                if not direct and _can_bypass_proxy():
                    direct = True
                    continue
                reason = exc.reason if isinstance(exc, URLError) else exc
                if isinstance(
                    reason, (ConnectionError, TimeoutError, SocketTimeout, SSLEOFError, IncompleteRead)
                ):
                    delay = next(retry_delays, None)
                    if delay is not None:
                        sleep(delay)
                        continue
                raise RuntimeError(f"请求 build-info 失败（{url}）：{exc}") from exc
            except ValueError as exc:
                raise RuntimeError(f"解析 build-info JSON 失败（{url}）：{exc}") from exc

            if direct:
                self._direct = True
            if not isinstance(payload, dict):
                raise RuntimeError(f"build-info 响应不是 JSON 对象：{url}")
            return payload

    def fetch_branch_index(self, branch: str = DEFAULT_BRANCH) -> Dict[str, Any]:
        branch_slug = _validate_branch(branch).replace("/", "-")
        return self.fetch_json(f"index_{branch_slug}.json")

    def iter_branch_builds(
        self, branch: str = DEFAULT_BRANCH
    ) -> Iterator[Dict[str, Any]]:
        """按 order 从新到旧惰性迭代指定分支的 build-info 记录。"""
        index = self.fetch_branch_index(branch)
        info_urls = index.get("info_urls")
        if not isinstance(info_urls, dict):
            raise RuntimeError(f"分支 {branch} 的 build-info 索引缺少 info_urls")
        ordered = []
        for order, detail_path in info_urls.items():
            if not isinstance(order, str) or not order.isdecimal() or int(order) < 1:
                raise RuntimeError(f"分支 {branch} 的索引 order 无效：{order!r}")
            ordered.append((int(order), _validate_detail_path(detail_path)))
        ordered.sort(key=lambda item: item[0], reverse=True)
        for _, detail_path in ordered:
            yield self.fetch_json(detail_path)


def _normalize_variants(
    variants: Sequence[Tuple[str, str]],
) -> Tuple[Tuple[str, str], ...]:
    normalized = tuple((chip.strip().lower(), os_name.strip().lower()) for chip, os_name in variants)
    if not normalized:
        raise ValueError("variants 不能为空")
    for chip, os_name in normalized:
        if not chip or not os_name:
            raise ValueError(f"无效的镜像变体：{(chip, os_name)!r}")
    return normalized


def _assemble_build(
    branch: str,
    nightly_run_id: int,
    nightly_record: Dict[str, Any],
    base_entry: Optional[Tuple[int, Dict[str, Any]]],
) -> NightlyImageBuild:
    chip, os_name = nightly_record["variant"]
    tag = nightly_record["tag"]
    swr = f"{SWR_IMAGE}:{tag}"
    return NightlyImageBuild(
        chip=chip,
        os_name=os_name,
        branch=branch,
        tag=tag,
        swr_image=swr,
        harbor_image=harbor_image(swr),
        digest=nightly_record["digest"],
        run_id=nightly_run_id,
        source_commits=base_entry[1]["commits"] if base_entry is not None else None,
        nightly_commits=nightly_record["commits"],
        base_tag=base_entry[1]["tag"] if base_entry is not None else None,
        base_digest=base_entry[1]["digest"] if base_entry is not None else None,
        base_run_id=base_entry[0] if base_entry is not None else None,
    )


def latest_nightly_builds(
    variants: Sequence[Tuple[str, str]] = NIGHTLY_VARIANTS,
    *,
    branch: str = DEFAULT_BRANCH,
    client: Optional[BuildInfoClient] = None,
) -> Dict[Tuple[str, str], NightlyImageBuild]:
    """查询各 (chip, os) 变体最新已发布的日构建镜像与对应源码提交。"""
    normalized = _normalize_variants(variants)
    requested = set(normalized)
    fetcher = client or BuildInfoClient()

    nightly_hits: Dict[Tuple[str, str], Tuple[int, Dict[str, Any]]] = {}
    base_hits: Dict[Tuple[str, str], Tuple[int, Dict[str, Any]]] = {}

    for build_info in fetcher.iter_branch_builds(branch):
        run_id = _extract_run_id(build_info)
        nightly_records = _extract_images(build_info, "nightly")
        base_records = _extract_images(build_info, "base")

        for variant in requested:
            if variant not in nightly_hits and variant in nightly_records:
                nightly_hits[variant] = (run_id, nightly_records[variant])
            # 仅在找到该变体的 nightly 之后（同一次或更早的 build-info）才匹配 base，
            # 避免把晚于该 nightly 发布的独立 base 构建误关联到旧 nightly 上。
            if (
                variant in nightly_hits
                and variant not in base_hits
                and variant in base_records
            ):
                base_hits[variant] = (run_id, base_records[variant])

        if len(nightly_hits) == len(requested) and len(base_hits) == len(requested):
            break

    missing = [
        f"{chip}/{os_name}"
        for chip, os_name in normalized
        if (chip, os_name) not in nightly_hits
    ]
    if missing:
        raise RuntimeError(
            f"OBS build-info 缺少分支 {branch} 的已发布日构建镜像（{', '.join(missing)}）"
        )

    return {
        variant: _assemble_build(
            branch,
            nightly_hits[variant][0],
            nightly_hits[variant][1],
            base_hits.get(variant),
        )
        for variant in normalized
    }


def iter_nightly_builds(
    chip: str,
    os_name: str = "openeuler",
    *,
    branch: str = DEFAULT_BRANCH,
    client: Optional[BuildInfoClient] = None,
) -> Iterator[NightlyImageBuild]:
    """按构建顺序从新到旧惰性迭代单个 (chip, os) 变体的日构建镜像及其对应 base 信息。"""
    variant = (chip.strip().lower(), os_name.strip().lower())
    if not variant[0] or not variant[1]:
        raise ValueError(f"无效的镜像变体：{variant!r}")
    fetcher = client or BuildInfoClient()
    pending: List[Tuple[int, Dict[str, Any]]] = []

    for build_info in fetcher.iter_branch_builds(branch):
        run_id = _extract_run_id(build_info)
        nightly_records = _extract_images(build_info, "nightly")
        base_records = _extract_images(build_info, "base")

        if variant in nightly_records:
            pending.append((run_id, nightly_records[variant]))
        if variant in base_records and pending:
            base_entry = (run_id, base_records[variant])
            for nightly_run_id, nightly_record in pending:
                yield _assemble_build(branch, nightly_run_id, nightly_record, base_entry)
            pending.clear()

    for nightly_run_id, nightly_record in pending:
        yield _assemble_build(branch, nightly_run_id, nightly_record, None)


def latest_nightly_build(
    chip: str,
    os_name: str = "openeuler",
    *,
    branch: str = DEFAULT_BRANCH,
    client: Optional[BuildInfoClient] = None,
) -> NightlyImageBuild:
    """查询单个 (chip, os) 变体最新日构建镜像及其源码提交。"""
    variant = (chip.strip().lower(), os_name.strip().lower())
    return latest_nightly_builds((variant,), branch=branch, client=client)[variant]


def latest_nightly_commits(
    variants: Sequence[Tuple[str, str]] = NIGHTLY_VARIANTS,
    *,
    branch: str = DEFAULT_BRANCH,
    client: Optional[BuildInfoClient] = None,
) -> Dict[Tuple[str, str], ArchCommits]:
    """批量查询最新日构建镜像内 vllm-ascend 源码对应的双架构 Git Commit。"""
    builds = latest_nightly_builds(variants, branch=branch, client=client)
    commits: Dict[Tuple[str, str], ArchCommits] = {}
    for variant, build in builds.items():
        if build.source_commits is None:
            raise RuntimeError(
                f"镜像 {build.tag} 缺少对应的 base 构建记录，无法确定镜像内 vllm-ascend 源码 commit"
            )
        commits[variant] = build.source_commits
    return commits


def latest_nightly_commit(
    chip: str,
    os_name: str = "openeuler",
    *,
    arch: Optional[str] = None,
    branch: str = DEFAULT_BRANCH,
    client: Optional[BuildInfoClient] = None,
) -> str:
    """查询最新日构建镜像基于哪个 vllm-ascend Git Commit 构建。"""
    build = latest_nightly_build(chip, os_name, branch=branch, client=client)
    return build.commit(arch=arch)


def _strip_tag(tag_or_image: str) -> str:
    value = tag_or_image.strip()
    if not value:
        raise ValueError("镜像或 tag 不能为空")
    if ":" in value:
        _, tag = value.rsplit(":", 1)
        if not tag or "/" in tag:
            raise ValueError(f"无法从镜像引用提取 tag：{tag_or_image!r}")
        return tag
    return value


def nightly_build_for_tag(
    tag_or_image: str,
    *,
    branch: str = DEFAULT_BRANCH,
    client: Optional[BuildInfoClient] = None,
) -> NightlyImageBuild:
    """根据指定的 nightly 镜像 tag（或完整镜像地址）反查其构建信息与源码提交。"""
    target_tag = _strip_tag(tag_or_image)
    fetcher = client or BuildInfoClient()

    nightly_hit: Optional[Tuple[int, Dict[str, Any]]] = None
    base_hit: Optional[Tuple[int, Dict[str, Any]]] = None

    for build_info in fetcher.iter_branch_builds(branch):
        run_id = _extract_run_id(build_info)
        if nightly_hit is None:
            nightly_records = _extract_images(build_info, "nightly")
            for record in nightly_records.values():
                if record["tag"] == target_tag:
                    nightly_hit = (run_id, record)
                    break
        if nightly_hit is not None:
            base_records = _extract_images(build_info, "base")
            variant = nightly_hit[1]["variant"]
            if variant in base_records:
                base_hit = (run_id, base_records[variant])
                break

    if nightly_hit is None:
        raise RuntimeError(
            f"OBS build-info（分支 {branch}）中未找到镜像 tag：{target_tag}"
        )
    return _assemble_build(branch, nightly_hit[0], nightly_hit[1], base_hit)
