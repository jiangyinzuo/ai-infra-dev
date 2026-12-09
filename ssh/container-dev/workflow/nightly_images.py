"""从 GitHub Actions 的 manifest 日志查询 vLLM Ascend 日构建镜像。"""

import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from urllib.parse import urlencode

from ssh_common.config import is_internet_access_host
from ssh_common.images import HARBOR_IMAGE, SWR_IMAGE

_ACTIONS = "repos/vllm-project/vllm-ascend/actions"
_WORKFLOW = "schedule_nightly_image_build_with_base.yaml"
_VARIANTS = tuple(
    (chip, os_name)
    for chip in ("a2", "a3", "a5", "310p")
    for os_name in ("ubuntu", "openeuler")
)
_MERGE_JOB = re.compile(
    r"Build nightly-(a2|a3|a5|310p) \((ubuntu|openeuler)\) / .*Merge multi-arch nightly-\1"
)
_PROXY_CONNECTION_ERROR = re.compile(
    r"connection reset by peer|connection refused|i/o timeout|"
    r"tls handshake timeout|proxyconnect tcp: eof",
    re.IGNORECASE,
)


def _proxy_bypass_env(error):
    if not (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")):
        return None
    if isinstance(
        error, subprocess.CalledProcessError
    ) and not _PROXY_CONNECTION_ERROR.search(error.stderr or ""):
        return None

    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy", "")
    if any(host.strip() == "*" for host in no_proxy.split(",")):
        return None
    # Actions log downloads follow redirects to storage endpoints.
    return {**os.environ, "NO_PROXY": "*"}


class _GitHubActions:
    def __init__(self):
        self._direct_env = None

    def get(self, endpoint, *options):
        command = [
            "gh",
            "api",
            "--hostname",
            "github.com",
            f"{_ACTIONS}/{endpoint}",
            *options,
        ]
        env = self._direct_env
        while True:
            try:
                response = subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    env=env,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "请安装 GitHub CLI（gh）并运行 gh auth login。"
                ) from exc
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                if env is None:
                    env = _proxy_bypass_env(exc)
                    if env is not None:
                        continue
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise RuntimeError(
                        f"GitHub Actions 请求超时（{endpoint}）"
                    ) from exc
                raise

            if env is not None:
                self._direct_env = env
            return response.stdout


def _list_actions(api, endpoint, key, *, per_page=100, **query):
    for page in count(1):
        params = urlencode({**query, "per_page": per_page, "page": page})
        rows = json.loads(api(f"{endpoint}?{params}"))[key]
        yield from rows
        if len(rows) < per_page:
            return


def _manifest_steps(api, run_id):
    for job in _list_actions(api, f"runs/{run_id}/jobs", "jobs"):
        match = _MERGE_JOB.fullmatch(job["name"])
        if not match or job["conclusion"] != "success":
            continue
        for step in job["steps"]:
            if (
                step["name"] == "Create multi-arch manifest"
                and step["conclusion"] == "success"
            ):
                yield match.groups(), f"jobs/{job['id']}/steps/{step['number']}/logs"
                break


def _published_image(api, variant, endpoint, run_number):
    chip, os_name = variant
    os_suffix = "-openeuler" if os_name == "openeuler" else ""
    stable_ref = re.escape(f"{SWR_IMAGE}:nightly-ci-main-{chip}{os_suffix}")
    match = re.search(
        rf"Creating multi-arch manifests: {stable_ref} and "
        rf"({stable_ref}-cann[a-z0-9_.-]+-[0-9]{{8}}-r{run_number})[ \t]*$",
        api(endpoint, "--allow-escape-sequences"),
        re.MULTILINE,
    )
    return match[1] if match else None


def _harbor_image(image):
    return image.replace(SWR_IMAGE, HARBOR_IMAGE, 1)


def image_for_host(image, host):
    if is_internet_access_host(host):
        return image
    return _harbor_image(image)


def latest_images(variants=_VARIANTS):
    """Find the latest published image reference for each requested variant."""
    api = _GitHubActions().get
    runs = _list_actions(
        api,
        f"workflows/{_WORKFLOW}/runs",
        "workflow_runs",
        per_page=10,
        branch="main",
        status="success",
    )
    latest = {}
    requested = set(variants)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for run in runs:
            pending = {
                variant: pool.submit(
                    _published_image, api, variant, endpoint, run["run_number"]
                )
                for variant, endpoint in _manifest_steps(api, run["id"])
                if variant in requested and variant not in latest
            }
            for variant, future in pending.items():
                image = future.result()
                if image:
                    latest[variant] = image
            if len(latest) == len(requested):
                return latest

    missing = ", ".join(
        f"{chip}/{os_name}"
        for chip, os_name in variants
        if (chip, os_name) not in latest
    )
    raise RuntimeError(f"GitHub Actions 日构建日志缺少已发布镜像（{missing}）")


def print_commands(_args):
    latest = latest_images()
    images = [latest[variant] for variant in _VARIANTS]
    for image in images:
        print(f"docker pull {image}")
    print()
    for image in images:
        print(f"docker pull {_harbor_image(image)}")
