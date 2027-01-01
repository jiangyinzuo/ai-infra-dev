from http.client import IncompleteRead
import io
import json
import shlex
from pathlib import Path
from socket import timeout as SocketTimeout
from ssl import SSLCertVerificationError, SSLEOFError
import subprocess
import shutil
import sys
from urllib.error import HTTPError, URLError

import pytest

from container_cli import build_parser
from workflow import images, nightly_images
from ai_infra_dev.common import nightly_images as shared_nightly_images
from ai_infra_dev.common import remote


@pytest.mark.parametrize("home_relative", [False, True])
def test_upload_real_rsync(monkeypatch, tmp_path, home_relative):
    if not shutil.which("rsync"):
        pytest.skip("rsync not installed")
    source = tmp_path / "vllm-ascend_test.tar.gz"
    source.write_bytes(b"image archive fixture")
    destination = tmp_path / "remote with spaces"
    home = tmp_path / "remote-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    if home_relative:
        destination = home / "ai-infra-dev/ssh/container-dev/devtools"
    ssh = tmp_path / "ssh2"
    ssh.write_text(
        '#!/bin/sh\nif [ "$1" = -l ]; then shift 2; fi\nshift\nexec sh -c "$*"\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setattr(images, "SSH_DIR", tmp_path)
    monkeypatch.setattr(
        images,
        "REMOTE_DEVTOOLS_DATA_DIR",
        "~/ai-infra-dev/ssh/container-dev/devtools"
        if home_relative
        else str(destination),
    )
    monkeypatch.setattr(images, "checked_command", lambda host, command: command)
    from ai_infra_dev.common import transfer

    monkeypatch.setattr(transfer, "checked_command", lambda host, command: command)
    monkeypatch.setattr(images, "is_wsl", lambda: True)
    statuses = iter(["missing", "loaded"])
    monkeypatch.setattr(images, "remote_load", lambda host, image: next(statuses))
    args = build_parser().parse_args(
        ["images", "upload", "--host", "suzhou-one", "--archive", str(source)]
    )
    assert images.upload(args) == 0
    assert (
        destination / "containers" / source.name
    ).read_bytes() == source.read_bytes()


def test_upload_rejects_server(monkeypatch):
    monkeypatch.setattr(images, "is_wsl", lambda: False)
    args = build_parser().parse_args(
        ["images", "upload", "--host", "suzhou-one", "--archive", "missing"]
    )
    with pytest.raises(ValueError, match="WSL"):
        images.upload(args)


SWR = "swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend"
BASE_SWR = "swr.cn-north-12.myhuaweicloud.com/ascend/vllm-ascend"
HARBOR = "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend"
VARIANTS = [
    (chip, os_name)
    for chip in ("a2", "a3", "a5", "310p")
    for os_name in ("ubuntu", "openeuler")
]
COMMIT_216_BASE = "a" * 40
COMMIT_216_NIGHTLY = "b" * 40
COMMIT_215_BASE = "c" * 40
COMMIT_215_AMD = "d" * 40
COMMIT_217_BASE_ONLY = "e" * 40


def ci_tag(chip, os_name, run=None):
    suffix = "-openeuler" if os_name == "openeuler" else ""
    if run is None:
        run = 215 if (chip, os_name) == ("a3", "openeuler") else 216
    return f"nightly-ci-main-{chip}{suffix}-cann9.3.0_20261201230000-20261202-r{run}"


def base_tag(chip, os_name):
    chip_part = "" if chip == "a2" else f"-{chip}"
    os_part = "-openeuler" if os_name == "openeuler" else ""
    return f"nightly-main{chip_part}{os_part}"


def make_image_entry(chip, os_name, tag, commits, repositories, digest_char):
    return {
        "hardware": chip,
        "os": os_name,
        "commits": commits,
        "tag": tag,
        "digest": f"sha256:{digest_char * 64}",
        "repositories": list(repositories),
    }


def build_obs_fixture(uniform_commit=False):
    commit_215_arm = COMMIT_216_BASE if uniform_commit else COMMIT_215_BASE
    commit_215_amd = COMMIT_216_BASE if uniform_commit else COMMIT_215_AMD
    builds = {
        "index_main.json": {
            "updated_at": "2026-12-02T20:03:47Z",
            "latest_order": 15,
            "info_urls": {
                # 故意包含跳号 order（13 -> 15）与更新的独立 base 构建（15）
                "12": "builds/2026/main/2026-12-01-main-base-nightly.json",
                "13": "builds/2026/main/2026-12-02-main-base-nightly.json",
                "15": "builds/2026/main/2026-12-02-main-base.json",
            },
        },
        "builds/2026/main/2026-12-02-main-base.json": {
            "run_id": 21700,
            "build_type": ["base"],
            "branch": "main",
            "base": {
                "images": [
                    make_image_entry(
                        "a3",
                        "openeuler",
                        base_tag("a3", "openeuler"),
                        {"arm64": COMMIT_217_BASE_ONLY, "amd64": COMMIT_217_BASE_ONLY},
                        [BASE_SWR],
                        "9",
                    )
                ]
            },
        },
        "builds/2026/main/2026-12-02-main-base-nightly.json": {
            "run_id": 21600,
            "build_type": ["base", "nightly"],
            "branch": "main",
            "base": {
                "images": [
                    make_image_entry(
                        chip,
                        os_name,
                        base_tag(chip, os_name),
                        {"arm64": COMMIT_216_BASE, "amd64": COMMIT_216_BASE},
                        [BASE_SWR],
                        "1",
                    )
                    for chip, os_name in VARIANTS
                    if (chip, os_name) != ("a3", "openeuler")
                ]
            },
            "nightly": {
                "images": [
                    make_image_entry(
                        chip,
                        os_name,
                        ci_tag(chip, os_name, run=216),
                        {"arm64": COMMIT_216_NIGHTLY, "amd64": COMMIT_216_NIGHTLY},
                        [SWR],
                        "2",
                    )
                    for chip, os_name in VARIANTS
                    if (chip, os_name) != ("a3", "openeuler")
                ]
            },
        },
        "builds/2026/main/2026-12-01-main-base-nightly.json": {
            "run_id": 21500,
            "build_type": ["base", "nightly"],
            "branch": "main",
            "base": {
                "images": [
                    make_image_entry(
                        chip,
                        os_name,
                        base_tag(chip, os_name),
                        {
                            "arm64": commit_215_arm,
                            "amd64": commit_215_amd
                            if (chip, os_name) == ("a3", "openeuler")
                            else commit_215_arm,
                        },
                        [BASE_SWR],
                        "3",
                    )
                    for chip, os_name in VARIANTS
                ]
            },
            "nightly": {
                "images": [
                    make_image_entry(
                        chip,
                        os_name,
                        ci_tag(chip, os_name, run=215),
                        {"arm64": COMMIT_216_NIGHTLY, "amd64": COMMIT_216_NIGHTLY},
                        [SWR],
                        "4",
                    )
                    for chip, os_name in VARIANTS
                ]
            },
        },
    }
    return builds


@pytest.fixture
def ci_images(monkeypatch):
    payloads = build_obs_fixture(uniform_commit=False)

    def fetch_json(self, relative_path):
        return payloads[relative_path]

    monkeypatch.setattr(shared_nightly_images.BuildInfoClient, "fetch_json", fetch_json)


@pytest.mark.parametrize("failure", ["reset", "timeout", "forbidden"])
def test_nightly_proxy_recovery(monkeypatch, failure):
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("no_proxy", "localhost,internal.example")
    modes = []

    def fake_open(self, request, *, direct):
        modes.append(direct)
        if not direct:
            if failure == "timeout":
                raise TimeoutError("timed out")
            if failure == "forbidden":
                raise HTTPError(request.full_url, 403, "Forbidden", {}, None)
            raise URLError(ConnectionResetError("connection reset by peer"))
        return io.BytesIO(b'{"info_urls": {}}')

    monkeypatch.setattr(shared_nightly_images.BuildInfoClient, "_open", fake_open)
    client = shared_nightly_images.BuildInfoClient()
    if failure == "forbidden":
        with pytest.raises(RuntimeError, match="HTTP 403"):
            client.fetch_json("index_main.json")
        assert modes == [False]
        return

    assert client.fetch_json("index_main.json") == {"info_urls": {}}
    assert client.fetch_json("index_main.json") == {"info_urls": {}}
    assert modes == [False, True, True]


@pytest.mark.parametrize("proxy", [False, True])
@pytest.mark.parametrize("failure", ["tls-eof", "incomplete-read"])
def test_nightly_retries_build_detail(monkeypatch, proxy, failure):
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    if proxy:
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    payloads = build_obs_fixture()
    detail = "builds/2026/main/2026-12-02-main-base-nightly.json"
    requests = []
    delays = []

    class TruncatedResponse(io.BytesIO):
        def read(self):
            raise IncompleteRead(b'{"run_id":')

    def fake_open(self, request, *, direct):
        path = request.full_url.removeprefix(self.base_url + "/")
        attempt = (path, direct)
        first_attempt = attempt not in requests
        requests.append(attempt)
        if proxy and not direct:
            raise URLError(ConnectionResetError("proxy reset"))
        if path == detail and first_attempt:
            if failure == "tls-eof":
                raise URLError(SSLEOFError(8, "UNEXPECTED_EOF_WHILE_READING"))
            return TruncatedResponse()
        return io.BytesIO(json.dumps(payloads[path]).encode())

    monkeypatch.setattr(shared_nightly_images.BuildInfoClient, "_open", fake_open)
    monkeypatch.setattr(shared_nightly_images, "sleep", delays.append)
    build = shared_nightly_images.latest_nightly_build("a5", "openeuler")

    assert build.tag == ci_tag("a5", "openeuler")
    assert build.commit() == COMMIT_216_BASE
    assert requests.count((detail, proxy)) == 2
    assert delays == [0.5]


@pytest.mark.parametrize(
    "reason,expected_delays",
    [
        (SSLEOFError(8, "UNEXPECTED_EOF_WHILE_READING"), [0.5, 1.0]),
        (SocketTimeout(1, "timed out"), [0.5, 1.0]),
        (SSLCertVerificationError(1, "certificate verify failed"), []),
    ],
)
def test_build_info_limits_retries_to_temporary_failures(monkeypatch, reason, expected_delays):
    monkeypatch.setenv("NO_PROXY", "*")
    requests = []
    delays = []

    def fail(self, request, *, direct):
        requests.append(request.full_url)
        raise URLError(reason)

    monkeypatch.setattr(shared_nightly_images.BuildInfoClient, "_open", fail)
    monkeypatch.setattr(shared_nightly_images, "sleep", delays.append)
    with pytest.raises(RuntimeError, match=f"index_main.json.*{reason.strerror}"):
        shared_nightly_images.BuildInfoClient().fetch_branch_index()
    assert len(requests) == len(expected_delays) + 1
    assert delays == expected_delays


@pytest.mark.parametrize("platform", ["a2", "a3", "a5"])
@pytest.mark.parametrize(
    "host,repository",
    [(None, HARBOR), ("localhost", HARBOR), ("suzhou-one", HARBOR), ("hidevlab-2", SWR)],
)
def test_download_pulls_published_openeuler_image(monkeypatch, ci_images, platform, host, repository):
    remote_host = host not in (None, "localhost")
    monkeypatch.setattr(images, "is_wsl", lambda: remote_host)
    monkeypatch.setattr(images, "npu_platform", lambda: {"platform": platform})
    monkeypatch.setattr(remote, "local_commit", lambda: "a" * 40)
    pulled = []
    probed = []

    def run(command, *, check, **kwargs):
        assert check
        if remote_host:
            assert command[2].endswith("@" + host)
            shell_command = command[-1].rsplit("; fi; ", 1)[1]
            if shell_command.startswith('cd "$HOME/ai-infra-dev" && python3 -c '):
                probed.append(host)
                return subprocess.CompletedProcess(command, 0, json.dumps({"platform": platform}))
            command = shlex.split(shell_command)
        assert command[:2] == ["docker", "pull"]
        pulled.append(command[2])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(images.subprocess, "run", run)
    args = build_parser().parse_args(["images", "download", *(["--host", host] if host else [])])
    assert args.handler(args) == 0
    assert probed == ([host] if remote_host else [])
    assert pulled == [f"{repository}:{ci_tag(platform, 'openeuler')}"]


def test_nightly_lists_published_images_with_uniform_commit(monkeypatch, capsys):
    payloads = build_obs_fixture(uniform_commit=True)
    monkeypatch.setattr(
        shared_nightly_images.BuildInfoClient,
        "fetch_json",
        lambda self, path: payloads[path],
    )
    args = build_parser().parse_args(["images", "nightly"])
    args.handler(args)
    swr = [f"docker pull {SWR}:{ci_tag(*variant)}" for variant in VARIANTS]
    harbor = [f"docker pull {HARBOR}:{ci_tag(*variant)}" for variant in VARIANTS]
    assert capsys.readouterr().out.splitlines() == [
        f"vllm-ascend commit: {COMMIT_216_BASE}",
        "",
        *swr,
        "",
        *harbor,
    ]


def test_nightly_lists_per_variant_commits_when_divergent(ci_images, capsys):
    args = build_parser().parse_args(["images", "nightly"])
    args.handler(args)
    expected_commits = [
        "vllm-ascend commits:",
        *[
            f"  {chip}/{os_name}: "
            + (
                f"arm64={COMMIT_215_BASE} amd64={COMMIT_215_AMD}"
                if (chip, os_name) == ("a3", "openeuler")
                else COMMIT_216_BASE
            )
            for chip, os_name in VARIANTS
        ],
    ]
    swr = [f"docker pull {SWR}:{ci_tag(*variant)}" for variant in VARIANTS]
    harbor = [f"docker pull {HARBOR}:{ci_tag(*variant)}" for variant in VARIANTS]
    assert capsys.readouterr().out.splitlines() == [
        *expected_commits,
        "",
        *swr,
        "",
        *harbor,
    ]


def test_nightly_json_output(ci_images, capsys):
    args = build_parser().parse_args(["images", "nightly", "--json"])
    assert args.handler(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["branch"] == "main"
    assert len(payload["images"]) == len(VARIANTS)
    by_variant = {(item["chip"], item["os"]): item for item in payload["images"]}
    a5 = by_variant[("a5", "openeuler")]
    assert a5["commit"] == COMMIT_216_BASE
    assert a5["source_commits"] == {"arm64": COMMIT_216_BASE, "amd64": COMMIT_216_BASE}
    assert a5["nightly_commits"] == {"arm64": COMMIT_216_NIGHTLY, "amd64": COMMIT_216_NIGHTLY}
    assert a5["swr_image"] == f"{SWR}:{ci_tag('a5', 'openeuler')}"
    assert a5["harbor_image"] == f"{HARBOR}:{ci_tag('a5', 'openeuler')}"
    # a3/openeuler 双架构 commit 不同，且不应误关联到更新的 order 15 独立 base
    a3 = by_variant[("a3", "openeuler")]
    assert a3["commit"] is None
    assert a3["source_commits"] == {"arm64": COMMIT_215_BASE, "amd64": COMMIT_215_AMD}
    assert a3["base_run_id"] == 21500


def test_shared_nightly_commit_api(ci_images):
    # 单变体一致提交：返回 base 源码提交而非 nightly 阶段提交
    assert shared_nightly_images.latest_nightly_commit("a5", "openeuler") == COMMIT_216_BASE
    assert (
        shared_nightly_images.latest_nightly_commit("a5", "openeuler", arch="aarch64")
        == COMMIT_216_BASE
    )
    # 双架构提交不同：不指定 arch 报错，指定 arch 精确返回
    with pytest.raises(ValueError, match="指定 arch"):
        shared_nightly_images.latest_nightly_commit("a3", "openeuler")
    assert (
        shared_nightly_images.latest_nightly_commit("a3", "openeuler", arch="aarch64")
        == COMMIT_215_BASE
    )
    assert (
        shared_nightly_images.latest_nightly_commit("a3", "openeuler", arch="x86_64")
        == COMMIT_215_AMD
    )
    # 批量查询与按 tag 反查
    commits = shared_nightly_images.latest_nightly_commits([("a5", "openeuler"), ("a3", "openeuler")])
    assert commits[("a5", "openeuler")].unique_commit == COMMIT_216_BASE
    assert commits[("a3", "openeuler")].arm64 == COMMIT_215_BASE
    assert commits[("a3", "openeuler")].amd64 == COMMIT_215_AMD

    historic = shared_nightly_images.nightly_build_for_tag(
        f"{HARBOR}:{ci_tag('a5', 'openeuler', run=215)}"
    )
    assert historic.run_id == 21500
    assert historic.commit() == COMMIT_215_BASE


def test_skip_base_nightly_resolves_previous_base(monkeypatch):
    payloads = {
        "index_main.json": {
            "latest_order": 2,
            "info_urls": {
                "1": "builds/2026/main/1-base.json",
                "2": "builds/2026/main/2-nightly-only.json",
            },
        },
        "builds/2026/main/2-nightly-only.json": {
            "run_id": 220,
            "build_type": ["nightly"],
            "branch": "main",
            "nightly": {
                "images": [
                    make_image_entry(
                        "a5",
                        "openeuler",
                        ci_tag("a5", "openeuler", run=220),
                        {"arm64": COMMIT_216_NIGHTLY, "amd64": COMMIT_216_NIGHTLY},
                        [SWR],
                        "5",
                    )
                ]
            },
        },
        "builds/2026/main/1-base.json": {
            "run_id": 219,
            "build_type": ["base"],
            "branch": "main",
            "base": {
                "images": [
                    make_image_entry(
                        "a5",
                        "openeuler",
                        base_tag("a5", "openeuler"),
                        {"arm64": COMMIT_215_BASE, "amd64": COMMIT_215_BASE},
                        [BASE_SWR],
                        "6",
                    )
                ]
            },
        },
    }
    monkeypatch.setattr(
        shared_nightly_images.BuildInfoClient,
        "fetch_json",
        lambda self, path: payloads[path],
    )
    build = shared_nightly_images.latest_nightly_build("a5", "openeuler")
    assert build.run_id == 220
    assert build.base_run_id == 219
    assert build.commit() == COMMIT_215_BASE


def test_download_requires_published_image(monkeypatch):
    monkeypatch.setattr(images, "is_wsl", lambda: False)
    monkeypatch.setattr(images, "npu_platform", lambda: {"platform": "a3"})
    monkeypatch.setattr(
        shared_nightly_images.BuildInfoClient,
        "fetch_json",
        lambda self, path: {"info_urls": {}},
    )
    monkeypatch.setattr(images.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not pull an unpublished image"))
    args = build_parser().parse_args(["images", "download", "--host", "localhost"])
    with pytest.raises(RuntimeError, match="a3/openeuler"):
        args.handler(args)


def test_wsl_download_requires_host(monkeypatch):
    monkeypatch.setattr(images, "is_wsl", lambda: True)
    args = build_parser().parse_args(["images", "download"])
    with pytest.raises(ValueError, match="--host"):
        args.handler(args)


def test_download_rejects_unknown_platform(monkeypatch):
    monkeypatch.setattr(
        images,
        "npu_platform",
        lambda: {"platform": "unknown", "errors": ["npu-smi unavailable"]},
    )
    with pytest.raises(RuntimeError, match="无法识别服务器 NPU 平台.*npu-smi unavailable"):
        images.detect_platform()


def test_download_reports_board_probe_failure(monkeypatch):
    monkeypatch.setattr(images, "is_wsl", lambda: False)
    monkeypatch.setattr(
        images,
        "npu_platform",
        lambda: {"platform": "unknown", "status": "failed", "errors": ["npu-smi board: timed out"]},
    )
    args = build_parser().parse_args(["images", "download", "--host", "localhost"])
    with pytest.raises(RuntimeError, match="NPU 平台探测失败.*npu-smi board: timed out"):
        args.handler(args)


@pytest.mark.parametrize(
    "filename",
    [
        "vllm-ascend:dev-26.2.0.B109-day20261019-A3.tar.gz",
        "vllm-ascend_dev-26.2.0.B109-day20261019-A3.tar.gz",
    ],
)
def test_image_name_formats(filename):
    assert (
        images.image_from_archive(filename)
        == "vllm-ascend:dev-26.2.0.B109-day20261019-A3"
    )


@pytest.mark.parametrize(
    "filename",
    [
        "other_tag.tar.gz",
        "vllm-ascend_.tar.gz",
        "vllm-ascend:bad tag.tar.gz",
        "vllm-ascend:tag.tar",
    ],
)
def test_invalid_archive_rejected(filename):
    with pytest.raises(ValueError):
        images.image_from_archive(filename)


@pytest.mark.parametrize("status", ["image", "loaded"])
def test_remote_existing_image_or_archive_needs_no_local_file(monkeypatch, status):
    monkeypatch.setattr(images, "is_wsl", lambda: True)
    monkeypatch.setattr(images, "remote_load", lambda host, image: status)
    args = build_parser().parse_args(
        [
            "images",
            "upload",
            "--host",
            "suzhou-one",
            "--archive",
            "/missing/vllm-ascend_tag.tar.gz",
        ]
    )
    assert images.upload(args) == 0


def test_remote_probe_loads_alternate_archive_and_verifies_tag(tmp_path):
    import os
    import json

    archive = tmp_path / "vllm-ascend_tag.tar.gz"
    archive.write_bytes(b"fixture")
    state = tmp_path / "docker-state"
    docker = tmp_path / "docker"
    docker.write_text(
        "#!"
        + sys.executable
        + '\nimport os,sys,pathlib\ns=pathlib.Path(os.environ["DOCKER_STATE"])\n'
        + 'if sys.argv[1]=="images":\n print(s.read_text() if s.exists() else "")\n'
        + 'elif sys.argv[1]=="load":\n assert pathlib.Path(sys.argv[3]).name=="vllm-ascend_tag.tar.gz"\n s.write_text("vllm-ascend:tag")\n'
    )
    docker.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
        DOCKER_STATE=str(state),
    )

    def probe():
        result = subprocess.run(
            [
                sys.executable,
                str(Path(images.__file__).with_name("image_store.py")),
                str(tmp_path),
                "vllm-ascend:tag",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        events = [json.loads(line) for line in result.stdout.splitlines()]
        if events[-1]["status"] == "loaded":
            assert events[0]["command"].startswith("docker load --input ")
        return events[-1]["status"]

    assert probe() == "loaded"
    archive.unlink()
    assert probe() == "image"
    state.unlink()
    assert probe() == "missing"


def test_dated_quay_nightly_archive_tag():
    assert (
        images.image_from_archive("nightly-main-a3-openeuler-20261019.tar.gz")
        == "quay.io/ascend/vllm-ascend:nightly-main-a3-openeuler-20261019"
    )


def test_iter_nightly_builds_pairs_each_nightly_with_nearest_older_base():
    payloads = build_obs_fixture()

    class StubClient(shared_nightly_images.BuildInfoClient):
        def fetch_json(self, relative_path):
            return payloads[relative_path]

    builds = list(
        shared_nightly_images.iter_nightly_builds("a5", "openeuler", client=StubClient())
    )
    assert [build.run_id for build in builds] == [21600, 21500]
    assert builds[0].tag == ci_tag("a5", "openeuler", run=216)
    assert builds[0].source_commits.arm64 == COMMIT_216_BASE
    assert builds[1].tag == ci_tag("a5", "openeuler", run=215)
    assert builds[1].source_commits.arm64 == COMMIT_215_BASE
