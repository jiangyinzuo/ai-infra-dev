import json
import shlex
from pathlib import Path
import subprocess
import sys
import shutil

import pytest

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2]),
    str(Path(__file__).resolve().parents[1] / "devtools"),
]
from workflow import images, nightly_images
from ssh_common import remote
from cli import build_parser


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
        "REMOTE_DIR",
        "~/ai-infra-dev/ssh/container-dev/devtools"
        if home_relative
        else str(destination),
    )
    monkeypatch.setattr(images, "checked_command", lambda host, command: command)
    from ssh_common import transfer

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
HARBOR = "harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend"
VARIANTS = [
    (chip, os_name)
    for chip in ("a2", "a3", "a5", "310p")
    for os_name in ("ubuntu", "openeuler")
]


def ci_tag(chip, os_name):
    suffix = "-openeuler" if os_name == "openeuler" else ""
    run = 215 if (chip, os_name) == ("a3", "openeuler") else 216
    return f"nightly-ci-main-{chip}{suffix}-cann9.3.0_20261201230000-20261202-r{run}"


@pytest.fixture
def ci_images(monkeypatch):
    def get(self, endpoint, *options):
        path = endpoint.split("?", 1)[0]
        if path.startswith("workflows/"):
            return json.dumps({
                "workflow_runs": [{"id": n, "run_number": n} for n in (216, 215)],
            })
        if path.startswith("runs/"):
            run = int(path.split("/")[1])
            return json.dumps({
                "jobs": [
                    {
                        "id": run * 100 + index,
                        "name": f"Build nightly-{chip} ({os_name}) / Build / Merge multi-arch nightly-{chip}",
                        "conclusion": "success",
                        "steps": [{"name": "Create multi-arch manifest", "number": 3, "conclusion": "success"}],
                    }
                    for index, (chip, os_name) in enumerate(VARIANTS)
                ],
            })
        _, job, _, step, _ = path.split("/")
        assert step == "3"
        run, index = divmod(int(job), 100)
        chip, os_name = VARIANTS[index]
        tag = ci_tag(chip, os_name)
        stable = tag.split("-cann", 1)[0]
        if not tag.endswith(f"-r{run}"):
            return f"Creating multi-arch manifests: {SWR}:{stable}\n"
        return f"Creating multi-arch manifests: {SWR}:{stable} and {SWR}:{tag}\n"

    monkeypatch.setattr(nightly_images._GitHubActions, "get", get)


@pytest.mark.parametrize("failure", ["reset", "timeout", "forbidden"])
def test_nightly_proxy_recovery(monkeypatch, failure):
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("no_proxy", "localhost,internal.example")
    proxies = []

    def run(command, *, env, timeout, **kwargs):
        if env is None:
            proxies.append(None)
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, timeout)
            stderr = (
                "gh: Resource not accessible by integration (HTTP 403)"
                if failure == "forbidden"
                else "Get https://api.github.com/: read tcp: connection reset by peer"
            )
            raise subprocess.CalledProcessError(1, command, stderr=stderr)
        proxies.append(env["NO_PROXY"])
        return subprocess.CompletedProcess(command, 0, stdout='{"jobs": []}')

    monkeypatch.setattr(nightly_images.subprocess, "run", run)
    github = nightly_images._GitHubActions()
    if failure == "forbidden":
        with pytest.raises(subprocess.CalledProcessError):
            github.get("runs/1/jobs")
        assert proxies == [None]
        return

    github.get("runs/1/jobs")
    github.get("runs/2/jobs")
    assert proxies == [None, "*", "*"]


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
            if shell_command.startswith('cd "$HOME/ai-infra-dev/ssh" && python3 -c '):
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


def test_nightly_lists_published_images(ci_images, capsys):
    args = build_parser().parse_args(["images", "nightly"])
    args.handler(args)
    assert capsys.readouterr().out.splitlines() == [
        f"docker pull {SWR}:{ci_tag(chip, os_name)}" for chip, os_name in VARIANTS
    ]


def test_download_requires_published_image(monkeypatch):
    monkeypatch.setattr(images, "is_wsl", lambda: False)
    monkeypatch.setattr(images, "npu_platform", lambda: {"platform": "a3"})
    monkeypatch.setattr(nightly_images._GitHubActions, "get", lambda *args: '{"workflow_runs": []}')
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
    with pytest.raises(RuntimeError, match="npu-smi unavailable"):
        images.detect_platform()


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
        PYTHONPATH=str(Path(images.__file__).resolve().parents[1]),
    )

    def probe():
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                images.REMOTE_LOAD,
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
