"""Exercise the freeze CLI with real local Git repositories."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


FREEZE = (
    Path(__file__).resolve().parents[1]
    / "multi_machine_pd_experiment/orchestration/freeze_sources.py"
)
WORKSPACE = Path("code/vllm-ascend-workspace")
WORKTREE = "feature"
PIN_FILE = ".github/vllm-main-verified.commit"
ASCEND_SOURCE = "vllm_ascend/__init__.py"
CORE_SOURCE = "vllm/__init__.py"


@pytest.fixture(autouse=True)
def isolated_git(tmp_path, monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    for key, value in {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"),
        "GIT_DEFAULT_HASH": "sha1",
        "GIT_ALLOW_PROTOCOL": "file",
        "GIT_AUTHOR_NAME": "Smoke",
        "GIT_AUTHOR_EMAIL": "smoke@example.test",
        "GIT_COMMITTER_NAME": "Smoke",
        "GIT_COMMITTER_EMAIL": "smoke@example.test",
    }.items():
        monkeypatch.setenv(key, value)


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _init(path: Path, source_file: str, contents: bytes, ignore: bytes) -> str:
    _write(path / source_file, contents)
    _write(path / ".gitignore", ignore)
    _git(path, "init", "-qb", "main")
    _git(path, "add", ".")
    _git(path, "commit", "-qm", "initial")
    return _git(path, "rev-parse", "HEAD")


@pytest.fixture
def home_sources(tmp_path: Path) -> tuple[Path, str, str]:
    home = tmp_path / "home checkout"
    workspace = home / WORKSPACE
    pin = _init(workspace / "vllm", CORE_SOURCE, b"# pinned core\n", b"*.so\n")
    main = workspace / "vllm-ascend"
    _init(main, ASCEND_SOURCE, b"# ascend main\n", b"*.so\n*.bin\n_cann_ops_custom/\n")
    linked = workspace / WORKTREE
    _git(main, "worktree", "add", "-qb", WORKTREE, str(linked))
    _write(linked / ASCEND_SOURCE, b"# selected ascend\n")
    _write(linked / PIN_FILE, (pin + "\n").encode())
    _git(linked, "add", ".")
    _git(linked, "commit", "-qm", "select Ascend and pin core")
    return home, _git(linked, "rev-parse", "HEAD"), pin


def _freeze(home: Path, frozen: Path, commit: str, pin: str | None = None,
            *, native_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-B", str(FREEZE), str(home), str(frozen),
         json.dumps({WORKTREE: commit}), json.dumps({"vllm": pin} if pin else {}),
         str(native_dir) if native_dir is not None else ""],
        cwd=home.parent, capture_output=True, text=True, timeout=30, check=False,
    )


@pytest.mark.parametrize("core_layout", ["legacy", "pinned"])
def test_freeze_isolates_deployment_worktrees_from_source_edits(tmp_path, home_sources, core_layout):
    home, commit, pin = home_sources
    workspace = home / WORKSPACE
    ascend = workspace / WORKTREE
    ascend_main = workspace / "vllm-ascend"
    legacy_core = workspace / "vllm"
    core_name = f"vllm-{pin}"
    core = legacy_core
    if core_layout == "pinned":
        core = workspace / core_name
        _git(legacy_core, "worktree", "add", "-q", "--detach", str(core), pin)
        _write(legacy_core / CORE_SOURCE, b"# different core revision\n")
        _git(legacy_core, "commit", "-qam", "advance legacy core")
    _git(ascend_main, "tag", "-a", "v1.2.0", "-m", "Ascend release")
    _git(legacy_core, "tag", "-a", "v2.3.0", pin, "-m", "Core release")

    frozen = tmp_path / "frozen checkout"
    _write(frozen / "code/dev/launcher.py", b"# already unpacked\n")
    frozen_ascend = frozen / WORKSPACE / WORKTREE
    frozen_core = frozen / WORKSPACE / "vllm"
    native = (
        (ascend, frozen_ascend, "vllm_ascend/vllm_ascend_C.abi3.so", b"ascend extension"),
        (ascend, frozen_ascend,
         "vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so",
         b"custom operator library"),
        (ascend, frozen_ascend, "vllm_ascend/_cann_ops_custom/vendors/config.ini", b"load_priority=custom_transformer\n"),
        (core, frozen_core, "vllm/_C.abi3.so", b"core extension"),
    )
    for source, _, path, content in native:
        _write(source / path, content)
    (ascend / "vllm_ascend/libextension.so").symlink_to("vllm_ascend_C.abi3.so")
    external = home / "external.so"
    external.write_bytes(b"outside the package")
    (ascend / "vllm_ascend/external.so").symlink_to(external)
    _write(ascend / "model/model.safetensors", b"untracked model")
    _write(ascend / "model/pytorch_model.bin", b"ignored weights")
    _write(core / "model/model.safetensors", b"untracked core-side model")

    result = _freeze(home, frozen, commit, pin)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (frozen / "code/dev/launcher.py").read_bytes() == b"# already unpacked\n"
    assert not (frozen_ascend / "model/model.safetensors").exists()
    assert not (frozen_ascend / "model/pytorch_model.bin").exists()
    assert not (frozen_core / "model/model.safetensors").exists()
    assert not (frozen_ascend / "vllm_ascend/external.so").exists()

    _write(ascend / ASCEND_SOURCE, b"# edited after freeze\n")
    _write(core / CORE_SOURCE, b"# edited after freeze\n")
    for source, _, path, _ in native:
        _write(source / path, b"rebuilt after freeze")
    _git(ascend, "commit", "-qam", "develop Ascend")
    _git(core, "commit", "-qam", "develop Core")
    _git(ascend_main, "worktree", "remove", "--force", str(ascend))
    if core_layout == "pinned":
        _git(legacy_core, "worktree", "remove", "--force", str(core))

    for checkout, main, revision, source_file, contents, tag in (
        (frozen_ascend, ascend_main, commit, ASCEND_SOURCE, b"# selected ascend\n", "v1.2.0"),
        (frozen_core, legacy_core, pin, CORE_SOURCE, b"# pinned core\n", "v2.3.0"),
    ):
        assert _git(checkout, "rev-parse", "HEAD") == revision
        assert _git(checkout, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
        common = _git(checkout, "rev-parse", "--path-format=absolute", "--git-common-dir")
        assert Path(common) == main / ".git"
        assert _git(checkout, "describe", "--tags").startswith(tag)
        assert (checkout / source_file).read_bytes() == contents
        assert _git(checkout, "show", f"HEAD:{source_file}") == contents.decode().strip()
    for _, checkout, path, contents in native:
        assert (checkout / path).read_bytes() == contents
    link = frozen_ascend / "vllm_ascend/libextension.so"
    assert not link.is_symlink() and link.read_bytes() == b"ascend extension"


def test_freeze_without_core_checkout(tmp_path, home_sources):
    home, commit, _ = home_sources
    frozen = tmp_path / "frozen checkout"
    frozen.mkdir()
    result = _freeze(home, frozen, commit)
    assert result.returncode == 0, result.stdout + result.stderr
    assert set(p.name for p in (frozen / WORKSPACE).iterdir()) == {WORKTREE}


@pytest.mark.parametrize("complete", [True, False])
def test_freeze_copies_explicit_native_artifacts_without_touching_source(tmp_path, home_sources, complete):
    home, commit, _ = home_sources
    artifacts = tmp_path / "artifacts"
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    ext = "vllm_ascend/vllm_ascend_C.abi3.so"
    api = "vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
    source = home / WORKSPACE / WORKTREE
    _write(source / ext, b"old extension")
    _write(artifacts / commit / ext, b"verified extension")
    if complete:
        _write(artifacts / commit / api, b"verified vendor")
    result = _freeze(home, frozen, commit, native_dir=artifacts)
    assert (source / ext).read_bytes() == b"old extension"
    assert not (source / api).exists()
    if not complete:
        assert result.returncode != 0
        assert "预制产物目录不完整" in result.stderr
        return
    assert result.returncode == 0, result.stdout + result.stderr
    target = frozen / WORKSPACE / WORKTREE
    assert (target / api).read_bytes() == b"verified vendor"
    assert (target / ext).read_bytes() == b"verified extension"


def test_freeze_rejects_mismatched_ascend_head_even_when_expected_commit_exists(tmp_path, home_sources):
    home, commit, pin = home_sources
    ascend = home / WORKSPACE / WORKTREE
    _write(ascend / ASCEND_SOURCE, b"# advanced after staging\n")
    _git(ascend, "commit", "-qam", "advance Ascend")
    frozen = tmp_path / "frozen checkout"
    frozen.mkdir()

    result = _freeze(home, frozen, commit, pin)

    assert result.returncode != 0, result.stdout + result.stderr
    assert not (frozen / WORKSPACE / WORKTREE).exists()
