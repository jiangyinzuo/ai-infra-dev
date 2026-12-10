"""Freeze control scripts and task configs during prepare."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

from serve_config_v2.native import render_scenario
from ssh_common.remote import REPO_ROOT

from ..directories import prepared_directory
from ..memcache_meta_service import freeze_memcache_configs
from ..remote_process import container_home, expand_home, in_container
from ..topology import backend_roles

EXPERIMENT_DIR = Path("code/dev/experiment")
NPU_SUMMARY = "ssh/npu-top/npu_smi_summary.py"
_CONTROL = (
    str(EXPERIMENT_DIR), "code/dev/aisbench", "code/dev/serve_config_v2",
    "code/dev/__main__.py", "code/dev/container_command.py",
    "code/dev/pkl_config.py", "code/dev/process_identity.py", "code/dev/tiny_random.py",
    "code/dev/requirements-dev.txt", "code/dev/serve_resources.py", "ssh/ssh2", "ssh/ssh_common", "pyscript_common",
    NPU_SUMMARY,
)
_REMOTE_FILES = {
    EXPERIMENT_DIR / "remote_process.py", EXPERIMENT_DIR / "service_state.py",
    EXPERIMENT_DIR / "orchestration/freeze_sources.py",
    Path("code/dev/container_command.py"), Path("ssh/ssh_common/__init__.py"),
    Path("code/dev/aisbench/prepare.py"),
    Path("code/dev/process_identity.py"),
    Path("ssh/ssh_common/config.py"), Path("ssh/ssh_common/remote.py"),
}
_INSTALL = r'''
import hashlib
import io
from pathlib import Path
import shutil
import sys
import tarfile

root = Path(sys.argv[1])
data = sys.stdin.buffer.read()
if hashlib.sha256(data).hexdigest() != sys.argv[2]:
    sys.exit("实验快照传输不完整（SHA-256 不一致）")
root.parent.mkdir(parents=True, exist_ok=True)
root.mkdir()
try:
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(root, filter="data")
except BaseException:
    shutil.rmtree(root)
    raise
'''


def controller_revision() -> dict:
    """Record the controller revision alongside the state of the experiment scripts."""
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True, timeout=10).strip()

    return {
        "ai_infra_dev_commit": git("rev-parse", "--verify", "HEAD"),
        "experiment_files_dirty": bool(git("status", "--porcelain", "--", "code/dev", "ssh/ssh2", "ssh/ssh_common", NPU_SUMMARY)),
    }


def freeze(root: Path, config: dict, directory: Path) -> set[Path]:
    names = subprocess.check_output([
        "git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", *_CONTROL,
    ], timeout=10)
    root.mkdir()
    for entry in sorted(set(names.split(b"\0")) - {b""}):
        path = Path(os.fsdecode(entry))
        source = REPO_ROOT / path
        if source.is_file() and not source.is_symlink():
            _copy(source, root / path)

    copied_configs = {}
    frozen_files = set()

    def copy_config(source: Path) -> Path:
        if source not in copied_configs:
            relative = (source.relative_to(REPO_ROOT) if source.is_relative_to(REPO_ROOT)
                        else Path("run-configs") / str(len(copied_configs)) / source.name)
            target = root / relative
            if not target.is_file():
                _copy(source, target)
            copied_configs[source] = relative
            frozen_files.add(relative)
        return copied_configs[source]

    # Freeze every role config so group ordering and step numbers stay stable when only one runtime is prepared.
    generated = root / "generated-scenarios"
    generated.mkdir()
    roles = backend_roles(config)
    for group, settings in config["groups"].items():
        for role in roles:
            target = generated / f"{group}-{role}.yaml"
            target.write_bytes(render_scenario(settings[role]["config"]))
            relative = target.relative_to(root)
            frozen_files.add(relative)
            settings[role] = {"config": (root.name / relative).as_posix()}
    for task in config["benchmark"]["tasks"]:
        relative = copy_config((directory / task["config"]).resolve())
        task["config"] = (root.name / relative).as_posix()
    return _REMOTE_FILES | frozen_files


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def publish(root: Path, config: dict, preparation_id: str, files: set[Path], revisions: dict[str, str],
            core_revisions: dict[str, str], *, groups: list[str]) -> tuple[dict[str, Path], str]:
    """Install the same bytes at new paths; never update a shared checkout."""
    roots = {}
    for role in backend_roles(config):
        node = config[role]
        home = container_home(node)
        if not home.is_absolute():
            raise ValueError(f"{node['host']}/{node['container']} 的容器 HOME 必须是绝对路径")
        node["home"] = str(home)
        roots[role] = prepared_directory(config, home, preparation_id) / role / "ai-infra-dev"
    files = files | freeze_memcache_configs(config, groups, root, roots)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as bundle:
        for path in sorted(files):
            bundle.add(root / path, arcname=path.as_posix(), recursive=False)
    data = archive.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    for role, target in roots.items():
        node = config[role]
        home = Path(node["home"])
        print(f"{role} {node['host']}/{node['container']} 固化实验脚本和配置：{target}", flush=True)
        command = in_container(node["host"], node["container"], "python3", "-B", "-c", _INSTALL,
                               str(target), digest, attach_stdin=True)
        status = subprocess.run(command, input=data, timeout=60, check=False).returncode
        if status:
            raise RuntimeError(f"{node['host']}/{node['container']} 无法安装本次实验脚本（{status}）：{target}")
        if revisions or core_revisions:
            native_dir = expand_home(node["native_artifacts_dir"], home) if node.get("native_artifacts_dir") else ""
            print(f"  冻结后的 runtime 目录：{target.parent / 'runtimes'}", flush=True)
            source = in_container(node["host"], node["container"], "python3", "-I", "-B",
                                  str(target / EXPERIMENT_DIR / "orchestration/freeze_sources.py"),
                                  str(home / "ai-infra-dev"), str(target), json.dumps(revisions), json.dumps(core_revisions), native_dir)
            status = subprocess.run(source, stdin=subprocess.DEVNULL, timeout=600, check=False).returncode
            if status:
                raise RuntimeError(f"{node['host']}/{node['container']} 无法固化源码（{status}）：{target}")
            print("  部署 worktree 共享主仓的 Git 对象；保留主仓，清理实验时先在容器内用 git worktree remove 注销。", flush=True)
    return roots, digest
