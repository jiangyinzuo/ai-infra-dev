"""Freeze control scripts and task configs during prepare."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

from ssh_common.remote import REPO_ROOT

from ..remote_process import container_home, expand_home, in_container
from ..scenario_config import dump_scenario, load_scenario

PD_DIR = Path("code/dev/multi_machine_pd_experiment")
_ROLES = ("prefill", "decode")
NPU_SUMMARY = "ssh/npu-top/npu_smi_summary.py"
_CONTROL = (
    str(PD_DIR), "code/dev/aisbench", "code/dev/__main__.py", "code/dev/container_command.py",
    "code/dev/requirements-dev.txt", "code/dev/serve_resources.py", "ssh/ssh2", "ssh/ssh_common", "pyscript_common",
    NPU_SUMMARY,
)
_REMOTE_FILES = {
    PD_DIR / "remote_process.py", PD_DIR / "service_state.py",
    PD_DIR / "orchestration/freeze_sources.py",
    Path("code/dev/container_command.py"), Path("ssh/ssh_common/__init__.py"),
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


def freeze(root: Path, config: dict, directory: Path, groups: list[str]) -> set[Path]:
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

    def freeze_config(settings: dict, key: str, group: str, role: str, *, compile_python: bool = False) -> None:
        source = (directory / settings[key]).resolve()
        relative = copy_config(source)
        if compile_python and source.suffix == ".py":
            frozen_source = root / relative
            config_args = settings.get("config_args", {})
            scenario = load_scenario(frozen_source, group, role, config_args)
            identity_data = json.dumps(config_args, sort_keys=True, separators=(",", ":")).encode()
            identity = hashlib.sha256(frozen_source.read_bytes() + identity_data + f"\0{group}\0{role}".encode()).hexdigest()[:16]
            relative = Path("generated-scenarios") / f"{identity}-{group}-{role}.yaml"
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(dump_scenario(scenario), encoding="utf-8")
            frozen_files.add(relative)
            settings.pop("config_args", None)
        settings[key] = (root.name / relative).as_posix()

    for group in groups:
        for role in _ROLES:
            scenario = config["groups"][group][role].copy()
            freeze_config(scenario, "config", group, role, compile_python=True)
            config["groups"][group][role] = scenario
    for key in ("perf_config", "accuracy_config"):
        if config["benchmark"].get(key):
            freeze_config(config["benchmark"], key, "benchmark", key)
    return _REMOTE_FILES | frozen_files


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def publish(root: Path, config: dict, preparation_id: str, files: set[Path], revisions: dict[str, str],
            core_revisions: dict[str, str]) -> tuple[dict[str, Path], str]:
    """Install the same bytes at new paths; never update a shared checkout."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as bundle:
        for path in sorted(files):
            bundle.add(root / path, arcname=path.as_posix(), recursive=False)
    data = archive.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    roots = {}
    for role in _ROLES:
        node = config[role]
        home = container_home(node)
        if not home.is_absolute():
            raise ValueError(f"{node['host']}/{node['container']} 的容器 HOME 必须是绝对路径")
        node["home"] = str(home)
        target = home / "ai-infra-dev-runtime-data" / "runs" / preparation_id / role / "ai-infra-dev"
        native_dir = expand_home(node["native_artifacts_dir"], home) if node.get("native_artifacts_dir") else ""
        print(f"{role} {node['host']}/{node['container']} 固化脚本和源码（detached 部署 worktree）：{target}", flush=True)
        print(f"  冻结后的 runtime 目录：{target.parent / 'runtimes'}", flush=True)
        command = in_container(node["host"], node["container"], "python3", "-B", "-c", _INSTALL,
                               str(target), digest, attach_stdin=True)
        status = subprocess.run(command, input=data, timeout=60, check=False).returncode
        if status:
            raise RuntimeError(f"{node['host']}/{node['container']} 无法安装本次实验脚本（{status}）：{target}")
        source = in_container(node["host"], node["container"], "python3", "-I", "-B",
                              str(target / PD_DIR / "orchestration/freeze_sources.py"),
                              str(home / "ai-infra-dev"), str(target), json.dumps(revisions), json.dumps(core_revisions), native_dir)
        status = subprocess.run(source, stdin=subprocess.DEVNULL, timeout=600, check=False).returncode
        if status:
            raise RuntimeError(f"{node['host']}/{node['container']} 无法固化源码（{status}）：{target}")
        print("  部署 worktree 共享主仓的 Git 对象；保留主仓，清理实验时先在容器内用 git worktree remove 注销。", flush=True)
        roots[role] = target
    return roots, digest
