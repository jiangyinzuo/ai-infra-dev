"""Resolve the manifest, selected groups and available provenance for inspect."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..deployment import load_deployment, load_snapshot
from ..directories import experiment_directory
from ..network import deployment_networks
from ..provenance import controller_revision
from ..records import read_object
from ..remote_process import checkout_path, container_home
from ..topology import backend_roles
from .report import ScriptReference
from ssh_common.remote import REPO_ROOT


@dataclass
class Context:
    config: dict[str, Any]
    manifest: Path
    groups: tuple[str, ...]
    evidence_directory: Path | None
    runtime_directory: Path | None
    source: dict[str, Any]
    frozen_root: Path | None
    actual_run: bool
    probe: bool = False
    source_manifest: Path | None = None

    def home(self, role: str) -> Path:
        return Path(self.config[role].get("home") or "~")

    def checkout(self, role: str) -> Path:
        remote = (self.source.get("script_snapshot") or {}).get("remote", {}).get(role)
        return Path(remote) if remote else checkout_path(self.home(role))

    def role_runtime(self, role: str) -> Path:
        return experiment_directory(self.config, self.home(role), self.source.get("runtime_id", "manual")) / role

    def script_reference(self, relative: Path, symbol: str, arguments: Sequence[str]) -> ScriptReference:
        if self.frozen_root is not None:
            archived = (self.frozen_root / relative).resolve()
            if archived.is_relative_to(self.frozen_root.resolve()) and archived.is_file():
                return ScriptReference(archived, symbol, arguments)
        if self.evidence_directory is not None:
            commit = self.source.get("ai_infra_dev_commit")
            note = (f"ai-infra-dev commit {commit}:{relative.as_posix()}"
                    if commit and self.frozen_root is None else "历史快照文件不可用，引用当前代码仓的对应实现")
        else:
            note = None
        return ScriptReference(REPO_ROOT / relative, symbol, arguments, note)

    def path_bases(self) -> dict[str, Path]:
        bases: dict[str, Path] = {}
        if self.frozen_root is not None:
            bases["快照"] = self.frozen_root
        if self.evidence_directory is not None:
            bases["实验目录"] = self.evidence_directory
        bases["代码仓"] = REPO_ROOT
        if not any(self.manifest.parent.is_relative_to(root) for root in bases.values()):
            bases["清单目录"] = self.manifest.parent
        return bases

    @classmethod
    def load(cls, *, config: Path | None, evidence: Path | None, groups: Sequence[str] | None,
             probe: bool = False) -> Context:
        if evidence is None:
            if config is None:
                raise ValueError("需要 --config 或 --evidence")
            manifest = config.expanduser().resolve()
            deployment = load_deployment(manifest)
            context = cls(deployment, manifest, tuple(deployment["groups"]), None, None,
                          controller_revision(), None, False, probe=probe, source_manifest=manifest)
        else:
            if probe:
                raise ValueError("--probe 需要 --config，用于采集当前环境")
            context = cls._from_evidence(evidence.expanduser().resolve())
        if groups:
            missing = [group for group in groups if group not in context.groups]
            if missing:
                raise ValueError(f"所选实验组不存在或没有证据：{', '.join(missing)}")
            context.groups = tuple(group for group in context.groups if group in groups)
        if not context.groups:
            raise ValueError("没有可检查的实验组")
        if probe:
            for role, network in zip(backend_roles(context.config), deployment_networks(context.config), strict=True):
                node = context.config[role]
                node["home"] = str(container_home(node))
                node["address"] = network.address
                node.setdefault("env", {}).update(network.env)
        return context

    @classmethod
    def _from_evidence(cls, directory: Path) -> Context:
        manifest = directory / "deployment.yaml"
        if not manifest.is_file():
            raise ValueError(f"复现实验目录缺少运行时部署清单：{manifest}")
        config = load_snapshot(manifest)
        groups = tuple(config["groups"])
        run_record = directory / "run-source.json"
        actual_run = run_record.is_file()
        source = read_object(run_record)
        runtime_marker = directory / "runtime.json"
        legacy_marker = directory / "prepared.json"
        runtime = directory if runtime_marker.is_file() else None
        if runtime is not None:
            source = {**read_object(runtime_marker), **source}
        if actual_run:
            groups = tuple(group for group in groups if (directory / group).is_dir()) or tuple(source.get("groups", groups))
            if runtime is None and source.get("prepared_dir"):
                runtime = Path(source["prepared_dir"])
                source = {**read_object(runtime / "prepared.json"), **source}
        elif runtime is not None:
            selected = source.get("groups", source.get("prepared_groups", groups))
            groups = tuple(group for group in groups if group in selected)
        elif legacy_marker.is_file():
            runtime = directory
            source = read_object(legacy_marker)
            groups = tuple(source.get("prepared_groups", groups))
        snapshot = (source.get("script_snapshot") or {}).get("local")
        frozen_root = runtime / snapshot if runtime is not None and isinstance(snapshot, str) else None
        original = source.get("source_manifest")
        return cls(config, manifest, groups, directory, runtime, source, frozen_root, actual_run,
                   source_manifest=Path(original).expanduser() if isinstance(original, str) else None)
