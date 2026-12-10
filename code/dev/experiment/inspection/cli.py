"""Coordinate one complete, engine-neutral reproduction report."""

from __future__ import annotations

import argparse
import hashlib
import sys

from ssh_common.remote import REPO_ROOT
from ssh_common.terminal import title

from ..topology import backend_roles
from .context import Context
from .registry import build_plan
from .render import render
from .report import Command, Report


def _add_control_steps(ctx: Context, report: Report) -> None:
    """Report the single run entrypoint and native reproducibility commands."""
    entry = [sys.executable, "-EP", "-B", str(REPO_ROOT / "code/dev"), "experiment", "run"]
    runtime = ctx.runtime_directory
    source_manifest = ctx.source_manifest
    if ctx.actual_run and (invocation := ctx.source.get("run_invocation")):
        report.add_command(Command("orchestration", "experiment run", invocation, status="运行记录中的命令"))
    elif runtime is not None and ctx.source.get("runtime_id") and not ctx.frozen_root and not ctx.actual_run:
        report.add_command(Command("orchestration", "experiment run", [*entry, "--runtime-dir", str(runtime)],
                                   status="准备完成，可继续启动服务"))
    elif source_manifest is not None and source_manifest.is_file():
        selections = [()] if ctx.groups == tuple(ctx.config["groups"]) else [("--group", group) for group in ctx.groups]
        for flags in selections:
            report.add_command(Command("orchestration", "experiment run",
                                       [*entry, "--config", str(source_manifest), *flags]))


def _add_hosts(ctx: Context, report: Report, roles: tuple[str, ...]) -> None:
    hosts = {}
    for role in roles:
        node = ctx.config[role]
        hosts[role] = {
            "host": node["host"],
            "container": node["container"],
            "image": node.get("image"),
            "devices": node.get("devices"),
            "address": node.get("address"),
        }
        if ctx.runtime_directory is not None:
            container_log = ctx.runtime_directory / f"{role}-container-prepare.log"
            if container_log.is_file():
                hosts[role]["container_setup_log"] = report.local_path(container_log)
            for group in ctx.groups:
                runtime_log = ctx.runtime_directory / "setup-logs" / group / f"{role}-prepare.log"
                if runtime_log.is_file():
                    hosts[role].setdefault("runtime_setup_logs", {})[group] = report.local_path(runtime_log)
    report.facts["部署目标"] = hosts
    if ctx.runtime_directory is not None:
        host_log = ctx.runtime_directory / "host-prepare.log"
        if host_log.is_file():
            report.facts["宿主机准备日志"] = report.local_path(host_log)


def _summarize_environment(ctx: Context, report: Report, roles: tuple[str, ...]) -> None:
    if ctx.evidence_directory is None and not ctx.probe:
        report.facts["实机信息"] = "--probe 可采集当前主机、NPU、镜像、网络和软件信息。"
        return
    summary = {}
    for group in ctx.groups:
        for role in roles:
            sample = report.samples.get(group, {}).get(role)
            if not isinstance(sample, dict):
                summary.setdefault(group, {})[role] = {
                    "采集状态": "原始 prepare/run 记录没有保存主机、NPU、Docker 镜像 ID 或软件版本采样。"
                }
                continue
            host = sample.get("host") or {}
            npu = host.get("npu") or {}
            container = sample.get("container") or {}
            docker = container.get("docker") or {}
            software = sample.get("software") or {}
            model = sample.get("model") or {}
            summary.setdefault(group, {})[role] = {
                "host": {key: host.get(key) for key in ("hostname", "os", "architecture", "kernel") if host.get(key)},
                "npu": {key: npu.get(key) for key in ("generation", "model", "driver") if npu.get(key)},
                "container": {"hostname": (container.get("facts") or {}).get("hostname"),
                              "python": (container.get("facts") or {}).get("python"),
                              "selected_python": (container.get("selected_python") or {}).get("path"),
                              "image": docker.get("configured_image"), "image_id": docker.get("image_id"),
                              "image_digests": docker.get("repo_digests"), "network": docker.get("network")},
                "software_versions": software.get("versions") or {},
                "software_origins": software.get("import_origins") or {},
                "package_revisions": software.get("package_revisions") or {},
                "source_revisions": sample.get("git") or {},
                "CANN": (sample.get("cann") or {}).get("version"),
                "model": {key: model.get(key) for key in
                          ("path", "filesystem", "index_shards", "index_total_bytes") if model.get(key) is not None},
                "configs": [{key: item[key] for key in ("path", "size_bytes", "sha256", "error") if key in item}
                            for item in sample.get("configs") or ()],
                "probe_errors": sample.get("errors") or [],
            }
    if summary:
        report.facts["实机环境"] = summary


def _show_manifest(ctx: Context) -> None:
    manifest, source_manifest = ctx.manifest, ctx.source_manifest
    if ctx.actual_run:
        kind = "运行记录"
    elif ctx.frozen_root is not None:
        kind = "历史部署清单"
    elif ctx.runtime_directory is not None:
        kind = "运行目录部署清单"
    else:
        kind = "部署计划"
    print(title("【experiment inspect · 实验复现】"))
    with manifest.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if source_manifest is not None and source_manifest == manifest:
        print(f"Pkl 部署清单：{manifest}（SHA-256 {digest}）")
    else:
        print(f"{kind}：{manifest}（SHA-256 {digest}）")
    if source_manifest is not None and source_manifest.is_file() and source_manifest != manifest:
        with source_manifest.open("rb") as stream:
            current_source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = ctx.source.get("source_manifest_sha256")
        print(f"原始 Pkl 清单：{source_manifest}（SHA-256 {expected or current_source_digest}）")
        if expected and current_source_digest != expected:
            print(f"警告：当前原始 Pkl SHA-256={current_source_digest}，与运行记录={expected} 不同；按运行目录中的 deployment.yaml 和原生配置复现。")
    elif source_manifest is not None and source_manifest != manifest:
        print(f"原始 Pkl 清单路径已不可用：{source_manifest}")
        print("按运行目录中的 deployment.yaml、原生配置和命令复现实验。")
    print(f"服务模型名：{ctx.config.get('served_model', '未记录')}\n实验组：{', '.join(ctx.groups)}")


def inspect_experiment(args: argparse.Namespace) -> int:
    ctx = Context.load(config=args.config, evidence=args.evidence, groups=args.group, probe=args.probe)
    _show_manifest(ctx)
    report = build_plan(ctx)
    roles = backend_roles(ctx.config)
    _summarize_environment(ctx, report, roles)
    _add_hosts(ctx, report, roles)
    _add_control_steps(ctx, report)
    if ctx.source_manifest is None and ctx.evidence_directory is not None:
        report.facts["原始 Pkl 清单"] = "运行记录未保存原始 Pkl 路径或哈希；可从运行目录中的 deployment.yaml、原生配置和命令复现实验。"
    version = {"ai-infra-dev commit": ctx.source.get("ai_infra_dev_commit", "未记录")}
    if "experiment_files_dirty" in ctx.source:
        version["本地脚本有未提交改动"] = ctx.source["experiment_files_dirty"]
    if digest := (ctx.source.get("script_snapshot") or {}).get("remote_bundle_sha256"):
        version["远端快照 SHA-256"] = digest
    report.facts["脚本版本"] = version
    render(report, preview=ctx.evidence_directory is None)
    return 0
