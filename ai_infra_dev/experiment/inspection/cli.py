"""Human-friendly pre-flight summary for `experiment inspect --config FILE.pkl`."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ai_infra_dev.aisbench.plan import Stage, perf_stage_parts, stages
from ai_infra_dev.common.remote import REPO_ROOT
from ai_infra_dev.common.vllm_config import parallelism, scenario_file

from ..cli import deployment_overrides, parse_groups
from ..deployment import ascend_worktree, core_worktree, load_deployment
from ..memcache_meta_service import memcache_roles
from ..network import deployment_networks
from ..orchestration import host_prepare
from ..orchestration.benchmark import dataset_cache
from ..remote_process import container_home
from ..topology import backend_roles, client_role, endpoint_port
from ..vllm_ascend import deploy


def _uncertain(reason: str) -> str:
    return f"<不确定（{' '.join(str(reason).split())}）>"


def _compact_path(path: Path) -> str:
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else str(resolved)


def _human_tokens(value: Any) -> str:
    if type(value) is not int:
        return str(value)
    if value >= 1024 * 1024 and value % (1024 * 1024) == 0:
        return f"{value // (1024 * 1024)}M"
    if value >= 1024 and value % 1024 == 0:
        return f"{value // 1024}K"
    return str(value)


def _format_devices(devices: Any) -> str:
    if isinstance(devices, int):
        return f"自动 {devices} 卡"
    if isinstance(devices, list) and devices:
        if len(devices) >= 3 and devices == list(range(devices[0], devices[0] + len(devices))):
            return f"{devices[0]}..{devices[-1]} ({len(devices)}卡)"
        return f"{','.join(map(str, devices))} ({len(devices)}卡)"
    return str(devices)


def _describe_host_plan(plan: dict[str, Any] | None) -> str:
    if not isinstance(plan, dict):
        return "未检查"
    action = plan.get("action")
    if action == "reuse":
        return "已运行，可直接复用"
    if action == "recover-and-start":
        return "已停止，run 时恢复启动"
    if action == "create":
        return "尚未创建，需拉取镜像" if plan.get("pull_min_free_bytes") is not None else "尚未创建（已有镜像）"
    if action == "unreachable":
        detail = plan.get("error") or "无法连接宿主机"
        return _uncertain(detail if "宿主机" in str(detail) else f"无法连接宿主机：{detail}")
    if action == "skipped":
        return _uncertain(str(plan.get("reason") or "已跳过检查"))
    return str(action or "未检查")


def _short_image(image: str) -> str:
    return image.rsplit("/", 1)[-1]


def _format_image_selection(config: dict[str, Any], roles: tuple[str, ...]) -> str:
    selection = config.get("image_selection")
    images = sorted({_short_image(str(config[role]["image"])) for role in roles if config[role].get("image")})
    image_label = ", ".join(images) if images else "?"
    if not isinstance(selection, dict):
        return f"{image_label}（显式指定）"
    mode = selection.get("mode")
    if mode == "auto":
        tag = selection.get("tag") or image_label
        notes = []
        if cached := selection.get("cached_hosts"):
            notes.append(f"已缓存: {', '.join(cached)}")
        if pull := selection.get("pull_hosts"):
            notes.append(f"需拉取: {', '.join(pull)}")
        suffix = f"（{'；'.join(notes)}）" if notes else "（自动匹配）"
        return f"auto → {tag}{suffix}"
    if mode == "unresolved":
        detail = selection.get("detail") or selection.get("reason") or "远端查询失败"
        return f"auto（远端不可达，离线预览）{_uncertain(detail)}"
    return f"{image_label}（显式指定）"


def _probe_hosts(config: dict[str, Any], roles: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    selection = config.get("image_selection") or {}
    if selection.get("mode") == "unresolved":
        unreachable = selection.get("unreachable_hosts") or {}
        reason = selection.get("reason") or "镜像未确定"
        return {
            role: (
                {"action": "unreachable", "error": unreachable[config[role]["host"]]}
                if config[role]["host"] in unreachable
                else {"action": "skipped", "reason": f"镜像与容器名未确定（{reason}）"}
            )
            for role in roles
        }
    with TemporaryDirectory(prefix="experiment-inspect-") as directory:
        host_plans = host_prepare.prepare_hosts(
            config, Path(directory), check_only=True, allow_unreachable=True,
        ) or {}
    live_roles: set[str] = set()
    for role in roles:
        if host_plans.get(role, {}).get("action") != "reuse":
            continue
        try:
            config[role]["home"] = str(container_home(config[role]))
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            host_plans[role] = {"action": "unreachable", "error": " ".join(str(error).split())}
        else:
            live_roles.add(role)
    if set(roles).issubset(live_roles):
        try:
            networks = deployment_networks(config)
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            print(f"警告：探测容器网络失败（{error}），地址回退为未探测。", flush=True)
        else:
            for role, network in zip(roles, networks, strict=True):
                config[role]["address"] = network.address
    return host_plans


def _summarize_connector(entry: dict[str, Any], *, mirror: bool = False) -> str:
    name = str(entry.get("kv_connector") or "unknown")
    extra = entry.get("kv_connector_extra_config") or {}
    if name == "MultiConnector":
        children = [
            _summarize_connector(child, mirror=mirror)
            for child in extra.get("connectors") or ()
            if isinstance(child, dict)
        ]
        return " + ".join(children)
    short = {
        "MooncakeConnectorV2": "Mooncake",
        "AscendStoreConnector": "MemCache",
        "HiSparseConnector": "HiSparse",
    }.get(name, name.removesuffix("Connector"))
    tags: list[str] = []
    if extra.get("use_layerwise"):
        tags.append("lw")
    if (buf := extra.get("layerwise_num_shared_buffers")) is not None:
        tags.append(f"buf={buf}")
    if (pool := extra.get("host_pool_gib")) is not None:
        tags.append(f"{pool}G")
    if name == "HiSparseConnector" and mirror:
        tags.append("mirror")
    return f"{short}({','.join(tags)})" if tags else short


def _topo_label(cfg: dict[str, Any], role: str) -> str:
    sizes = parallelism(cfg, role)
    parts = [f"TP{sizes['tensor-parallel-size']}", f"DP{sizes['data-parallel-size']}"]
    for prefix, key in (
        ("PP", "pipeline-parallel-size"),
        ("PCP", "prefill-context-parallel-size"),
        ("DCP", "decode-context-parallel-size"),
    ):
        if sizes[key] > 1:
            parts.append(f"{prefix}{sizes[key]}")
    return " ".join(parts)


def _exec_mode(cfg: dict[str, Any]) -> str:
    if cfg.get("enforce-eager"):
        return "eager"
    if mode := (cfg.get("compilation-config") or {}).get("cudagraph_mode"):
        return str(mode)
    return "default"


def _kv_summary(cfg: dict[str, Any]) -> str:
    transfer = cfg.get("kv-transfer-config")
    hs = (cfg.get("attention-config") or {}).get("hisparse_config")
    mirror = isinstance(hs, dict) and bool(hs.get("eager_host_mirror"))
    if isinstance(transfer, dict):
        return _summarize_connector(transfer, mirror=mirror)
    if isinstance(hs, dict):
        return "HiSparse(mirror)" if mirror else "HiSparse"
    return "-"


@dataclass(frozen=True)
class _GroupSummary:
    name: str
    ascend: str
    core: str
    fields: dict[str, str]


def _extract_group_summaries(
    config: dict[str, Any], groups: tuple[str, ...], roles: tuple[str, ...], manifest_dir: Path
) -> list[_GroupSummary]:
    split = len(roles) > 1
    rows: list[_GroupSummary] = []
    for group in groups:
        scenarios: dict[str, dict[str, Any]] = {}
        for role in roles:
            scenarios[role], _ = scenario_file(config["groups"][group][role]["config"], manifest_dir)
        fields: dict[str, str] = {}
        if split:
            p, d = scenarios["prefill"], scenarios["decode"]
            fields["P 并行"] = _topo_label(p, "prefill")
            fields["D 并行"] = _topo_label(d, "decode")
            fields["max_len"] = (
                _human_tokens(p.get("max-model-len"))
                if p.get("max-model-len") == d.get("max-model-len")
                else f"P:{_human_tokens(p.get('max-model-len'))}/D:{_human_tokens(d.get('max-model-len'))}"
            )
            fields["P batched"] = _human_tokens(p.get("max-num-batched-tokens", "-"))
            fields["D batched"] = _human_tokens(d.get("max-num-batched-tokens", "-"))
            fields["seqs"] = (
                str(p.get("max-num-seqs", "-"))
                if p.get("max-num-seqs") == d.get("max-num-seqs")
                else f"{p.get('max-num-seqs', '-')}/{d.get('max-num-seqs', '-')}"
            )
            fields["KV dtype"] = (
                str(p.get("kv-cache-dtype", "-"))
                if p.get("kv-cache-dtype") == d.get("kv-cache-dtype")
                else f"P:{p.get('kv-cache-dtype', '-')}/D:{d.get('kv-cache-dtype', '-')}"
            )
            fields["执行模式"] = f"P:{_exec_mode(p)} / D:{_exec_mode(d)}"
            fields["P KV"] = _kv_summary(p)
            fields["D KV"] = _kv_summary(d)
            layerwise = deploy._uses_layerwise_mooncake(d.get("kv-transfer-config"))
            fields["调度"] = "cdp" if layerwise else "cpcd"
        else:
            s = scenarios["server"]
            fields["并行"] = _topo_label(s, "server")
            fields["max_len"] = _human_tokens(s.get("max-model-len", "-"))
            fields["batched"] = _human_tokens(s.get("max-num-batched-tokens", "-"))
            fields["seqs"] = str(s.get("max-num-seqs", "-"))
            fields["KV dtype"] = str(s.get("kv-cache-dtype", "-"))
            fields["执行模式"] = _exec_mode(s)
            fields["KV"] = _kv_summary(s)
        rows.append(_GroupSummary(
            name=group,
            ascend=ascend_worktree(config, group) or "镜像内置",
            core=core_worktree(config, group) or "镜像内置",
            fields=fields,
        ))
    return rows


def _summarize_memcache(config: dict[str, Any], groups: tuple[str, ...], manifest_dir: Path) -> str | None:
    if not memcache_roles(config, groups, manifest_dir):
        return None
    service = config.get("memcache_meta_service")
    if not isinstance(service, dict):
        return "外部池（清单未配置托管 MetaService）"
    owner = service.get("role") or "?"
    ports = service.get("ports") or {}
    port_text = "/".join(f":{p}" for p in ports.values()) if ports else ""
    parts = [f"meta@{owner}" + (f" ({port_text})" if port_text else "")]
    local = service.get("mmc-local.conf") or {}
    if dram := local.get("ock.mmc.local_service.dram.size"):
        parts.append(f"DRAM={dram}")
    if proto := local.get("ock.mmc.local_service.protocol"):
        parts.append(str(proto))
    return "  ".join(parts)


def _compact_config_ref(ref: str) -> str:
    return ref.removeprefix("repo:").removeprefix("ai_infra_dev/")


def _group_benchmark_rows(tasks: list[Stage], *, single_group_offset: int | None) -> list[tuple[str, str, str, str]]:
    """Fold adjacent perf tiers of the same workload family into one readable row."""
    rows: list[tuple[str, str, str, str]] = []
    indexed = list(enumerate(tasks, start=1))

    def family_key(item: tuple[int, Stage]) -> tuple[str, str, bool]:
        _, stage = item
        if stage.kind == "perf" and (parts := perf_stage_parts(stage.id)):
            return ("perf", parts[0], stage.reset_prefix_cache)
        return ("other", stage.id, stage.reset_prefix_cache)

    for (kind, family, reset_cache), group_iter in groupby(indexed, key=family_key):
        items = list(group_iter)
        first_idx, last_idx = items[0][0], items[-1][0]
        if single_group_offset is not None:
            start, end = single_group_offset + first_idx, single_group_offset + last_idx
            step_label = f"Step {start}" if start == end else f"Step {start}..{end}"
        else:
            step_label = f"+{first_idx}" if first_idx == last_idx else f"+{first_idx}..+{last_idx}"
        if kind == "perf":
            tiers: list[str] = []
            for _, stage in items:
                if stage.batch_size is None:
                    tiers.append("auto")
                elif stage.num_prompts is not None and stage.num_prompts != stage.batch_size:
                    tiers.append(f"{stage.batch_size}(n={stage.num_prompts})")
                else:
                    tiers.append(str(stage.batch_size))
            load_text = "c=" + ", ".join(tiers) if tiers != ["auto"] else "auto"
            if reset_cache:
                load_text += " [reset_prefix_cache]"
            configs = [_compact_config_ref(stage.config) for _, stage in items]
            if len(configs) == 1:
                cfg_text = configs[0]
            else:
                parents = {Path(c).parent.as_posix() for c in configs}
                if len(parents) == 1:
                    stems = [Path(c).stem for c in configs]
                    cfg_text = f"{next(iter(parents))}/{{{','.join(stems)}}}.py"
                else:
                    cfg_text = f"{configs[0]} 等 {len(configs)} 项"
            rows.append((step_label, family, load_text, cfg_text))
        else:
            stage = items[0][1]
            detail = "accuracy"
            if stage.num_prompts is not None:
                detail += f" (n={stage.num_prompts})"
            if reset_cache:
                detail += " [reset_prefix_cache]"
            rows.append((step_label, stage.id, detail, _compact_config_ref(stage.config)))
    return rows


def _render_run_command(
    manifest: Path, overrides: dict[str, str], all_groups: tuple[str, ...], selected: tuple[str, ...]
) -> str:
    cmd = ["python3", "~/ai-infra-dev", "experiment", "run", "--config", _compact_path(manifest)]
    for key, value in overrides.items():
        cmd.extend((f"--{key}", value))
    if selected != all_groups:
        for group in selected:
            cmd.extend(("--group", group))
    return " ".join(shlex.quote(word) if word != "~/ai-infra-dev" else word for word in cmd)


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


class _Printer:
    """Render clean aligned tables with Rich when available, switching to cards on narrow terminals."""

    def __init__(self) -> None:
        self._rich = None
        self.width = shutil.get_terminal_size((140, 40)).columns if sys.stdout.isatty() else 160
        try:
            from rich import box
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table
            from rich.text import Text

            kwargs: dict[str, Any] = {"file": sys.stdout, "highlight": False, "markup": False, "soft_wrap": True}
            if not sys.stdout.isatty():
                kwargs["width"] = 160
            console = Console(**kwargs)
            self.width = console.width
            self._rich = (console, box, Panel, Table, Text)
        except ImportError:
            pass

    def header(self, title_text: str, rows: list[tuple[str, str]]) -> None:
        if self._rich is not None:
            console, _box, Panel, Table, Text = self._rich
            grid = Table.grid(padding=(0, 2))
            grid.add_column(style="bold cyan", no_wrap=True)
            grid.add_column(overflow="fold")
            for label, value in rows:
                grid.add_row(label, value)
            console.print(Panel.fit(grid, title=Text(title_text, style="bold"), title_align="left", border_style="blue"))
            return
        print(f"=== {title_text} ===")
        width = max((_display_width(label) for label, _ in rows), default=0)
        for label, value in rows:
            print(f"  {_pad(label, width)}  {value}")

    def section(self, heading: str, note: str | None = None) -> None:
        if self._rich is not None:
            console, _box, _Panel, _Table, Text = self._rich
            line = Text("\n")
            line.append(heading, style="bold cyan")
            if note:
                line.append(" " + note, style="dim")
            console.print(line)
            return
        suffix = f" {note}" if note else ""
        print(f"\n{heading}{suffix}")

    def table(self, headers: list[str], rows: list[list[str]]) -> None:
        if not rows:
            return
        widths = [max(_display_width(h), *(map(_display_width, col))) for h, col in zip(headers, zip(*rows), strict=True)]
        natural_width = sum(widths) + 3 * len(headers)
        if natural_width > self.width and len(headers) >= 3:
            # Narrow terminal: render compact cards instead of slicing words mid-token.
            for row in rows:
                self._card(row[0], list(zip(headers[1:], row[1:], strict=True)))
            return
        if self._rich is not None:
            console, box, _Panel, Table, _Text = self._rich
            tbl = Table(box=box.SIMPLE_HEAD, pad_edge=False, padding=(0, 1), header_style="bold")
            for header in headers:
                tbl.add_column(header, no_wrap=True)
            for row in rows:
                tbl.add_row(*row)
            console.print(tbl)
            return
        print("  " + "  ".join(_pad(h, w) for h, w in zip(headers, widths, strict=True)))
        print("  " + "  ".join("-" * w for w in widths))
        for row in rows:
            print("  " + "  ".join(_pad(cell, w) for cell, w in zip(row, widths, strict=True)))

    def _card(self, heading: str, pairs: list[tuple[str, str]]) -> None:
        if self._rich is not None:
            console, _box, _Panel, _Table, Text = self._rich
            console.print(Text(f"  • {heading}", style="bold"))
            label_w = max((_display_width(k) for k, _ in pairs), default=0)
            for key, value in pairs:
                line = Text("      ")
                line.append(_pad(key, label_w) + "  ", style="dim")
                line.append(value)
                console.print(line)
            return
        print(f"  • {heading}")
        label_w = max((_display_width(k) for k, _ in pairs), default=0)
        for key, value in pairs:
            print(f"      {_pad(key, label_w)}  {value}")

    def line(self, text: str, *, dim: bool = False) -> None:
        if self._rich is not None:
            console, _box, _Panel, _Table, Text = self._rich
            console.print(Text(text, style="dim") if dim else text)
            return
        print(text)


def inspect_experiment(args: argparse.Namespace) -> int:
    manifest = args.config.expanduser().resolve()
    overrides = deployment_overrides(args)
    config = load_deployment(manifest, **overrides, allow_remote_fallback=True)
    all_groups = tuple(config["groups"])
    if requested := parse_groups(args.group):
        missing = [group for group in requested if group not in all_groups]
        if missing:
            raise ValueError(f"所选实验组不存在：{', '.join(missing)}")
        selected_groups = tuple(group for group in all_groups if group in requested)
    else:
        selected_groups = all_groups

    roles = backend_roles(config)
    split = len(roles) > 1
    host_plans = _probe_hosts(config, roles)
    summaries = _extract_group_summaries(config, selected_groups, roles, manifest.parent)
    printer = _Printer()

    # 1. Overview card
    tiny = config.get("tiny_random")
    model_paths = sorted({config[role]["model"] for role in roles})
    model_desc = f"{config.get('served_model', '?')}  (tiny-random, {', '.join(model_paths)})" if tiny else (
        f"{config.get('served_model', '?')}  ({', '.join(model_paths)})"
    )
    overview = [
        ("模型", model_desc),
        ("镜像", _format_image_selection(config, roles)),
    ]
    unique_ascend = {s.ascend for s in summaries}
    unique_core = {s.core for s in summaries}
    if len(unique_ascend) == 1 and len(unique_core) == 1:
        overview.append(("源码", f"worktree={next(iter(unique_ascend))}   core={next(iter(unique_core))}"))
    if memcache := _summarize_memcache(config, selected_groups, manifest.parent):
        overview.append(("缓存池", f"MemCache {memcache}"))
    if split:
        overview.append(("调度器", f"{deploy.MINDIE_MOTOR_COORD} (:{endpoint_port(config)})"))
    printer.header(f"experiment inspect · {_compact_path(manifest)}", overview)

    # 2. Deployment targets
    containers = {config[role].get("container") for role in roles}
    shared_container = next(iter(containers)) if len(containers) == 1 else None
    target_headers = ["角色", "宿主机:端口", "设备", "地址", "容器状态"]
    if not shared_container:
        target_headers.insert(2, "容器")
    target_rows: list[list[str]] = []
    for role in roles:
        node = config[role]
        row = [
            role,
            f"{node['host']}:{node['port']}",
            _format_devices(node["devices"]),
            node.get("address") or "<未探测>",
            _describe_host_plan(host_plans.get(role)),
        ]
        if not shared_container:
            row.insert(2, node.get("container") or _uncertain("镜像未确定"))
        target_rows.append(row)
    printer.section("部署目标", f"（容器: {shared_container or _uncertain('镜像未确定')}）" if shared_container else None)
    printer.table(target_headers, target_rows)

    # 3. Group comparison (hoist identical settings, highlight differences)
    all_keys = list(summaries[0].fields)
    always_show = {"P 并行", "D 并行", "并行", "P KV", "D KV", "KV", "调度"}
    common_notes: list[str] = []
    table_cols: list[str] = []
    if len(unique_ascend) > 1:
        table_cols.append("__ascend__")
    if len(unique_core) > 1:
        table_cols.append("__core__")
    for key in all_keys:
        values = {s.fields[key] for s in summaries}
        if len(summaries) > 1 and len(values) == 1 and key not in always_show:
            val = next(iter(values))
            if val != "-":
                common_notes.append(f"{key}={val}")
        elif any(s.fields[key] != "-" for s in summaries) or key in always_show:
            table_cols.append(key)

    col_labels = ["实验组"] + [
        "worktree" if c == "__ascend__" else ("core" if c == "__core__" else c) for c in table_cols
    ]
    group_rows: list[list[str]] = []
    for s in summaries:
        row = [s.name]
        for c in table_cols:
            if c == "__ascend__":
                row.append(s.ascend)
            elif c == "__core__":
                row.append(s.core)
            else:
                row.append(s.fields[c])
        group_rows.append(row)
    group_note = f"（共 {len(summaries)} 组" + (f"；公共: {', '.join(common_notes)}" if common_notes else "") + "）"
    printer.section("实验组对比" if len(summaries) > 1 else "实验组配置", group_note)
    printer.table(col_labels, group_rows)

    # 4. Benchmark plan
    tasks = stages(config.get("benchmark") or {})
    if tasks:
        client = config[client_role(config)]
        cache = dataset_cache(config, Path(client.get("home") or "~"))
        total_steps = len(tasks) * len(selected_groups)
        single_offset = all_groups.index(selected_groups[0]) * len(tasks) if len(selected_groups) == 1 else None
        plan_note = f"（每组 {len(tasks)} 步，共 {total_steps} 步；cache={cache}）"
        printer.section("测评计划", plan_note)
        if len(selected_groups) > 1:
            indices = {name: i for i, name in enumerate(all_groups, start=1)}
            ranges = []
            for group in selected_groups:
                start = (indices[group] - 1) * len(tasks) + 1
                end = indices[group] * len(tasks)
                ranges.append(f"{group}=Step {start}" if start == end else f"{group}=Step {start}..{end}")
            printer.line("  各组步号：" + "  ".join(ranges), dim=True)
        bench_rows = [list(row) for row in _group_benchmark_rows(tasks, single_group_offset=single_offset)]
        printer.table(["步骤", "任务", "规模", "配置"], bench_rows)
    else:
        printer.section("测评计划", "（无，仅部署模式）")

    # 5. Executable run command
    printer.section("运行命令")
    printer.line("  " + _render_run_command(manifest, overrides, all_groups, selected_groups))
    return 0
