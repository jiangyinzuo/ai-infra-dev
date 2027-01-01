"""在 WSL 解析 npu-smi info；从 stdin 读取原表，向 stdout 输出精简行。

独立使用：npu-smi info | python3 npu_smi_summary.py
按表头区分芯片级 AICore 与设备级 NPU Util，不按工具版本或卡型号推断。
ChipProcesses / Processes 显示每个 (NPU, Chip) 或设备的可见进程名（无进程为 -，缺表为 N/A）。
设备级表输出 NPUUtil / Processes，不虚构 Chip 编号。
npu-smi 的进程显示上限和容器可见范围可能使可见进程不全。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable
from typing import NamedTuple, TypedDict


class ChipUsage(TypedDict):
    npu: int
    chip: int | None
    aicore: str
    memory: str
    hbm: str
    processes: int | None
    process_names: list[str] | None
    health: str


BUS_ID = re.compile(r"[0-9A-Fa-f]+:[0-9A-Fa-f]+:[0-9A-Fa-f]+\.[0-9A-Fa-f]+")
METRICS = re.compile(
    r"(?P<usage>\d+(?:\.\d+)?|N/A|NA)\s+"
    + r"(?P<memory>(?:\d+|N/A|NA)\s*/\s*(?:\d+|N/A|NA))\s+"
    + r"(?P<hbm>(?:\d+|N/A|NA)\s*/\s*(?:\d+|N/A|NA))"
)


def usage_row(npu: int, chip: int | None, metrics: str, health: str) -> ChipUsage | None:
    match = METRICS.fullmatch(metrics)
    if match is None:
        if health.casefold() == "critical" and all(
            value in ("-", "N/A", "NA", "/") for value in metrics.split()
        ):
            return None
        raise ValueError(f"无法解析利用率和内存：{metrics}")
    return {
        "npu": npu,
        "chip": chip,
        "aicore": match["usage"],
        "memory": re.sub(r"\s*/\s*", " / ", match["memory"]),
        "hbm": re.sub(r"\s*/\s*", " / ", match["hbm"]),
        "processes": None,
        "process_names": None,
        "health": health,
    }


class _CardHealth:
    def __init__(self, include_usage: bool):
        self.card: int | None = None
        self.health = ""
        self.include_usage = include_usage
        self.card_health: dict[int, str] = {}
        self.critical_cards: set[int] = set()

    def set_card(self, card: int, health: str) -> None:
        self.card, self.health = card, health
        self.card_health[card] = health
        if health.casefold() == "critical":
            self.critical_cards.add(card)


class ChipTableParser(_CardHealth):
    """
    NPU / Chip / AICore(%) 表，进程按 (NPU, Chip) 计数。
    Ascend 910采用这种格式。
    """

    def parse_usage(self, fields: list[str]) -> ChipUsage | None:
        ids = fields[0].split()
        if not ids or not ids[0].isdigit():
            return None
        if len(ids) >= 2 and not ids[1].isdigit():
            self.set_card(int(ids[0]), fields[1])
            return None
        if not self.include_usage or len(fields) < 3 or not BUS_ID.fullmatch(fields[1]):
            return None
        if self.card is None:
            raise ValueError("Chip 利用率行之前缺少 NPU 编号")
        return usage_row(self.card, int(ids[0]), " ".join(fields[2:]), self.health)

    def process_key(self, fields: list[str]) -> tuple[int, int] | None:
        ids = fields[0].split()
        if len(ids) == 2 and all(value.isdigit() for value in ids):
            return int(ids[0]), int(ids[1])
        return None


class DeviceTableParser(_CardHealth):
    """
    NPU ID / NPU Util(%) 表，进程按设备计数，无 Chip 列。
    Ascend 950PR采用这种格式。
    """

    def parse_usage(self, fields: list[str]) -> ChipUsage | None:
        if len(fields) >= 3 and fields[0].isdigit():
            self.set_card(int(fields[0]), fields[2])
            return None
        if not self.include_usage or fields[0] or len(fields) < 4:
            return None
        if self.card is None:
            raise ValueError("设备利用率行之前缺少 NPU ID")
        return usage_row(self.card, None, " ".join(fields[3:]), self.health)

    def process_key(self, fields: list[str]) -> tuple[int, None] | None:
        if fields[0].isdigit():
            return int(fields[0]), None
        return None


class _Report(NamedTuple):
    rows: list[ChipUsage]
    critical_cards: set[int]
    pids: dict[tuple[int, int | None], set[int]]
    process_names: dict[tuple[int, int | None], dict[int, str]]
    process_memory_mb: dict[tuple[int, int | None], dict[int, int]]
    has_process_table: bool
    no_process_cards: set[int]
    card_health: dict[int, str]
    device_level: bool


def _parse_report(text: str, *, include_usage: bool = True) -> _Report:
    parser: ChipTableParser | DeviceTableParser
    if "NPU Util(%)" in text:
        parser = DeviceTableParser(include_usage)
    elif "AICore(%)" in text:
        parser = ChipTableParser(include_usage)
    else:
        raise ValueError("未识别到 NPU 利用率表，请检查 npu-smi info 输出格式。")
    rows: list[ChipUsage] = []
    pids: dict[tuple[int, int | None], set[int]] = {}
    process_names: dict[tuple[int, int | None], dict[int, str]] = {}
    process_memory_mb: dict[tuple[int, int | None], dict[int, int]] = {}
    in_processes = False
    no_process_cards: set[int] = set()
    for line in text.splitlines():
        if "Process id" in line and "Process name" in line:
            in_processes = True
            continue
        if not line.strip().startswith("|"):
            continue
        fields = [field.strip() for field in line.strip().split("|")[1:-1]]
        if not fields:
            continue
        no_process = re.fullmatch(r"No running processes found in NPU (\d+)\.?", fields[0])
        if no_process:
            no_process_cards.add(int(no_process[1]))
            continue
        if "Memory-Usage(MB)" in line:
            continue
        if in_processes:
            if not fields[0][:1].isdigit():
                continue
            key = parser.process_key(fields)
            if key is None:
                raise ValueError(f"无法识别进程所属设备：{fields[0]}")
            if len(fields) < 3 or not fields[1].isdigit():
                raise ValueError(f"NPU 进程信息不完整：{fields[0]}")
            pid = int(fields[1])
            pids.setdefault(key, set()).add(pid)
            process_names.setdefault(key, {})[pid] = fields[2] or "unknown"
            if len(fields) >= 4 and fields[3].isdigit():
                process_memory_mb.setdefault(key, {})[pid] = int(fields[3])
        elif len(fields) >= 2:
            row = parser.parse_usage(fields)
            if row is not None:
                rows.append(row)
    if include_usage and not rows and not parser.critical_cards:
        raise ValueError("未识别到 NPU 利用率表，请检查 npu-smi info 输出格式。")
    for row in rows:
        key = (row["npu"], row["chip"])
        if in_processes or row["npu"] in no_process_cards:
            row["processes"] = len(pids.get(key, ()))
            row["process_names"] = list(dict.fromkeys(process_names.get(key, {}).values()))
    return _Report(rows, parser.critical_cards, pids, process_names, process_memory_mb,
                   in_processes, no_process_cards, parser.card_health,
                   isinstance(parser, DeviceTableParser))


def parse_report(text: str) -> tuple[list[ChipUsage], set[int]]:
    """按表头解析利用率，并单独保留未必报告利用率的 Critical 卡。"""
    report = _parse_report(text)
    return report.rows, report.critical_cards


def format_row(row: ChipUsage) -> str:
    usage = row["aicore"]
    if usage not in ("N/A", "NA"):
        usage += "%"
    names = row["process_names"]
    processes = "N/A" if names is None else (",".join(names) or "-")
    device = f"NPU={row['npu']}"
    metric = "NPUUtil" if row["chip"] is None else "AICore"
    process_label = "Processes" if row["chip"] is None else "ChipProcesses"
    if row["chip"] is not None:
        device += f" Chip={row['chip']}"
    return (
        f"{device} {metric}={usage} "
        + f"Memory={row['memory']} MB HBM={row['hbm']} MB "
        + f"{process_label}={processes}"
    )


def idle_cards(rows: Iterable[ChipUsage]) -> list[int]:
    """同一卡的所有已报告芯片都健康、利用率为零且无可见进程。"""
    cards: dict[int, bool] = {}
    for row in rows:
        usage = row["aicore"]
        idle = (
            row["health"] == "OK" and usage not in ("N/A", "NA")
            and float(usage) == 0 and row["processes"] == 0
        )
        cards[row["npu"]] = cards.get(row["npu"], True) and idle
    return sorted(card for card, idle in cards.items() if idle)


def parse_mapping(text: str) -> dict[int, tuple[int, int]]:
    """A3 使用 Chip Logic ID，A5 的设备级映射使用 NPU ID。"""
    lines = [line.strip().strip("|").strip() for line in text.splitlines()]
    for i, line in enumerate(lines):
        if "NPU ID" in line and "Chip ID" in line:
            header = re.split(r"\s{2,}|\s*\|\s*", line)
            break
    else:
        raise RuntimeError("npu-smi -m must report NPU ID and Chip ID")
    # 仅接受已知的设备级表头，避免把缺少逻辑 ID 的多芯片卡误当成单个设备。
    device_level = header == [
        "NPU ID",
        "Slot ID",
        "Chip ID",
        "Chip Phy-ID",
        "Chip Name",
    ]
    try:
        card, chip = header.index("NPU ID"), header.index("Chip ID")
        logic = card if device_level else header.index("Chip Logic ID")
    except ValueError as exc:
        raise RuntimeError("Unrecognized npu-smi -m header") from exc
    mapping = {}
    physical_ids = set()
    for line in lines[i + 1 :]:
        fields = line.replace("|", " ").split()
        if not fields or not fields[0].isdigit():
            continue
        if len(fields) <= max(card, chip, logic):
            raise RuntimeError("Incomplete npu-smi mapping row")
        if fields[logic] == "-":
            continue
        if not all(fields[index].isdigit() for index in (card, chip, logic)):
            raise RuntimeError("Invalid npu-smi mapping row")
        key = (int(fields[card]), int(fields[chip]))
        device = int(fields[logic])
        if device in mapping or key in physical_ids:
            raise RuntimeError("Ambiguous npu-smi mapping")
        mapping[device] = key
        physical_ids.add(key)
    if not mapping:
        raise RuntimeError("No runtime devices in npu-smi mapping")
    return mapping


def _probe_runtime(query: Callable[..., str], *, include_usage: bool):
    """Read npu-smi info and resolve global runtime IDs for either table format."""
    try:
        report = _parse_report(query(), include_usage=include_usage)
    except ValueError as exc:
        raise RuntimeError(f"Cannot parse NPU occupancy: {exc}") from exc
    mapping = ({card: (card, None) for card in report.card_health}
               if report.device_level else parse_mapping(query("-m")))
    return report, mapping


def runtime_inventory(query: Callable[..., str]):
    """Return measured usage rows and the global IDs available for strict selection."""
    report, mapping = _probe_runtime(query, include_usage=True)
    rows = report.rows
    if not rows:
        raise RuntimeError("Cannot parse NPU occupancy: 未识别到 NPU 利用率表，请检查 npu-smi info 输出格式。")
    reported = {(row["npu"], row["chip"]): row for row in rows}
    if len(reported) != len(rows):
        raise RuntimeError("Duplicate NPU occupancy rows")
    if report.device_level and len(reported) != len(mapping):
        # A5 may report a Critical card's health without any utilization row.
        mapping = {device: key for device, key in mapping.items() if key in reported}
    return reported, mapping


def require_unoccupied_devices(
    query: Callable[..., str],
    devices: Iterable[int],
    *,
    allow_low_activity_processes: bool = False,
    max_process_memory_mb: int = 4096,
    max_utilization_percent: float = 3.0,
) -> list[str]:
    """Strict by default; optionally allow small processes below a utilization cap."""
    report, mapping = _probe_runtime(query, include_usage=allow_low_activity_processes)
    pids_by_card: dict[int, set[int]] = {}
    memory_by_card: dict[int, dict[int, int]] = {}
    for (card, _), pids in report.pids.items():
        pids_by_card.setdefault(card, set()).update(pids)
    for (card, _), process_memory in report.process_memory_mb.items():
        card_memory = memory_by_card.setdefault(card, {})
        for pid, memory in process_memory.items():
            card_memory[pid] = card_memory.get(pid, 0) + memory

    checked, errors = [], []
    for device in devices:
        if device not in mapping:
            errors.append(f"Runtime={device} 未报告该设备")
            continue
        card, chip = mapping[device]
        label = f"Runtime={device} NPU={card}" + (f" Chip={chip}" if chip is not None else "")
        if pids := pids_by_card.get(card):
            if not allow_low_activity_processes:
                errors.append(f"{label} 已占用，PID={','.join(map(str, sorted(pids)))}")
                continue
            process_memory = memory_by_card.get(card, {})
            usage = [row["aicore"] for row in report.rows if row["npu"] == card]
            memory_mb = sum(process_memory.values())
            if set(process_memory) != pids:
                errors.append(f"{label} 进程显存信息不完整，PID={','.join(map(str, sorted(pids)))}")
            elif not usage or any(value in ("N/A", "NA") for value in usage):
                errors.append(f"{label} NPU 利用率信息不完整")
            elif memory_mb > max_process_memory_mb:
                errors.append(f"{label} 进程显存 {memory_mb} MiB 超过允许值 {max_process_memory_mb} MiB")
            elif max(map(float, usage)) > max_utilization_percent:
                errors.append(f"{label} NPU 利用率超过允许值 {max_utilization_percent:g}%")
            else:
                health = report.card_health.get(card)
                checked.append(
                    f"{label} Processes={len(pids)} ProcessMemory={memory_mb}MiB "
                    + f"NPUUtil<={max_utilization_percent:g}%"
                    + (f" Health={health}" if health else "")
                )
        elif not report.has_process_table and card not in report.no_process_cards:
            errors.append(f"{label} 缺少进程信息")
        else:
            health = report.card_health.get(card)
            checked.append(f"{label} Processes=0" + (f" Health={health}" if health else ""))
    if errors:
        raise RuntimeError("\n".join(errors))
    return checked




def rank_hosts(results: dict) -> list[str]:
    ranked = []
    failed = []
    critical = []
    for host, result in results.items():
        if result.get("rc") != 0:
            failed.append(host)
            continue
        summary = json.loads(result["stdout"])
        ranked.append((host, summary["idle_cards"], summary["total_cards"]))
        critical.extend((host, card) for card in summary.get("critical_cards", ()))
    ranked.sort(key=lambda item: (-len(item[1]), item[0]))
    lines = ["空闲卡最多的服务器 TOP10（无可见进程）"]
    for index, (host, cards, total) in enumerate(ranked[:10], 1):
        ids = ",".join(map(str, cards)) or "-"
        lines.append(f"{index:2}. {host} IdleCards={len(cards)}/{total} NPU=[{ids}]")
    if not ranked:
        lines.append("无成功查询的服务器")
    if critical:
        lines.append("Critical NPU 健康告警（物理卡）")
        lines.extend(f"{host} NPU={card} Health=Critical" for host, card in sorted(critical))
    if failed:
        lines.append("查询失败或未获得有效汇总：" + ", ".join(sorted(failed)))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--json", action="store_true", help="输出结构化汇总供 Ansible 使用"
    )
    mode.add_argument(
        "--rank", action="store_true", help="读取主机汇总结果 JSON，输出 TOP10"
    )
    args = parser.parse_args()
    try:
        text = sys.stdin.read()
        if args.rank:
            for line in rank_hosts(json.loads(text)):
                print(line)
            return 0
        report = _parse_report(text)
        lines = [format_row(row) for row in report.rows]
        if args.json:
            cards = report.critical_cards | {row["npu"] for row in report.rows}
            known = cards if report.has_process_table else cards & report.no_process_cards
            cards_with_processes = {card for card, _ in report.pids}
            print(
                json.dumps(
                    {
                        "rows": report.rows,
                        "lines": lines,
                        "idle_cards": sorted(known - cards_with_processes),
                        "total_cards": len(cards),
                        "critical_cards": sorted(report.critical_cards),
                    }
                )
            )
        else:
            for line in lines:
                print(line)
            for card in sorted(report.critical_cards):
                print(f"NPU={card} Health=Critical")
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
