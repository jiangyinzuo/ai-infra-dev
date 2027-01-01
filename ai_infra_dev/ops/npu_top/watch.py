"""只读监测多台宿主机；所有 NPU 持续低于阈值时打印一次通知并退出。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math
import subprocess
import time
from typing import Optional

from ai_infra_dev.common.npu_smi_summary import parse_report
from ai_infra_dev.common.remote import add_host_argument, ssh_arguments

_QUERY_TIMEOUT = 15
_NOTICE = "NPU_LOW_UTILIZATION"


def _sample(
    host: str, expected_cards: Optional[int]
) -> tuple[set[tuple[int, Optional[int]]], int, float]:
    command = ssh_arguments(host, "npu-smi info", tty=False)
    command[1:1] = ["-oBatchMode=yes", "-oConnectTimeout=5"]
    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=_QUERY_TIMEOUT,
        check=True,
    )
    rows, critical_cards = parse_report(result.stdout)
    devices = {(row["npu"], row["chip"]) for row in rows}
    if len(devices) != len(rows):
        raise ValueError("NPU 利用率记录重复")
    cards = {card for card, _ in devices}
    if expected_cards is not None and len(cards) != expected_cards:
        raise ValueError(f"NPU 数量不符：报告 {len(cards)} 张，预期 {expected_cards} 张")
    usage = [row["aicore"] for row in rows]
    if critical_cards - cards or any(value in ("NA", "N/A") for value in usage):
        raise ValueError("NPU 利用率有缺失值")
    # 比较全部芯片；不能用主机平均值掩盖某张忙卡。
    peak = max(map(float, usage))
    if peak > 100:
        raise ValueError(f"NPU 利用率超出范围：{peak:g}%")
    return devices, len(cards), peak


def watch(
    hosts: list[str],
    threshold: float,
    duration: float,
    interval: float,
    expected_cards: Optional[int],
) -> None:
    since = previous = None
    inventory = None
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        while True:
            active = [pool.submit(_sample, host, expected_cards) for host in hosts]
            samples = []
            reports = []
            for host, future in zip(hosts, active):
                try:
                    devices, cards, peak = future.result()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    reports.append(f"{host}: 采样失败 ({error})")
                else:
                    samples.append((devices, peak))
                    reports.append(f"{host}: {cards} 张，最高 {peak:g}%")
            now = time.monotonic()
            current = tuple(devices for devices, _ in samples)
            if len(samples) != len(hosts) or any(
                peak >= threshold for _, peak in samples
            ):
                since = None
            elif (
                since is None
                or current != inventory
                or previous is None
                or now - previous > interval + _QUERY_TIMEOUT + 1
            ):
                # 查询失败或采样间隔太长时，不能把未观测时段算入连续达标时间。
                since = now
            inventory, previous = current, now
            elapsed = 0 if since is None else now - since
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            print(
                f"{stamp} {'; '.join(reports)}；低于 {threshold:g}% 已 {elapsed / 60:.1f} 分钟",
                flush=True,
            )
            if since is not None and elapsed > duration:
                duration_text = f"{', '.join(hosts)} 全部 NPU 低于 {threshold:g}% 已超过 {duration / 60:g} 分钟"
                print(f"{_NOTICE}: {duration_text}。仅通知，未启动任务。", flush=True)
                return
            time.sleep(interval)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_host_argument(parser, required=True, multiple=True)
    parser.add_argument(
        "--below",
        type=float,
        required=True,
        metavar="PERCENT",
        help="严格低于此利用率（%%）",
    )
    parser.add_argument(
        "--minutes", type=float, required=True, help="连续达标时间，单位分钟"
    )
    parser.add_argument(
        "--interval", type=float, default=30, help="采样间隔秒数（默认 30）"
    )
    parser.add_argument(
        "--cards-per-host", type=int, help="每台主机应报告的卡数，少卡时不计时"
    )


def execute(args: argparse.Namespace) -> int:
    if len(set(args.host)) != len(args.host):
        raise ValueError("--host 不能重复")
    if not 0 < args.below <= 100:
        raise ValueError("--below 必须大于 0 且不超过 100")
    if not all(
        math.isfinite(value) and value > 0 for value in (args.minutes * 60, args.interval)
    ):
        raise ValueError("--minutes 和 --interval 必须是有限的正数")
    if args.cards_per_host is not None and args.cards_per_host < 1:
        raise ValueError("--cards-per-host 必须是正整数")
    watch(
        args.host,
        args.below,
        args.minutes * 60,
        args.interval,
        args.cards_per_host,
    )
    return 0
