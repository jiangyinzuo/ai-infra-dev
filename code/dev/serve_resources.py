"""Local model selection and fail-closed accelerator occupancy checks.

NPU IDs remain global ASCEND runtime IDs from ``npu-smi info -m``. By default,
an idle card requires all sibling chips to be idle. NVIDIA indices are nvidia-smi
indices, never CUDA ordinals; selected GPUs are returned as full UUIDs.
Visibility masks restrict selection without renumbering it. Numeric CUDA masks
require an existing CUDA_DEVICE_ORDER=PCI_BUS_ID; otherwise use UUID masks.
MIG is unsupported.
Occupancy is a snapshot, not a reservation; process visibility can be container-limited.
GPU idle means no compute processes and zero utilization, not zero used memory:
display/driver allocations can remain and reduce the memory available to vLLM.
Unknown devices and incomplete telemetry are errors; the CLI resource selects the platform.
"""

import csv
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
from collections.abc import Callable
from typing import NamedTuple, TextIO

ROOT = Path(__file__).resolve().parents[2]


def load_npu_summary():
    path = ROOT / "ssh/npu-top/npu_smi_summary.py"
    spec = importlib.util.spec_from_file_location("serve_npu_summary", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _discover_models() -> list[str]:
    # models imports ai_infra_dev.common; use the repository root and container-dev paths.
    for path in (ROOT, ROOT / "ssh/container-dev"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    from models import discover_models

    return discover_models()


def _select_model(options: list[str]) -> str:
    if not options:
        raise RuntimeError("No model candidates available")
    fzf = Path.home() / "plugged/fzf/bin/fzf"
    if (
        sys.stdin.isatty()
        and sys.stdout.isatty()
        and fzf.is_file()
        and os.access(fzf, os.X_OK)
    ):
        try:
            result = subprocess.run(
                [str(fzf), "--prompt", "Model: "],
                input="\n".join(options) + "\n",
                text=True,
                stdout=subprocess.PIPE,
                check=False,
            )
        except OSError as exc:
            raise RuntimeError(f"Cannot execute fzf: {exc}") from exc
        if result.returncode in (1, 130):
            raise EOFError("Selection cancelled")
        if result.returncode:
            raise RuntimeError(f"fzf failed with exit code {result.returncode}")
        selected = result.stdout.splitlines()
        if not selected:
            raise EOFError("Selection cancelled")
        if len(selected) != 1 or selected[0] not in options:
            raise RuntimeError("fzf returned an invalid model selection")
        return selected[0]
    print(
        "Using numbered selection (fzf missing/not executable or terminal is not a TTY).",
        file=sys.stderr,
    )
    for index, value in enumerate(options, 1):
        print(f"{index}. {value}", file=sys.stderr)
    while True:
        answer = input("Model [number, q cancels]: ").strip()
        if not answer or answer.lower() in {"q", "quit"}:
            raise EOFError("Selection cancelled")
        if answer.isascii() and answer.isdecimal() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print("Invalid selection; choose listed numbers only.", file=sys.stderr)


def choose_model(model: str | None) -> str:
    """Return an absolute local directory; remote HF IDs are intentionally rejected."""
    if model is None:
        model = _select_model(_discover_models())
    path = Path(model).expanduser()
    if not path.is_dir():
        raise ValueError(
            f"Model must be an existing local directory (HF IDs are unsupported): {model}"
        )
    return str(path.resolve())


def _run_smi(*arguments: str) -> str:
    try:
        return subprocess.run(
            ["npu-smi", "info", *arguments],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Cannot obtain npu-smi metrics/mapping: {exc}") from exc


def parse_npu_ids(value: str, label: str) -> list[int]:
    parts = value.split(",")
    if not parts or any(not re.fullmatch(r"[0-9]+", part.strip()) for part in parts):
        raise ValueError(
            f"{label} must be comma-separated nonnegative global runtime IDs"
        )
    ids = [int(part.strip()) for part in parts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{label} contains duplicate IDs")
    return ids


def _select_idle_ids(label: str, available: list[str], count: int | None, *, automatic: bool) -> str:
    if not available or (count is not None and len(available) < count):
        raise RuntimeError(f"{label} 可选数量不足：可选 {len(available)} 个，至少需要 {count or 1} 个")
    if automatic:
        if count is None:
            raise ValueError("自动选卡需要配方指定设备数量")
        return ",".join(available[:count])
    required = f"（需选 {count} 个）" if count is not None else ""
    while True:
        answer = input(f"输入空闲的 {label}{required}，用逗号或空格分隔，q 取消：").strip()
        if not answer or answer.lower() in {"q", "quit"}:
            raise EOFError("Selection cancelled")
        ids = re.split(r"\s*,\s*|\s+", answer)
        if any(device not in available for device in ids):
            print("请输入上方标记为 idle/selectable 的设备编号。", file=sys.stderr)
        elif len(set(ids)) != len(ids):
            print("设备编号重复，请重新输入。", file=sys.stderr)
        elif count is not None and len(ids) != count:
            print(f"需要 {count} 个设备编号，请重新输入。", file=sys.stderr)
        else:
            return ",".join(ids)


def choose_npu_devices(
    devices: str | None, count: int | None, *, query: Callable[..., str], mask: str | None, output: TextIO,
    skip_npu_util_check: bool = False,
) -> str:
    """Select global runtime device IDs in inventory or visibility-mask order.

    By default a busy sibling chip makes the entire card ineligible. When
    sharing is allowed, only query the ID mapping, without collecting metrics.
    """
    summary = load_npu_summary()
    if skip_npu_util_check:
        mapping = summary.parse_mapping(query("-m"))
        reported = None
    else:
        reported, mapping = summary.runtime_inventory(query)
        if any(key not in reported for key in mapping.values()):
            raise RuntimeError("NPU metrics do not cover every mapped card/chip")
    visible = list(mapping)
    variable = device_visibility_variable("vllm-ascend")
    if mask is not None:
        visible = parse_npu_ids(mask, variable)
        if any(device not in mapping for device in visible):
            raise RuntimeError(
                f"{variable} cannot be mapped to npu-smi global IDs"
            )
    if reported is None:
        available = set(visible)
        print("已跳过 NPU 利用率和进程占用检查，允许与已有任务共卡。请确认剩余 HBM 足够。", file=output)
        for device in visible:
            card, chip = mapping[device]
            print(f"Runtime={device} NPU={card} Chip={chip} [selectable/check-skipped]", file=output)
    else:
        idle = set(summary.idle_cards(reported.values()))
        available = {device for device in visible if mapping[device][0] in idle}
        for device in visible:
            row = reported[mapping[device]]
            state = "idle/selectable" if device in available else "busy/unavailable"
            print(f"Runtime={device} {summary.format_row(row)} [{state}]", file=output)
    if devices is None or devices == "auto":
        candidates = [str(device) for device in visible if device in available]
        devices = _select_idle_ids("NPU Runtime ID", candidates, count, automatic=devices == "auto")
    chosen = parse_npu_ids(devices, "--devices")
    if any(device not in available for device in chosen):
        raise ValueError(
            f"Selected devices are busy, unavailable, unknown, or outside {variable}"
        )
    print("已选择 NPU devices: " + ",".join(map(str, chosen)), file=output)
    return ",".join(map(str, chosen))


def device_visibility_variable(resource: str) -> str:
    """Use the requested platform, never infer it from installed tools."""
    return {"vllm": "CUDA_VISIBLE_DEVICES", "vllm-ascend": "ASCEND_RT_VISIBLE_DEVICES"}[resource]


def _run_nvidia_smi(query: str) -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Cannot obtain nvidia-smi telemetry: {exc}") from exc


class _Gpu(NamedTuple):
    index: str
    uuid: str
    name: str
    total: int
    used: int
    utilization: int
    bus: tuple[int, int, int, int]


def _gpu_metrics() -> tuple[list[_Gpu], set[str]]:
    # MIG 模式也必须查询；仅看父 GPU 的利用率无法证明 MIG 实例空闲。
    text = _run_nvidia_smi(
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,mig.mode.current,pci.bus_id"
    )
    gpus: list[_Gpu] = []
    indices: set[str] = set()
    uuids: set[str] = set()
    for row in csv.reader(text.splitlines()):
        if len(row) != 8:
            raise RuntimeError("Incomplete nvidia-smi GPU telemetry")
        index, uuid, name, total, used, utilization, mig, bus = [
            part.strip() for part in row
        ]
        if mig == "Enabled" or uuid.startswith("MIG-"):
            raise RuntimeError("MIG devices are unsupported by idle GPU selection")
        if mig not in {"Disabled", "N/A", "[N/A]"}:
            raise RuntimeError("Unknown nvidia-smi MIG telemetry")
        bus_match = re.fullmatch(
            r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", bus
        )
        if (
            not index.isascii()
            or not index.isdecimal()
            or not re.fullmatch(
                r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid
            )
            or not name
            or name in {"N/A", "[N/A]"}
            or any(
                not re.fullmatch(r"[0-9]+", value)
                for value in (total, used, utilization)
            )
            or bus_match is None
        ):
            raise RuntimeError("Invalid or unavailable nvidia-smi GPU telemetry")
        gpu = _Gpu(
            str(int(index)), uuid, name, int(total), int(used), int(utilization),
            tuple(int(part, 16) for part in bus_match.groups()),
        )
        if gpu.total <= 0 or gpu.used > gpu.total or gpu.utilization > 100:
            raise RuntimeError("Out-of-range nvidia-smi GPU telemetry")
        if gpu.index in indices or gpu.uuid in uuids:
            raise RuntimeError("Duplicate nvidia-smi GPU index or UUID")
        indices.add(gpu.index)
        uuids.add(gpu.uuid)
        gpus.append(gpu)
    if not gpus:
        raise RuntimeError("No GPUs reported by nvidia-smi")
    processes = _run_nvidia_smi("--query-compute-apps=gpu_uuid")
    busy: set[str] = set()
    for row in csv.reader(processes.splitlines()):
        if len(row) != 1 or row[0].strip() not in uuids:
            raise RuntimeError(
                "Unknown GPU or unavailable nvidia-smi compute-process telemetry "
                "(MIG unsupported)"
            )
        busy.add(row[0].strip())
    return gpus, busy


def _gpu_ids(value: str, gpus: list[_Gpu], label: str) -> list[str]:
    """Resolve global indices or unambiguous UUID prefixes, preserving order."""
    result: list[str] = []
    for part in value.split(","):
        token = part.strip()
        if token.startswith("MIG-"):
            raise ValueError(f"{label}: MIG devices are unsupported")
        if re.fullmatch(r"[0-9]+", token):
            matches = [gpu.uuid for gpu in gpus if gpu.index == str(int(token))]
        elif token.startswith("GPU-") and len(token) > 4:
            matches = [gpu.uuid for gpu in gpus if gpu.uuid.startswith(token)]
        else:
            matches = []
        if len(matches) != 1:
            raise ValueError(f"{label}: unknown or ambiguous GPU index/UUID: {token!r}")
        if matches[0] in result:
            raise ValueError(f"{label}: duplicate GPU: {token}")
        result.append(matches[0])
    return result


def _gpu_visibility(mask: str | None, gpus: list[_Gpu]) -> list[str]:
    if mask is None:
        return [gpu.uuid for gpu in gpus]
    if mask.strip() in {"", "-1"}:
        return []
    tokens = [part.strip() for part in mask.split(",")]
    if any(re.fullmatch(r"[0-9]+", token) for token in tokens):
        # CUDA 默认 FASTEST_FIRST 顺序并不等于 nvidia-smi index；不能猜测映射。
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            raise ValueError(
                "Numeric CUDA_VISIBLE_DEVICES requires CUDA_DEVICE_ORDER=PCI_BUS_ID; "
                "use GPU UUIDs to avoid ambiguous CUDA ordinals"
            )
        ordered = sorted(gpus, key=lambda gpu: gpu.bus)
        if len({gpu.bus for gpu in gpus}) != len(gpus):
            raise RuntimeError("Ambiguous GPU PCI bus IDs")
        for index, token in enumerate(tokens):
            if re.fullmatch(r"[0-9]+", token):
                ordinal = int(token)
                if ordinal >= len(ordered):
                    raise ValueError(
                        "CUDA_VISIBLE_DEVICES contains an unknown CUDA ordinal"
                    )
                tokens[index] = ordered[ordinal].uuid
    return _gpu_ids(",".join(tokens), gpus, "CUDA_VISIBLE_DEVICES")


def _choose_gpu_devices(devices: str | None, count: int | None) -> str:
    gpus, busy = _gpu_metrics()
    visible = _gpu_visibility(os.environ.get("CUDA_VISIBLE_DEVICES"), gpus)
    by_uuid = {gpu.uuid: gpu for gpu in gpus}
    available = {
        uuid for uuid in visible
        if uuid not in busy and by_uuid[uuid].utilization == 0
    }
    print(
        "GPU idle = no compute processes and 0% utilization; residual display/driver "
        "memory remains occupied. This snapshot does not reserve devices.",
        file=sys.stderr,
    )
    for uuid in visible:
        gpu = by_uuid[uuid]
        state = "idle/selectable" if uuid in available else "busy/unavailable"
        description = (
            f"{uuid}: index={gpu.index} {gpu.name} "
            f"memory={gpu.used}/{gpu.total} MiB "
            f"utilization={gpu.utilization}% [{state}]"
        )
        print(description, file=sys.stderr)
    if devices is None or devices == "auto":
        candidates = [by_uuid[uuid].index for uuid in visible if uuid in available]
        devices = _select_idle_ids("GPU index", candidates, count, automatic=devices == "auto")
    chosen = _gpu_ids(devices, gpus, "--devices")
    if any(uuid not in available for uuid in chosen):
        raise ValueError("Selected GPUs are busy or outside CUDA_VISIBLE_DEVICES")
    print("已选择 GPU devices: " + ",".join(chosen), file=sys.stderr)
    return ",".join(chosen)


def choose_devices(
    devices: str | None, resource: str, count: int | None = None
) -> str:
    """Select idle visible devices only on the explicitly requested platform."""
    if device_visibility_variable(resource) == "CUDA_VISIBLE_DEVICES":
        return _choose_gpu_devices(devices, count)
    return choose_npu_devices(
        devices, count, query=_run_smi, mask=os.environ.get(device_visibility_variable(resource)), output=sys.stderr
    )
