import importlib.util
import io
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


MAPPING = """NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name
8 0 2 10 Ascend
8 1 3 11 Ascend
8 2 - - Mcu
9 0 6 14 Ascend
9 1 7 15 Ascend
"""

A5_METRICS = """+------------------+------------------+------------------+
| NPU ID | Name | Health | Power(W) | Temp(C) |
|        |      |        | NPU Util(%) Memory-Usage(MB) HBM-Usage(MB) |
| 0 | Ascend950DT | OK | 401 | 51 | 0 / 0 |
|   | NA | 0 | 0 | 0 / 0 100 / 100 |
| 1 | Ascend950DT | OK | 402 | 52 | 0 / 0 |
|   | NA | 0 | 0 | 0 / 0 100 / 100 |
| NPU ID | Process id | Process name |
"""


def metrics(busy=False, processes=True):
    text = "| NPU Name | Health | Power |\n| Chip | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |\n"
    for card in (8, 9):
        text += f"| {card} Ascend | OK | 100 |\n"
        for chip in (0, 1):
            usage = 25 if busy and (card, chip) == (8, 1) else 0
            text += f"| {chip} | 0000:01:00.0 | {usage} 0 / 100 0 / 100 |\n"
    if processes:
        text += "| NPU Chip | Process id | Process name |\n"
    return text


@pytest.fixture
def resources(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "serve_resources.py"
    spec = importlib.util.spec_from_file_location("serve_resources_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setattr(
        module, "_run_smi", lambda *args: MAPPING if args else metrics()
    )
    return module


def test_model_requires_existing_local_directory(resources, tmp_path, monkeypatch):
    monkeypatch.setattr(
        resources, "_discover_models", lambda: pytest.fail("explicit path scanned")
    )
    assert resources.choose_model(str(tmp_path)) == str(tmp_path.resolve())
    with pytest.raises(ValueError, match="local directory"):
        resources.choose_model("org/nonexistent-model")
    file = tmp_path / "file"
    file.touch()
    with pytest.raises(ValueError):
        resources.choose_model(str(file))


def test_discovery_uses_existing_one_level_scanner(resources, tmp_path, monkeypatch):
    root = tmp_path / "models"
    direct = root / "direct"
    nested = root / "other" / "nested"
    for path in (direct, nested):
        path.mkdir(parents=True)
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").touch()
    # Load the real discovery function, replacing only its default search roots.
    for path in (resources.ROOT / "ssh", resources.ROOT / "ssh/container-dev"):
        monkeypatch.syspath_prepend(str(path))
    import models

    monkeypatch.setattr(models, "_default_roots", lambda: [str(root)])
    monkeypatch.setattr(models, "is_wsl", lambda: False)
    assert resources._discover_models() == [str(direct)]
    monkeypatch.setattr(resources.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    assert resources.choose_model(None) == str(direct)


def test_a3_mapping_never_equates_card_and_runtime_ids(resources):
    assert resources.choose_devices("3,6", "vllm-ascend") == "3,6"
    with pytest.raises(ValueError):
        resources.choose_devices("8", "vllm-ascend")


def test_busy_sibling_blocks_whole_card(resources, monkeypatch):
    monkeypatch.setattr(
        resources, "_run_smi", lambda *args: MAPPING if args else metrics(busy=True)
    )
    with pytest.raises(ValueError, match="busy"):
        resources.choose_devices("2", "vllm-ascend")
    assert resources.choose_devices("6,7", "vllm-ascend") == "6,7"
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,7,6")
    assert resources.choose_devices("auto", "vllm-ascend", 2) == "7,6"
    with pytest.raises(RuntimeError, match="可选数量不足"):
        resources.choose_devices("auto", "vllm-ascend", 3)


@pytest.mark.parametrize("devices", ["auto", "3,2"])
def test_skip_npu_util_check_only_queries_mapping_and_preserves_mask_order(resources, devices):
    def query(*args):
        assert args == ("-m",)
        return MAPPING

    output = io.StringIO()
    selected = resources.choose_npu_devices(
        devices, 2, query=query,
        mask="3,2", output=output, skip_npu_util_check=True,
    )
    assert selected == "3,2"
    assert "已跳过 NPU 利用率和进程占用检查" in output.getvalue()
    assert "selectable/check-skipped" in output.getvalue()


@pytest.mark.parametrize(("devices", "count", "mask", "error", "message"), [
    ("auto", 3, "3,2", RuntimeError, "可选数量不足"),
    ("6", None, "3,2", ValueError, "outside"),
    ("99", None, None, ValueError, "unknown"),
    ("auto", 1, "99", RuntimeError, "cannot be mapped"),
    ("2,2", None, None, ValueError, "duplicate"),
    ("auto", 1, "3,3", ValueError, "duplicate"),
])
def test_skip_npu_util_check_preserves_device_validation(resources, devices, count, mask, error, message):
    with pytest.raises(error, match=message):
        resources.choose_npu_devices(
            devices, count, query=lambda *args: MAPPING if args else metrics(busy=True),
            mask=mask, output=io.StringIO(), skip_npu_util_check=True,
        )


def test_machine_recipe_selects_model_and_four_devices_without_prompt(resources, monkeypatch):
    dev = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(dev))
    monkeypatch.setitem(sys.modules, "serve_resources", resources)
    from local_pd import role_devices
    from serve import select_resources
    from serve_config_v2 import read_recipe, recipe_from_mapping

    path = dev / "serve_config_v2/vllm-ascend/pd-hisparse/tiny-glm53/pd-single-machine-xiaoqiaoling-a5-125.pkl"
    recipe = read_recipe(path)
    args = SimpleNamespace(resource="vllm-ascend", model=None, devices=None)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected interactive selection"))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7,3,6,2")
    model, variable, devices = select_resources(args, recipe)
    assert model == "/mnt/weight/GLM-5.3-BF16"
    assert devices == "7,3,6,2"
    monkeypatch.setenv(variable, devices)
    assert role_devices(vars(recipe), variable) == {"prefill": "7,3", "decode": "6,2"}
    recipe = recipe_from_mapping({**vars(recipe), "devices": [3, 2, 6, 7]})
    assert select_resources(args, recipe)[2] == "3,2,6,7"
    monkeypatch.setenv(variable, "7,3,6")
    with pytest.raises(ValueError, match="outside"):
        select_resources(args, recipe)
    monkeypatch.setenv(variable, devices)
    args.devices = "2,6,3,7"
    assert select_resources(args, recipe)[2] == "2,6,3,7"



def test_visibility_mask_preserves_global_ids(resources, monkeypatch):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7,3")
    assert resources.choose_devices("3,7", "vllm-ascend") == "3,7"
    with pytest.raises(ValueError):
        resources.choose_devices("0", "vllm-ascend")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "99")
    with pytest.raises(RuntimeError, match="cannot be mapped"):
        resources.choose_devices("99", "vllm-ascend")


def test_a5_device_level_metrics_do_not_require_npu_smi_mapping(resources, monkeypatch):
    def run_smi(*args):
        if args:
            pytest.fail("A5 device-level output must not call npu-smi -m")
        return A5_METRICS

    monkeypatch.setattr(resources, "_run_smi", run_smi)
    assert resources.choose_devices("0,1", "vllm-ascend") == "0,1"


def test_a5_strict_selection_excludes_card_without_usage(resources, monkeypatch):
    report = A5_METRICS.replace("| 1 | Ascend950DT | OK |", "| 1 | Ascend950DT | Critical |")
    report = report.replace("|   | NA | 0 | 0 | 0 / 0 100 / 100 |\n| NPU ID | Process", "| NPU ID | Process")
    monkeypatch.setattr(resources, "_run_smi", lambda: report)
    assert resources.choose_devices("0", "vllm-ascend") == "0"
    with pytest.raises(ValueError, match="unavailable"):
        resources.choose_devices("1", "vllm-ascend")


@pytest.mark.parametrize("value", ["", "-1", "1,", "2,2", "0-3", "x"])
def test_invalid_device_and_visibility_lists(resources, monkeypatch, value):
    with pytest.raises(ValueError):
        resources.choose_devices(value, "vllm-ascend")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", value)
    with pytest.raises(ValueError):
        resources.choose_devices("2", "vllm-ascend")


def test_missing_process_visibility_is_not_idle(resources, monkeypatch):
    monkeypatch.setattr(
        resources,
        "_run_smi",
        lambda *args: MAPPING if args else metrics(processes=False),
    )
    with pytest.raises(ValueError, match="busy"):
        resources.choose_devices("2", "vllm-ascend")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "NPU ID  Chip ID\n8 0",
        "NPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name\n0 0 0 0 A5\n0 0 1 1 A5",
        MAPPING + "9 2 3 20 Ascend\n",
        MAPPING + "9 1 8 20 Ascend\n",
    ],
)
def test_missing_or_ambiguous_mapping_rejected(resources, text):
    with pytest.raises(RuntimeError):
        resources.load_npu_summary().parse_mapping(text)


def test_missing_chip_metrics_rejected(resources, monkeypatch):
    monkeypatch.setattr(
        resources,
        "_run_smi",
        lambda *args: (
            MAPPING
            if args
            else metrics().replace("| 1 | 0000:01:00.0 | 0 0 / 100 0 / 100 |\n", "")
        ),
    )
    with pytest.raises(RuntimeError, match="every mapped"):
        resources.choose_devices("2", "vllm-ascend")


def test_smi_failure_does_not_use_sudo_or_fallback(resources, monkeypatch):
    commands = []

    def fail(command, **kwargs):
        commands.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(resources.subprocess, "run", fail)
    # Restore the real runner replaced by the fixture.
    path = Path(resources.__file__)
    spec = importlib.util.spec_from_file_location("serve_resources_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(RuntimeError, match="Cannot obtain"):
        module.choose_devices("2", "vllm-ascend")
    assert all(command[0] == "npu-smi" for command in commands)
    assert len(commands) == 1


@pytest.mark.parametrize("answer", ["7,3,6", "7 3 6", " 7, 3  6 "])
def test_npu_picker_uses_runtime_ids_in_input_order(resources, monkeypatch, answer):
    # Runtime IDs are 2, 3, 6 and 7. A menu position or a physical card ID is invalid.
    answers = iter(["bad", "1,2,3", "8,3,6", "7,7,3", "7,3", "7,,3,6", answer])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert resources.choose_devices(None, "vllm-ascend", count=3) == "7,3,6"


def test_interactive_device_selection_cancels(resources, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "q")
    with pytest.raises(EOFError):
        resources.choose_devices(None, "vllm-ascend")


def test_fzf_uses_hardcoded_home_path(resources, monkeypatch, tmp_path):
    fzf = tmp_path / "plugged/fzf/bin/fzf"
    fzf.parent.mkdir(parents=True)
    fzf.touch(mode=0o755)
    monkeypatch.setattr(resources.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(resources.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(resources.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs["input"] == "one\ntwo\n"
        return SimpleNamespace(returncode=0, stdout="two\n")

    monkeypatch.setattr(resources.subprocess, "run", run)
    assert resources._select_model(["one", "two"]) == "two"
    assert commands[0][0] == str(fzf)
    monkeypatch.setattr(
        resources.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=130, stdout=""),
    )
    with pytest.raises(EOFError):
        resources._select_model(["one"])


GPU_A = "GPU-aaaaaaaa-1111-2222-3333-444444444444"
GPU_B = "GPU-bbbbbbbb-1111-2222-3333-444444444444"


def gpu_metrics(utilization=0):
    # Index and PCI ordering deliberately disagree: CUDA PCI ordinal 0 is index 7.
    return (
        f"2, {GPU_A}, RTX PRO 2000, 16384, 512, {utilization}, [N/A], 00000000:04:00.0\n"
        f"7, {GPU_B}, RTX PRO 2000, 16384, 128, 0, [N/A], 00000000:01:00.0\n"
    )


@pytest.fixture
def gpu_resources(resources, monkeypatch):

    def run(command, **kwargs):
        assert command[0] == "nvidia-smi", "GPU selection must not invoke npu-smi"
        query = command[1]
        if query.startswith("--query-gpu="):
            return SimpleNamespace(stdout=gpu_metrics())
        assert query == "--query-compute-apps=gpu_uuid"
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(resources.subprocess, "run", run)
    return resources


def test_gpu_selects_full_uuids_with_residual_memory(gpu_resources):
    assert gpu_resources.choose_devices("7,2", "vllm") == f"{GPU_B},{GPU_A}"


def test_gpu_compute_process_blocks_selection(gpu_resources, monkeypatch):
    monkeypatch.setattr(
        gpu_resources, "_run_nvidia_smi",
        lambda query: gpu_metrics() if query.startswith("--query-gpu=") else GPU_A + "\n",
    )
    with pytest.raises(ValueError):
        gpu_resources.choose_devices("2", "vllm")
    assert gpu_resources.choose_devices("7", "vllm") == GPU_B
    assert gpu_resources.choose_devices("auto", "vllm", 1) == GPU_B
    with pytest.raises(RuntimeError, match="可选数量不足"):
        gpu_resources.choose_devices("auto", "vllm", 2)


def test_gpu_utilization_blocks_without_processes(gpu_resources, monkeypatch):
    monkeypatch.setattr(
        gpu_resources, "_run_nvidia_smi",
        lambda query: gpu_metrics(1) if query.startswith("--query-gpu=") else "",
    )
    with pytest.raises(ValueError):
        gpu_resources.choose_devices("2", "vllm")
    assert gpu_resources.choose_devices("7", "vllm") == GPU_B


def test_gpu_uuid_visibility_and_selection_order(gpu_resources, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{GPU_B},GPU-aaaaaaaa")
    monkeypatch.setattr("builtins.input", lambda prompt: "7 2")
    assert gpu_resources.choose_devices(None, "vllm", count=2) == f"{GPU_B},{GPU_A}"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU_B)
    with pytest.raises(ValueError):
        gpu_resources.choose_devices("2", "vllm")


def test_gpu_numeric_mask_uses_pci_ordinals_not_smi_indices(gpu_resources, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    with pytest.raises(ValueError):
        gpu_resources.choose_devices("7", "vllm")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr("builtins.input", lambda prompt: "2,7")
    assert gpu_resources.choose_devices(None, "vllm", count=2) == f"{GPU_A},{GPU_B}"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert gpu_resources.choose_devices("7", "vllm") == GPU_B
    with pytest.raises(ValueError):
        gpu_resources.choose_devices("2", "vllm")


@pytest.mark.parametrize("mask", ["", "-1"])
def test_gpu_disabled_visibility(gpu_resources, monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(ValueError):
        gpu_resources.choose_devices("2", "vllm")
    with pytest.raises(RuntimeError):
        gpu_resources.choose_devices(None, "vllm")


@pytest.mark.parametrize("value", ["99", "GPU-unknown", "GPU-", "2,2", "2,GPU-aaaaaaaa", "MIG-123", "2,", "-1"])
def test_gpu_invalid_requests(gpu_resources, value):
    with pytest.raises(ValueError):
        gpu_resources.choose_devices(value, "vllm")


def test_gpu_ambiguous_uuid_prefix_rejected(gpu_resources, monkeypatch):
    other = GPU_A.replace("444444444444", "555555555555")
    monkeypatch.setattr(
        gpu_resources, "_run_nvidia_smi",
        lambda query: gpu_metrics().replace(GPU_B, other) if query.startswith("--query-gpu=") else "",
    )
    with pytest.raises(ValueError):
        gpu_resources.choose_devices("GPU-aaaaaaaa", "vllm")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaaaaaa")
    with pytest.raises(ValueError):
        gpu_resources.choose_devices("2", "vllm")


@pytest.mark.parametrize(
    "telemetry",
    [
        "", "2, GPU-unknown, RTX\n",
        gpu_metrics().replace("16384, 512", "N/A, 512"),
        gpu_metrics().replace("16384, 512", "16384, 17000"),
        gpu_metrics().replace("512, 0", "512, 101"),
        gpu_metrics().replace("[N/A]", "Enabled"),
        gpu_metrics().replace("[N/A]", "Unknown"),
        gpu_metrics().replace("00000000:04:00.0", "unknown"),
        gpu_metrics().replace(GPU_B, GPU_A),
        gpu_metrics().replace("7, GPU-", "2, GPU-"),
    ],
)
def test_gpu_bad_telemetry_fails_closed(gpu_resources, monkeypatch, telemetry):
    monkeypatch.setattr(
        gpu_resources, "_run_nvidia_smi",
        lambda query: telemetry if query.startswith("--query-gpu=") else "",
    )
    with pytest.raises(RuntimeError):
        gpu_resources.choose_devices("2", "vllm")


@pytest.mark.parametrize("processes", ["N/A\n", "GPU-unknown\n", "MIG-123\n", "\n", f"{GPU_A}, unexpected\n"])
def test_gpu_bad_process_telemetry_fails_closed(gpu_resources, monkeypatch, processes):
    monkeypatch.setattr(
        gpu_resources, "_run_nvidia_smi",
        lambda query: gpu_metrics() if query.startswith("--query-gpu=") else processes,
    )
    with pytest.raises(RuntimeError):
        gpu_resources.choose_devices("2", "vllm")


@pytest.mark.parametrize("fail_process_query", [False, True])
def test_nvidia_failure_never_falls_back(gpu_resources, monkeypatch, fail_process_query):
    commands = []

    def fail(command, **kwargs):
        commands.append(command)
        if fail_process_query and command[1].startswith("--query-gpu="):
            return SimpleNamespace(stdout=gpu_metrics())
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(gpu_resources.subprocess, "run", fail)
    with pytest.raises(RuntimeError):
        gpu_resources.choose_devices("2", "vllm")
    assert len(commands) == (2 if fail_process_query else 1)
    assert all(command[0] == "nvidia-smi" for command in commands)


@pytest.mark.parametrize("resource,devices,expected", [
    ("vllm", "2", GPU_A),
    ("vllm-ascend", "3,6", "3,6"),
])
def test_explicit_platform_with_both_telemetries(gpu_resources, resource, devices, expected):
    assert gpu_resources.choose_devices(devices, resource) == expected
