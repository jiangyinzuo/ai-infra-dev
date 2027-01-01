"""Expand AISBench task configurations into stable, topology-independent stages."""

import re
from dataclasses import dataclass
from pathlib import Path

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_PERF = re.compile(r"perf(?:-([A-Za-z0-9][A-Za-z0-9_.-]*))?-c([0-9]+|auto)")
_ACCURACY = re.compile(r"accuracy(?:-[A-Za-z0-9][A-Za-z0-9_.-]*)?")


@dataclass(frozen=True)
class Stage:
    id: str
    kind: str
    config: str
    batch_size: int | None = None
    num_prompts: int | None = None
    gpqa_dataset: str | None = None
    args: tuple[str, ...] = ()
    preparer: str | None = None
    source: str | None = None
    reset_prefix_cache: bool = False

    @property
    def input_file(self) -> str:
        return "gpqa-input.json" if self.id == "accuracy" else f"{self.id}-input.json"


def perf_stage_parts(stage: str) -> tuple[str, int | None] | None:
    if match := _PERF.fullmatch(stage):
        return match[1] or "perf", None if match[2] == "auto" else int(match[2])
    return None


def stage_kind(stage: str) -> str | None:
    if perf_stage_parts(stage):
        return "perf"
    if _ACCURACY.fullmatch(stage):
        return "accuracy"
    return None


def option_value(argv, *flags):
    """Read a native option for bookkeeping. Return its last value as argparse does."""
    for index in reversed(range(len(argv))):
        token = argv[index]
        key, equals, value = token.partition("=")
        if key in flags:
            if equals:
                return value
            return argv[index + 1] if index + 1 < len(argv) else None
        for flag in flags:
            if len(flag) == 2 and token.startswith(flag) and len(token) > 2:
                return token[2:]
    return None


def _legacy_tasks(settings: dict):
    """Interpret frozen plans predating native argv and the standalone convenience flags."""
    if (named := settings.get("tasks")) is None:
        named = []
        if perf := settings.get("perf_config"):
            named.append({"name": "perf", "kind": "perf", "config": perf, "aisbench_args": [
                {"batch_size": n, "num_prompts": n} for n in settings.get("perf_concurrency", [])
            ]})
        if accuracy := settings.get("accuracy_config"):
            named.append({"name": "accuracy", "kind": "accuracy", "config": accuracy,
                          "gpqa_dataset": settings.get("gpqa_dataset")})
    for task in named:
        if "kind" not in task:
            yield task
        elif task["kind"] == "perf":
            if not task.get("aisbench_args"):
                yield {**task, "aisbench_args": ["--mode", "perf"]}
            for load in task["aisbench_args"]:
                yield {**task, "aisbench_args": ["--mode", "perf", "--batch-size", str(load["batch_size"]),
                                                "--num-prompts", str(load["num_prompts"])]}
        else:
            yield {**task, "aisbench_args": ["--mode", "all", "--dump-eval-details"]}


def tasks(settings: dict):
    for task in _legacy_tasks(settings):
        mode = option_value(task.get("aisbench_args", ()), "--mode", "-m")
        yield {**task, "kind": "perf" if mode in {"perf", "perf_viz", "pressure"} else "accuracy"}


def _integer_option(argv, flag):
    value = option_value(argv, flag)
    if value is None:
        return None
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"{flag} 需要正整数，收到 {value!r}")
    return int(value)


def stages(settings: dict) -> list[Stage]:
    result = []
    kinds = {}
    ids = set()
    for task in tasks(settings):
        name, kind, config = (task[key] for key in ("name", "kind", "config"))
        if not _NAME.fullmatch(name) or kinds.setdefault(name, kind) != kind:
            raise ValueError(f"无效的测评名称，或同名任务类型不同：{name}")
        argv = tuple(task.get("aisbench_args", ()))
        if "--" in argv or any(arg == "--work-dir" or arg.startswith(("--work-dir=", "-w")) for arg in argv):
            raise ValueError(f"{name} 的 config 位置参数和 --work-dir 由编排器提供，请从 aisbench_args 移除冲突参数")
        reset_prefix_cache = bool(task.get("reset_prefix_cache", False))
        if kind == "perf":
            batch = _integer_option(argv, "--batch-size")
            count = _integer_option(argv, "--num-prompts")
            prefix = "perf" if name == "perf" else f"perf-{name}"
            suffix = f"{batch:02}" if batch is not None else "auto"
            stage = Stage(f"{prefix}-c{suffix}", kind, config, batch, count, args=argv,
                          preparer=task.get("preparer"), source=task.get("source"),
                          reset_prefix_cache=reset_prefix_cache)
        else:
            label = "accuracy" if name == "accuracy" else f"accuracy-{name}"
            dataset = settings.get("gpqa_inputs", {}).get(label, task.get("gpqa_dataset"))
            stage = Stage(label, kind, config, num_prompts=_integer_option(argv, "--num-prompts"),
                          gpqa_dataset=dataset, args=argv,
                          preparer=task.get("preparer"), source=task.get("source"),
                          reset_prefix_cache=reset_prefix_cache)
        if stage.id in ids:
            raise ValueError(f"重复的测评阶段 {stage.id}，请为不同调用指定不同的 name")
        ids.add(stage.id)
        result.append(stage)
    return result


def numbered_stages(plan: list[Stage], group_index: int, start: int, stage_id: str | None) -> dict[int, Stage]:
    """Select from the original group-major plan without renumbering subsequent stages."""
    first = (group_index - 1) * len(plan) + 1
    return {number: stage for number, stage in enumerate(plan, start=first)
            if number >= start and (stage_id is None or stage_id == stage.id)}


def read_plan(path: Path) -> dict:
    """Evaluate the same benchmark task list for standalone AISBench."""
    from ai_infra_dev.common.pkl_config import evaluate

    if path.suffix != ".pkl":
        raise ValueError(f"测评计划须为 .pkl：{path}")
    return evaluate(path, Path(__file__).resolve().parents[1] / "configs/aisbench/plan-schema.pkl")
