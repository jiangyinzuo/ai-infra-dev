"""Load the reproduction providers requested by a deployment manifest."""

from collections.abc import Callable
from importlib import import_module

from .context import Context
from .report import Report

Adapter = Callable[[Context, Report], None]
_BUILTINS = tuple(f"{__package__}.adapters.{name}:build" for name in ("memcache", "vllm_ascend", "aisbench"))
# The module:function identifiers are persisted in deployment.yaml. Decode the historical
# identifiers at the archive boundary, leaving third-party adapters untouched.
_ARCHIVED_NAMES = {
    alias: spec
    for spec in _BUILTINS
    for alias in (
        spec.removeprefix("ai_infra_dev."),
        spec.removeprefix("ai_infra_dev.").replace(".inspection.adapters.", ".orchestration.inspect_adapters."),
        spec.replace(".inspection.adapters.", ".orchestration.inspect_adapters."),
    )
}


def _load_adapter(spec: str) -> Adapter:
    module, separator, name = _ARCHIVED_NAMES.get(spec, spec).partition(":")
    if not separator or not module or not name:
        raise ValueError(f"复现适配器应为 module:function：{spec!r}")
    function = getattr(import_module(module), name, None)
    if not callable(function):
        raise TypeError(f"复现适配器 {spec!r} 不是可调用函数")
    return function


def build_plan(context: Context) -> Report:
    report = Report(group_order=context.groups, path_bases=context.path_bases())
    settings = context.config.get("reproducibility") or {}
    specs = settings.get("adapters", _BUILTINS)
    if not isinstance(specs, (list, tuple)) or not all(isinstance(spec, str) for spec in specs):
        raise TypeError("reproducibility.adapters 必须是 module:function 字符串列表")
    for spec in specs:
        _load_adapter(spec)(context, report)
    return report
