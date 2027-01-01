"""YAML loader and dumper with a pure-stdlib JSON fallback for minimal remote hosts.

JSON is a strict subset of YAML 1.2: serializing handoff manifests as JSON lets
remote controllers without PyYAML parse them with stdlib ``json``, while local
tools and in-container vLLM (which have PyYAML) continue to read both YAML and
JSON transparently.
"""

from __future__ import annotations

import json
from typing import Any

try:
    import yaml as _yaml

    YAMLError: type[Exception] = _yaml.YAMLError
except ImportError:
    _yaml = None
    YAMLError = json.JSONDecodeError


def safe_load(data: bytes | str) -> Any:
    if _yaml is not None:
        return _yaml.safe_load(data)
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    return json.loads(text) if text.strip() else None


def safe_dump(value: Any, *, sort_keys: bool = True, allow_unicode: bool = False) -> str:
    if _yaml is not None:
        return _yaml.safe_dump(value, sort_keys=sort_keys, allow_unicode=allow_unicode)
    return json.dumps(value, indent=2, sort_keys=sort_keys, ensure_ascii=not allow_unicode) + "\n"


def dump_json_yaml(value: Any) -> str:
    """Render valid YAML 1.2 in JSON syntax so PyYAML-free hosts can parse it."""
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"
