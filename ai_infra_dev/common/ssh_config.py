"""解析 SSH config 的具体 Host 与字段；不展开 Include 或通配符。"""

from __future__ import annotations

from pathlib import Path
import re
import shlex
from typing import Collection, Optional

_WILDCARDS = "*?!["
_ALIAS_PATTERN = re.compile(r"[A-Za-z0-9_.:\-]+")


def parse_single_value(raw: str, field: str) -> str:
    """解析单个 SSH config 值，支持引号保护空格或 #，拒绝换行。"""
    try:
        values = shlex.split(raw, comments=True)
    except ValueError:
        raise ValueError(f"{field} 的引号格式无效") from None
    if len(values) != 1:
        raise ValueError(f"{field} 必须是单个值；含空格或 # 时请使用引号")
    value = values[0]
    if "\n" in value or "\r" in value:
        raise ValueError(f"{field} 不允许包含换行符")
    return value


def read_ssh_hosts(
    config: Path,
    *,
    fields: Optional[Collection[str]] = None,
    missing_ok: bool = False,
    validate_aliases: bool = False,
) -> dict[str, dict[str, list[str]]]:
    """读取每个具体别名首次出现的 Host 段，返回小写字段名到原始值列表的映射。"""
    hosts: dict[str, dict[str, list[str]]] = {}
    if missing_ok and not config.is_file():
        return hosts
    allowed = None if fields is None else {name.lower() for name in fields}
    entry: Optional[dict[str, list[str]]] = None
    for raw_line in config.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^(\w+)\s*=\s*", r"\1 ", line)
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        key, value = parts[0].lower(), parts[1]
        if key == "host":
            entry = {}
            for alias in shlex.split(value, comments=True):
                if any(char in alias for char in _WILDCARDS):
                    continue
                if validate_aliases and (
                    alias.startswith("-") or not _ALIAS_PATTERN.fullmatch(alias)
                ):
                    raise ValueError(f"{config}：不支持的主机别名：{alias}")
                hosts.setdefault(alias, entry)
        elif key == "match":
            entry = None
        elif entry is not None and (allowed is None or key in allowed):
            entry.setdefault(key, []).append(value)
    return hosts


def host_passwords(config: Path) -> dict[str, Optional[str]]:
    """枚举具体别名及所在 Host 段的 Password，字段名不区分大小写。"""
    raw_hosts = read_ssh_hosts(
        config,
        fields=("password",),
        missing_ok=False,
        validate_aliases=True,
    )
    hosts: dict[str, Optional[str]] = {}
    for alias, fields in raw_hosts.items():
        values = fields.get("password")
        if not values:
            hosts[alias] = None
            continue
        if len(values) > 1:
            raise ValueError("同一 Host 段只能配置一个 Password")
        hosts[alias] = parse_single_value(values[0], "Password")
    return hosts
