"""Read literal MMEngine base-config dependencies without importing task configs."""

import ast
import os
from pathlib import Path


def base_config_paths(config: Path) -> tuple[Path, ...]:
    tree = ast.parse(config.read_text(encoding="utf-8"), filename=str(config))
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or not any(
            isinstance(target, ast.Name) and target.id == "_base_" for target in statement.targets
        ):
            continue
        value = ast.literal_eval(statement.value)
        bases = [value] if isinstance(value, str) else value
        if not isinstance(bases, (list, tuple)) or not all(isinstance(base, str) for base in bases):
            raise TypeError(f"{config}: _base_ must be a literal path or list of paths")
        if any(Path(base).is_absolute() for base in bases):
            raise ValueError(f"{config}: _base_ paths must be relative")
        return tuple(config.parent / base for base in bases)
    return ()


def config_files(config: Path) -> tuple[Path, ...]:
    """Return the config and all recursive local _base_ files, parent-first."""
    result: list[Path] = []
    visited: set[Path] = set()

    def visit(path: Path) -> None:
        path = Path(os.path.abspath(path))
        if path in visited:
            return
        visited.add(path)
        if not path.is_file():
            raise FileNotFoundError(f"MMEngine base config not found: {path}")
        result.append(path)
        for base in base_config_paths(path):
            visit(base)

    visit(config)
    return tuple(result)
