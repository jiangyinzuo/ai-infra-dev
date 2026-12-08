"""Load single-instance vLLM recipes for the GPU teaching traces."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.utils.argparse_utils import FlexibleArgumentParser

DEV = Path(__file__).resolve().parents[1] / "code/dev"
sys.path.insert(0, str(DEV))
try:
    from serve_config_v2 import RoleRecipe, read_recipe
finally:
    sys.path.pop(0)


def single_recipe(filename: str = "deepseek-v3.2-hisparse.pkl") -> tuple[str, dict]:
    """Return the selected model and fresh options for trace-specific overrides."""
    recipe = read_recipe(DEV / "serve_config_v2/vllm/single" / filename)
    if not isinstance(recipe, RoleRecipe):
        raise ValueError(f"Expected a single serve recipe: {filename}")
    return recipe.model, recipe.serve_options


def recipe_argv(options: dict, parser: FlexibleArgumentParser | None = None) -> list[str]:
    """Expand native YAML with the target parser, including its negative boolean flags."""
    from serve_config_v2.native import render_scenario

    if parser is None:
        from vllm.entrypoints.common.cli_args import make_arg_parser
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser = make_arg_parser(FlexibleArgumentParser())
    with NamedTemporaryFile(suffix=".yaml") as scenario:
        scenario.write(render_scenario(options))
        scenario.flush()
        return parser.load_config_file(scenario.name)
