"""Regression tests ensuring spawned runners do not re-import skulk.main/api."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import cast

_PROBE = """
import json
import sys

import skulk.cli  # noqa: F401

print(json.dumps({
    "has_skulk_main": "skulk.main" in sys.modules,
    "has_skulk_api": "skulk.api.main" in sys.modules,
    "has_fastapi": "fastapi" in sys.modules,
}))
"""


def test_cli_entrypoint_imports_no_node_or_api_modules() -> None:
    """Importing ``skulk.cli`` (executed on mp.spawn) must stay stdlib-only."""
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    payload = cast(dict[str, bool], json.loads(proc.stdout.strip().splitlines()[-1]))
    assert payload["has_skulk_main"] is False
    assert payload["has_skulk_api"] is False
    assert payload["has_fastapi"] is False


def test_runner_process_env_skips_attribute_docstring_ast_parsing() -> None:
    """Setting ``SKULK_RUNNER_PROCESS=1`` disables AST docstring parsing in runners."""
    probe = (
        "import json, os; "
        "os.environ['SKULK_RUNNER_PROCESS'] = '1'; "
        "from skulk.utils.pydantic_ext import CamelCaseModel, FrozenModel; "
        "print(json.dumps({"
        "'camel': CamelCaseModel.model_config.get('use_attribute_docstrings'), "
        "'frozen': FrozenModel.model_config.get('use_attribute_docstrings')"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    payload = cast(dict[str, bool], json.loads(proc.stdout.strip().splitlines()[-1]))
    assert payload["camel"] is False
    assert payload["frozen"] is False
