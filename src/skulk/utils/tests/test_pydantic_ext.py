"""Tests for Pydantic base model extensions: lazy docstrings and lean main import."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import cast

from pydantic import TypeAdapter

from skulk.shared.types.events import Event, WireEvent
from skulk.shared.types.state import State
from skulk.utils.pydantic_ext import CamelCaseModel, FrozenModel


class _LazyDocLeaf(CamelCaseModel):
    """Leaf model with attribute docstrings."""

    alpha_value: int = 1
    """Documented alpha field."""

    beta_label: str = "ok"
    """Documented beta field."""


class _LazyDocFrozen(FrozenModel):
    """Frozen model with attribute docstrings."""

    frozen_flag: bool = True
    """Documented frozen field."""


def test_attribute_docstrings_are_deferred_until_json_schema() -> None:
    """Defining a model skips eager AST extraction, yet JSON schema emits field docs."""
    assert CamelCaseModel.model_config.get("use_attribute_docstrings") is False
    assert FrozenModel.model_config.get("use_attribute_docstrings") is False

    leaf_schema = _LazyDocLeaf.model_json_schema()
    props = cast(dict[str, dict[str, object]], leaf_schema["properties"])
    assert props["alphaValue"]["description"] == "Documented alpha field."
    assert props["betaLabel"]["description"] == "Documented beta field."

    frozen_schema = _LazyDocFrozen.model_json_schema()
    frozen_props = cast(dict[str, dict[str, object]], frozen_schema["properties"])
    assert frozen_props["frozenFlag"]["description"] == "Documented frozen field."


def test_wire_event_json_schema_matches_original_after_state_is_built() -> None:
    """Lazy docstring hooks preserve Event/WireEvent JSON schema even after State builds."""
    _ = State()
    original = TypeAdapter[Event](Event)
    wire = TypeAdapter[Event](WireEvent)
    assert wire.json_schema() == original.json_schema()


def test_skulk_main_import_skips_api_and_sovereign_modules() -> None:
    """Importing ``skulk.main`` must not eagerly pull in FastAPI or Sovereign host modules."""
    probe = (
        "import json, sys, skulk.main; "
        "print(json.dumps({"
        "'fastapi': 'fastapi' in sys.modules, "
        "'api_main': 'skulk.api.main' in sys.modules, "
        "'api_sovereign': 'skulk.api.sovereign' in sys.modules, "
        "'card_compiler': 'foxlight_card_compiler' in sys.modules"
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
    assert payload["fastapi"] is False
    assert payload["api_main"] is False
    assert payload["api_sovereign"] is False
    assert payload["card_compiler"] is False
