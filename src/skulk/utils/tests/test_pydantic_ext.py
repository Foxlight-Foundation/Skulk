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


class _DocBase(CamelCaseModel):
    """Base model whose attribute docstrings are inherited by subclasses."""

    inherited_field: int = 1
    """Base inherited field doc."""

    overridden_with_doc: int = 2
    """Base overridden_with_doc."""

    overridden_no_doc: int = 3
    """Base overridden_no_doc."""


class _DocMixin(CamelCaseModel):
    """Secondary base to test multiple-inheritance MRO precedence."""

    mixin_field: str = "m"
    """Mixin field doc."""

    inherited_field: int = 99
    """Mixin inherited field doc (lower MRO precedence)."""


class _DocSubclass(_DocBase, _DocMixin):
    """Subclass created before any parent JSON schema is rendered."""

    overridden_with_doc: int = 20
    """Subclass override doc."""

    overridden_no_doc: int = 30

    own_field: str = "sub"
    """Subclass own field doc."""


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


def test_inherited_attribute_docstrings_follow_mro_and_overrides() -> None:
    """Subclasses inherit declaring-class docstrings with MRO and override precedence."""
    # Render subclass schema BEFORE any parent schema is rendered.
    sub_schema = _DocSubclass.model_json_schema()
    props = cast(dict[str, dict[str, object]], sub_schema["properties"])
    assert props["inheritedField"]["description"] == "Base inherited field doc."
    assert props["mixinField"]["description"] == "Mixin field doc."
    assert props["overriddenWithDoc"]["description"] == "Subclass override doc."
    assert "description" not in props["overriddenNoDoc"]
    assert props["ownField"]["description"] == "Subclass own field doc."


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
