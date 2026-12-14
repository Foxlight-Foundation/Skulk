"""Per-model engine package options stored independently of signed model cards (OP2).

Operators may store package-specific options for a ``(model_id, backend_key)``
pair (for example ``("org/qwen3-custom", "strata")`` or
``("org/qwen3-custom", "strata-rocm")``). Options are strictly optional:
ordinary models and derivatives use valid package descriptor defaults with zero
manual setup. Values are bounded (``<= 16 KiB`` canonical JSON, nesting depth
``<= 4``) and never written onto signed model cards.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from typing import Final

from pydantic import JsonValue

from skulk.shared.types.common import ModelId

MAX_MODEL_ENGINE_OPTIONS_MODELS: Final = 512
"""Most models that may hold saved per-model engine options at once."""

MAX_ENGINES_PER_MODEL_OPTIONS: Final = 16
"""Most engine/backend keys one model may store options for."""

MAX_ENGINE_OPTION_BACKEND_KEY_LENGTH: Final = 64
"""Longest single backend/engine key, in characters."""

MAX_ENGINE_OPTIONS_BYTES: Final = 16 * 1024
"""Largest canonical JSON representation of one option entry (16 KiB)."""

MAX_ENGINE_OPTIONS_DEPTH: Final = 4
"""Deepest container nesting permitted in one option entry."""

_BACKEND_KEY_PATTERN: Final = re.compile(r"^[a-z0-9_]+(?:-[a-z0-9_]+)?$")

ModelEngineOptionsMap = Mapping[ModelId, Mapping[str, Mapping[str, JsonValue]]]


def _container_depth(value: JsonValue, *, _guard: int = 0) -> int:
    if _guard > MAX_ENGINE_OPTIONS_DEPTH + 4:
        return _guard
    if isinstance(value, dict):
        if not value:
            return 1
        return 1 + max(
            _container_depth(child, _guard=_guard + 1) for child in value.values()
        )
    if isinstance(value, list):
        if not value:
            return 1
        return 1 + max(
            _container_depth(child, _guard=_guard + 1) for child in value
        )
    return 0


def backend_key_problem(backend_key: str) -> str | None:
    """Say why ``backend_key`` cannot key per-model engine options, or ``None``."""
    if (
        not backend_key
        or len(backend_key) > MAX_ENGINE_OPTION_BACKEND_KEY_LENGTH
        or _BACKEND_KEY_PATTERN.fullmatch(backend_key) is None
    ):
        return (
            "Each backend key is an engine name, optionally followed by its "
            f"hardware lane, such as 'strata' or 'strata-rocm'; got {backend_key[:80]!r}."
        )
    return None


def engine_options_value_problem(options: Mapping[str, JsonValue]) -> str | None:
    """Say why ``options`` violates bounded canonical JSON rules, or ``None``."""
    raw_dict = dict(options)
    try:
        encoded = json.dumps(
            raw_dict, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        return f"Engine options must be valid canonical JSON ({error})."
    if len(encoded) > MAX_ENGINE_OPTIONS_BYTES:
        return (
            f"Engine options are {len(encoded)} canonical bytes; "
            f"the limit is {MAX_ENGINE_OPTIONS_BYTES}."
        )
    if _container_depth(raw_dict) > MAX_ENGINE_OPTIONS_DEPTH:
        return (
            f"Engine options exceed maximum nesting depth of {MAX_ENGINE_OPTIONS_DEPTH}."
        )
    return None


def model_engine_options_for_backend(
    all_options: ModelEngineOptionsMap | None,
    model_id: ModelId,
    backend_tag: str,
) -> dict[str, JsonValue] | None:
    """Resolve stored per-model options for ``(model_id, backend_tag)``.

    Consults both the bare engine name (e.g. ``strata``) and the exact lane tag
    (e.g. ``strata-rocm``); when both are set, the lane-specific entry overlays
    the bare engine entry. Returns ``None`` when no options are stored.
    """
    if not all_options:
        return None
    per_backend = all_options.get(model_id)
    if not per_backend:
        return None
    engine_name = backend_tag.split("-", 1)[0]
    base = per_backend.get(engine_name) if engine_name != backend_tag else None
    exact = per_backend.get(backend_tag)
    if base is None and exact is None:
        return None
    merged: dict[str, JsonValue] = {}
    if base is not None:
        merged.update(copy.deepcopy(dict(base)))
    if exact is not None:
        merged.update(copy.deepcopy(dict(exact)))
    return merged
