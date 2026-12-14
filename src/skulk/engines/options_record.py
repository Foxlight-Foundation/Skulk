"""Each node's saved copy of per-model engine options (OP2).

Replicated ``State`` holds per-model engine options while a cluster runs, and
failover carries them from a surviving node. A single-node reboot, or every
node restarting at once, leaves no survivor, so each node keeps the options in
a small file of its own (independent of signed model card bytes) and a master
that starts with no replicated view reads its file back.

The file mirrors ``State``; it is never edited on its own. A node writes it
only from a view that has applied at least one event, because a node that has
not caught up yet holds an empty view and would otherwise replace its saved
options with none.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal, final

import anyio
from anyio import to_thread
from loguru import logger
from pydantic import Field, JsonValue, ValidationError, field_validator

from skulk.shared.constants import SKULK_DATA_HOME
from skulk.shared.types.common import ModelId
from skulk.shared.types.engine_options import (
    MAX_ENGINES_PER_MODEL_OPTIONS,
    MAX_MODEL_ENGINE_OPTIONS_MODELS,
    ModelEngineOptionsMap,
    backend_key_problem,
    engine_options_value_problem,
)
from skulk.shared.types.state import State
from skulk.utils.pydantic_ext import FrozenModel

MODEL_ENGINE_OPTIONS_PATH: Final = (
    SKULK_DATA_HOME / "engine-options" / "model-engine-options.json"
)
"""Where each node keeps its copy (under ``SKULK_HOME`` when that is set)."""

OPTIONS_CHECK_SECONDS: Final = 5.0
"""How often the node compares its view with the file on disk."""


class ModelEngineOptionsFile(FrozenModel):
    """Saved per-model engine options, keyed by model name and backend key."""

    format_version: Literal[1] = Field(default=1, description="File schema version.")
    options: dict[str, dict[str, dict[str, JsonValue]]] = Field(
        default_factory=dict,
        description="Bounded package options keyed by model name then backend key.",
    )

    @field_validator("options")
    @classmethod
    def _require_well_formed_options(
        cls, value: dict[str, dict[str, dict[str, JsonValue]]]
    ) -> dict[str, dict[str, dict[str, JsonValue]]]:
        """Refuse a file no command could have produced."""
        if len(value) > MAX_MODEL_ENGINE_OPTIONS_MODELS:
            raise ValueError("too many models hold saved engine options")
        for per_backend in value.values():
            if not per_backend:
                raise ValueError("a model entry must hold at least one backend key")
            if len(per_backend) > MAX_ENGINES_PER_MODEL_OPTIONS:
                raise ValueError("too many backend keys hold options for one model")
            for backend_key, entry in per_backend.items():
                if (problem := backend_key_problem(backend_key)) is not None:
                    raise ValueError(problem)
                if not entry:
                    raise ValueError("an engine options entry must not be empty")
                if (val_problem := engine_options_value_problem(entry)) is not None:
                    raise ValueError(val_problem)
        return value


def _normalize_options(
    options: ModelEngineOptionsMap,
) -> dict[ModelId, dict[str, dict[str, JsonValue]]]:
    normalized: dict[ModelId, dict[str, dict[str, JsonValue]]] = {}
    for model_id in sorted(options):
        per_backend = options[model_id]
        cleaned = {
            backend_key: copy.deepcopy(dict(per_backend[backend_key]))
            for backend_key in sorted(per_backend)
            if per_backend[backend_key]
        }
        if cleaned:
            normalized[model_id] = cleaned
    return normalized


def _as_file(options: ModelEngineOptionsMap) -> ModelEngineOptionsFile:
    """Build the file content for per-model engine options in stable key order."""
    normalized = _normalize_options(options)
    return ModelEngineOptionsFile(
        options={
            str(model_id): per_backend
            for model_id, per_backend in normalized.items()
        }
    )


def read_model_engine_options(
    path: Path = MODEL_ENGINE_OPTIONS_PATH,
) -> dict[ModelId, dict[str, dict[str, JsonValue]]] | None:
    """Return the saved per-model engine options, or ``None`` when unavailable.

    A missing file means no options were ever saved here. A damaged or
    malformed file is logged and ignored so it never stops the node.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as error:
        logger.warning(f"Saved engine options unreadable at {path}: {error}")
        return None
    try:
        saved = ModelEngineOptionsFile.model_validate_json(raw)
    except ValidationError as error:
        logger.warning(
            f"Saved engine options at {path} are not valid; ignoring them: "
            f"{error.error_count()} problem(s)"
        )
        return None
    return {
        ModelId(model_id): {
            backend_key: copy.deepcopy(entry)
            for backend_key, entry in per_backend.items()
        }
        for model_id, per_backend in saved.options.items()
    }


def write_model_engine_options(path: Path, options: ModelEngineOptionsMap) -> None:
    """Replace the saved per-model engine options in one durable step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.tmp")
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(_as_file(options).model_dump_json(by_alias=True).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, path)
    if os.name != "nt":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def options_are_writable(state: State | None) -> bool:
    """Whether a view may replace the saved per-model engine options."""
    return state is not None and state.last_event_applied_idx >= 0


@final
class ModelEngineOptionsRecorder:
    """Keep this node's saved per-model engine options equal to its replicated view."""

    def __init__(
        self,
        *,
        state_provider: Callable[[], State | None],
        path: Path = MODEL_ENGINE_OPTIONS_PATH,
    ) -> None:
        self._state_provider = state_provider
        self._path = path
        self._saved: dict[ModelId, dict[str, dict[str, JsonValue]]] | None = (
            read_model_engine_options(path)
        )

    async def record_once(self) -> bool:
        """Write the file when the view is writable and differs from it."""
        state = self._state_provider()
        if not options_are_writable(state):
            return False
        assert state is not None
        current = _normalize_options(state.model_engine_options)
        if current == (self._saved or {}):
            return False
        try:
            await to_thread.run_sync(write_model_engine_options, self._path, current)
        except OSError as error:
            logger.warning(f"Could not save engine options: {error}")
            return False
        self._saved = current
        return True

    async def run(self) -> None:
        """Check every few seconds for the life of the node."""
        while True:
            await self.record_once()
            await anyio.sleep(OPTIONS_CHECK_SECONDS)
