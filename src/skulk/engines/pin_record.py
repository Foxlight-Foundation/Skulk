"""Each node's saved copy of the cluster's revisioned engine package pins.

Replicated ``State`` holds every pin and explicit unpin tombstone while a
cluster runs, and failover carries them from a surviving node. When every node
restarts at once, each node's saved file preserves its last caught-up pin map
(including unpin tombstones at their latest revision) so startup reconciliation
by highest revision never resurrects an older cleared pin.
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal, final

import anyio
from anyio import to_thread
from loguru import logger
from pydantic import Field, ValidationError, field_validator

from skulk.shared.constants import SKULK_DATA_HOME
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_pins import (
    MAX_ENGINE_PACKAGE_PINS,
    EnginePackagePin,
    EnginePackagePinMap,
)
from skulk.shared.types.state import State
from skulk.utils.pydantic_ext import FrozenModel

ENGINE_PACKAGE_PINS_PATH: Final = (
    SKULK_DATA_HOME / "engine-pins" / "engine-package-pins.json"
)
"""Where each node keeps its durable pin snapshot."""

PINS_CHECK_SECONDS: Final = 5.0
"""How often the node compares its caught-up view with the file on disk."""


class EnginePackagePinsFile(FrozenModel):
    """On-disk representation of per-node revisioned engine package pins."""

    format_version: Literal[1] = Field(default=1, description="File schema version.")
    pins: dict[str, dict[str, EnginePackagePin]] = Field(
        default_factory=dict,
        description="Revisioned pin and unpin tombstone records by node and lane slot.",
    )

    @field_validator("pins")
    @classmethod
    def _require_well_formed_pins(
        cls, value: dict[str, dict[str, EnginePackagePin]]
    ) -> dict[str, dict[str, EnginePackagePin]]:
        """Refuse a file whose keys or count no valid pin command could produce."""
        total = 0
        for node_key, entries in value.items():
            total += len(entries)
            if total > MAX_ENGINE_PACKAGE_PINS:
                raise ValueError("too many engine package pin records")
            for slot, pin in entries.items():
                if str(pin.node_id) != node_key or pin.slot != slot:
                    raise ValueError(
                        "pin entry key does not match its node_id, engine_id and lane"
                    )
        return value


def _normalize_pins(
    pins: EnginePackagePinMap,
) -> dict[NodeId, dict[str, EnginePackagePin]]:
    """Copy a pin map into canonical sorted mutable dictionaries."""
    return {
        node_id: dict(sorted(pins[node_id].items()))
        for node_id in sorted(pins)
        if pins[node_id]
    }


def _as_file(pins: EnginePackagePinMap) -> EnginePackagePinsFile:
    """Build deterministic file content for ``pins``."""
    return EnginePackagePinsFile(
        pins={
            str(node_id): dict(sorted(pins[node_id].items()))
            for node_id in sorted(pins)
            if pins[node_id]
        }
    )


def read_engine_package_pins(
    path: Path = ENGINE_PACKAGE_PINS_PATH,
) -> dict[NodeId, dict[str, EnginePackagePin]] | None:
    """Return the saved pins and tombstones, or ``None`` when absent/unusable."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as error:
        logger.warning(f"Saved engine package pins unreadable at {path}: {error}")
        return None
    try:
        saved = EnginePackagePinsFile.model_validate_json(raw)
    except ValidationError as error:
        logger.warning(
            f"Saved engine package pins at {path} are not valid; ignoring them: "
            f"{error.error_count()} problem(s)"
        )
        return None
    return {
        NodeId(node_id): dict(entries)
        for node_id, entries in saved.pins.items()
        if entries
    }


def write_engine_package_pins(path: Path, pins: EnginePackagePinMap) -> None:
    """Replace the saved engine package pins atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.tmp")
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(_as_file(pins).model_dump_json(by_alias=True).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, path)
    if os.name != "nt":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def pins_are_writable(state: State | None) -> bool:
    """Whether a replicated view has caught up enough to persist its pins."""
    return state is not None and state.last_event_applied_idx >= 0


@final
class EnginePackagePinRecorder:
    """Keep this node's saved engine package pins equal to its caught-up view."""

    def __init__(
        self,
        *,
        state_provider: Callable[[], State | None],
        path: Path = ENGINE_PACKAGE_PINS_PATH,
    ) -> None:
        self._state_provider = state_provider
        self._path = path
        self._saved: dict[NodeId, dict[str, EnginePackagePin]] | None = (
            read_engine_package_pins(path)
        )

    async def record_once(self) -> bool:
        """Write the file when the view is caught up and differs from disk."""
        state = self._state_provider()
        if not pins_are_writable(state):
            return False
        assert state is not None
        current = _normalize_pins(state.engine_package_pins)
        if current == (self._saved or {}):
            return False
        try:
            await to_thread.run_sync(write_engine_package_pins, self._path, current)
        except OSError as error:
            logger.warning(f"Could not save engine package pins: {error}")
            return False
        self._saved = current
        return True

    async def run(self) -> None:
        """Check periodically for the life of the node."""
        while True:
            await self.record_once()
            await anyio.sleep(PINS_CHECK_SECONDS)
