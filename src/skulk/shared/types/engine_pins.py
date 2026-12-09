"""Durable revisioned per-node, per-engine, per-lane pin policy and helpers.

A pin binds one ``(node_id, engine_id, lane)`` to an exact package manifest
digest so new placements and first-use on-demand installs on that node resolve
to the pinned build rather than a newer channel recommendation, and unguarded
activations or rollbacks to another build are refused with ``pin_conflict``.

Clearing a pin writes an explicit unpin tombstone (``pinned_build=None`` at
``revision + 1``) rather than deleting the record. That monotonic revision
ensures an older saved pin can never resurrect across master elections, event
replay, or cold-start file reconciliation.
"""

from collections.abc import Mapping, Sequence
from typing import Final, Literal

from pydantic import ConfigDict, Field

from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_packages import (
    ENGINE_BUILD_PATTERN,
    ENGINE_ID_PATTERN,
    EnginePackageLane,
    NodeEnginePackage,
)
from skulk.utils.pydantic_ext import CamelCaseModel

MAX_ENGINE_PACKAGE_PINS: Final = 1024
"""Most distinct ``(node_id, engine_id, lane)`` pin records retained at once."""

EnginePinRefusalCode = Literal[
    "pin_revision_conflict",
    "pin_limit_reached",
    "pin_operation_in_progress",
]
"""Typed refusal codes for revisioned pin mutations."""


def engine_pin_slot(engine_id: str, lane: str) -> str:
    """Return the unambiguous per-node map key for ``(engine_id, lane)``."""
    return f"{engine_id}:{lane}"


class EnginePackagePin(CamelCaseModel):
    """Revisioned pin or unpin tombstone for one node, engine ID and lane."""

    model_config = ConfigDict(frozen=True)

    node_id: NodeId = Field(
        min_length=1,
        max_length=128,
        description="Node whose engine package lane this pin governs.",
    )
    engine_id: str = Field(
        max_length=64,
        pattern=ENGINE_ID_PATTERN,
        description="The publisher.engine identity.",
    )
    lane: EnginePackageLane = Field(
        description="The accelerator class: metal, cuda, rocm, vulkan or cpu."
    )
    revision: int = Field(
        ge=1,
        description=(
            "Monotonically increasing revision for this (node_id, engine_id, "
            "lane), starting at 1 and advancing on every pin or unpin change."
        ),
    )
    pinned_build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description=(
            "Pinned manifest digest, or null for an explicit unpin tombstone "
            "that prevents older pins from resurrecting on failover or restart."
        ),
    )

    @property
    def slot(self) -> str:
        """Per-node dictionary key ``<engine_id>:<lane>``."""
        return engine_pin_slot(self.engine_id, self.lane)

    @property
    def backend_tag(self) -> str:
        """Concrete backend tag governed by this pin, e.g. ``tensorfold-rocm``."""
        return f"{self.engine_id.split('.', 1)[1]}-{self.lane}"


EnginePackagePinMap = Mapping[NodeId, Mapping[str, EnginePackagePin]]
"""Nested ``node_id -> '<engine_id>:<lane>' -> EnginePackagePin`` mapping."""


def engine_package_pin(
    pins: EnginePackagePinMap | None,
    node_id: NodeId,
    engine_id: str,
    lane: str,
) -> EnginePackagePin | None:
    """Look up the pin or tombstone record for ``(node_id, engine_id, lane)``."""
    if not pins:
        return None
    for_node = pins.get(node_id)
    if not for_node:
        return None
    return for_node.get(engine_pin_slot(engine_id, lane))


def active_pinned_build(
    pins: EnginePackagePinMap | None,
    node_id: NodeId,
    engine_id: str,
    lane: str,
) -> str | None:
    """Return the active pinned build digest, or ``None`` if unpinned/tombstoned."""
    record = engine_package_pin(pins, node_id, engine_id, lane)
    return None if record is None else record.pinned_build


def pin_record_count(pins: EnginePackagePinMap | None) -> int:
    """Count total ``(node_id, engine_id, lane)`` entries across all nodes."""
    if not pins:
        return 0
    return sum(len(for_node) for for_node in pins.values())


def put_engine_package_pin(
    pins: EnginePackagePinMap,
    pin: EnginePackagePin,
) -> dict[NodeId, dict[str, EnginePackagePin]]:
    """Return a copy of ``pins`` with ``pin`` applied if its revision is not older."""
    copied: dict[NodeId, dict[str, EnginePackagePin]] = {
        node_id: dict(entries) for node_id, entries in sorted(pins.items()) if entries
    }
    slot = pin.slot
    existing = copied.get(pin.node_id, {}).get(slot)
    if existing is not None and pin.revision < existing.revision:
        return copied
    for_node = dict(copied.get(pin.node_id, {}))
    for_node[slot] = pin
    copied[pin.node_id] = dict(sorted(for_node.items()))
    return dict(sorted(copied.items()))


def reconcile_engine_package_pins(
    *sources: EnginePackagePinMap | None,
) -> dict[NodeId, dict[str, EnginePackagePin]]:
    """Merge pin maps by ``(node_id, engine_id, lane)``, keeping highest revision.

    When two sources carry the same revision, the earlier source in ``sources``
    wins. An unpin tombstone (``pinned_build=None``) at revision ``r`` always
    beats an active pin at revision ``< r``.
    """
    merged: dict[NodeId, dict[str, EnginePackagePin]] = {}
    for source in sources:
        if not source:
            continue
        for node_id, entries in source.items():
            for slot, candidate in entries.items():
                canonical_slot = candidate.slot
                if slot != canonical_slot or candidate.node_id != node_id:
                    continue
                for_node = merged.setdefault(node_id, {})
                current = for_node.get(canonical_slot)
                if current is None or candidate.revision > current.revision:
                    for_node[canonical_slot] = candidate
    return {
        node_id: dict(sorted(entries.items()))
        for node_id, entries in sorted(merged.items())
        if entries
    }


def with_engine_pins(
    packages: Sequence[NodeEnginePackage],
    pins_for_node: Mapping[str, EnginePackagePin] | None,
) -> tuple[NodeEnginePackage, ...]:
    """Overlay ``pinned_build`` and ``pin_revision`` onto a node's package rows."""
    if not pins_for_node:
        return tuple(packages)
    updated: list[NodeEnginePackage] = []
    for package in packages:
        pin = pins_for_node.get(engine_pin_slot(package.engine_id, package.lane))
        if pin is None:
            updated.append(package)
            continue
        if (
            package.pinned_build == pin.pinned_build
            and package.pin_revision == pin.revision
        ):
            updated.append(package)
            continue
        updated.append(
            package.model_copy(
                update={
                    "pinned_build": pin.pinned_build,
                    "pin_revision": pin.revision,
                }
            )
        )
    return tuple(updated)
