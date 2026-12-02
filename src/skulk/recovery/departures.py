"""Pure helpers for bringing a model back when its own machine returns.

Restart recovery covers a cluster that starts cold. This covers the other
case: one machine of a running cluster restarts. The master tears down the
placements on it once the machine has been gone for the liveness timeout,
and the restarted machine joins under a new node ID, so nothing connects the
two. The master therefore keeps each such placement, with its machines named
by install ID, and places it again when those machines are back.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime
from uuid import UUID

from loguru import logger

from skulk.master.placement import (
    PlacementError,
    replacement_command_for_download_failed_instance,
)
from skulk.recovery.record import placement_intent_of
from skulk.recovery.restore import INFO_WAIT_AFTER_SETTLE_SECONDS
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import InstanceFailureRecorded
from skulk.shared.types.restart_recovery import DepartedPlacement, PlacementIntent
from skulk.shared.types.worker.instances import Instance, InstanceFailure, InstanceId

DEPARTED_PLACEMENT_LIMIT = 32
"""Most placements kept waiting for a machine. The oldest leaves first."""

RETURN_SETTLE_SECONDS = 60.0
"""How long, after a machine is seen back, a placement that does not fit is
tried again. A machine that has just started may still be freeing what its
last run held, or have reported only part of what it can do."""

RETURN_INFO_WAIT_SECONDS = INFO_WAIT_AFTER_SETTLE_SECONDS
"""How long a placement is tried again while the planner still lacks the
returned machine's memory or resources."""

CopyKey = tuple[str, int]
"""A model and the number of machines one copy of it spans."""


def copy_key(intent: PlacementIntent) -> CopyKey:
    """The model and width that identify interchangeable copies of an intent."""
    return (str(intent.model_id), intent.min_nodes)


def running_copies(instances: Mapping[InstanceId, Instance]) -> Counter[CopyKey]:
    """Count ordinary instances by model and width.

    Args:
        instances: The instances to count; the caller leaves out those being
            torn down.

    Returns:
        How many ordinary copies of each model and width there are. System
        placements and instances with no shards are not counted.
    """
    counts: Counter[CopyKey] = Counter()
    for instance in instances.values():
        if instance.system_role is not None:
            continue
        try:
            width = replacement_command_for_download_failed_instance(
                instance, frozenset()
            ).min_nodes
        except PlacementError:
            continue
        counts[(str(instance.shard_assignments.model_id), width)] += 1
    return counts


def departures_of(
    torn_down: Sequence[Instance],
    *,
    install_ids: Mapping[NodeId, UUID],
    surviving_copies: Mapping[CopyKey, int],
    now: datetime,
) -> list[DepartedPlacement]:
    """Describe the ordinary placements a machine's departure is taking down.

    System placements are left out: the steward has its own rule. So is a
    placement with a machine that cannot be named by install ID, because its
    return could not be recognized.

    Args:
        torn_down: Instances this planning pass tears down for node loss.
        install_ids: Stable install ID per node, from node telemetry, used
            for a machine the instance itself does not name.
        surviving_copies: Ordinary copies that keep running, by model and
            width.
        now: UTC time of this pass.

    Returns:
        One entry per placement that can be brought back.
    """
    departed: list[DepartedPlacement] = []
    for instance in torn_down:
        if instance.system_role is not None:
            continue
        intent = placement_intent_of(instance, install_ids)
        if intent is None:
            continue
        if len(intent.host_install_ids) != len(instance.shard_assignments.node_to_runner):
            logger.info(
                f"{intent.model_id} will not be placed again when its machine "
                "returns: the machine it ran on was never identified"
            )
            continue
        departed.append(
            DepartedPlacement(
                instance_id=instance.instance_id,
                intent=intent,
                engine_order=tuple(instance.engine_order),
                departed_at=now,
                other_copies=surviving_copies.get(copy_key(intent), 0),
            )
        )
    return departed


def add_departures(
    waiting: Sequence[DepartedPlacement], new: Sequence[DepartedPlacement]
) -> tuple[DepartedPlacement, ...]:
    """Add new entries to the ones already waiting, within the limit.

    A copy that an earlier entry counted as still running may be one of the
    new departures, so each earlier entry's count drops by the new entries of
    its model and width.

    Args:
        waiting: Entries already kept, oldest first.
        new: Entries from this planning pass.

    Returns:
        The combined list, oldest first, holding at most
        ``DEPARTED_PLACEMENT_LIMIT`` entries.
    """
    if not new:
        return tuple(waiting)
    gone = Counter(copy_key(entry.intent) for entry in new)
    lowered = [
        entry.model_copy(
            update={
                "other_copies": max(
                    0, entry.other_copies - gone[copy_key(entry.intent)]
                )
            }
        )
        if gone[copy_key(entry.intent)]
        else entry
        for entry in waiting
    ]
    return tuple([*lowered, *new][-DEPARTED_PLACEMENT_LIMIT:])


def hosts_back(
    intent: PlacementIntent, live: Mapping[UUID, NodeId]
) -> frozenset[NodeId] | None:
    """The nodes an intent's machines run as now, when every one is back.

    Args:
        intent: The departed placement.
        live: Install ID to node ID for machines connected now.

    Returns:
        The current node IDs of all its machines, or ``None`` while at least
        one is still away.
    """
    if not all(install_id in live for install_id in intent.host_install_ids):
        return None
    return frozenset(live[install_id] for install_id in intent.host_install_ids)


def with_one_more_copy(
    entries: Sequence[DepartedPlacement], key: CopyKey
) -> list[DepartedPlacement]:
    """Count a copy just placed again in every other entry of its model."""
    return [
        entry.model_copy(update={"other_copies": entry.other_copies + 1})
        if copy_key(entry.intent) == key
        else entry
        for entry in entries
    ]


def return_failure_event(
    intent: PlacementIntent, reason: str, *, now: datetime
) -> InstanceFailureRecorded:
    """Record, where the operator looks, that a placement could not come back.

    Args:
        intent: The placement that could not be placed again.
        reason: Plain-language cause, completing "Could not bring back X when
            its machine returned: ...".
        now: UTC time of the decision.

    Returns:
        The failure event. The torn-down instance already has its own record,
        so this one carries a fresh identity.
    """
    return InstanceFailureRecorded(
        failure=InstanceFailure(
            instance_id=InstanceId(),
            model_id=intent.model_id,
            system_role=None,
            error_code="placement_failed",
            error_message=(
                f"Could not bring back {intent.model_id} when its machine "
                f"returned: {reason}"
            )[:2048],
            affected_node_ids=(),
            recorded_at=now,
        )
    )
