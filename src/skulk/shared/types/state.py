from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, cast

from pydantic import (
    ConfigDict,
    Field,
    JsonValue,
    field_serializer,
    field_validator,
)
from pydantic.alias_generators import to_camel

from skulk.shared.topology import Topology, TopologySnapshot
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.engine_pins import EnginePackagePin
from skulk.shared.types.profiling import (
    NodeNetworkInfo,
    NodeThunderboltInfo,
    ThunderboltBridgeStatus,
)
from skulk.shared.types.restart_recovery import DepartedPlacement, PlacementIntent
from skulk.shared.types.steward_actions import (
    StewardActionProposal,
    StewardActionProposalId,
)
from skulk.shared.types.tasks import Task, TaskId
from skulk.shared.types.worker.downloads import DownloadProgress
from skulk.shared.types.worker.instances import Instance, InstanceFailure, InstanceId
from skulk.shared.types.worker.runners import RunnerId, RunnerStatus
from skulk.utils.pydantic_ext import CamelCaseModel


class State(CamelCaseModel):
    """Global system state.

    The :class:`Topology` instance is encoded/decoded via an immutable
    :class:`~shared.topology.TopologySnapshot` to ensure compatibility with
    standard JSON serialisation.
    """

    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=True,
        extra="forbid",
        # I want to reenable this ASAP, but it's causing an issue with TaskStatus
        strict=True,
        arbitrary_types_allowed=True,
    )
    instances: Mapping[InstanceId, Instance] = {}
    instance_failures: tuple[InstanceFailure, ...] = Field(
        default_factory=tuple,
        description=(
            "Bounded newest-first history of terminal placement failures retained "
            "after their instances are removed. Clean operator stops are excluded."
        ),
    )
    steward_action_proposals: Mapping[
        StewardActionProposalId, StewardActionProposal
    ] = Field(
        default={},
        description="Bounded authoritative steward proposals keyed by identity.",
    )
    restart_recovery_pending: bool = Field(
        default=False,
        description=(
            "True from a cold-started session's first event until its master has "
            "restored from the restart recovery record. While it is set, no node "
            "overwrites its own record with the nearly empty view of a cluster "
            "that is still coming back. Failover carries it, so a master that "
            "takes over mid-recovery finishes the job."
        ),
    )

    restart_recovery_placements: int | None = Field(
        default=None,
        ge=0,
        description=(
            "While a restore runs, how many placements the master is bringing "
            "back from the restart recovery record. None outside a restore and "
            "before the master has chosen which record to restore from."
        ),
    )

    restart_recovery_intents: tuple[PlacementIntent, ...] | None = Field(
        default=None,
        description=(
            "The placements a restore is bringing back, once the master has "
            "settled them (chosen its record, then reconciled it with what is "
            "running). Replicated so a master promoted in the middle of a "
            "restore finishes the same plan even when the node that held the "
            "chosen record is gone. None outside a restore and before the plan "
            "is settled."
        ),
    )

    departed_placements: tuple[DepartedPlacement, ...] = Field(
        default=(),
        description=(
            "Ordinary placements the master tore down because a machine they "
            "ran on went away, kept for a bounded time so the model is placed "
            "again when that machine returns. Replicated, and carried by "
            "failover, so a master promoted while the machine is away still "
            "brings the model back. Oldest first."
        ),
    )

    @field_validator("departed_placements", mode="before")
    @classmethod
    def _coerce_departed_placements(cls, value: object) -> object:
        """Restore the immutable list from JSON array wire values."""
        if isinstance(value, list):
            return tuple(cast("list[object]", value))
        return value

    @field_validator("restart_recovery_intents", mode="before")
    @classmethod
    def _coerce_restart_recovery_intents(cls, value: object) -> object:
        """Restore the immutable restore plan from JSON array wire values."""
        if isinstance(value, list):
            return tuple(cast("list[object]", value))
        return value

    @field_validator("instance_failures", mode="before")
    @classmethod
    def _coerce_instance_failures(cls, value: object) -> object:
        """Restore immutable failure history from JSON array wire values."""
        if isinstance(value, list):
            return tuple(cast("list[object]", value))
        return value

    runners: Mapping[RunnerId, RunnerStatus] = {}
    engine_package_needs: Mapping[RunnerId, int] = Field(
        default={},
        description=(
            "Bytes an engine package said a placed load takes, by runner. "
            "Memory accounting reserves the larger of this and its own "
            "estimate for that runner. Present only for runners served by an "
            "engine package whose engine gave a figure; removed with the "
            "placement."
        ),
    )
    downloads: Mapping[NodeId, Sequence[DownloadProgress]] = Field(
        default={},
        description=(
            "Durable per-node download outcomes. Current state retains completed "
            "and failed outcomes only; pending and ongoing progress is live telemetry."
        ),
    )
    tasks: Mapping[TaskId, Task] = {}
    last_seen: Mapping[NodeId, datetime] = Field(
        default={},
        description=(
            "Last indexed control-plane event timestamp per node. This is not a "
            "heartbeat or proof of current liveness and is stale by design for "
            "healthy nodes that have no changing control-plane state."
        ),
    )
    topology: Topology = Field(default_factory=Topology)
    tracing_enabled: bool = False
    model_trust_approved_remote_code_identities: tuple[str, ...] = Field(
        default_factory=tuple,
        description=(
            "Master-ordered immutable model-card identities approved to execute "
            "repository code across the cluster."
        ),
    )

    @field_validator(
        "model_trust_approved_remote_code_identities",
        mode="before",
    )
    @classmethod
    def _coerce_model_trust_identities(cls, value: object) -> object:
        """Restore the immutable trust set from JSON array wire values."""
        if isinstance(value, list):
            return tuple(cast("list[object]", value))
        return value

    model_engine_orders: Mapping[ModelId, tuple[str, ...]] = Field(
        default={},
        description=(
            "Each person-set engine order, by model name: backend tags, most "
            "preferred first. Placement consults a model's order ahead of its "
            "card's default order. A model with no entry follows its card. "
            "Set and cleared only by an explicit request, never by a launch."
        ),
    )

    @field_validator("model_engine_orders", mode="before")
    @classmethod
    def _coerce_model_engine_orders(cls, value: object) -> object:
        """Restore each order's immutable tuple from a JSON array."""
        if isinstance(value, Mapping):
            return {
                key: tuple(cast("list[object]", item)) if isinstance(item, list) else item
                for key, item in cast("Mapping[object, object]", value).items()
            }
        return value

    model_engine_options: Mapping[ModelId, Mapping[str, dict[str, JsonValue]]] = Field(
        default={},
        description=(
            "Optional per-model engine package options keyed by model name "
            "and backend key (engine name or lane tag), stored independently "
            "of signed model cards (OP2)."
        ),
    )

    engine_package_pins: Mapping[NodeId, Mapping[str, EnginePackagePin]] = Field(
        default={},
        description=(
            "Durable revisioned per-node, per-engine, per-lane pin records, "
            "including explicit unpin tombstones (pinned_build=None) that "
            "prevent older pins from resurrecting across failover or restart."
        ),
    )

    last_event_applied_idx: int = Field(default=-1, ge=-1)

    # Connectivity mappings stay on the control plane: apply() builds the
    # topology graph (RDMA edges, thunderbolt-bridge cycles) from them and the
    # placement planner reads node_network, so they must be ordered, not
    # last-write-wins telemetry (#279 slice 3 scoping).
    node_network: Mapping[NodeId, NodeNetworkInfo] = {}
    node_thunderbolt: Mapping[NodeId, NodeThunderboltInfo] = {}
    node_thunderbolt_bridge: Mapping[NodeId, ThunderboltBridgeStatus] = {}
    # node_resources (#279 slice 1), node_memory + node_system (#279 slice 2),
    # and node_identities + node_disk + node_rdma_ctl (#279 slice 3, the
    # observational readings) moved to the telemetry plane — gossiped
    # last-write-wins off the event log, held in TelemetryView, not here.
    # NB: do NOT add a model_validator(mode=
    # "before") to strip legacy keys for cross-version snapshots — that forces
    # the whole model into strict PYTHON-mode validation, where ISO datetime
    # strings (last_seen, serialized over the wire) are rejected, which silently
    # broke state-sync entirely (followers livelock requesting the event log
    # from 0). Mixed-version clusters are unsupported anyway (see #293 / the
    # versioning policy in CLAUDE.md), so extra="forbid" simply rejecting an
    # old snapshot's removed keys is the correct, intended behavior.

    # Detected cycles where all nodes have Thunderbolt bridge enabled (>2 nodes)
    thunderbolt_bridge_cycles: Sequence[Sequence[NodeId]] = []

    @field_serializer("topology", mode="plain")
    def _encode_topology(self, value: Topology) -> TopologySnapshot:
        return value.to_snapshot()

    @field_validator("topology", mode="before")
    @classmethod
    def _deserialize_topology(cls, value: object) -> Topology:  # noqa: D401 – Pydantic validator signature
        """Convert an incoming *value* into a :class:`Topology` instance.

        Accepts either an already constructed :class:`Topology` or a mapping
        representing :class:`~shared.topology.TopologySnapshot`.
        """

        if isinstance(value, Topology):
            return value

        if isinstance(value, Mapping):  # likely a snapshot-dict coming from JSON
            snapshot = TopologySnapshot(**cast(dict[str, Any], value))  # type: ignore[arg-type]
            return Topology.from_snapshot(snapshot)

        raise TypeError("Invalid representation for Topology field in State")

    @field_validator("last_seen", mode="before")
    @classmethod
    def _coerce_last_seen(cls, value: object) -> object:
        """Coerce ISO datetime strings in ``last_seen`` back to ``datetime``.

        A ``StateSnapshotHydrated`` event persisted to the disk event log is
        read back through the ``Event`` TypeAdapter, whose ``TaggedModel`` wrap
        validator unwraps the ``{ClassName: inner}`` envelope by re-validating
        the inner payload as a *python* object. Under ``strict=True`` that path
        does not apply JSON-mode coercion to the nested ``State``, so the ISO
        datetime strings that JSON serialization produced for ``last_seen`` are
        rejected (``datetime_type``), halting event-log replay (#279 Phase 3 /
        the failover-seed read). Coerce them here — scoped to this one field, so
        unlike a model-level ``before`` validator it does not force the whole
        model into python-mode validation (which previously broke state-sync,
        see the note on ``last_seen`` above). Over-the-wire state-sync seeds
        ``last_seen`` empty, so this only matters for the disk path.
        """
        if isinstance(value, Mapping):
            return {
                key: (
                    datetime.fromisoformat(item) if isinstance(item, str) else item
                )
                for key, item in cast("Mapping[object, object]", value).items()
            }
        return value
