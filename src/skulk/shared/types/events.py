from datetime import datetime
from typing import Annotated, Literal, cast, final, get_args

from pydantic import (
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    JsonValue,
    field_validator,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema

from skulk.shared.models.model_cards import ModelCard
from skulk.shared.topology import Connection
from skulk.shared.types.chunks import GenerationChunk, InputChunk
from skulk.shared.types.common import (
    CommandId,
    Id,
    ModelId,
    NodeId,
    SessionId,
    SystemId,
)
from skulk.shared.types.engine_packages import (
    ENGINE_BUILD_PATTERN,
    ENGINE_ID_PATTERN,
    ENGINE_OPERATION_ID_PATTERN,
    EnginePackageAction,
    EnginePackageLane,
    EnginePackageOperation,
    EnginePackageOperationKind,
    EnginePinAction,
)
from skulk.shared.types.engine_pins import EnginePackagePin, EnginePinRefusalCode
from skulk.shared.types.native_music import NativeMusicDevice
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.restart_recovery import DepartedPlacement, PlacementIntent
from skulk.shared.types.state import State
from skulk.shared.types.steward_actions import StewardActionProposal
from skulk.shared.types.tasks import Task, TaskId, TaskStatus
from skulk.shared.types.worker.downloads import (
    DownloadCompleted,
    DownloadFailed,
    DownloadPending,
    DownloadProgress,
)
from skulk.shared.types.worker.instances import Instance, InstanceFailure, InstanceId
from skulk.shared.types.worker.runners import RunnerId, RunnerStatus
from skulk.utils.info_gatherer.info_gatherer import (
    GatheredInfo,
    MacThunderboltConnections,
    MacThunderboltIdentifiers,
    NodeNetworkInterfaces,
    ThunderboltBridgeInfo,
)
from skulk.utils.pydantic_ext import CamelCaseModel, FrozenModel, TaggedModel


class EventId(Id):
    """
    Newtype around `ID`
    """


class BaseEvent(TaggedModel):
    event_id: EventId = Field(default_factory=EventId)
    # Internal, for debugging. Please don't rely on this field for anything!
    _master_time_stamp: None | datetime = None


class TestEvent(BaseEvent):
    __test__ = False


class TaskCreated(BaseEvent):
    task_id: TaskId
    task: Task


class TaskAcknowledged(BaseEvent):
    task_id: TaskId


class TaskDeleted(BaseEvent):
    task_id: TaskId


class TaskStatusUpdated(BaseEvent):
    task_id: TaskId
    task_status: TaskStatus


class TaskFailed(BaseEvent):
    task_id: TaskId
    error_type: str
    error_message: str


class AudioCppPreparationRequested(BaseEvent):
    """Master-ordered request for a single worker to prepare the music engine."""

    request_id: CommandId
    target_node: NodeId
    owner_node: NodeId
    variant: Literal["cpu", "vulkan", "cuda"] = Field(
        default="cpu",
        description="Pinned engine package variant selected by the requesting API node.",
    )
    expires_at: float = Field(
        description="Unix deadline after which replay must not trigger package acquisition."
    )


class AudioCppPreparationCompleted(BaseEvent):
    """Target worker's verified readiness snapshot, ordered before mount."""

    request_id: CommandId
    target_node: NodeId
    owner_node: NodeId
    success: bool
    error: str | None = Field(default=None, max_length=1024)
    resources: NodeResources | None = Field(
        default=None,
        description="Fresh worker-verified resources on success, used as a placement barrier.",
    )

    @model_validator(mode="after")
    def _require_success_resources(self) -> "AudioCppPreparationCompleted":
        """A successful preparation must carry the exact verified resource facts."""

        if self.success and self.resources is None:
            raise ValueError("Successful audio.cpp preparation requires resources")
        return self


@final
class DemucsPreparationRequested(BaseEvent):
    """Ordered exact-package preparation request; no installable lane is ready yet."""

    model_config = ConfigDict(frozen=True, strict=True)

    request_id: CommandId = Field(description="Correlated preparation request.")
    target_node: NodeId = Field(description="Selected live worker.")
    owner_node: NodeId = Field(description="Accepting API node.")
    package_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
        description="Fixed whole-package digest.",
    )
    device: Literal["cpu", "mps"] = Field(description="Explicit native compute lane.")
    expires_at: float = Field(
        description="Absolute Unix deadline including queued work."
    )


@final
class DemucsPreparationCompleted(BaseEvent):
    """Ordered verified-library snapshot; loaded-model readiness remains separate."""

    model_config = ConfigDict(frozen=True, strict=True)

    request_id: CommandId = Field(description="Correlated preparation request.")
    target_node: NodeId = Field(description="Worker that verified this package/device.")
    owner_node: NodeId = Field(description="Accepting API node.")
    success: bool = Field(
        description="Whether exact package/device verification succeeded."
    )
    error: str | None = Field(
        default=None, max_length=1024, description="Bounded preparation failure."
    )
    resources: NodeResources | None = Field(
        default=None, description="Fresh worker-owned resource snapshot on success."
    )

    @model_validator(mode="after")
    def require_verified_resources(self) -> "DemucsPreparationCompleted":
        """Require a resource snapshot exactly when verification succeeded."""
        if self.success and self.resources is None:
            raise ValueError(
                "successful native preparation requires verified resources"
            )
        if not self.success and self.resources is not None:
            raise ValueError(
                "failed native preparation cannot publish resource evidence"
            )
        return self


@final
class AceStepPreparationRequested(BaseEvent):
    """Order an exact native music library request without advertising readiness."""

    model_config = ConfigDict(frozen=True, strict=True)

    request_id: CommandId = Field(description="Correlated preparation command.")
    target_node: NodeId = Field(description="Selected live worker.")
    owner_node: NodeId = Field(description="Accepting API node.")
    package_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$", description="Fixed complete package digest."
    )
    device: NativeMusicDevice = Field(description="Explicit native compute lane.")
    expires_at: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Absolute Unix deadline covering queue, verification and execution.",
    )


@final
class AceStepPreparationCompleted(BaseEvent):
    """Publish one ordered verified library snapshot, separate from model loading."""

    model_config = ConfigDict(frozen=True, strict=True)

    request_id: CommandId = Field(description="Correlated preparation command.")
    target_node: NodeId = Field(description="Worker owning the library observation.")
    owner_node: NodeId = Field(description="Accepting API node.")
    package_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$", description="Requested complete package digest."
    )
    device: NativeMusicDevice = Field(description="Requested explicit compute lane.")
    success: bool = Field(description="Exact package/device verification succeeded.")
    error: str | None = Field(
        default=None,
        min_length=1,
        max_length=1024,
        description="Bounded diagnostic on failed preparation only.",
    )
    resources: NodeResources | None = Field(
        default=None,
        description="Fresh worker-owned verified snapshot on success only.",
    )

    @model_validator(mode="after")
    def require_verification_outcome(self) -> "AceStepPreparationCompleted":
        """Bind successful evidence and unsuccessful diagnostics without ambiguity."""
        if self.success:
            if self.resources is None or self.error is not None:
                raise ValueError(
                    "native music verification needs resources and no error"
                )
            backend = (
                "ace_step-metal" if self.device == "mps" else f"ace_step-{self.device}"
            )
            probe = self.resources.native_music_probes.get(backend)
            if probe is None or probe.device != self.device:
                raise ValueError("native music success needs its executed library lane")
        elif self.resources is not None or self.error is None:
            raise ValueError(
                "native music failure needs a diagnostic without resources"
            )
        return self


class InstanceCreated(BaseEvent):
    instance: Instance

    def __eq__(self, other: object) -> bool:
        if isinstance(other, InstanceCreated):
            return self.instance == other.instance and self.event_id == other.event_id

        return False


class InstanceDeleted(BaseEvent):
    instance_id: InstanceId


class InstanceFailureRecorded(BaseEvent):
    """Retain why a terminally failed placement vanished before deleting it."""

    model_config = ConfigDict(frozen=True)

    failure: InstanceFailure


class RunnerStatusUpdated(BaseEvent):
    runner_id: RunnerId
    runner_status: RunnerStatus


class EnginePackageNeedStated(BaseEvent):
    """An engine package said what one placed load takes on its node.

    The worker asks the package's adapter just before it dispatches the load
    and sends this once its own live memory check has passed. The master
    reserves the larger of this figure and its own estimate for that runner,
    so a later placement on the node is not admitted against memory the
    engine is about to take.
    """

    model_config = ConfigDict(frozen=True)

    runner_id: RunnerId = Field(
        description="The runner of the placement the engine was asked about."
    )
    need_bytes: int = Field(
        ge=0,
        description=(
            "Bytes the engine said this load takes, in the memory pool the "
            "runner's backend is admitted against."
        ),
    )


class EnginePackageChangeRequested(BaseEvent):
    """Master-ordered request for one worker to change an engine package it holds."""

    model_config = ConfigDict(frozen=True)

    request_id: CommandId = Field(description="The command this request answers.")
    target_node: NodeId = Field(description="The node whose package is changed.")
    owner_node: NodeId = Field(description="The API node waiting for the answer.")
    engine_id: str = Field(max_length=64, pattern=ENGINE_ID_PATTERN)
    lane: EnginePackageLane
    action: EnginePackageAction
    build: str | None = Field(default=None, pattern=ENGINE_BUILD_PATTERN)
    expected_active_build: str | None = Field(
        default=None, pattern=ENGINE_BUILD_PATTERN
    )
    require_expected_active_build: bool = False
    effective_pinned_build: str | None = Field(
        default=None, pattern=ENGINE_BUILD_PATTERN
    )
    pin_action: EnginePinAction = "keep"
    expected_pin_revision: int | None = Field(default=None, ge=0)
    expires_at: float = Field(
        description="Unix deadline after which a replayed request changes nothing."
    )


class EnginePackageChangeCompleted(BaseEvent):
    """How a requested engine package change ended on its node.

    A refusal carries only a short code. The node's own words can name local
    paths and stay in its log.
    """

    model_config = ConfigDict(frozen=True)

    request_id: CommandId = Field(description="The command this answers.")
    target_node: NodeId = Field(description="The node that was asked.")
    owner_node: NodeId = Field(description="The API node waiting for the answer.")
    success: bool = Field(description="Whether the change was made.")
    code: str | None = Field(
        default=None,
        pattern=r"^[a-z_]{1,64}$",
        description="Why the change was not made. Present only for a refusal.",
    )
    resources: NodeResources | None = Field(
        default=None,
        description=(
            "What the node reports about itself after the change, so the next "
            "launch is stamped with the build that is now active."
        ),
    )
    committed_active_build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description="Active build committed by this change, when applicable.",
    )
    engine_id: str | None = Field(
        default=None, max_length=64, pattern=ENGINE_ID_PATTERN
    )
    lane: EnginePackageLane | None = None
    pin_action: EnginePinAction = "keep"
    expected_pin_revision: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _require_matching_outcome(self) -> "EnginePackageChangeCompleted":
        """A change made carries the node's facts; a refusal carries its code."""
        if self.success and (self.resources is None or self.code is not None):
            raise ValueError("A completed engine package change requires resources")
        if not self.success and (self.code is None or self.resources is not None):
            raise ValueError("A refused engine package change requires its code")
        return self


class EnginePackagePinSet(BaseEvent):
    """Master-ordered revisioned pin or explicit unpin tombstone mutation."""

    model_config = ConfigDict(frozen=True)

    pin: EnginePackagePin = Field(
        description="New revisioned pin or explicit unpin tombstone."
    )
    mutation_command_id: CommandId | None = Field(
        default=None, description="Command this pin mutation answers, when direct."
    )


class EnginePackagePinRefused(BaseEvent):
    """Master-ordered typed refusal of a stale or over-limit pin mutation."""

    model_config = ConfigDict(frozen=True)

    mutation_command_id: CommandId = Field(description="Command being refused.")
    node_id: NodeId
    engine_id: str = Field(max_length=64, pattern=ENGINE_ID_PATTERN)
    lane: EnginePackageLane
    code: EnginePinRefusalCode
    expected_revision: int = Field(ge=0)
    current_revision: int = Field(ge=0)
    current_pinned_build: str | None = Field(default=None, pattern=ENGINE_BUILD_PATTERN)


class EnginePackageOperationRequested(BaseEvent):
    """Master-ordered request for one worker to run an engine package operation."""

    model_config = ConfigDict(frozen=True)

    request_id: CommandId = Field(description="Correlated command ID.")
    operation_id: str = Field(pattern=ENGINE_OPERATION_ID_PATTERN)
    target_node: NodeId
    owner_node: NodeId
    kind: EnginePackageOperationKind
    engine_id: str | None = Field(
        default=None, max_length=64, pattern=ENGINE_ID_PATTERN
    )
    lane: EnginePackageLane | None = None
    target_build: str | None = Field(default=None, pattern=ENGINE_BUILD_PATTERN)
    bundle_path: str | None = Field(default=None, min_length=1, max_length=1024)
    offline: bool = False
    expected_active_build: str | None = Field(
        default=None, pattern=ENGINE_BUILD_PATTERN
    )
    require_expected_active_build: bool = False
    effective_pinned_build: str | None = Field(
        default=None, pattern=ENGINE_BUILD_PATTERN
    )
    pin_action: EnginePinAction = "keep"
    expected_pin_revision: int | None = Field(default=None, ge=0)
    expires_at: float = Field(
        description="Unix deadline after which a replayed request starts nothing."
    )


class EnginePackageOperationCancelRequested(BaseEvent):
    """Master-ordered request to cancel an engine package operation on a worker."""

    model_config = ConfigDict(frozen=True)

    request_id: CommandId = Field(description="Correlated cancel command ID.")
    operation_id: str = Field(pattern=ENGINE_OPERATION_ID_PATTERN)
    target_node: NodeId
    owner_node: NodeId
    expires_at: float = Field(
        description="Unix deadline after which a replayed cancel is ignored."
    )


class EnginePackageOperationCompleted(BaseEvent):
    """Terminal result of one engine package operation on a worker node."""

    model_config = ConfigDict(frozen=True)

    request_id: CommandId = Field(description="Correlated command ID.")
    target_node: NodeId
    owner_node: NodeId
    operation: EnginePackageOperation
    resources: NodeResources | None = Field(
        default=None,
        description="Fresh worker-reported node resources when inventory may have changed.",
    )
    pin_action: EnginePinAction = "keep"
    expected_pin_revision: int | None = Field(default=None, ge=0)


class NodeTimeoutEvidence(FrozenModel):
    """Signal ages captured when the master decides to prune a node."""

    last_logged_event_age_seconds: float = Field(
        ge=0,
        description="Age of the node's last indexed control-plane event.",
    )
    heartbeat_age_seconds: float | None = Field(
        default=None,
        ge=0,
        description="Age of the node's last dedicated telemetry heartbeat receipt.",
    )
    fallback_telemetry_age_seconds: float | None = Field(
        default=None,
        ge=0,
        description="Age of the node's last non-heartbeat telemetry receipt.",
    )
    effective_age_seconds: float = Field(
        ge=0,
        description="Age of the freshest available liveness signal.",
    )
    timeout_seconds: float = Field(
        gt=0,
        description="Configured liveness timeout used for the prune decision.",
    )


class NodeTimedOut(BaseEvent):
    """Remove a node after every available liveness signal becomes stale."""

    node_id: NodeId = Field(description="Node removed from cluster membership.")
    evidence: NodeTimeoutEvidence | None = Field(
        default=None,
        description=(
            "Signal ages captured by the deciding master; absent only on legacy "
            "or manually constructed events."
        ),
    )


# TODO: bikeshed this name
class NodeGatheredInfo(BaseEvent):
    node_id: NodeId
    when: str  # this is a manually cast datetime overrode by the master when the event is indexed, rather than the local time on the device
    info: GatheredInfo


class NodeDownloadProgress(BaseEvent):
    """Durable download outcome or reset decision.

    Current producers emit only ``DownloadCompleted``/``DownloadFailed`` and
    rare ``DownloadPending`` reset decisions here. ``DownloadOngoing`` remains
    decodable for replay of older event logs but is ignored by current apply.
    """

    download_progress: DownloadProgress


class ChunkGenerated(BaseEvent):
    command_id: CommandId
    chunk: GenerationChunk


class InputChunkReceived(BaseEvent):
    command_id: CommandId
    chunk: InputChunk


class TopologyEdgeCreated(BaseEvent):
    conn: Connection


class TopologyEdgeDeleted(BaseEvent):
    conn: Connection


class CustomModelCardAdded(BaseEvent):
    model_card: ModelCard
    mutation_command_id: CommandId | None = None
    """Command acknowledged by this applied card mutation, when available."""


class CustomModelCardDeleted(BaseEvent):
    model_id: ModelId
    mutation_command_id: CommandId | None = None
    """Command acknowledged by this applied card mutation, when available."""


class ModelEngineOrderChanged(BaseEvent):
    """A person's engine order for one model was set or cleared."""

    model_id: ModelId = Field(description="Name of the model the order is for.")
    engine_order: list[str] | None = Field(
        default=None,
        description=(
            "Backend tags, most preferred first. ``None`` means the model no "
            "longer has an order of its own."
        ),
    )
    mutation_command_id: CommandId | None = Field(
        default=None, description="Command this change answers, when known."
    )


class ModelEngineOptionsSet(BaseEvent):
    """Per-model engine package options for ``(model_id, backend_key)`` were set or cleared."""

    model_id: ModelId = Field(description="Name of the model the options are for.")
    backend_key: str = Field(
        description="Engine name or backend lane tag the options apply to."
    )
    engine_options: dict[str, JsonValue] | None = Field(
        default=None,
        description=(
            "Bounded package option map. ``None`` or empty means the entry was cleared."
        ),
    )
    mutation_command_id: CommandId | None = Field(
        default=None, description="Command this change answers, when known."
    )


class StagedModelEvicted(BaseEvent):
    """A store-deleted model whose staged copies every node should drop (#427).

    apply() clears the model's download entries from State (so the planner
    re-stages on a future placement instead of loading deleted files); each
    worker reacts by removing the model's staged directory from disk.
    """

    model_id: ModelId


class StateSnapshotHydrated(BaseEvent):
    """Local-only bootstrap event that replaces follower state from a snapshot."""

    state: State


@final
class TraceEventData(FrozenModel):
    name: str
    start_us: int
    duration_us: int
    rank: int
    category: str
    node_id: str | None = None
    model_id: str | None = None
    task_kind: Literal["image", "text", "embedding", "speech"] | None = None
    tags: list[str] = Field(default_factory=list)
    attrs: dict[str, str | int | float | bool | list[str]] = Field(default_factory=dict)


@final
class TracesCollected(BaseEvent):
    task_id: TaskId
    rank: int
    traces: list[TraceEventData]


@final
class TracesMerged(BaseEvent):
    task_id: TaskId
    traces: list[TraceEventData]


@final
class TracingStateChanged(BaseEvent):
    """Cluster-wide runtime tracing state change."""

    enabled: bool


class ModelTrustApprovalChanged(BaseEvent):
    """One master-ordered exact-card repository-code trust decision."""

    trust_identity: str = Field(
        pattern=r"^(?:card|local)_[a-z2-7]{52}$",
        description="Immutable signed-card or content-derived model trust identity.",
    )
    approved: bool = Field(
        description="Whether repository code for the exact identity is authorized."
    )


class StewardActionProposalChanged(BaseEvent):
    """Create or replace one authoritative steward proposal record."""

    proposal: StewardActionProposal


class RestartRecoveryStarted(BaseEvent):
    """What a restore is bringing back was settled or changed.

    Sets ``State.restart_recovery_placements`` and, when present,
    ``State.restart_recovery_intents``. The cold-start seed already carries
    the count from the master's own record; this is ordered when the master
    chooses a record and when it reconciles that record with what is running,
    so a master promoted mid-restore can finish the same plan.
    """

    placements: int = Field(
        ge=0, description="Placements the master is about to request from the record."
    )
    intents: tuple[PlacementIntent, ...] | None = Field(
        default=None,
        description=(
            "The placements themselves, in order; None when only the count is known."
        ),
    )

    @field_validator("intents", mode="before")
    @classmethod
    def _coerce_intents(cls, value: object) -> object:
        """Restore the immutable plan from JSON array wire values."""
        if isinstance(value, list):
            return tuple(cast("list[object]", value))
        return value


class DepartedPlacementsChanged(BaseEvent):
    """The placements waiting for their machine to come back changed.

    Replaces ``State.departed_placements`` with the master's current list. It
    is ordered when a placement is torn down because a machine went away, and
    again when such a placement is brought back, given up on, or outlives its
    wait.
    """

    departed: tuple[DepartedPlacement, ...] = Field(
        description="Every placement still waiting for its machine, oldest first."
    )

    @field_validator("departed", mode="before")
    @classmethod
    def _coerce_departed(cls, value: object) -> object:
        """Restore the immutable list from JSON array wire values."""
        if isinstance(value, list):
            return tuple(cast("list[object]", value))
        return value


class RestartRecoveryCompleted(BaseEvent):
    """The master finished restoring a cold-started cluster from its record.

    Clears ``State.restart_recovery_pending`` so nodes resume keeping their
    restart recovery records current, and clears the placement count.
    """

    restored_placements: int = Field(
        ge=0, description="Placements re-requested from the record."
    )
    restored_proposals: int = Field(
        ge=0, description="Steward proposals carried back from the record."
    )


Event = (
    TestEvent
    | TaskCreated
    | TaskStatusUpdated
    | TaskFailed
    | AudioCppPreparationRequested
    | AudioCppPreparationCompleted
    | DemucsPreparationRequested
    | DemucsPreparationCompleted
    | AceStepPreparationRequested
    | AceStepPreparationCompleted
    | TaskDeleted
    | TaskAcknowledged
    | InstanceCreated
    | InstanceFailureRecorded
    | InstanceDeleted
    | RunnerStatusUpdated
    | EnginePackageNeedStated
    | EnginePackageChangeRequested
    | EnginePackageChangeCompleted
    | EnginePackagePinSet
    | EnginePackagePinRefused
    | EnginePackageOperationRequested
    | EnginePackageOperationCancelRequested
    | EnginePackageOperationCompleted
    | NodeTimedOut
    | NodeGatheredInfo
    | NodeDownloadProgress
    | ChunkGenerated
    | InputChunkReceived
    | TopologyEdgeCreated
    | TopologyEdgeDeleted
    | TracesCollected
    | TracesMerged
    | TracingStateChanged
    | ModelTrustApprovalChanged
    | StewardActionProposalChanged
    | RestartRecoveryStarted
    | DepartedPlacementsChanged
    | RestartRecoveryCompleted
    | CustomModelCardAdded
    | CustomModelCardDeleted
    | ModelEngineOrderChanged
    | ModelEngineOptionsSet
    | StagedModelEvicted
    | StateSnapshotHydrated
)


_PERSISTED_CONTROL_EVENT_TYPES: tuple[type[BaseEvent], ...] = (
    TestEvent,
    AudioCppPreparationRequested,
    AudioCppPreparationCompleted,
    DemucsPreparationRequested,
    DemucsPreparationCompleted,
    AceStepPreparationRequested,
    AceStepPreparationCompleted,
    TaskCreated,
    TaskStatusUpdated,
    TaskFailed,
    TaskDeleted,
    TaskAcknowledged,
    InstanceCreated,
    InstanceFailureRecorded,
    InstanceDeleted,
    RunnerStatusUpdated,
    EnginePackageNeedStated,
    EnginePackageChangeRequested,
    EnginePackageChangeCompleted,
    EnginePackagePinSet,
    EnginePackagePinRefused,
    EnginePackageOperationRequested,
    EnginePackageOperationCancelRequested,
    EnginePackageOperationCompleted,
    NodeTimedOut,
    TopologyEdgeCreated,
    TopologyEdgeDeleted,
    TracingStateChanged,
    ModelTrustApprovalChanged,
    StewardActionProposalChanged,
    RestartRecoveryStarted,
    RestartRecoveryCompleted,
    DepartedPlacementsChanged,
    CustomModelCardAdded,
    CustomModelCardDeleted,
    ModelEngineOrderChanged,
    ModelEngineOptionsSet,
    StagedModelEvicted,
    StateSnapshotHydrated,
)

_CONTROL_TOPOLOGY_INFO_TYPES = (
    NodeNetworkInterfaces,
    MacThunderboltIdentifiers,
    MacThunderboltConnections,
    ThunderboltBridgeInfo,
)


def is_persistable_control_event(event: Event) -> bool:
    """Return whether an event is a durable control-plane decision or fact.

    Payload-bearing runner IPC events and observational telemetry remain
    decodable for compatibility, but the master must reject them before
    ordering, indexing, persistence, replay, or global broadcast.
    """

    if isinstance(event, NodeGatheredInfo):
        return isinstance(event.info, _CONTROL_TOPOLOGY_INFO_TYPES)
    if isinstance(event, NodeDownloadProgress):
        return isinstance(
            event.download_progress,
            (DownloadPending, DownloadCompleted, DownloadFailed),
        )
    return isinstance(event, _PERSISTED_CONTROL_EVENT_TYPES)


class _EventDispatch:
    """Use the existing single-key TaggedModel envelope to select a validator.

    Keep Pydantic's full union for legacy unwrapped inputs and local snapshot
    hydration. Registering StateSnapshotHydrated twice makes Pydantic emit a
    JSON schema reference to the non-JSON rustworkx graph inside State.
    """

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: object, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        original = handler(source)
        choices: dict[str, core_schema.CoreSchema] = {
            variant.__name__: handler.generate_schema(variant)
            for variant in cast(tuple[type[BaseEvent], ...], get_args(Event))
            if variant is not StateSnapshotHydrated
        }

        def tag(value: object) -> str:
            if isinstance(value, BaseEvent):
                key = type(value).__name__
            elif isinstance(value, dict):
                envelope = cast(dict[object, object], value)
                if len(envelope) != 1:
                    return ""
                key = next(iter(envelope))
            else:
                return ""
            return key if isinstance(key, str) and key in choices else ""

        choices[""] = original
        return core_schema.tagged_union_schema(choices, tag)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        if schema["type"] == "tagged-union":
            # Keep the original public union schema in both JSON modes.
            return handler(schema["choices"][""])
        return handler(schema)


WireEvent = Annotated[Event, _EventDispatch]


class IndexedEvent(CamelCaseModel):
    """An event indexed by the master, with a globally unique index"""

    idx: int = Field(ge=0)
    event: WireEvent


class GlobalForwarderEvent(CamelCaseModel):
    """An event the forwarder will serialize and send over the network"""

    origin_idx: int = Field(ge=0)
    origin: NodeId
    session: SessionId
    event: WireEvent


class LocalForwarderEvent(CamelCaseModel):
    """An event the forwarder will serialize and send over the network"""

    origin_idx: int = Field(ge=0)
    origin: SystemId
    session: SessionId
    event: WireEvent
