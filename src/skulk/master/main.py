import copy
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final, Literal, cast, final
from uuid import UUID

import anyio
import yaml
from loguru import logger
from pydantic import JsonValue

from skulk.engines.dialect import instance_supports_text_request
from skulk.master.placement import (
    PlacementError,
    PlacementInfoPendingError,
    PlacementModelCardIdentityError,
    add_instance_to_placements,
    cancel_unnecessary_downloads,
    delete_instance,
    fallback_command_for_refused_instance,
    get_transition_events,
    place_instance,
    replacement_command_for_download_failed_instance,
    replacement_command_for_engine_refused_instance,
    replacement_command_for_refused_instance,
    require_instance_model_card_identity,
    without_engine_builds,
)
from skulk.master.placement_utils import (
    carve_first_gpu_node_ids,
    gb10_node_ids,
    reserve_instance_vram,
    reserve_system_ram_usage,
    shared_unified_gpu_memory_by_node,
    unified_memory_gpu_node_ids,
    usable_vram_by_node,
)
from skulk.master.steward_staleness import (
    describe_instance_drift,
    download_target_staleness,
    lifecycle_target_staleness,
    placement_card_staleness,
    steward_proposal_staleness,
)
from skulk.provisioning.ace_step_inventory import ACE_STEP_PACKAGES
from skulk.recovery.departures import (
    RETURN_INFO_WAIT_SECONDS,
    RETURN_SETTLE_SECONDS,
    add_departures,
    copy_key,
    departures_of,
    hosts_back,
    return_failure_event,
    running_copies,
    with_one_more_copy,
)
from skulk.recovery.fetch import RestartRecordFetcher, fetch_peer_record
from skulk.recovery.record import (
    DEPARTURE_GRACE,
    ClusterIntentRecord,
    PlacementIntent,
    restored_steward_proposals,
)
from skulk.recovery.restore import (
    HOST_WAIT_AFTER_SETTLE_SECONDS,
    INFO_WAIT_AFTER_SETTLE_SECONDS,
    awaited_peers,
    intent_nodes,
    live_nodes_by_install_id,
    record_sources,
    restore_failure_event,
    unrestored_intents,
)
from skulk.shared.apply import apply
from skulk.shared.backends import package_engine_of
from skulk.shared.constants import SKULK_EVENT_LOG_DIR, SKULK_TRACING_ENABLED
from skulk.shared.log_summaries import summarize_command_for_log
from skulk.shared.models.capabilities import resolve_model_capability_profile
from skulk.shared.models.memory_estimate import (
    estimate_shard_footprint,
    shard_fraction_of_model,
)
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelId,
    ModelTask,
    VideoMode,
    card_serves_speech,
    get_card,
    get_current_registry_card,
    get_custom_card_storage_collision,
    get_model_cards,
    same_authorized_model_card,
)
from skulk.shared.models.video_support import video_request_supported
from skulk.shared.types.commands import (
    AddCustomModelCard,
    AudioSeparation,
    AudioTranscription,
    CancelDownload,
    CancelEnginePackageOperation,
    ChangeEnginePackage,
    CreateInstance,
    DecideStewardAction,
    DeleteCustomModelCard,
    DeleteInstance,
    EvictStagedModel,
    FailInstance,
    ForwarderCommand,
    ForwarderDownloadCommand,
    ImageEdits,
    ImageGeneration,
    MusicEditing,
    MusicGeneration,
    PlaceInstance,
    PrepareAceStep,
    PrepareAudioCpp,
    PrepareDemucs,
    ProposeStewardAction,
    RealtimeAudioTranscription,
    RefuseInstancePlacement,
    RequestEventLog,
    SendInputChunk,
    SetEnginePackagePin,
    SetModelEngineOptions,
    SetModelEngineOrder,
    SetModelTrustApproval,
    SetTracingEnabled,
    SpeechSynthesis,
    StartDownload,
    StartEnginePackageOperation,
    TaskCancelled,
    TaskFinished,
    TestCommand,
    TextEmbedding,
    TextGeneration,
    VideoGeneration,
)
from skulk.shared.types.common import CommandId, NodeId, SessionId, SystemId
from skulk.shared.types.engine_options import (
    MAX_ENGINES_PER_MODEL_OPTIONS,
    MAX_MODEL_ENGINE_OPTIONS_MODELS,
    ModelEngineOptionsMap,
)
from skulk.shared.types.engine_orders import MAX_MODEL_ENGINE_ORDERS
from skulk.shared.types.engine_packages import (
    EnginePackageLane,
    EnginePackageOperation,
    EnginePinAction,
)
from skulk.shared.types.engine_pins import (
    MAX_ENGINE_PACKAGE_PINS,
    EnginePackagePin,
    EnginePackagePinMap,
    engine_package_pin,
    engine_pin_slot,
    pin_record_count,
    put_engine_package_pin,
    reconcile_engine_package_pins,
)
from skulk.shared.types.events import (
    AceStepPreparationCompleted,
    AceStepPreparationRequested,
    AudioCppPreparationCompleted,
    AudioCppPreparationRequested,
    CustomModelCardAdded,
    CustomModelCardDeleted,
    DemucsPreparationCompleted,
    DemucsPreparationRequested,
    DepartedPlacementsChanged,
    EnginePackageChangeCompleted,
    EnginePackageChangeRequested,
    EnginePackageOperationCancelRequested,
    EnginePackageOperationCompleted,
    EnginePackageOperationRequested,
    EnginePackagePinRefused,
    EnginePackagePinSet,
    Event,
    GlobalForwarderEvent,
    IndexedEvent,
    InstanceCreated,
    InstanceDeleted,
    InstanceFailureRecorded,
    LocalForwarderEvent,
    ModelEngineOptionsSet,
    ModelEngineOrderChanged,
    ModelTrustApprovalChanged,
    NodeDownloadProgress,
    NodeGatheredInfo,
    NodeTimedOut,
    NodeTimeoutEvidence,
    RestartRecoveryCompleted,
    RestartRecoveryStarted,
    StagedModelEvicted,
    StateSnapshotHydrated,
    StewardActionProposalChanged,
    TaskCreated,
    TaskDeleted,
    TaskFailed,
    TaskStatusUpdated,
    TracingStateChanged,
    is_persistable_control_event,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.music_edits import MusicEditingTaskParams
from skulk.shared.types.profiling import MemoryUsage, NodeResources
from skulk.shared.types.restart_recovery import DepartedPlacement
from skulk.shared.types.state import State
from skulk.shared.types.state_sync import (
    LocalEventReceipt,
    StateSnapshot,
    StateSyncMessage,
)
from skulk.shared.types.steward_actions import (
    StewardActionProposal,
    StewardActionProposalId,
    StewardCancelDownloadAction,
    StewardPlaceModelAction,
    StewardRestartInstanceAction,
    StewardStopInstanceAction,
    steward_action_proposal_is_prunable,
)
from skulk.shared.types.tasks import (
    AudioSeparation as AudioSeparationTask,
)
from skulk.shared.types.tasks import (
    AudioTranscription as AudioTranscriptionTask,
)
from skulk.shared.types.tasks import (
    ImageEdits as ImageEditsTask,
)
from skulk.shared.types.tasks import (
    ImageGeneration as ImageGenerationTask,
)
from skulk.shared.types.tasks import (
    MusicEditing as MusicEditingTask,
)
from skulk.shared.types.tasks import (
    MusicGeneration as MusicGenerationTask,
)
from skulk.shared.types.tasks import (
    RealtimeAudioTranscription as RealtimeAudioTranscriptionTask,
)
from skulk.shared.types.tasks import (
    SpeechSynthesis as SpeechSynthesisTask,
)
from skulk.shared.types.tasks import (
    TaskId,
    TaskStatus,
)
from skulk.shared.types.tasks import (
    TextEmbedding as TextEmbeddingTask,
)
from skulk.shared.types.tasks import (
    TextGeneration as TextGenerationTask,
)
from skulk.shared.types.tasks import (
    VideoGeneration as VideoGenerationTask,
)
from skulk.shared.types.telemetry import (
    NODE_LIVENESS_TIMEOUT,
    TelemetryView,
    record_membership_from_event,
)
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.video import VideoGenerationTaskParams
from skulk.shared.types.worker.downloads import (
    DownloadAttemptId,
    DownloadCompleted,
    DownloadFailed,
    DownloadOngoing,
    DownloadPending,
    DownloadProgress,
)
from skulk.shared.types.worker.instances import (
    Instance,
    InstanceFailure,
    InstanceFailureCode,
    InstanceId,
    InstanceMeta,
    MlxRingInstance,
)
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerId,
    RunnerLoaded,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerShuttingDown,
    RunnerStatus,
    RunnerWarmingUp,
)
from skulk.shared.types.worker.shards import (
    RpcDonorShardMetadata,
    Sharding,
    ShardMetadata,
)
from skulk.store.config import (
    load_skulk_config,
    persist_model_trust_config,
    resolve_config_path,
    served_context_default,
)
from skulk.utils.channels import Receiver, Sender
from skulk.utils.disk_event_log import DiskEventLog
from skulk.utils.event_buffer import MultiSourceBuffer
from skulk.utils.state_snapshot_store import StateSnapshotStore
from skulk.utils.task_group import TaskGroup

EVENT_LOG_REPLAY_BATCH_SIZE = 10_000
EVENT_LOG_REPLAY_CHUNK_SIZE = 32
EVENT_LOG_REPLAY_CHUNK_INTERVAL_SECONDS = 0.25
SNAPSHOT_EVENT_CADENCE = 10_000
REPLAY_TAIL_RETENTION_EVENTS = SNAPSHOT_EVENT_CADENCE
EVENT_LOG_GROWTH_WINDOW_SECONDS = 60.0
EVENT_LOG_IDLE_GROWTH_WARNING_EVENTS_PER_MINUTE = 60.0
EVENT_LOG_GROWTH_WARNING_COOLDOWN_SECONDS = 300.0
NON_CONTROL_EVENT_WARNING_COOLDOWN_SECONDS = 60.0
NON_CONTROL_EVENT_WARNING_KEY_LIMIT = 256
STEWARD_UPGRADE_STABILITY_SECONDS = 300.0
STEWARD_UPGRADE_IDLE_SECONDS = 30.0
STEWARD_UPGRADE_RETRY_COOLDOWN_SECONDS = 1800.0


@final
@dataclass(slots=True)
class EventLogGrowthMonitor:
    """Detect sustained event-log growth while the master has no active work."""

    window_seconds: float = EVENT_LOG_GROWTH_WINDOW_SECONDS
    warning_rate_per_minute: float = EVENT_LOG_IDLE_GROWTH_WARNING_EVENTS_PER_MINUTE
    warning_cooldown_seconds: float = EVENT_LOG_GROWTH_WARNING_COOLDOWN_SECONDS
    _idle_event_times: deque[float] = field(default_factory=deque)
    _idle_since: float | None = None
    _last_warning_at: float | None = None

    def observe(self, *, now: float, idle: bool) -> float | None:
        """Record one indexed event and return its warning rate when elevated.

        Active placement, download, and inference work resets the idle window so
        legitimate lifecycle bursts cannot prime a later warning. The returned
        rate is limited by ``warning_cooldown_seconds``; callers may log it or
        expose it through operator diagnostics without retaining event payloads.
        """

        if not idle:
            self._idle_event_times.clear()
            self._idle_since = None
            return None

        if self._idle_since is None:
            self._idle_since = now
        self._idle_event_times.append(now)
        cutoff = now - self.window_seconds
        while self._idle_event_times and self._idle_event_times[0] < cutoff:
            self._idle_event_times.popleft()

        observed_seconds = now - self._idle_since
        if observed_seconds < self.window_seconds:
            return None
        if (
            self._last_warning_at is not None
            and now - self._last_warning_at < self.warning_cooldown_seconds
        ):
            return None

        rate = len(self._idle_event_times) * 60.0 / self.window_seconds
        if rate < self.warning_rate_per_minute:
            return None
        self._last_warning_at = now
        return rate


TOPOLOGY_SETTLE_GRACE_SECONDS = 60.0
"""How long after master start the plan loop trusts topology for pruning.

A new session's topology starts empty and is rebuilt from live gossip:
worker connection probes re-emit edges on a 10s cycle, plus router/mDNS
events. A failover-seeded master (#273) carries instances from the prior
session but deliberately NOT the prior topology (a dead node's out-edges
would persist forever — only their source node ever deletes them), so for
the first moments every carried instance's nodes look "disconnected".
Pruning during that window would delete the very placements the seed
preserved. 60s comfortably covers several probe cycles; the dead master's
instances are still pruned — just one minute later, once absence reflects
real liveness rather than an unsettled view."""

RECENTLY_FREED_MEMORY_GRACE_SECONDS = 0.0

# Before the master refuses a placement whose card differs from its own, it
# reads the model store once more: its own read can be a minute old, and the
# store may have taken a newer signed card since. The read holds the command
# loop, so it is short, and it is not repeated for this long after one.
STORE_CARD_REREAD_SECONDS = 2.0
STORE_CARD_REREAD_MIN_INTERVAL_SECONDS = 5.0
"""How long the planner credits just-deleted instance memory during placement.

This is intentionally disabled by default. The old 30s credit bridged gossip
lag after teardown, but live MLX runs showed the inverse failure: Metal memory
can remain unwired locally after the master has deleted the instance, so
crediting the freed footprint over-admits the next placement and leaves the
worker to refuse it. Placement must prefer the observed telemetry over an
optimistic teardown credit; the worker's local guard should be a last resort,
not the normal correction path."""

RESERVATION_SETTLE_SECONDS = 5.0
"""How long a placement stays charged against observed memory after its runners
report loaded. A runner publishes the status the moment the model is in
memory, while node memory telemetry is sampled on its own cadence and can be
coalesced, so for this long after a transition this master applied the
placement's footprint is still taken off the observed figure; after it, and
for a runner loaded before this master watched, only the working-set ceiling
bound remains, so a load telemetry carries is never counted twice."""
JsonObject = dict[str, object]

# API-facing task types: the ones whose loss strands an open HTTP request.
# Worker lifecycle tasks (CreateRunner, LoadModel, ...) are reconciled by the
# worker's own plan loop and must not be failed from here.
_COMMAND_TASK_TYPES = (
    TextGenerationTask,
    ImageGenerationTask,
    ImageEditsTask,
    TextEmbeddingTask,
    SpeechSynthesisTask,
    AudioTranscriptionTask,
    RealtimeAudioTranscriptionTask,
    MusicGenerationTask,
    MusicEditingTask,
    AudioSeparationTask,
)


NODE_HEARTBEAT_GAP_WARNING = timedelta(seconds=10)
_INSTANCE_FAILURE_MESSAGE_LIMIT = 2048
# How long a worker may take to start an ordered engine package change. A
# request replayed after this changes nothing.
_ENGINE_PACKAGE_CHANGE_SECONDS = 120.0


def _node_unavailable_failure_message(node_id: NodeId, reason: str) -> str:
    """Return a bounded liveness explanation for an unconstrained node id."""
    prefix = "The placement was torn down because assigned node "
    suffix = f" {reason}."
    available_node_characters = max(
        0, _INSTANCE_FAILURE_MESSAGE_LIMIT - len(prefix) - len(suffix)
    )
    return f"{prefix}{str(node_id)[:available_node_characters]}{suffix}"


ENGINE_REFUSAL_LINEAGE_LIMIT: Final = 256
"""Most engine-refusal repair lineages the master keeps. The oldest leaves
first; a lineage lost this way can only cost one more refused load."""


def engine_package_builds_of(instance: Instance) -> frozenset[str]:
    """The engine package builds an instance's shards were placed on."""
    return frozenset(
        shard.resolved_engine_build
        for shard in instance.shard_assignments.runner_to_shard.values()
        if shard.resolved_engine_build is not None
        and shard.resolved_backend is not None
        and package_engine_of(shard.resolved_backend) is not None
    )


def engine_refusal_failure_message(
    model_id: ModelId, code: str, unplaced_because: str | None
) -> str:
    """The operator record for a placement an engine package refused to load.

    Args:
        model_id: The model that was refused.
        code: The engine's typed refusal code. Its own explanation may name
            local paths, so it stays in the refusing node's log.
        unplaced_because: Why no other engine took the model, or ``None``
            when the model was placed again.

    Returns:
        A bounded message that says what Skulk did next.
    """
    if unplaced_because is None:
        return (
            f"An add-on engine refused to load {model_id} ({code}), so Skulk "
            "placed it again on the next engine that can run it. The engine's "
            "own reason is in the node's log."
        )[:2048]
    return (
        f"An add-on engine refused to load {model_id} ({code}) and no other "
        f"engine could take it: {unplaced_because}"
    )[:2048]


def instance_failure_event(
    instance: Instance,
    *,
    error_code: InstanceFailureCode,
    error_message: str,
    recorded_at: datetime | None = None,
) -> InstanceFailureRecorded:
    """Build durable operator truth while the failed placement still exists.

    Args:
        instance: Placement whose terminal failure is being retained.
        error_code: Stable operator-facing category for the failure.
        error_message: Bounded, payload-safe explanation shown to operators.
        recorded_at: Optional authoritative occurrence time. Defaults to the
            current UTC time when omitted.

    Returns:
        A new failure event containing the placement identity and assigned
        nodes. Constructing the event does not mutate cluster state or emit it.
    """
    return InstanceFailureRecorded(
        failure=InstanceFailure(
            instance_id=instance.instance_id,
            model_id=instance.shard_assignments.model_id,
            system_role=instance.system_role,
            error_code=error_code,
            error_message=error_message,
            affected_node_ids=tuple(instance.shard_assignments.node_to_runner),
            recorded_at=recorded_at or datetime.now(tz=timezone.utc),
        )
    )


def dead_node_instance_failure_events(
    state: State,
    connected_node_ids: AbstractSet[NodeId],
    timed_out_node_ids: AbstractSet[NodeId],
) -> list[InstanceFailureRecorded]:
    """Return one retained failure for every placement affected by node loss.

    A timed-out node can remain in the replicated topology until
    :class:`NodeTimedOut` applies, so topology absence alone is insufficient.
    This helper intentionally considers both signals and leaves event emission
    and subsequent teardown to the planning loop.

    Args:
        state: Current immutable cluster state containing live placements.
        connected_node_ids: Nodes currently present in topology.
        timed_out_node_ids: Nodes whose liveness evidence has expired, even if
            their topology entry has not yet been removed.

    Returns:
        One payload-safe failure event per affected placement. The helper does
        not mutate state, emit events, or tear down placements.
    """
    failures: list[InstanceFailureRecorded] = []
    for instance in state.instances.values():
        unavailable_nodes = sorted(
            node_id
            for node_id in instance.shard_assignments.node_to_runner
            if node_id not in connected_node_ids or node_id in timed_out_node_ids
        )
        if not unavailable_nodes:
            continue
        node_id = unavailable_nodes[0]
        reason = (
            "timed out" if node_id in timed_out_node_ids else "left the live topology"
        )
        failures.append(
            instance_failure_event(
                instance,
                error_code="node_unavailable",
                error_message=_node_unavailable_failure_message(node_id, reason),
            )
        )
    return failures


_SPECIALIZED_RUNNER_TASKS: frozenset[ModelTask] = frozenset(
    {
        ModelTask.TextToMusic,
        ModelTask.TextToVideo,
        ModelTask.ImageToVideo,
        ModelTask.ReferenceToVideo,
        ModelTask.TextToImage,
        ModelTask.ImageToImage,
        ModelTask.TextEmbedding,
    }
)
"""Tasks whose cards the worker routes to a non-text runner.

The worker's runner bootstrap dispatches music, video, image, and embedding
cards (and speech cards, see ``card_serves_speech``) to their own runners
before it selects a text engine, so a card declaring any of these never
serves text generation, whatever else it declares.
"""


def steward_candidate_is_servable(card: ModelCard) -> bool:
    """Whether a configured steward candidate can actually serve steward turns.

    The steward harness always dispatches text generation with server-side
    tools. A candidate must therefore be a text-generation card that the
    worker routes to a text runner, and its resolved capability profile must
    support tool calling. Any other card named in ``steward_models`` would
    place a steward that fails every turn instead of letting the walk fall
    through to the next candidate.

    Args:
        card: The candidate's model card.

    Returns:
        True when the card can serve tool-driven steward text generation.
    """
    if ModelTask.TextGeneration not in card.tasks:
        return False
    if _SPECIALIZED_RUNNER_TASKS.intersection(card.tasks) or card_serves_speech(card):
        return False
    profile = resolve_model_capability_profile(card.model_id, model_card=card)
    return profile.supports_tool_calling


def _aware_timestamp(when: datetime) -> datetime:
    """Return a timestamp that is safe to compare with UTC receipt times."""
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)


def _signal_age_seconds(*, now: datetime, seen_at: datetime) -> float:
    """Return a non-negative signal age, defensively tolerating clock drift."""
    return max(
        0.0,
        (_aware_timestamp(now) - _aware_timestamp(seen_at)).total_seconds(),
    )


def compute_node_timeout_evidence(
    last_seen: Mapping[NodeId, datetime],
    heartbeat_last_seen: Mapping[NodeId, datetime],
    telemetry_last_seen: Mapping[NodeId, datetime],
    *,
    now: datetime,
    timeout: timedelta = NODE_LIVENESS_TIMEOUT,
) -> dict[NodeId, NodeTimeoutEvidence]:
    """Build reproducible liveness evidence for every event-known node.

    Args:
        last_seen: Last indexed control-plane event per node.
        heartbeat_last_seen: Local receipt time of each dedicated heartbeat.
        telemetry_last_seen: Local receipt time of ordinary fallback telemetry.
        now: Decision wall clock, injected for deterministic tests.
        timeout: Configured node-prune timeout.

    Returns:
        Evidence keyed by every node represented in ``last_seen``.
    """
    evidence: dict[NodeId, NodeTimeoutEvidence] = {}
    for node_id, last_logged_event_at in last_seen.items():
        last_logged_event_age = _signal_age_seconds(
            now=now, seen_at=last_logged_event_at
        )
        heartbeat_at = heartbeat_last_seen.get(node_id)
        heartbeat_age = (
            _signal_age_seconds(now=now, seen_at=heartbeat_at)
            if heartbeat_at is not None
            else None
        )
        fallback_telemetry_at = telemetry_last_seen.get(node_id)
        fallback_telemetry_age = (
            _signal_age_seconds(now=now, seen_at=fallback_telemetry_at)
            if fallback_telemetry_at is not None
            else None
        )
        available_ages = [last_logged_event_age]
        if heartbeat_age is not None:
            available_ages.append(heartbeat_age)
        if fallback_telemetry_age is not None:
            available_ages.append(fallback_telemetry_age)
        evidence[node_id] = NodeTimeoutEvidence(
            last_logged_event_age_seconds=last_logged_event_age,
            heartbeat_age_seconds=heartbeat_age,
            fallback_telemetry_age_seconds=fallback_telemetry_age,
            effective_age_seconds=min(available_ages),
            timeout_seconds=timeout.total_seconds(),
        )
    return evidence


def _timed_out_nodes_from_evidence(
    evidence: Mapping[NodeId, NodeTimeoutEvidence],
) -> set[NodeId]:
    """Select nodes whose freshest liveness signal exceeds the timeout."""
    return {
        node_id
        for node_id, observation in evidence.items()
        if observation.effective_age_seconds > observation.timeout_seconds
    }


def compute_timed_out_nodes(
    last_seen: Mapping[NodeId, datetime],
    heartbeat_last_seen: Mapping[NodeId, datetime],
    telemetry_last_seen: Mapping[NodeId, datetime],
    *,
    now: datetime,
    timeout: timedelta = NODE_LIVENESS_TIMEOUT,
) -> set[NodeId]:
    """Return nodes whose event, heartbeat, and telemetry signals are stale.

    Args:
        last_seen: ``State.last_seen`` (last logged event per node).
        heartbeat_last_seen: Local receipt time of each dedicated heartbeat.
        telemetry_last_seen: Local receipt time of ordinary fallback telemetry.
        now: The wall clock (tz-aware); injected for testing.
        timeout: Staleness past which a node is considered gone.

    Returns:
        Node ids to time out.
    """
    return _timed_out_nodes_from_evidence(
        compute_node_timeout_evidence(
            last_seen,
            heartbeat_last_seen,
            telemetry_last_seen,
            now=now,
            timeout=timeout,
        )
    )


def compute_heartbeat_gap_nodes(
    last_seen: Mapping[NodeId, datetime],
    heartbeat_last_seen: Mapping[NodeId, datetime],
    *,
    now: datetime,
    warning_after: timedelta = NODE_HEARTBEAT_GAP_WARNING,
) -> set[NodeId]:
    """Return live members whose dedicated heartbeat is late or absent.

    Before a node's first heartbeat, its last indexed event anchors the warning
    window so a new member gets a full grace period without making a missing
    heartbeat invisible forever.
    """
    return {
        node_id
        for node_id, last_logged_event_at in last_seen.items()
        if _signal_age_seconds(
            now=now,
            seen_at=heartbeat_last_seen.get(node_id, last_logged_event_at),
        )
        >= warning_after.total_seconds()
    }


def instances_on_dead_nodes(
    state: State,
    connected_node_ids: AbstractSet[NodeId],
    timed_out_node_ids: AbstractSet[NodeId],
) -> set[InstanceId]:
    """Instances with at least one shard on a disconnected or timed-out node.

    Timed-out nodes matter even while still present in topology: NodeTimedOut
    removes the node's instances AND their tasks from state in one apply, so
    any TaskFailed for those tasks must be emitted before that event — a
    later plan pass would no longer see them (#224 review catch).
    """
    dying: set[InstanceId] = set()
    for instance_id, instance in state.instances.items():
        for node_id in instance.shard_assignments.node_to_runner:
            if node_id not in connected_node_ids or node_id in timed_out_node_ids:
                dying.add(instance_id)
                break
    return dying


def orphaned_task_failure_events(
    state: State,
    dying_instance_ids: AbstractSet[InstanceId],
) -> list[TaskFailed]:
    """Fail in-flight API tasks whose instance is gone or being torn down.

    Without this, a node death mid-generation leaves the task in state
    forever and the API's chunk queue never receives a terminal chunk — the
    client request hangs until its own timeout (issue #223). The master is
    the only component with the global view to declare these tasks dead.

    Pure function of the master's current state so it can be tested without
    channel plumbing; ``dying_instance_ids`` covers instances whose
    InstanceDeleted was emitted in the same plan pass (state still lists
    them until the event round-trips through indexing and apply).
    """
    events: list[TaskFailed] = []
    for task_id, task in state.tasks.items():
        if not isinstance(task, _COMMAND_TASK_TYPES):
            continue
        if task.task_status not in (TaskStatus.Pending, TaskStatus.Running):
            continue
        instance_gone = (
            task.instance_id not in state.instances
            or task.instance_id in dying_instance_ids
        )
        if not instance_gone:
            continue
        events.append(
            TaskFailed(
                task_id=task_id,
                error_type="instance_lost",
                error_message=(
                    "The instance executing this request was lost "
                    "(node disconnected or instance deleted)"
                ),
            )
        )
    return events


#: A lifecycle task whose instance no longer exists can only ever be
#: completed by the worker that was executing it. Healthy teardown completes
#: in seconds; past this grace the executor is presumed gone for good (a
#: killed node returns with a NEW ephemeral identity that knows nothing of
#: the old tasks, #647) and the master declares the task dead.
ORPHANED_LIFECYCLE_TASK_GRACE_SECONDS = 60.0


def stale_lifecycle_task_failures(
    state: State,
    first_seen_orphaned: dict[TaskId, float],
    *,
    now: float,
    grace_seconds: float = ORPHANED_LIFECYCLE_TASK_GRACE_SECONDS,
) -> list[TaskFailed]:
    """Fail lifecycle tasks orphaned past the grace by a vanished executor.

    The #223 pass covers API-facing command tasks via their instance. The
    complementary gap (#647): worker LIFECYCLE tasks (Shutdown, CreateRunner,
    LoadModel, ...) belonging to an already-deleted instance are normally
    reconciled by the executing worker's own plan loop, but when that worker
    died ungracefully its restarted process carries a new node identity and
    can never report; the task sits Pending/Running in state forever, and
    anything waiting on task convergence hangs. Instance deletion also
    removed the task-to-node attribution, so the reap is grace-based rather
    than membership-based: a lifecycle task that stays non-terminal with no
    instance for longer than a healthy teardown could possibly take has no
    living executor.

    Mutates ``first_seen_orphaned`` (master-local tracking, not state):
    stamps newly orphaned tasks, drops tasks that left the orphaned
    condition, and drops tasks it emits for (TaskFailed flips the status on
    apply, so each task is emitted at most once; if the emit were ever lost
    the task re-stamps and gets another full grace, which is self-healing).

    Args:
        state: The master's current applied state.
        first_seen_orphaned: Monotonic first-observation stamps, owned by
            the caller across ticks.
        now: Current monotonic time.
        grace_seconds: How long a task may stay orphaned before it is
            declared dead.

    Returns:
        Terminal ``TaskFailed`` events to index through the ordered path.
    """
    events: list[TaskFailed] = []
    orphaned_now: set[TaskId] = set()
    for task_id, task in state.tasks.items():
        if isinstance(task, _COMMAND_TASK_TYPES):
            continue  # the #223 pass owns API-facing tasks
        if task.task_status not in (TaskStatus.Pending, TaskStatus.Running):
            continue
        if task.instance_id in state.instances:
            continue
        orphaned_now.add(task_id)
        first_seen = first_seen_orphaned.setdefault(task_id, now)
        if now - first_seen >= grace_seconds:
            events.append(
                TaskFailed(
                    task_id=task_id,
                    error_type="executor_lost",
                    error_message=(
                        "Lifecycle task outlived its instance with no "
                        "surviving executor"
                    ),
                )
            )
    emitted = {event.task_id for event in events}
    for task_id in list(first_seen_orphaned):
        if task_id not in orphaned_now or task_id in emitted:
            del first_seen_orphaned[task_id]
    return events


def instances_wedged_by_download_failure(
    state: State,
) -> dict[InstanceId, tuple[frozenset[NodeId], str]]:
    """Not-yet-ready instances that can never load because a rank's download failed.

    A multi-node instance forms its ring and every rank waits for all ranks to
    become load-ready. If one rank's model download terminally fails (disk full,
    transient HF or network error) that rank never advances, so the whole
    instance sits at ``RunnerConnected`` forever with nothing to fail or recover
    it (#381). This detects exactly that wedge from the master's own state: an
    instance not all-ready whose any rank node carries a terminal
    ``DownloadFailed`` for the instance's model. Returns, per wedged instance,
    the failed node id(s) and a human-readable cause. Pure for testability.

    A fully-ready instance (all runners ``RunnerReady``/``RunnerRunning``) is
    never reported even if a stale ``DownloadFailed`` lingers in state, so a
    serving instance is never torn down by this path.
    """
    wedged: dict[InstanceId, tuple[frozenset[NodeId], str]] = {}
    for instance_id, instance in state.instances.items():
        runner_ids = list(instance.shard_assignments.runner_to_shard.keys())
        if not runner_ids:
            continue
        all_ready = all(
            isinstance(state.runners.get(runner_id), (RunnerReady, RunnerRunning))
            for runner_id in runner_ids
        )
        if all_ready:
            continue
        shards = list(instance.shard_assignments.runner_to_shard.values())
        model_id = shards[0].model_card.model_id
        failed_nodes: set[NodeId] = set()
        cause = ""
        for node_id, runner_id in instance.shard_assignments.node_to_runner.items():
            # RPC donors never download the model, so a stale DownloadFailed
            # for this model on a donor node (from an earlier placement) must
            # not condemn a pooled instance that only needs the DRIVER's copy.
            shard = instance.shard_assignments.runner_to_shard.get(runner_id)
            if isinstance(shard, RpcDonorShardMetadata):
                continue
            for progress in state.downloads.get(node_id, []):
                if (
                    isinstance(progress, DownloadFailed)
                    and progress.shard_metadata.model_card.model_id == model_id
                ):
                    failed_nodes.add(node_id)
                    cause = progress.error_message
        if failed_nodes:
            wedged[instance_id] = (frozenset(failed_nodes), cause)
    return wedged


def retire_download_failure_lineages(
    lineages: Mapping[InstanceId, frozenset[NodeId]],
    seen: AbstractSet[InstanceId],
    state: State,
) -> tuple[dict[InstanceId, frozenset[NodeId]], set[InstanceId]]:
    """Drop download-failure repair lineages whose chain has ended.

    A chain ends when its latest replacement becomes ready (recovery worked) or
    when it was present in state and is now gone (an operator or another path
    deleted it). Keeping either would carry exclusions into an unrelated later
    failure of the same instance and grow for the master's lifetime. A
    replacement not yet in state and never seen there is kept: the planning
    pass emits its creation, which only appears once the event round-trips.

    Args:
        lineages: Accumulated failed nodes per replacement instance.
        seen: Replacement instances already observed in state.
        state: The master's current state.

    Returns:
        The lineages still in progress, and which of them are in state now.
    """
    kept: dict[InstanceId, frozenset[NodeId]] = {}
    present: set[InstanceId] = set()
    for instance_id, failed_nodes in lineages.items():
        instance = state.instances.get(instance_id)
        if instance is None:
            if instance_id not in seen:
                kept[instance_id] = failed_nodes
            continue
        runner_ids = list(instance.shard_assignments.runner_to_shard)
        if runner_ids and all(
            isinstance(state.runners.get(runner_id), (RunnerReady, RunnerRunning))
            for runner_id in runner_ids
        ):
            continue
        kept[instance_id] = failed_nodes
        present.add(instance_id)
    return kept, present


def text_generation_instances(
    state: State,
    model_id: ModelId,
    *,
    task_params: TextGenerationTaskParams | None = None,
    node_resources: Mapping[NodeId, NodeResources] | None = None,
) -> list[InstanceId]:
    """Rank viable text placements by readiness, ordinary role and active load.

    A failed or shutting-down rank cannot execute queued work. Keep cold placements
    eligible only after their initial runner status arrives and behind ready
    capacity, and do not divert ordinary requests into
    a resident steward when an ordinary placement is ready. Completed lifecycle
    tasks are retained state, not outstanding inference load. When ``task_params``
    is supplied, packaged instances whose negotiated chat features cannot carry
    the request are excluded.
    """
    candidates = _generation_instances(state, model_id, TextGenerationTask)
    if task_params is None:
        return candidates
    return [
        instance_id
        for instance_id in candidates
        if instance_supports_text_request(
            state.instances[instance_id],
            task_params,
            node_resources=node_resources,
        )
    ]


def image_generation_instances(state: State, model_id: ModelId) -> list[InstanceId]:
    """Rank executable image instances by readiness and outstanding image load."""
    return _generation_instances(state, model_id, ImageGenerationTask)


def _generation_instances(
    state: State,
    model_id: ModelId,
    task_type: type[TextGenerationTask] | type[ImageGenerationTask],
) -> list[InstanceId]:
    """Share lifecycle admission while counting only the requested workload."""
    ranked: list[tuple[bool, bool, int, InstanceId]] = []
    for instance in state.instances.values():
        assignments = instance.shard_assignments
        if assignments.model_id != model_id or not assignments.runner_to_shard:
            continue
        statuses = [state.runners.get(runner) for runner in assignments.runner_to_shard]
        if any(
            status is None
            or isinstance(status, (RunnerFailed, RunnerShuttingDown, RunnerShutdown))
            for status in statuses
        ):
            continue
        ready = all(
            isinstance(status, (RunnerReady, RunnerRunning)) for status in statuses
        )
        active = sum(
            isinstance(task, task_type)
            and task.instance_id == instance.instance_id
            and task.task_status in (TaskStatus.Pending, TaskStatus.Running)
            for task in state.tasks.values()
        )
        ranked.append(
            (not ready, instance.system_role is not None, active, instance.instance_id)
        )
    return [identifier for _, _, _, identifier in sorted(ranked)]


def video_generation_instances(
    state: State,
    model_id: ModelId,
    mode: VideoMode,
    params: VideoGenerationTaskParams | None = None,
) -> list[InstanceId]:
    """Rank viable video placements for one generation mode.

    An instance qualifies only when its card declares the mode and no rank is
    failed, stopping, or unreported; a still-loading rank may queue behind
    ready capacity, as text routing allows. Ties break on active render load
    and then on the instance identifier so placement is deterministic.
    """
    ranked: list[tuple[bool, int, str, InstanceId]] = []
    for instance in state.instances.values():
        assignments = instance.shard_assignments
        if (
            assignments.model_id != model_id
            or len(assignments.runner_to_shard) != 1
            or len(assignments.node_to_runner) != 1
        ):
            # Video engines are single-host; a multi-rank instance has no
            # single output owner and never qualifies.
            continue
        shard = next(iter(assignments.runner_to_shard.values()))
        video = shard.model_card.video
        if video is None or mode not in video.modes:
            continue
        if params is not None and not video_request_supported(
            shard.model_card,
            params,
            shard.resolved_backend,
            shard.resolved_engine_build,
        ):
            continue
        statuses = [state.runners.get(runner) for runner in assignments.runner_to_shard]
        if any(
            status is None
            or isinstance(status, (RunnerFailed, RunnerShuttingDown, RunnerShutdown))
            for status in statuses
        ):
            continue
        ready = all(
            isinstance(status, (RunnerReady, RunnerRunning)) for status in statuses
        )
        active = sum(
            isinstance(task, VideoGenerationTask)
            and task.instance_id == instance.instance_id
            and task.task_status in (TaskStatus.Pending, TaskStatus.Running)
            for task in state.tasks.values()
        )
        ranked.append(
            (not ready, active, str(instance.instance_id), instance.instance_id)
        )
    return [identifier for _, _, _, identifier in sorted(ranked)]


def music_generation_instances(
    state: State,
    model_id: ModelId,
    pending_events: Sequence[Event] = (),
    *,
    node_resources: Mapping[NodeId, NodeResources] | None = None,
) -> list[InstanceId]:
    """Rank healthy single-host music instances by readiness and active load."""
    ranked: list[tuple[bool, int, str, InstanceId]] = []
    for instance in state.instances.values():
        assignments = instance.shard_assignments
        if (
            assignments.model_id != model_id
            or len(assignments.runner_to_shard) != 1
            or len(assignments.node_to_runner) != 1
        ):
            continue
        shard = next(iter(assignments.runner_to_shard.values()))
        if shard.model_card.music is None:
            continue
        native = shard.model_card.music.native
        if native is not None and not _native_music_ready(
            state, instance, pending_events, node_resources or {}
        ):
            continue
        statuses = [state.runners.get(runner) for runner in assignments.runner_to_shard]
        if any(
            status is None
            or isinstance(status, (RunnerFailed, RunnerShuttingDown, RunnerShutdown))
            for status in statuses
        ):
            continue
        ready = all(
            isinstance(status, (RunnerReady, RunnerRunning)) for status in statuses
        )
        active = sum(
            isinstance(task, (MusicGenerationTask, MusicEditingTask))
            and task.instance_id == instance.instance_id
            and task.task_status in (TaskStatus.Pending, TaskStatus.Running)
            for task in state.tasks.values()
        )
        ranked.append(
            (not ready, active, str(instance.instance_id), instance.instance_id)
        )
    return [identifier for _, _, _, identifier in sorted(ranked)]


def music_generation_events(
    state: State,
    command: MusicGeneration,
    pending_events: Sequence[Event] = (),
    *,
    node_resources: Mapping[NodeId, NodeResources],
) -> tuple[list[Event], TaskId]:
    """Create generation events with the same native serial gate as edits.

    Legacy audio.cpp ranking is unchanged. Native execution additionally needs
    the placed runner's current verified build and an unreserved model slot.
    """
    candidates = music_generation_instances(
        state,
        ModelId(command.task_params.model),
        pending_events,
        node_resources=node_resources,
    )
    identifier = TaskId()
    result: list[Event] = [
        TaskCreated(
            task_id=identifier,
            task=MusicGenerationTask(
                task_id=identifier,
                command_id=command.command_id,
                owner_node=command.owner_node,
                instance_id=candidates[0]
                if candidates
                else InstanceId(str(command.command_id)),
                task_status=TaskStatus.Pending if candidates else TaskStatus.Failed,
                task_params=command.task_params,
                trace_enabled=state.tracing_enabled,
            ),
        )
    ]
    if not candidates:
        result.append(
            TaskFailed(
                task_id=identifier,
                error_type="music_model_unavailable",
                error_message=f"No healthy single-host music instance serves {command.task_params.model}",
            )
        )
    return result, identifier


def _native_music_ready(
    state: State,
    instance: Instance,
    pending_events: Sequence[Event],
    node_resources: Mapping[NodeId, NodeResources],
) -> bool:
    """Require current complete mounted native execution and serial admission.

    Library/package availability alone cannot create this readiness. The placed
    runner must have loaded successfully, its live node must still advertise the
    exact verified build, and no generation/edit may already own this instance.
    """
    assignments = instance.shard_assignments
    if len(assignments.node_to_runner) != 1 or len(assignments.runner_to_shard) != 1:
        return False
    node, runner = next(iter(assignments.node_to_runner.items()))
    shard = assignments.runner_to_shard.get(runner)
    resources = node_resources.get(node)
    if (
        shard is None
        or resources is None
        or shard.model_card.model_id != assignments.model_id
        or shard.model_card.music is None
        or shard.model_card.music.native is None
        or shard.world_size != 1
        or shard.device_rank != 0
        or shard.start_layer != 0
        or shard.end_layer != shard.model_card.n_layers
        or shard.n_layers != shard.model_card.n_layers
        or shard.resolved_backend
        not in {"ace_step-cpu", "ace_step-metal", "ace_step-cuda", "ace_step-rocm"}
        or shard.resolved_engine_build is None
        or not shard.resolved_engine_build.startswith("ace_step@sha256:")
        or shard.resolved_backend not in resources.backends
        or resources.engine_builds.get(shard.resolved_backend)
        != shard.resolved_engine_build
        or not isinstance(state.runners.get(runner), RunnerReady)
    ):
        return False
    return not any(
        isinstance(task, (MusicEditingTask, MusicGenerationTask))
        and task.instance_id == instance.instance_id
        and task.task_status in (TaskStatus.Pending, TaskStatus.Running)
        for task in (
            *state.tasks.values(),
            *(event.task for event in pending_events if isinstance(event, TaskCreated)),
        )
    )


def music_editing_instances(
    state: State,
    params: MusicEditingTaskParams,
    pending_events: Sequence[Event] = (),
    *,
    node_resources: Mapping[NodeId, NodeResources],
) -> list[InstanceId]:
    """Select ready native models implementing this exact operation and part class."""
    eligible: list[InstanceId] = []
    for instance in state.instances.values():
        if (
            instance.shard_assignments.model_id != params.model
            or not _native_music_ready(state, instance, pending_events, node_resources)
        ):
            continue
        shard = next(iter(instance.shard_assignments.runner_to_shard.values()))
        profile = shard.model_card.music
        native = profile.native if profile is not None else None
        if (
            profile is None
            or native is None
            or ModelTask.MusicEditing not in shard.model_card.tasks
            or params.task not in native.editing_modes
            or params.part_class is not None
            and params.part_class not in native.part_classes
            or params.target_frames > profile.max_seconds * 48000
            or profile.lyrics.value == "required"
            and params.lyrics == "[Instrumental]"
            or profile.lyrics.value == "unsupported"
            and params.lyrics != "[Instrumental]"
        ):
            continue
        eligible.append(instance.instance_id)
    return sorted(eligible, key=str)


def music_editing_events(
    state: State,
    command: MusicEditing,
    pending_events: Sequence[Event] = (),
    *,
    node_resources: Mapping[NodeId, NodeResources],
) -> tuple[list[Event], TaskId]:
    """Reserve one ready native instance or emit a correlated terminal refusal."""
    eligible = music_editing_instances(
        state, command.task_params, pending_events, node_resources=node_resources
    )
    identifier = TaskId()
    result: list[Event] = [
        TaskCreated(
            task_id=identifier,
            task=MusicEditingTask(
                task_id=identifier,
                command_id=command.command_id,
                owner_node=command.owner_node,
                instance_id=eligible[0]
                if eligible
                else InstanceId(str(command.command_id)),
                task_status=TaskStatus.Pending if eligible else TaskStatus.Failed,
                task_params=command.task_params,
                trace_enabled=state.tracing_enabled,
            ),
        )
    ]
    if not eligible:
        result.append(
            TaskFailed(
                task_id=identifier,
                error_type="music_edit_unavailable",
                error_message="No idle ready native music instance serves this operation with the current verified engine build.",
            )
        )
    return result, identifier


def separation_generation_instances(
    state: State, model_id: ModelId, pending_events: Sequence[Event] = ()
) -> list[InstanceId]:
    """Find idle, actually ready native separators, including same-batch admission.

    Requests in one master batch see the same State snapshot. Counting only
    that snapshot admits several tasks to a single nominally idle model. Pending
    created tasks are therefore reservations until the ordered events apply.
    No qualification/hardware permission list participates in this selection.
    """
    occupied = {
        task.instance_id
        for task in (
            *state.tasks.values(),
            *(event.task for event in pending_events if isinstance(event, TaskCreated)),
        )
        if isinstance(task, AudioSeparationTask)
        and task.task_status in (TaskStatus.Pending, TaskStatus.Running)
    }
    eligible: list[InstanceId] = []
    for instance in state.instances.values():
        assignments = instance.shard_assignments
        if (
            assignments.model_id != model_id
            or instance.instance_id in occupied
            or len(assignments.runner_to_shard) != 1
            or len(assignments.node_to_runner) != 1
        ):
            continue
        runner_id, shard = next(iter(assignments.runner_to_shard.items()))
        if (
            shard.model_card.separation is None
            or shard.world_size != 1
            or shard.device_rank != 0
            or shard.start_layer != 0
            or shard.end_layer != shard.model_card.n_layers
            or shard.n_layers != shard.model_card.n_layers
            or shard.resolved_backend
            not in {"demucs-cpu", "demucs-metal", "demucs-cuda", "demucs-rocm"}
            or shard.resolved_engine_build is None
            or shard.separation_policy is None
            or not isinstance(state.runners.get(runner_id), RunnerReady)
        ):
            continue
        eligible.append(instance.instance_id)
    return sorted(eligible, key=str)


def separation_generation_events(
    state: State,
    command: AudioSeparation,
    pending_events: Sequence[Event] = (),
) -> tuple[list[Event], TaskId]:
    """Reserve one idle separator or publish a correlated terminal refusal."""
    eligible = separation_generation_instances(
        state, ModelId(command.task_params.model), pending_events
    )
    identifier = TaskId()
    result: list[Event] = [
        TaskCreated(
            task_id=identifier,
            task=AudioSeparationTask(
                task_id=identifier,
                command_id=command.command_id,
                owner_node=command.owner_node,
                instance_id=eligible[0]
                if eligible
                else InstanceId(str(command.command_id)),
                task_status=TaskStatus.Pending if eligible else TaskStatus.Failed,
                task_params=command.task_params,
                trace_enabled=state.tracing_enabled,
            ),
        )
    ]
    if not eligible:
        result.append(
            TaskFailed(
                task_id=identifier,
                error_type="audio_separation_unavailable",
                error_message="No idle ready single-host source-separation instance serves the selected model",
            )
        )
    return result, identifier


def _image_generation_events(
    state: State, command: ImageGeneration
) -> tuple[list[Event], TaskId]:
    """Admit one image task or emit a correlated terminal failure without fallback."""
    eligible = image_generation_instances(state, ModelId(command.task_params.model))
    unavailable = False
    if command.target_instance_id is not None:
        selected = command.target_instance_id
        unavailable = selected not in eligible
    elif eligible:
        selected = eligible[0]
    else:
        selected = InstanceId(str(command.command_id))
        unavailable = True
    identifier = TaskId()
    result: list[Event] = [
        TaskCreated(
            task_id=identifier,
            task=ImageGenerationTask(
                task_id=identifier,
                command_id=command.command_id,
                owner_node=command.owner_node,
                instance_id=selected,
                task_status=TaskStatus.Failed if unavailable else TaskStatus.Pending,
                task_params=command.task_params,
                trace_enabled=state.tracing_enabled,
            ),
        )
    ]
    if unavailable:
        result.append(
            TaskFailed(
                task_id=identifier,
                error_type="instance_unavailable",
                error_message="Requested image-generation instance is unavailable or does not serve the requested model",
            )
        )
    return result, identifier


def ace_step_preparation_event(
    state: State,
    command: PrepareAceStep,
    *,
    now_unix: float,
) -> AceStepPreparationRequested | AceStepPreparationCompleted:
    """Order one fixed package/device within the original mount deadline.

    Args:
        state: Authoritative current membership; no readiness is created here.
        command: API-owned exact preparation and its total absolute deadline.
        now_unix: Current wall-clock observation, injected by the command owner.

    Returns:
        A bounded worker request, or a correlated actionable refusal. Queue time
        and later candidate attempts cannot renew the caller's original budget.
    """
    package = next(
        (item for item in ACE_STEP_PACKAGES if item.sha256 == command.package_sha256),
        None,
    )
    error: str | None = None
    if command.target_node not in state.topology.list_nodes():
        error = "target worker is not a live cluster member"
    elif command.expires_at <= now_unix:
        error = "Native music mount preparation deadline expired"
    elif package is None or not (
        package.variant == command.device
        or package.variant == "cpu"
        and command.device == "mps"
        and package.platform_tag.startswith("macosx_")
    ):
        error = "No fixed native music package implements that digest/device"
    if error is not None:
        return AceStepPreparationCompleted(
            request_id=command.command_id,
            target_node=command.target_node,
            owner_node=command.owner_node,
            package_sha256=command.package_sha256,
            device=command.device,
            success=False,
            error=error,
        )
    return AceStepPreparationRequested(
        request_id=command.command_id,
        target_node=command.target_node,
        owner_node=command.owner_node,
        package_sha256=command.package_sha256,
        device=command.device,
        expires_at=min(command.expires_at, now_unix + 30 * 60),
    )


def _order_text_cancellation(state: State, event: Event) -> Event | None:
    """Keep cancellation visible until the sole runner has stopped."""
    if not isinstance(event, (TaskCreated, TaskStatusUpdated, TaskFailed)):
        return event
    current = state.tasks.get(event.task_id)
    if (
        not isinstance(current, TextGenerationTask)
        or current.task_status != TaskStatus.Cancelled
    ):
        return event
    instance = state.instances.get(current.instance_id)
    if (
        not isinstance(instance, MlxRingInstance)
        or len(instance.shard_assignments.runner_to_shard) != 1
    ):
        return event
    # A worker can echo the task or report start after the master has
    # indexed cancellation. Neither is permission to resume generation.
    if isinstance(event, TaskCreated):
        return None
    if isinstance(event, TaskStatusUpdated):
        if event.task_status in (TaskStatus.Pending, TaskStatus.Running):
            return None
        if event.task_status == TaskStatus.Cancelled:
            return event  # The supervisor follows this with TaskDeleted.
    # Natural completion or failure won the race with cancellation.
    # The disconnected API will never send TaskFinished.
    return TaskDeleted(task_id=event.task_id)


class _CommandTaskMapping(dict[CommandId, TaskId]):
    """Command-to-task dict with an O(1) reverse task-to-commands index."""

    def __init__(self) -> None:
        super().__init__()
        self._by_task: dict[TaskId, set[CommandId]] = {}

    def __setitem__(self, key: CommandId, value: TaskId) -> None:
        previous = self.get(key)
        if previous is not None and previous != value:
            prev_cmds = self._by_task.get(previous)
            if prev_cmds is not None:
                prev_cmds.discard(key)
                if not prev_cmds:
                    self._by_task.pop(previous, None)
        super().__setitem__(key, value)
        self._by_task.setdefault(value, set()).add(key)

    def __delitem__(self, key: CommandId) -> None:
        task_id = super().__getitem__(key)
        super().__delitem__(key)
        cmds = self._by_task.get(task_id)
        if cmds is not None:
            cmds.discard(key)
            if not cmds:
                self._by_task.pop(task_id, None)

    def pop(self, key: CommandId, default: TaskId | None = None) -> TaskId | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        if key in self:
            task_id = super().pop(key)
            cmds = self._by_task.get(task_id)
            if cmds is not None:
                cmds.discard(key)
                if not cmds:
                    self._by_task.pop(task_id, None)
            return task_id
        return default

    def clear(self) -> None:
        super().clear()
        self._by_task.clear()

    def commands_for_task(self, task_id: TaskId) -> tuple[CommandId, ...]:
        cmds = self._by_task.get(task_id)
        return tuple(cmds) if cmds else ()

    def pop_task(self, task_id: TaskId) -> tuple[CommandId, ...]:
        cmds = self._by_task.pop(task_id, None)
        if not cmds:
            return ()
        for command_id in cmds:
            super().pop(command_id, None)
        return tuple(cmds)


class Master:
    def __init__(
        self,
        node_id: NodeId,
        session_id: SessionId,
        *,
        command_receiver: Receiver[ForwarderCommand],
        event_sender: Sender[Event],
        local_event_receiver: Receiver[LocalForwarderEvent],
        global_event_sender: Sender[GlobalForwarderEvent],
        state_sync_receiver: Receiver[StateSyncMessage],
        state_sync_sender: Sender[StateSyncMessage],
        download_command_sender: Sender[ForwarderDownloadCommand],
        receipt_sender: Sender[LocalEventReceipt] | None = None,
        receipt_receiver: Receiver[tuple[str | None, LocalEventReceipt]] | None = None,
        local_event_consumed: Callable[[SystemId, int, int], Awaitable[None]]
        | None = None,
        snapshot_event_cadence: int = SNAPSHOT_EVENT_CADENCE,
        initial_state: State | None = None,
        telemetry_view: TelemetryView | None = None,
        state_sync_store_http_host: str | None = None,
        initial_model_trust_identities: tuple[str, ...] = (),
        initial_model_engine_orders: Mapping[ModelId, Sequence[str]] | None = None,
        initial_model_engine_options: ModelEngineOptionsMap | None = None,
        initial_engine_package_pins: EnginePackagePinMap | None = None,
        restart_recovery_record: ClusterIntentRecord | None = None,
        restart_recovery_enabled: bool = False,
        restart_recovery_fetcher: RestartRecordFetcher = fetch_peer_record,
        restart_recovery_restores_placements: bool = True,
        refresh_store_cards: Callable[[], Awaitable[None]] | None = None,
    ):
        """Configure authoritative indexing and placement for one session.

        Args:
            node_id: Identity of the node hosting this master.
            session_id: Election epoch whose commands and events are accepted.
            command_receiver: Authoritative command input.
            event_sender: Producer for the master's own ordered control events.
            local_event_receiver: Per-source ordered events from all nodes.
            global_event_sender: Indexed event broadcast output.
            state_sync_receiver: Snapshot request input.
            state_sync_sender: Snapshot response output.
            download_command_sender: Targeted download/preparation output.
            receipt_sender: Optional remote consumption-response output.
            receipt_receiver: Optional authenticated consumption-probe input.
            local_event_consumed: Optional owned post-persistence prefix effect;
                production wiring retires local retention without a peer send.
            snapshot_event_cadence: Event interval for periodic snapshots.
            initial_state: Optional replicated state carried through failover.
            telemetry_view: Node-owned live resources and liveness observations.
            state_sync_store_http_host: Optional store host included in snapshots.
            initial_model_trust_identities: Initially approved remote-code identities.
            initial_model_engine_orders: Person-set engine orders this node
                saved, for a session that starts with no replicated view to
                carry them. ``None`` keeps whatever ``initial_state`` carries.
            restart_recovery_record: Optional durable local restart record.
            restart_recovery_enabled: Whether cold-start recovery is enabled.
            restart_recovery_fetcher: Effect used to retrieve peer restart records.
            restart_recovery_restores_placements: Whether recovery restores models.
            refresh_store_cards: Effect that reads the model store's registry
                and applies the cards it holds to this node's catalog. It
                must not raise. ``None`` when the node has no such reader.

        Creates session state and opens the event log. Component loops start in
        ``run``; construction performs no inference or placement dispatch.
        """
        self.node_id = node_id
        self.session_id = session_id
        # Live node telemetry off the event log (#279). Node-owned so it
        # survives this master's election: a freshly promoted master keeps the
        # cluster's current node_resources instead of starting blind and
        # risking a placement on a management node. None only in tests/standalone
        # construction; the planner falls back to "no telemetry constraints".
        self._telemetry_view = (
            telemetry_view if telemetry_view is not None else TelemetryView()
        )
        # A promoted master seeds its session from the node's prior
        # replicated state (shared/session_carryover.py) so placements
        # survive failover (#273) — previously every new session started
        # empty, the empty snapshot propagated, and every worker shut down
        # its healthy runners (a full serving outage from one master
        # restart). The seed is indexed as the FIRST EVENT of the new
        # session in run() (see _index_seed_event) rather than assigned
        # here: a pre-seeded snapshot at idx -1 is indistinguishable from
        # "fresh empty state" to the event router, which deliberately skips
        # hydration for idx < 0 — making the seed an ordinary logged event
        # gives every consumer exactly one delivery path. A genuinely fresh
        # node (cold start, or a rebooted node winning election before ever
        # hydrating) passes None and starts empty exactly as before — a
        # stale-boot winner cannot resurrect a cluster view it does not
        # have.
        initial_trust_identities = (
            initial_state.model_trust_approved_remote_code_identities
            if initial_state is not None
            else initial_model_trust_identities
        )
        # Commands are processed serially, but their indexed echoes return on a
        # separate task. Keep the master's authoritative decision set here so
        # back-to-back mutations cannot each read the same stale State snapshot
        # and accidentally resurrect a revocation or discard an approval.
        self._model_trust_approvals = set(initial_trust_identities)
        # Person-set engine orders, by model name. Like trust decisions, the
        # master keeps its own ordered copy so back-to-back changes do not each
        # read a State snapshot that predates the other's indexed echo. A
        # session that carries a replicated view keeps that view's orders; one
        # that starts without a view takes the orders this node saved.
        starting_engine_orders: Mapping[ModelId, Sequence[str]] = (
            initial_model_engine_orders
            if initial_model_engine_orders is not None
            else initial_state.model_engine_orders
            if initial_state is not None
            else {}
        )
        self._model_engine_orders: dict[ModelId, tuple[str, ...]] = {
            model_id: tuple(order)
            for model_id, order in starting_engine_orders.items()
            if order
        }
        if initial_state is not None and initial_model_engine_orders is not None:
            # A carried view that never applied an event is empty; index the
            # saved orders with it so no node replaces its saved copy with none.
            initial_state = initial_state.model_copy(
                update={"model_engine_orders": dict(self._model_engine_orders)}
            )
        starting_engine_options: ModelEngineOptionsMap = (
            initial_model_engine_options
            if initial_model_engine_options is not None
            else initial_state.model_engine_options
            if initial_state is not None
            else {}
        )
        self._model_engine_options: dict[ModelId, dict[str, dict[str, JsonValue]]] = {
            model_id: {
                backend_key: copy.deepcopy(dict(entry))
                for backend_key, entry in per_backend.items()
                if entry
            }
            for model_id, per_backend in starting_engine_options.items()
            if any(per_backend.values())
        }
        if initial_state is not None and initial_model_engine_options is not None:
            initial_state = initial_state.model_copy(
                update={
                    "model_engine_options": copy.deepcopy(self._model_engine_options)
                }
            )
        self._engine_package_pins: dict[NodeId, dict[str, EnginePackagePin]] = (
            reconcile_engine_package_pins(
                initial_state.engine_package_pins
                if initial_state is not None
                else None,
                initial_engine_package_pins,
            )
        )
        self._pending_pin_mutations: dict[
            tuple[NodeId, str], tuple[CommandId, float]
        ] = {}
        self._pending_pin_events: list[Event] = []
        if (
            initial_state is not None
            and self._engine_package_pins != initial_state.engine_package_pins
        ):
            initial_state = initial_state.model_copy(
                update={"engine_package_pins": dict(self._engine_package_pins)}
            )
        # Custom-card events are pass-through State events, so authoritative
        # ownership races need a master-local ordered view. Seed aliases lazily
        # from this node's converged card cache, then update the view before the
        # indexed event round-trips. Indexed echoes deliberately never rewrite
        # this view: an older echo may arrive after a newer command decision.
        # A promoted master starts a new view and lazily seeds each alias from
        # its node's already converged card cache before the first new command.
        self._ordered_model_cards: dict[ModelId, ModelCard | None] = {}
        # Local placement effects reach indexed State on another task. Reserve
        # their GPU capacity before queuing the event so consecutive decisions
        # cannot spend the same memory while that echo is outstanding.
        self._pending_instance_reservations: dict[InstanceId, Instance] = {}
        # Task events use the same asynchronous indexed path as placements.
        # Reserve serial native capacity across command iterations until State
        # contains the admission, rather than relying on one command's list.
        self._pending_native_audio_reservations: dict[TaskId, TaskCreated] = {}
        self._runner_loaded_at: dict[RunnerId, float] = {}
        # Restart recovery (initiative/restart-recovery). A cold start, with no
        # prior replicated view, is a single-node reboot or a whole-cluster
        # restart: nobody carried State, so this node's on-disk record is the
        # only memory of what was running. Restored proposals are all terminal
        # (restored_steward_proposals), so even a stale record cannot cause an
        # action. A promoted master that inherits an unfinished restore keeps
        # its record to finish the job.
        # Production nodes enable recovery; a bare Master (tests, tools) keeps
        # the historical empty cold start.
        cold_start = initial_state is None and restart_recovery_enabled
        self._restart_recovery_record = (
            restart_recovery_record
            if cold_start
            or (initial_state is not None and initial_state.restart_recovery_pending)
            else None
        )
        restored_proposals = (
            restored_steward_proposals(
                restart_recovery_record, now=datetime.now(tz=timezone.utc)
            )
            if cold_start and restart_recovery_record is not None
            else {}
        )
        self._restart_recovery_completion_queued = False
        # Placements still owed by restore, in their recorded order.
        self._restart_recovery_remaining: list[PlacementIntent] = (
            list(self._restart_recovery_record.placements)
            if self._restart_recovery_record is not None
            else []
        )
        self._restart_recovery_restored = 0
        self._restart_recovery_info_deadline: datetime | None = None
        # Latched once a recovering session has seen more than one node, or
        # inherited from a failover (which needs a second node): restoring
        # across nodes needs the freshest record from each, so a later shrink
        # to one node must not restore from this node's record alone.
        self._restart_recovery_spans_nodes = (
            initial_state is not None and initial_state.restart_recovery_pending
        )
        # Multi-node cold start: which record restore uses is chosen once,
        # across every node's advert, before any placement is requested.
        self._restart_recovery_fetcher = restart_recovery_fetcher
        # The Settings toggle ("Bring models back after a restart"). Off, a
        # restore still carries steward history but requests no placements.
        self._restart_recovery_restores_placements = (
            restart_recovery_restores_placements
        )
        # The node sets this after construction for its first master, which
        # is built before the node that owns the store client exists.
        self.refresh_store_cards = refresh_store_cards
        self._store_cards_reread_at: float | None = None
        # The model count operators see while restore runs: seeded from this
        # node's record, then updated when the chosen record or the
        # reconciliation with running instances changes it.
        self._restart_recovery_announced: int | None = (
            (
                len(self._restart_recovery_remaining)
                if restart_recovery_restores_placements
                else 0
            )
            if cold_start
            else (
                initial_state.restart_recovery_placements
                if initial_state is not None
                else None
            )
        )
        # The settled plan, replicated so a promoted master finishes it.
        self._restart_recovery_announced_intents: tuple[PlacementIntent, ...] | None = (
            initial_state.restart_recovery_intents
            if initial_state is not None
            else None
        )
        # A master promoted after its predecessor settled the plan finishes
        # that plan: the record it came from may have left with that node.
        carried_plan = (
            initial_state.restart_recovery_intents
            if initial_state is not None and initial_state.restart_recovery_pending
            else None
        )
        self._restart_recovery_chosen = carried_plan is not None
        if carried_plan is not None:
            self._restart_recovery_remaining = list(carried_plan)
        self._restart_recovery_settled_at: datetime | None = None
        self._restart_recovery_unfetchable: set[NodeId] = set()
        # Every peer seen while recovering, with its install ID once known.
        self._restart_recovery_observed: dict[NodeId, UUID | None] = {}
        self._restart_recovery_fetched: (
            tuple[NodeId, datetime, ClusterIntentRecord] | None
        ) = None
        self._restart_recovery_reconciled = False
        self._restart_recovery_accounted_instances: set[InstanceId] = set()
        # A machine that restarts on its own returns under a new node ID after
        # the master has torn its placements down. Those placements are kept
        # here, and in replicated State, until the machine is back. The same
        # two controls as restart recovery turn this off.
        self._returns_departed_placements = (
            restart_recovery_enabled and restart_recovery_restores_placements
        )
        self._departed_placements: tuple[DepartedPlacement, ...] = (
            initial_state.departed_placements if initial_state is not None else ()
        )
        # Torn-down instances already considered, while they are still in
        # State: the teardown takes a moment to be applied.
        self._departures_noted: set[InstanceId] = set()
        # When each waiting placement's machines were first seen back.
        self._departure_returned_at: dict[InstanceId, datetime] = {}
        self._ordered_steward_proposals = dict(
            initial_state.steward_action_proposals
            if initial_state is not None
            else restored_proposals
        )
        # Restart approval and teardown are separate indexed steps. This
        # process-local marker prevents duplicate teardown while allowing a
        # promoted master to reissue it once when approval survived but the
        # original master's deletion did not reach replicated State.
        self._steward_restart_teardown_issued: set[StewardActionProposalId] = set()
        # A dispatched proposal is indexed before its action transitions. Keep
        # a process-local marker so the current master waits for that echo,
        # while a promoted master can reissue the exact command once.
        self._steward_dispatched_effect_issued: set[StewardActionProposalId] = set()
        self._steward_reserved_placements: dict[
            StewardActionProposalId, dict[InstanceId, Instance]
        ] = {}
        self.state = State(
            tracing_enabled=SKULK_TRACING_ENABLED,
            model_trust_approved_remote_code_identities=tuple(
                sorted(self._model_trust_approvals)
            ),
            steward_action_proposals=restored_proposals,
            model_engine_orders=dict(self._model_engine_orders),
            model_engine_options=copy.deepcopy(self._model_engine_options),
            engine_package_pins=dict(self._engine_package_pins),
            # Every node keeps its record untouched until this session has
            # restored from it; RestartRecoveryCompleted clears the flag.
            restart_recovery_pending=cold_start,
            # How many models are coming back is known from the start, so the
            # dashboard can say so through the whole settling wait.
            restart_recovery_placements=self._restart_recovery_announced,
        )
        # A cold-start baseline (trust approvals, restored proposal history,
        # the pending-recovery flag) needs the same indexed delivery path as
        # failover state. Leaving it only in this idx=-1 State makes state-sync
        # followers treat it as a fresh empty snapshot; their first unrelated
        # event then replaces it. Index the baseline as event 0 before serving
        # sync.
        self._seed_state = (
            initial_state
            if initial_state is not None
            else self.state
            if (
                self._model_trust_approvals
                or cold_start
                or self._model_engine_orders
                or self._model_engine_options
                or self._engine_package_pins
            )
            else None
        )
        self._started_monotonic = time.monotonic()
        self._tg: TaskGroup = TaskGroup()
        self.command_task_mapping: _CommandTaskMapping = _CommandTaskMapping()
        self._realtime_instance_by_command: dict[CommandId, InstanceId] = {}
        self.command_receiver = command_receiver
        self.local_event_receiver = local_event_receiver
        self.global_event_sender = global_event_sender
        self.state_sync_receiver = state_sync_receiver
        self.state_sync_sender = state_sync_sender
        self.download_command_sender = download_command_sender
        self.event_sender = event_sender
        self._state_sync_store_http_host = state_sync_store_http_host
        self._system_id = SystemId()
        self._multi_buffer = MultiSourceBuffer[SystemId, Event]()
        self._consumed_local_indices: dict[SystemId, int] = {}
        self._local_event_consumed = local_event_consumed
        self._local_receipt_sender = receipt_sender
        self._local_receipt_receiver = receipt_receiver
        self._event_log = DiskEventLog(SKULK_EVENT_LOG_DIR / "master")
        self._snapshot_store = StateSnapshotStore(
            SKULK_EVENT_LOG_DIR / "master" / "snapshots"
        )
        self._snapshot_event_cadence = snapshot_event_cadence
        self._last_snapshot_idx = -1
        self._pending_replay_start_idx: int | None = None
        self._replay_worker_running = False
        self._active_replay_next_idx: int | None = None
        self._active_replay_end_idx: int | None = None
        self._event_log_growth_monitor = EventLogGrowthMonitor()
        self._non_control_event_warning_times: dict[
            tuple[SystemId, type[Event]], float
        ] = {}
        # Nodes with an active dedicated-heartbeat gap warning. Tracking the
        # transition makes a 10-second planning loop emit one warning and one
        # recovery message instead of repeating the same warning indefinitely.
        self._heartbeat_gap_warned_nodes: set[NodeId] = set()
        # First-observation stamps for lifecycle tasks orphaned by a deleted
        # instance (#647); master-local, feeds stale_lifecycle_task_failures.
        self._orphaned_lifecycle_first_seen: dict[TaskId, float] = {}
        # Instance ids whose memory-refusal re-placement has already been
        # initiated (#290). The command processor generates events but does not
        # apply them — self.state only updates when they round-trip through
        # _event_processor — so two ranks of the same instance refusing in the
        # same window would both still see the instance present and each spawn a
        # wider replacement. Deduping on the refused id makes re-placement
        # happen at most once per instance regardless of how many ranks refuse
        # or of redelivery. Grows only by refused ids (rare); never reused since
        # InstanceIds are unique.
        self._refusal_replaced: set[InstanceId] = set()
        # Instances minted by the anywhere-but-the-refuser FALLBACK (second
        # recovery hop). A refusal against one of these is TERMINAL: without
        # this, exclusions are lost across recovery cycles (the replacement
        # command is rebuilt from shard assignments alone) and a tight fleet
        # oscillates -- A refuses full width, fallback lands on B/C, B refuses,
        # the wider re-place returns to A at the share it already refused.
        # Two hops per original placement bounds recovery; ids are unique and
        # rare, matching _refusal_replaced's growth rationale.
        self._fallback_placed_instances: set[InstanceId] = set()
        # Instance ids whose download-failure recovery has already been initiated
        # (#381), same dedup rationale as _refusal_replaced: the plan pass emits
        # events but does not apply them, so the wedged instance stays visible
        # for several ticks until InstanceDeleted round-trips. Deduping on the
        # id makes recovery fire once per wedged instance. Grows only by wedged
        # ids (rare); never reused since InstanceIds are unique.
        self._download_failure_recovered: set[InstanceId] = set()
        # Nodes whose download already failed for a repair lineage, keyed by
        # the replacement instance that recovery minted. Recovery stamps only
        # the caller's original exclusions on a replacement (#667: a transient
        # failure must not become permanent placement intent), so without this
        # each hop forgets the earlier failures: A fails, B is chosen, B fails,
        # A is eligible again, and a failure that repeats everywhere (offline,
        # auth, a missing revision) re-places forever under new ids. Excluding
        # the accumulated set from each hop's search bounds a lineage to one
        # attempt per node; placement then runs out of nodes and recovery
        # stops at the teardown. A memory refusal of a replacement carries
        # the lineage to the refusal's replacement, and a lineage retires once
        # its replacement is ready or deleted. Master-local like the sets
        # above: a new master starts fresh lineages, which is still bounded.
        self._download_failure_lineage: dict[InstanceId, frozenset[NodeId]] = {}
        # Replacements from the lineage map already observed in state, so a
        # later absence reads as a deletion rather than a pending creation
        # (see retire_download_failure_lineages).
        self._download_failure_lineage_seen: set[InstanceId] = set()
        # Engine package builds that already refused a model in a repair
        # lineage, keyed by the replacement an engine refusal minted. Each hop
        # takes the refusing build off offer, and without this the next hop
        # would forget the earlier ones: two builds that both refuse would
        # hand the model back and forth forever. Excluding the accumulated set
        # bounds a lineage to one attempt per build. A node also reports the
        # builds that refused a model as unsupported, which placement reads
        # for later launches; this covers the hops before that report arrives
        # and the refusals a node does not keep. Master-local like the maps
        # above, and bounded (see ENGINE_REFUSAL_LINEAGE_LIMIT).
        self._engine_refusal_lineage: dict[InstanceId, frozenset[str]] = {}
        # Steward invariant pacing: at most one placement attempt per minute,
        # so an unplaceable steward (no eligible node yet) logs and retries
        # calmly instead of hammering the planner every 10s tick.
        self._steward_last_attempt_monotonic: float = 0.0
        # Logged once per wait, not on every 10s tick while restart recovery
        # holds the steward back.
        self._steward_waiting_for_restart_recovery: bool = False
        self._steward_upgrade_model: ModelId | None = None
        self._steward_upgrade_stable_since: float | None = None
        self._steward_upgrade_prestaged_model: ModelId | None = None
        self._steward_upgrade_idle_since: float | None = None
        self._steward_upgrade_replacing_instance: InstanceId | None = None
        self._steward_upgrade_retry_after: float = 0.0
        # Steward candidates already reported as unservable. The upgrade walk
        # revisits the preference list on every planning tick, so the warning
        # is logged once per candidate rather than every ten seconds.
        self._steward_unservable_warned: set[str] = set()
        # Per-node memory (bytes) freed by a just-deleted instance. The grace
        # window is zero by default, so entries are normally pruned without being
        # applied; keeping the structure preserves one place to revisit this if
        # we later have a shutdown-complete signal that proves memory recovered.
        self._recently_freed_bytes: dict[NodeId, list[tuple[int, float]]] = {}

    def _effective_downloads(self) -> dict[NodeId, list[DownloadProgress]]:
        """Return durable outcomes overlaid with live download telemetry."""

        return self._telemetry_view.effective_downloads(self.state.downloads)

    def _should_warn_for_non_control_event(
        self,
        origin: SystemId,
        event_type: type[Event],
        *,
        now: float,
    ) -> bool:
        """Rate-limit rejected-event warnings without weakening fail-closed ingest."""

        key = (origin, event_type)
        last_warning_at = self._non_control_event_warning_times.get(key)
        if (
            last_warning_at is not None
            and now - last_warning_at < NON_CONTROL_EVENT_WARNING_COOLDOWN_SECONDS
        ):
            return False

        if (
            key not in self._non_control_event_warning_times
            and len(self._non_control_event_warning_times)
            >= NON_CONTROL_EVENT_WARNING_KEY_LIMIT
        ):
            oldest_key = min(
                self._non_control_event_warning_times,
                key=self._non_control_event_warning_times.__getitem__,
            )
            self._non_control_event_warning_times.pop(oldest_key)
        self._non_control_event_warning_times[key] = now
        return True

    def _apply_indexed_event(self, indexed: IndexedEvent) -> None:
        """Apply one durable event and synchronize the master's telemetry view."""

        before = self.state.runners
        self.state = apply(self.state, indexed)
        self._record_runner_loaded_transitions(before)
        if isinstance(indexed.event, InstanceCreated):
            self._pending_instance_reservations.pop(
                indexed.event.instance.instance_id, None
            )
        elif isinstance(indexed.event, InstanceDeleted):
            self._pending_instance_reservations.pop(indexed.event.instance_id, None)
        if isinstance(indexed.event, TaskCreated):
            self._pending_native_audio_reservations.pop(indexed.event.task_id, None)
        record_membership_from_event(self._telemetry_view, indexed.event)
        if isinstance(indexed.event, DemucsPreparationCompleted):
            result = indexed.event
            resources = result.resources
            if (
                result.success
                and resources is not None
                and result.target_node in self.state.topology.list_nodes()
                and any(
                    lane.startswith("demucs-") and lane in resources.engine_builds
                    for lane in resources.backends
                )
            ):
                self._telemetry_view.node_resources[result.target_node] = resources
        if isinstance(indexed.event, AudioCppPreparationCompleted):
            self._record_audio_cpp_preparation(indexed.event)
        if isinstance(indexed.event, EnginePackageChangeCompleted):
            self._record_engine_package_change(indexed.event)
        if isinstance(indexed.event, EnginePackageOperationCompleted):
            self._record_engine_package_operation(indexed.event)
        if isinstance(indexed.event, AceStepPreparationCompleted):
            result = indexed.event
            resources = result.resources
            package = next(
                (
                    package
                    for package in ACE_STEP_PACKAGES
                    if package.sha256 == result.package_sha256
                ),
                None,
            )
            backend = (
                "ace_step-metal"
                if result.device == "mps"
                else f"ace_step-{result.device}"
            )
            if (
                result.success
                and resources is not None
                and package is not None
                and (
                    package.variant == result.device
                    or package.variant == "cpu"
                    and result.device == "mps"
                    and package.platform_tag.startswith("macosx_")
                )
                and result.target_node in self.state.topology.list_nodes()
                and backend in resources.backends
                and resources.engine_builds.get(backend) == package.build_identity
                and (probe := resources.native_music_probes.get(backend)) is not None
                and probe.payload_sha256 == package.payload_sha256
                and probe.device == result.device
            ):
                self._telemetry_view.node_resources[result.target_node] = resources

    def _record_audio_cpp_preparation(
        self, event: AudioCppPreparationCompleted
    ) -> None:
        """Make verified resources visible to placement before broadcasting success."""

        resources = event.resources
        if (
            not event.success
            or resources is None
            or event.target_node not in self.state.topology.list_nodes()
        ):
            return
        if not any(
            backend.startswith("audio_cpp-") and backend in resources.engine_builds
            for backend in resources.backends
        ):
            return
        # Telemetry is lossy and can reach API and master in either order. The
        # worker's fresh verified snapshot rides the ordered completion event,
        # so the master's planner has the exact build before the API can send
        # its following placement command. Ordinary telemetry continues to
        # refresh these facts after the preparation barrier.
        self._telemetry_view.node_resources[event.target_node] = resources

    def _placement_resources_for_command(
        self,
        command: PlaceInstance | CreateInstance,
    ) -> Mapping[NodeId, NodeResources]:
        """Overlay one verified engine preparation for this placement only.

        Telemetry can deliver an older resource packet after the indexed
        preparation event. Carrying its worker-verified snapshot on the
        following command keeps placement ordered across that race.
        """

        prepared = command.prepared_node_resources
        if not prepared:
            return self._telemetry_view.node_resources
        model_id = (
            command.model_card.model_id
            if isinstance(command, PlaceInstance)
            else command.instance.shard_assignments.model_id
        )
        card = self._ordered_placement_model_card(model_id)
        if (
            card is None
            or not {ModelTask.TextToMusic, ModelTask.AudioSeparation}.intersection(
                card.tasks
            )
            or len(prepared) != 1
        ):
            raise ValueError(
                "Prepared engine resources require one single-host media node"
            )
        prefix = (
            "demucs-"
            if ModelTask.AudioSeparation in card.tasks
            else "ace_step-"
            if card.music is not None and card.music.native is not None
            else "audio_cpp-"
        )
        node_id, resources = next(iter(prepared.items()))
        if node_id not in self.state.topology.list_nodes():
            raise ValueError("Prepared engine node is no longer a cluster member")
        if isinstance(command, CreateInstance) and (
            node_id not in command.instance.shard_assignments.node_to_runner
        ):
            raise ValueError("Prepared engine node does not match exact placement")
        if not any(
            backend.startswith(prefix) and backend in resources.engine_builds
            for backend in resources.backends
        ):
            raise ValueError("Prepared engine resources contain no ready build")
        return {**self._telemetry_view.node_resources, node_id: resources}

    def _shared_gpu_memory_for_placement(
        self,
        node_memory: Mapping[NodeId, MemoryUsage],
        node_vram: Mapping[NodeId, Memory],
        current_instances: Mapping[InstanceId, Instance],
        node_resources: Mapping[NodeId, NodeResources],
        *,
        include_reservations: bool = True,
    ) -> dict[NodeId, Memory]:
        placements = (
            self._placement_reservations(current_instances)
            if include_reservations
            else current_instances
        )
        return shared_unified_gpu_memory_by_node(
            self._telemetry_view.node_system,
            node_memory,
            node_vram=node_vram,
            current_instances=placements,
            node_resources=node_resources,
            package_needs=self.state.engine_package_needs,
        )

    def _place_refused_instance_replacement(
        self,
        candidate_command: PlaceInstance,
        refused: Instance,
        after_delete: Mapping[InstanceId, Instance],
        lineage_failed: frozenset[NodeId],
    ) -> dict[InstanceId, Instance]:
        repair_memory, repair_vram = self._reserved_placement_inputs(
            self._telemetry_view.node_memory,
            self._placement_reservations(after_delete),
        )
        return place_instance(
            candidate_command,
            self.state.topology,
            after_delete,
            repair_memory,
            self.state.node_network,
            download_status=self._effective_downloads(),
            excluded_nodes=set(candidate_command.excluded_nodes) | lineage_failed,
            stamped_exclusions=set(refused.excluded_nodes),
            node_install_ids=self._node_install_ids(),
            node_resources=self._telemetry_view.node_resources,
            node_vram=repair_vram,
            unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
                self._telemetry_view.node_system,
                self._telemetry_view.node_resources,
                node_memory=repair_memory,
            ),
            approved_remote_code_identities=self._model_trust_approvals,
            model_engine_orders=self._model_engine_orders,
            model_engine_options=getattr(self, "_model_engine_options", {}),
            engine_package_pins=self._effective_engine_package_pins(),
            served_context_default=self._served_context_default(),
            native_music_commitments=self._native_music_placement_commitments(
                candidate_command, after_delete
            ),
            package_needs=self.state.engine_package_needs,
            shared_gpu_memory=self._shared_gpu_memory_for_placement(
                repair_memory,
                repair_vram,
                after_delete,
                self._telemetry_view.node_resources,
            ),
        )

    def _place_requested_instance(
        self,
        command: PlaceInstance,
    ) -> dict[InstanceId, Instance]:
        """Place one quick command using its prepared music snapshot if present."""

        self._require_ordered_place_instance_card(command)
        resources = self._placement_resources_for_command(command)
        credited_memory, credited_vram = self._placement_memory_inputs(
            node_resources=resources,
        )
        return place_instance(
            command,
            self.state.topology,
            self.state.instances,
            credited_memory,
            self.state.node_network,
            required_nodes=(
                set(command.prepared_node_resources)
                if command.prepared_node_resources
                else None
            ),
            download_status=self._effective_downloads(),
            excluded_nodes=set(command.excluded_nodes),
            node_resources=resources,
            node_install_ids=self._node_install_ids(),
            node_vram=credited_vram,
            unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
                self._telemetry_view.node_system,
                resources,
                node_memory=credited_memory,
            ),
            approved_remote_code_identities=self._model_trust_approvals,
            model_engine_orders=self._model_engine_orders,
            model_engine_options=getattr(self, "_model_engine_options", {}),
            engine_package_pins=self._effective_engine_package_pins(),
            served_context_default=self._served_context_default(),
            native_music_commitments=self._native_music_placement_commitments(
                command, self.state.instances
            ),
            package_needs=self.state.engine_package_needs,
            shared_gpu_memory=self._shared_gpu_memory_for_placement(
                credited_memory,
                credited_vram,
                self.state.instances,
                resources,
            ),
        )

    def _create_requested_instance(
        self,
        command: CreateInstance,
    ) -> Mapping[InstanceId, Instance]:
        """Validate one exact placement with its prepared music snapshot."""

        self._require_ordered_create_instance_card(command)
        resources = self._placement_resources_for_command(command)
        credited_memory, credited_vram = self._placement_memory_inputs(
            node_resources=resources,
        )
        placement = dict(
            add_instance_to_placements(
                command,
                self.state.topology,
                self.state.instances,
                credited_memory,
                node_vram=credited_vram,
                unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
                    self._telemetry_view.node_system,
                    resources,
                    node_memory=credited_memory,
                ),
                approved_remote_code_identities=self._model_trust_approvals,
                model_engine_orders=self._model_engine_orders,
                model_engine_options=getattr(self, "_model_engine_options", {}),
                engine_package_pins=self._effective_engine_package_pins(),
                node_resources=resources,
                native_music_commitments=self._native_music_placement_commitments(
                    command, self.state.instances
                ),
                package_needs=self.state.engine_package_needs,
                shared_gpu_memory=self._shared_gpu_memory_for_placement(
                    credited_memory,
                    credited_vram,
                    self.state.instances,
                    resources,
                ),
            )
        )
        # The caller built this instance; which machine each node is comes
        # from the master's own view, as for a placement the planner made.
        created = placement.get(command.instance.instance_id)
        if created is not None:
            install_ids = self._node_install_ids()
            placement[created.instance_id] = created.model_copy(
                update={
                    "host_install_ids": {
                        node_id: install_ids[node_id]
                        for node_id in created.shard_assignments.node_to_runner
                        if node_id in install_ids
                    }
                }
            )
        return placement

    def _record_runner_loaded_transitions(
        self, before: Mapping[RunnerId, RunnerStatus]
    ) -> None:
        """Note when a runner first reports loaded, for the reservation settle.

        Only a transition this master saw counts: a runner already loaded
        when the master started has no record, and its instance reads as
        reflected in telemetry at once rather than being charged again.
        """
        loaded = (RunnerLoaded, RunnerWarmingUp, RunnerReady, RunnerRunning)
        now = time.monotonic()
        for runner_id, status in self.state.runners.items():
            if isinstance(status, loaded) and not isinstance(
                before.get(runner_id), loaded
            ):
                self._runner_loaded_at[runner_id] = now
        for runner_id in list(self._runner_loaded_at):
            if runner_id not in self.state.runners:
                del self._runner_loaded_at[runner_id]

    def _ordered_model_card(self, model_id: ModelId) -> ModelCard | None:
        """Return model-card truth at the master's current command order."""
        if model_id not in self._ordered_model_cards:
            self._ordered_model_cards[model_id] = get_card(model_id)
        registry_card = get_current_registry_card(model_id)
        ordered = self._ordered_model_cards[model_id]
        if registry_card is not None and (
            ordered is None
            or ordered.qualification_only
            or ordered.registry_card_id is not None
        ):
            # Registry refreshes do not traverse the command/event stream.  Pull
            # newer signed truth into the service-ownership view without
            # replacing an operator-owned custom override.  Signed truth always
            # supersedes a lifecycle-owned temporary card for future mutations.
            self._ordered_model_cards[model_id] = registry_card
        return self._ordered_model_cards[model_id]

    def _ordered_placement_model_card(self, model_id: ModelId) -> ModelCard | None:
        """Return authorized card truth for a placement at command order.

        Registry publication can advance from generation A to B while complete
        installed bytes deliberately keep A active until B has been staged.
        ``get_card`` exposes that effective installed generation. Preserve it
        for placement revalidation without letting an out-of-band custom card
        bypass the master's ordered add/delete ownership boundary.

        Args:
            model_id: Alias whose placement card is being revalidated.

        Returns:
            The command-ordered custom card, active signed installed card, or
            current authorized catalog card; ``None`` after an ordered removal.
        """
        ordered_card = self._ordered_model_card(model_id)
        if (
            ordered_card is None
            or ordered_card.is_custom
            or ordered_card.qualification_only
        ):
            return ordered_card

        effective_card = get_card(model_id)
        if (
            effective_card is not None
            and not effective_card.is_custom
            and effective_card.registry_card_id is not None
        ):
            return effective_card
        return ordered_card

    def _order_engine_change(
        self,
        command: (
            SetModelEngineOrder
            | SetModelEngineOptions
            | ChangeEnginePackage
            | SetEnginePackagePin
            | StartEnginePackageOperation
            | CancelEnginePackageOperation
        ),
    ) -> list[Event]:
        """Order one of the engine package, pin, options or engine-order commands.

        The command loop's own match is as large as the type checker can
        follow, so all engine commands share one of its cases and are told
        apart here.
        """
        if isinstance(command, ChangeEnginePackage):
            return [self._order_engine_package_change(command)]
        if isinstance(command, SetModelEngineOptions):
            opt_event = self._order_model_engine_options(command)
            return [] if opt_event is None else [opt_event]
        if isinstance(command, SetEnginePackagePin):
            return [self._order_engine_package_pin(command)]
        if isinstance(command, StartEnginePackageOperation):
            return [self._order_engine_package_operation(command)]
        if isinstance(command, CancelEnginePackageOperation):
            return self._order_engine_package_operation_cancel(command)
        event = self._order_model_engine_order(command)
        return [] if event is None else [event]

    def _effective_engine_package_pins(self) -> EnginePackagePinMap:
        """Return ordered pin policy, falling back to State in bare test instances."""
        try:
            return self._engine_package_pins
        except AttributeError:
            return self.state.engine_package_pins

    def _ensure_pin_tracking(
        self,
    ) -> tuple[
        dict[NodeId, dict[str, EnginePackagePin]],
        dict[tuple[NodeId, str], tuple[CommandId, float]],
        list[Event],
    ]:
        try:
            pins = self._engine_package_pins
        except AttributeError:
            pins = reconcile_engine_package_pins(self.state.engine_package_pins)
            self._engine_package_pins = pins
        try:
            pending = self._pending_pin_mutations
        except AttributeError:
            pending = {}
            self._pending_pin_mutations = pending
        try:
            events = self._pending_pin_events
        except AttributeError:
            events = []
            self._pending_pin_events = events
        return pins, pending, events

    def _expire_pending_pin_mutations(self, now: float) -> None:
        _, pending_mutations, _ = self._ensure_pin_tracking()
        expired = [
            key
            for key, (_, deadline) in pending_mutations.items()
            if deadline <= now or key[0] not in self.state.topology.list_nodes()
        ]
        for key in expired:
            pending_mutations.pop(key, None)

    def _validate_action_pin_guard(
        self,
        *,
        request_id: CommandId,
        target_node: NodeId,
        engine_id: str,
        lane: EnginePackageLane,
        action_kind: str,
        target_build: str | None,
        pin_action: EnginePinAction,
        expected_pin_revision: int | None,
        expires_at: float,
    ) -> tuple[str | None, str | None]:
        """Validate pin preconditions and reserve pending pin updates if needed."""
        now = time.time()
        pins, pending_mutations, _ = self._ensure_pin_tracking()
        self._expire_pending_pin_mutations(now)
        current = engine_package_pin(pins, target_node, engine_id, lane)
        cur_rev = 0 if current is None else current.revision
        cur_pin = None if current is None else current.pinned_build
        slot = engine_pin_slot(engine_id, lane)
        if expected_pin_revision is not None and expected_pin_revision != cur_rev:
            return None, "pin_revision_conflict"
        if pin_action != "keep":
            if expected_pin_revision is None:
                return None, "pin_revision_conflict"
            if (target_node, slot) in pending_mutations:
                return None, "pin_operation_in_progress"
            if current is None and pin_record_count(pins) >= MAX_ENGINE_PACKAGE_PINS:
                return None, "pin_limit_reached"
            pending_mutations[(target_node, slot)] = (
                request_id,
                expires_at,
            )
            return None, None
        if (
            action_kind in ("activate", "update", "rollback")
            and cur_pin is not None
            and target_build is not None
            and target_build != cur_pin
        ):
            return None, "pin_conflict"
        return cur_pin, None

    def _commit_action_pin_mutation(
        self,
        *,
        request_id: CommandId,
        target_node: NodeId,
        engine_id: str | None,
        lane: EnginePackageLane | None,
        succeeded: bool,
        committed_active_build: str | None,
        pin_action: EnginePinAction,
        expected_pin_revision: int | None,
    ) -> None:
        """Release any pending pin reservation and commit pin changes on success."""
        if engine_id is None or lane is None:
            return
        pins, pending_mutations, pending_events = self._ensure_pin_tracking()
        slot = engine_pin_slot(engine_id, lane)
        pending = pending_mutations.get((target_node, slot))
        if pending is not None and pending[0] == request_id:
            pending_mutations.pop((target_node, slot), None)
        if not succeeded or pin_action == "keep":
            return
        current = engine_package_pin(pins, target_node, engine_id, lane)
        cur_rev = 0 if current is None else current.revision
        if expected_pin_revision is not None and cur_rev != expected_pin_revision:
            return
        if pin_action == "pin_target":
            if committed_active_build is None:
                return
            new_build: str | None = committed_active_build
        else:
            new_build = None
        pin = EnginePackagePin(
            node_id=target_node,
            engine_id=engine_id,
            lane=lane,
            revision=cur_rev + 1,
            pinned_build=new_build,
        )
        self._engine_package_pins = put_engine_package_pin(pins, pin)
        pending_events.append(
            EnginePackagePinSet(pin=pin, mutation_command_id=request_id)
        )

    def _order_engine_package_pin(
        self, command: SetEnginePackagePin
    ) -> EnginePackagePinSet | EnginePackagePinRefused:
        """Order one revisioned pin or explicit unpin tombstone mutation."""
        pins, pending_mutations, _ = self._ensure_pin_tracking()
        self._expire_pending_pin_mutations(time.time())
        current = engine_package_pin(
            pins,
            command.node_id,
            command.engine_id,
            command.lane,
        )
        cur_rev = 0 if current is None else current.revision
        cur_build = None if current is None else current.pinned_build
        slot = engine_pin_slot(command.engine_id, command.lane)
        if (command.node_id, slot) in pending_mutations:
            return EnginePackagePinRefused(
                mutation_command_id=command.command_id,
                node_id=command.node_id,
                engine_id=command.engine_id,
                lane=command.lane,
                code="pin_operation_in_progress",
                expected_revision=command.expected_revision,
                current_revision=cur_rev,
                current_pinned_build=cur_build,
            )
        if (
            current is not None
            and cur_build == command.pinned_build
            and command.expected_revision <= cur_rev
        ):
            return EnginePackagePinSet(
                pin=current,
                mutation_command_id=command.command_id,
            )
        if command.expected_revision != cur_rev:
            return EnginePackagePinRefused(
                mutation_command_id=command.command_id,
                node_id=command.node_id,
                engine_id=command.engine_id,
                lane=command.lane,
                code="pin_revision_conflict",
                expected_revision=command.expected_revision,
                current_revision=cur_rev,
                current_pinned_build=cur_build,
            )
        if current is None and pin_record_count(pins) >= MAX_ENGINE_PACKAGE_PINS:
            return EnginePackagePinRefused(
                mutation_command_id=command.command_id,
                node_id=command.node_id,
                engine_id=command.engine_id,
                lane=command.lane,
                code="pin_limit_reached",
                expected_revision=command.expected_revision,
                current_revision=cur_rev,
                current_pinned_build=cur_build,
            )
        pin = EnginePackagePin(
            node_id=command.node_id,
            engine_id=command.engine_id,
            lane=command.lane,
            revision=cur_rev + 1,
            pinned_build=command.pinned_build,
        )
        self._engine_package_pins = put_engine_package_pin(pins, pin)
        return EnginePackagePinSet(
            pin=pin,
            mutation_command_id=command.command_id,
        )

    def _order_engine_package_change(
        self, command: ChangeEnginePackage
    ) -> EnginePackageChangeRequested | EnginePackageChangeCompleted:
        """Order one engine package change for the node that holds the package.

        A node that is not a live member is answered at once, so the API that
        asked does not wait for a worker that will never read the request.
        """
        if command.target_node not in self.state.topology.list_nodes():
            return EnginePackageChangeCompleted(
                request_id=command.command_id,
                target_node=command.target_node,
                owner_node=command.owner_node,
                success=False,
                code="node_unavailable",
            )
        expires_at = time.time() + _ENGINE_PACKAGE_CHANGE_SECONDS
        effective_pin, refusal_code = self._validate_action_pin_guard(
            request_id=command.command_id,
            target_node=command.target_node,
            engine_id=command.engine_id,
            lane=command.lane,
            action_kind=command.action,
            target_build=command.build,
            pin_action=command.pin_action,
            expected_pin_revision=command.expected_pin_revision,
            expires_at=expires_at,
        )
        if refusal_code is not None:
            return EnginePackageChangeCompleted(
                request_id=command.command_id,
                target_node=command.target_node,
                owner_node=command.owner_node,
                success=False,
                code=refusal_code,
            )
        return EnginePackageChangeRequested(
            request_id=command.command_id,
            target_node=command.target_node,
            owner_node=command.owner_node,
            engine_id=command.engine_id,
            lane=command.lane,
            action=command.action,
            build=command.build,
            expected_active_build=command.expected_active_build,
            require_expected_active_build=command.require_expected_active_build,
            effective_pinned_build=effective_pin,
            pin_action=command.pin_action,
            expected_pin_revision=command.expected_pin_revision,
            expires_at=expires_at,
        )

    def _order_engine_package_operation(
        self, command: StartEnginePackageOperation
    ) -> EnginePackageOperationRequested | EnginePackageOperationCompleted:
        """Order one engine package operation on its target worker node."""
        now_ms = int(time.time() * 1000)
        if command.target_node not in self.state.topology.list_nodes():
            return EnginePackageOperationCompleted(
                request_id=command.command_id,
                target_node=command.target_node,
                owner_node=command.owner_node,
                operation=EnginePackageOperation(
                    operation_id=command.operation_id,
                    node_id=str(command.target_node),
                    engine_id=command.engine_id,
                    lane=command.lane,
                    kind=command.kind,
                    target_build=command.target_build,
                    expected_active_build=command.expected_active_build,
                    require_expected_active_build=command.require_expected_active_build,
                    phase="failed",
                    error_code="node_unavailable",
                    message="Target node is not a live member of the cluster.",
                    started_at_unix_ms=now_ms,
                    updated_at_unix_ms=now_ms,
                ),
            )
        expires_at = time.time() + max(_ENGINE_PACKAGE_CHANGE_SECONDS, 900.0)
        effective_pin: str | None = None
        if command.kind != "refresh":
            assert command.engine_id is not None and command.lane is not None
            effective_pin, refusal_code = self._validate_action_pin_guard(
                request_id=command.command_id,
                target_node=command.target_node,
                engine_id=command.engine_id,
                lane=command.lane,
                action_kind=command.kind,
                target_build=command.target_build,
                pin_action=command.pin_action,
                expected_pin_revision=command.expected_pin_revision,
                expires_at=expires_at,
            )
            if refusal_code is not None:
                return EnginePackageOperationCompleted(
                    request_id=command.command_id,
                    target_node=command.target_node,
                    owner_node=command.owner_node,
                    operation=EnginePackageOperation(
                        operation_id=command.operation_id,
                        node_id=str(command.target_node),
                        engine_id=command.engine_id,
                        lane=command.lane,
                        kind=command.kind,
                        target_build=command.target_build,
                        expected_active_build=command.expected_active_build,
                        require_expected_active_build=command.require_expected_active_build,
                        phase="failed",
                        error_code=refusal_code,
                        message="Engine package operation refused by pin policy.",
                        started_at_unix_ms=now_ms,
                        updated_at_unix_ms=now_ms,
                    ),
                )
        return EnginePackageOperationRequested(
            request_id=command.command_id,
            operation_id=command.operation_id,
            target_node=command.target_node,
            owner_node=command.owner_node,
            kind=command.kind,
            engine_id=command.engine_id,
            lane=command.lane,
            target_build=command.target_build,
            bundle_path=command.bundle_path,
            offline=command.offline,
            expected_active_build=command.expected_active_build,
            require_expected_active_build=command.require_expected_active_build,
            effective_pinned_build=effective_pin,
            pin_action=command.pin_action,
            expected_pin_revision=command.expected_pin_revision,
            expires_at=expires_at,
        )

    def _order_engine_package_operation_cancel(
        self, command: CancelEnginePackageOperation
    ) -> list[Event]:
        """Order a cancellation request for an in-flight operation on a live worker."""
        if command.target_node not in self.state.topology.list_nodes():
            return []
        return [
            EnginePackageOperationCancelRequested(
                request_id=command.command_id,
                operation_id=command.operation_id,
                target_node=command.target_node,
                owner_node=command.owner_node,
                expires_at=time.time() + _ENGINE_PACKAGE_CHANGE_SECONDS,
            )
        ]

    def _record_engine_package_change(
        self, event: EnginePackageChangeCompleted
    ) -> None:
        """Let placement see a changed node's packages before the answer is broadcast."""
        if (
            event.success
            and event.resources is not None
            and event.target_node in self.state.topology.list_nodes()
        ):
            self._telemetry_view.node_resources[event.target_node] = event.resources
        self._commit_action_pin_mutation(
            request_id=event.request_id,
            target_node=event.target_node,
            engine_id=event.engine_id,
            lane=event.lane,
            succeeded=event.success,
            committed_active_build=event.committed_active_build,
            pin_action=event.pin_action,
            expected_pin_revision=event.expected_pin_revision,
        )

    def _record_engine_package_operation(
        self, event: EnginePackageOperationCompleted
    ) -> None:
        """Update cached node resources and commit any guarded pin transition."""
        if (
            event.resources is not None
            and event.target_node in self.state.topology.list_nodes()
        ):
            self._telemetry_view.node_resources[event.target_node] = event.resources
        self._commit_action_pin_mutation(
            request_id=event.request_id,
            target_node=event.target_node,
            engine_id=event.operation.engine_id,
            lane=event.operation.lane,
            succeeded=event.operation.phase == "completed",
            committed_active_build=event.operation.committed_active_build,
            pin_action=event.pin_action,
            expected_pin_revision=event.expected_pin_revision,
        )

    def _order_model_engine_order(
        self, command: SetModelEngineOrder
    ) -> ModelEngineOrderChanged | None:
        """Order one change to a model's person-set engine order.

        A change that leaves the order as it is still answers its command, so
        the caller is not left waiting. A new model is refused once
        ``MAX_MODEL_ENGINE_ORDERS`` models hold an order; changing or clearing
        an existing one is always accepted.

        Args:
            command: The set or clear request.

        Returns:
            The event to index, or ``None`` when the change is refused.
        """
        order = tuple(command.engine_order) if command.engine_order else None
        if (
            order is not None
            and command.model_id not in self._model_engine_orders
            and len(self._model_engine_orders) >= MAX_MODEL_ENGINE_ORDERS
        ):
            logger.warning(
                "Rejected an engine order: the cluster already holds an order "
                f"for {MAX_MODEL_ENGINE_ORDERS} models (model_id={command.model_id})"
            )
            return None
        if order is None:
            self._model_engine_orders.pop(command.model_id, None)
        else:
            self._model_engine_orders[command.model_id] = order
        return ModelEngineOrderChanged(
            model_id=command.model_id,
            engine_order=list(order) if order is not None else None,
            mutation_command_id=command.command_id,
        )

    def _order_model_engine_options(
        self, command: SetModelEngineOptions
    ) -> ModelEngineOptionsSet | None:
        """Order one change to stored per-model engine package options (OP2)."""
        options = (
            copy.deepcopy(dict(command.engine_options))
            if command.engine_options
            else None
        )
        existing_model = self._model_engine_options.get(command.model_id)
        if options is not None:
            if (
                existing_model is None
                and len(self._model_engine_options) >= MAX_MODEL_ENGINE_OPTIONS_MODELS
            ):
                logger.warning(
                    "Rejected engine options: the cluster already holds saved "
                    f"options for {MAX_MODEL_ENGINE_OPTIONS_MODELS} models "
                    f"(model_id={command.model_id})"
                )
                return None
            if (
                existing_model is not None
                and command.backend_key not in existing_model
                and len(existing_model) >= MAX_ENGINES_PER_MODEL_OPTIONS
            ):
                logger.warning(
                    "Rejected engine options: model already holds saved "
                    f"options for {MAX_ENGINES_PER_MODEL_OPTIONS} backends "
                    f"(model_id={command.model_id})"
                )
                return None
            per_backend = self._model_engine_options.setdefault(command.model_id, {})
            per_backend[command.backend_key] = options
        elif existing_model is not None:
            existing_model.pop(command.backend_key, None)
            if not existing_model:
                self._model_engine_options.pop(command.model_id, None)
        return ModelEngineOptionsSet(
            model_id=command.model_id,
            backend_key=command.backend_key,
            engine_options=options,
            mutation_command_id=command.command_id,
        )

    def _order_custom_model_card_add(
        self, command: AddCustomModelCard
    ) -> CustomModelCardAdded | None:
        """Enforce service ownership before ordering a custom-card addition."""
        model_id = command.model_card.model_id
        storage_collision = get_custom_card_storage_collision(model_id)
        if storage_collision is None:
            storage_collision = next(
                (
                    ordered
                    for ordered_model_id, ordered in self._ordered_model_cards.items()
                    if ordered is not None
                    and ordered.is_custom
                    and ordered_model_id != model_id
                    and ordered_model_id.normalize() == model_id.normalize()
                ),
                None,
            )
        if storage_collision is not None:
            logger.warning(
                "Rejected custom model card whose persistence key belongs to "
                f"another alias (model_id={model_id}, "
                f"owner={storage_collision.model_id})"
            )
            return None
        existing = self._ordered_model_card(model_id)
        if (
            command.require_absent_or_identical
            and existing is not None
            and not same_authorized_model_card(existing, command.model_card)
        ):
            logger.warning(f"Rejected conflicting exact-copy card for {model_id}")
            return None
        if (
            command.requires_qualification_ownership
            and existing is not None
            and not existing.qualification_only
        ):
            logger.warning(
                "Rejected qualification card addition at authoritative ordering "
                f"boundary (model_id={model_id})"
            )
            return None
        self._ordered_model_cards[model_id] = command.model_card
        return CustomModelCardAdded(
            model_card=command.model_card,
            mutation_command_id=command.command_id,
        )

    def _order_custom_model_card_delete(
        self, command: DeleteCustomModelCard
    ) -> CustomModelCardDeleted | None:
        """Enforce service ownership before ordering a custom-card deletion."""
        existing = self._ordered_model_card(command.model_id)
        if command.requires_qualification_ownership and (
            existing is None
            or not existing.qualification_only
            or command.expected_qualification_card is None
            or existing != command.expected_qualification_card
        ):
            logger.warning(
                "Rejected qualification card deletion at authoritative ordering "
                f"boundary (model_id={command.model_id})"
            )
            return None
        # A retirement names the exact card it saw; the ordering boundary is the
        # one place a concurrent replacement is visible for certain, so a card
        # that changed since the caller looked stays.
        if command.expected_card is not None and (
            existing is None or existing != command.expected_card
        ):
            logger.warning(
                "Rejected custom card retirement at authoritative ordering "
                f"boundary: the card changed (model_id={command.model_id})"
            )
            return None
        self._ordered_model_cards[command.model_id] = None
        return CustomModelCardDeleted(
            model_id=command.model_id,
            mutation_command_id=command.command_id,
        )

    def _require_ordered_place_instance_card(self, command: PlaceInstance) -> None:
        """Require a quick-placement command to match master-ordered card truth.

        Args:
            command: Placement command carrying the API node's selected card.

        Raises:
            PlacementModelCardIdentityError: If the card was removed or replaced
                before the command reached the master's serialized order.
        """
        ordered_card = self._ordered_placement_model_card(command.model_card.model_id)
        if ordered_card is None or not same_authorized_model_card(
            command.model_card, ordered_card
        ):
            raise PlacementModelCardIdentityError(
                "Placement model-card identity no longer matches the authorized "
                f"catalog card for {command.model_card.model_id}. Refresh model "
                "truth and retry."
            )

    def _placement_card_is_ordered(
        self, command: PlaceInstance | CreateInstance
    ) -> bool:
        """Whether a placement's card is the one this master would place with."""
        if isinstance(command, PlaceInstance):
            ordered_card = self._ordered_placement_model_card(
                command.model_card.model_id
            )
            return ordered_card is not None and same_authorized_model_card(
                command.model_card, ordered_card
            )
        ordered_card = self._ordered_placement_model_card(
            command.instance.shard_assignments.model_id
        )
        if ordered_card is None:
            return False
        try:
            require_instance_model_card_identity(command.instance, ordered_card)
        except PlacementError:
            return False
        return True

    async def _reread_store_for_placement_card(
        self, command: PlaceInstance | CreateInstance
    ) -> None:
        """Read the model store again when a placement's card is not this node's.

        Every node places an alias the store holds with the store's card, and
        learns that card from a read that can be a minute old. The node that
        sent this placement read the store just before it did. When its card
        differs from this master's, the likely cause is that the store took a
        newer signed card and this master has not read it yet, so the master
        reads the store before the ordinary check decides. A card that still
        differs afterwards is refused as before.

        A matching card costs nothing here. The read is bounded, is skipped
        when one ran moments ago, and leaves the last answer in place when the
        store cannot be read.

        Args:
            command: The quick or exact placement about to be checked.
        """
        refresh = self.refresh_store_cards
        if refresh is None or self._placement_card_is_ordered(command):
            return
        now = time.monotonic()
        if (
            self._store_cards_reread_at is not None
            and now - self._store_cards_reread_at
            < STORE_CARD_REREAD_MIN_INTERVAL_SECONDS
        ):
            return
        self._store_cards_reread_at = now
        with anyio.move_on_after(STORE_CARD_REREAD_SECONDS):
            await refresh()

    def _require_ordered_create_instance_card(self, command: CreateInstance) -> None:
        """Require an exact placement to match master-ordered card truth.

        Args:
            command: Exact placement command containing embedded shard cards.

        Raises:
            PlacementModelCardIdentityError: If the card was removed or replaced
                before the command reached the master's serialized order.
        """
        model_id = command.instance.shard_assignments.model_id
        ordered_card = self._ordered_placement_model_card(model_id)
        if ordered_card is None:
            raise PlacementModelCardIdentityError(
                "Exact placement model-card identity is no longer present in "
                f"the authorized catalog for {model_id}. Refresh model truth "
                "and retry."
            )
        require_instance_model_card_identity(command.instance, ordered_card)

    def _record_freed_instance(self, instance: Instance) -> None:
        """Record a deleted instance's per-node footprint for the grace window.

        The default grace is zero, which makes this a no-credit bookkeeping path.
        A future nonzero grace should be tied to a signal that the local worker
        has actually released the model memory, not merely to InstanceDeleted.
        """
        assignments = instance.shard_assignments
        deadline = time.monotonic() + RECENTLY_FREED_MEMORY_GRACE_SECONDS
        for node_id, runner_id in assignments.node_to_runner.items():
            shard = assignments.runner_to_shard.get(runner_id)
            if shard is None:
                continue
            fraction = shard_fraction_of_model(shard)
            if fraction is None or fraction <= 0.0:
                continue
            footprint = estimate_shard_footprint(
                shard.model_card,
                fraction,
                resolved_backend=shard.resolved_backend,
                llama_server_settings=shard.llama_server_settings,
            )
            self._recently_freed_bytes.setdefault(node_id, []).append(
                (footprint.in_bytes, deadline)
            )

    def _freed_credit_by_node(self) -> dict[NodeId, int]:
        """Current non-expired freed-memory credit (bytes) per node, pruning the
        expired entries as a side effect (#314)."""
        now = time.monotonic()
        credit: dict[NodeId, int] = {}
        for node_id in list(self._recently_freed_bytes):
            live = [(b, d) for (b, d) in self._recently_freed_bytes[node_id] if d > now]
            if live:
                self._recently_freed_bytes[node_id] = live
                credit[node_id] = sum(b for (b, _) in live)
            else:
                del self._recently_freed_bytes[node_id]
        return credit

    async def _queue_control_event(self, event: Event) -> None:
        """Reserve placement and serial native work before the indexed echo returns."""
        if isinstance(event, InstanceCreated):
            self._pending_instance_reservations[event.instance.instance_id] = (
                event.instance
            )
        if (
            isinstance(event, TaskCreated)
            and isinstance(
                event.task, (AudioSeparationTask, MusicEditingTask, MusicGenerationTask)
            )
            and event.task.task_status in (TaskStatus.Pending, TaskStatus.Running)
        ):
            self._pending_native_audio_reservations[event.task_id] = event
        await self.event_sender.send(event)

    def _placement_reservations(
        self, instances: Mapping[InstanceId, Instance]
    ) -> dict[InstanceId, Instance]:
        """Overlay local committed creations on a real or hypothetical placement set."""
        reservations: dict[InstanceId, Instance] = dict(
            getattr(self, "_pending_instance_reservations", {})
        )
        steward_reserved: Mapping[str, Mapping[InstanceId, Instance]] = getattr(
            self, "_steward_reserved_placements", {}
        )
        for reservation in steward_reserved.values():
            reservations.update(reservation)
        reservations.update(instances)
        return reservations

    def _native_music_placement_commitments(
        self,
        command: PlaceInstance | CreateInstance,
        instances: Mapping[InstanceId, Instance],
    ) -> Mapping[InstanceId, Instance] | None:
        """Supply raw native admission with complete identities only when needed.

        Ordinary engine admission already uses reserved generic pool inputs.
        Native admission independently reads its raw actual probe, so it also
        needs this deduplicated pending/Steward/indexed map. Keeping that input
        native-specific preserves the existing other-engine placement contract.
        """
        cards = (
            (command.model_card,)
            if isinstance(command, PlaceInstance)
            else tuple(
                shard.model_card
                for shard in command.instance.shard_assignments.runner_to_shard.values()
            )
        )
        if not any(
            card.music is not None and card.music.native is not None for card in cards
        ):
            return None
        return self._placement_reservations(instances)

    def _unreflected_placements(
        self, placements: Mapping[InstanceId, Instance]
    ) -> frozenset[InstanceId]:
        """Placements whose load telemetry cannot have shown yet.

        A placement awaiting its indexed echo has no runners in state, and a
        replicated one is still loading until every runner reports loaded or
        beyond; memory telemetry reflects neither, so the reservation takes
        their footprints off the observed figure as well. A runner this
        master saw report loaded less than ``RESERVATION_SETTLE_SECONDS``
        ago is still unreflected, since memory telemetry is sampled on its
        own cadence; a runner loaded before this master watched has no
        transition on record and reads as reflected at once.
        """
        loaded = (RunnerLoaded, RunnerWarmingUp, RunnerReady, RunnerRunning)
        now = time.monotonic()
        unreflected: set[InstanceId] = set()
        for instance_id, instance in placements.items():
            runners = instance.shard_assignments.runner_to_shard
            if not all(
                isinstance(self.state.runners.get(runner_id), loaded)
                for runner_id in runners
            ):
                unreflected.add(instance_id)
                continue
            loaded_at = [
                self._runner_loaded_at[runner_id]
                for runner_id in runners
                if runner_id in self._runner_loaded_at
            ]
            if loaded_at and now - max(loaded_at) < RESERVATION_SETTLE_SECONDS:
                unreflected.add(instance_id)
        return frozenset(unreflected)

    def _served_context_default(self) -> int:
        """Fleet default served window for placements that name none.

        Read at placement time from the converged cluster config, so a change
        in Settings applies to the next placement without a restart; an
        unreadable config falls back to the built-in default rather than
        blocking placement.
        """
        try:
            return served_context_default(load_skulk_config())
        except Exception:
            return served_context_default(None)

    def _reserved_placement_inputs(
        self,
        node_memory: Mapping[NodeId, MemoryUsage],
        placements: Mapping[InstanceId, Instance],
        node_resources: Mapping[NodeId, NodeResources] | None = None,
    ) -> tuple[dict[NodeId, MemoryUsage], dict[NodeId, Memory]]:
        """Node memory and usable GPU memory net of what ``placements`` committed.

        The system-RAM counterpart of the VRAM reservation, applied first: a
        placement whose indexed echo has not returned, or whose load
        telemetry has not shown, is charged against its node so the next
        placement neither admits nor sizes a served window against memory
        that is spoken for. The GPU pool is then derived from the reserved
        memory, so a unified-memory APU's host-RAM share of the pool reflects
        the reservation too, and the discrete-VRAM reservation is applied on
        top as before.
        """
        resources = (
            self._telemetry_view.node_resources
            if node_resources is None
            else node_resources
        )
        unified_nodes = unified_memory_gpu_node_ids(
            self._telemetry_view.node_system,
            resources,
            node_memory=node_memory,
        )
        vram_membership = usable_vram_by_node(
            self._telemetry_view.node_system,
            resources,
            node_memory=node_memory,
        )
        gb10_nodes = gb10_node_ids(self._telemetry_view.node_system, node_memory)
        carve_first_nodes = carve_first_gpu_node_ids(
            self._telemetry_view.node_system,
            resources,
            node_memory=node_memory,
        )
        unreflected = self._unreflected_placements(placements)

        def reserved(*, gb10_pool_input: bool) -> dict[NodeId, MemoryUsage]:
            return reserve_system_ram_usage(
                node_memory,
                placements,
                vram_membership,
                unified_memory_gpu_nodes=unified_nodes,
                carve_first_nodes=carve_first_nodes,
                unreflected=unreflected,
                gb10_nodes=gb10_nodes,
                gb10_pool_input=gb10_pool_input,
                node_resources=resources,
                package_needs=self.state.engine_package_needs,
            )

        memory = reserved(gb10_pool_input=False)
        # A GB10's pool charges the OS headroom itself, so it is derived from
        # the figure that leaves the headroom out (see gb10_pool_input).
        pool_memory = reserved(gb10_pool_input=True) if gb10_nodes else memory
        vram = usable_vram_by_node(
            self._telemetry_view.node_system,
            resources,
            node_memory=pool_memory,
            current_instances=placements,
            package_needs=self.state.engine_package_needs,
        )
        return memory, vram

    def _placement_memory_inputs(
        self,
        current_instances: Mapping[InstanceId, Instance] | None = None,
        node_resources: Mapping[NodeId, NodeResources] | None = None,
    ) -> tuple[
        Mapping[NodeId, MemoryUsage],
        Mapping[NodeId, Memory],
    ]:
        """Build the node-memory and usable-GPU placement inputs.

        Expired recently-freed entries are pruned before building the inputs.
        With the default zero grace, no speculative credit is applied: live MLX
        teardown can lag InstanceDeleted, and using observed telemetry produces
        placements whose concrete shard allocations match the worker's local
        pre-load guard.

        If an operator later enables a nonzero grace, both ``ram_available`` and
        the derived usable-GPU map are built from the credited memory snapshot;
        ``ram_total`` is never credited, so context-ceiling math stays anchored
        to physical capacity.
        """
        placements = self._placement_reservations(
            self.state.instances if current_instances is None else current_instances
        )
        credit = self._freed_credit_by_node()
        base_memory = self._telemetry_view.node_memory
        if not credit:
            return self._reserved_placement_inputs(
                base_memory,
                placements,
                node_resources,
            )
        # Credit the freed bytes onto each node's ram_available, clamped to
        # ram_total so credited availability never exceeds capacity (telemetry
        # may already have partly caught up, or the footprint estimate may be
        # conservative).
        memory = {
            node_id: (
                usage.model_copy(
                    update={
                        "ram_available": Memory.from_bytes(
                            min(
                                usage.ram_total.in_bytes,
                                usage.ram_available.in_bytes + credit[node_id],
                            )
                        )
                    }
                )
                if node_id in credit
                else usage
            )
            for node_id, usage in base_memory.items()
        }
        # Derive VRAM from the credited memory rather than crediting the VRAM
        # figure directly: usable_vram_by_node applies its own working-set /
        # GTT ceiling, so the credited VRAM is naturally capped and can never
        # exceed the ceiling or total VRAM.
        return self._reserved_placement_inputs(
            memory,
            placements,
            node_resources,
        )

    def _place_for_steward_action(
        self,
        command: PlaceInstance,
        current_instances: Mapping[InstanceId, Instance],
        *,
        stamped_exclusions: set[NodeId] | None = None,
    ) -> dict[InstanceId, Instance]:
        """Compute one approved steward placement using authoritative inputs.

        Args:
            command: The placement to compute; its exclusions bound the search.
            current_instances: Instance map to place against.
            stamped_exclusions: The operator's exclusions to record on the new
                instance when the search excludes more than they did; None
                records the command's own exclusions.
        """
        self._require_ordered_place_instance_card(command)
        credited_memory, credited_vram = self._placement_memory_inputs(
            current_instances
        )
        return place_instance(
            command,
            self.state.topology,
            current_instances,
            credited_memory,
            self.state.node_network,
            download_status=self._effective_downloads(),
            excluded_nodes=set(command.excluded_nodes),
            stamped_exclusions=stamped_exclusions,
            node_install_ids=self._node_install_ids(),
            node_resources=self._telemetry_view.node_resources,
            node_vram=credited_vram,
            unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
                self._telemetry_view.node_system,
                self._telemetry_view.node_resources,
                node_memory=credited_memory,
            ),
            approved_remote_code_identities=self._model_trust_approvals,
            model_engine_orders=self._model_engine_orders,
            model_engine_options=getattr(self, "_model_engine_options", {}),
            engine_package_pins=self._effective_engine_package_pins(),
            served_context_default=self._served_context_default(),
            native_music_commitments=self._native_music_placement_commitments(
                command, current_instances
            ),
            package_needs=self.state.engine_package_needs,
            shared_gpu_memory=self._shared_gpu_memory_for_placement(
                credited_memory,
                credited_vram,
                current_instances,
                self._telemetry_view.node_resources,
            ),
        )

    async def _execute_approved_steward_action(
        self, proposal: StewardActionProposal
    ) -> tuple[list[Event], CommandId, Literal["approved", "dispatched"]]:
        """Execute one approved basic action through existing typed machinery.

        This method owns no free-form effects. It translates the proposal's
        validated action union into the same placement, deletion, and download
        commands used by ordinary operator endpoints.
        """
        action = proposal.action
        if isinstance(action, StewardPlaceModelAction):
            # Name a changed card the way the pending check would, before the
            # placer's generic card-identity refusal can.
            card_staleness = placement_card_staleness(
                action,
                ordered_card=self._ordered_placement_model_card(
                    action.model_card.model_id
                ),
            )
            if card_staleness is not None:
                raise ValueError(card_staleness)
            command = PlaceInstance(
                model_card=action.model_card,
                sharding=action.sharding,
                instance_meta=action.instance_meta,
                min_nodes=action.min_nodes,
                excluded_nodes=list(action.excluded_nodes),
            )
            ordered_instances = dict(self.state.instances)
            for reservation in self._steward_reserved_placements.values():
                ordered_instances.update(reservation)
            placement = self._place_for_steward_action(command, ordered_instances)
            self._steward_reserved_placements[proposal.proposal_id] = {
                instance_id: instance
                for instance_id, instance in placement.items()
                if instance_id not in ordered_instances
            }
            self._steward_dispatched_effect_issued.add(proposal.proposal_id)
            return (
                list(
                    get_transition_events(
                        ordered_instances, placement, self.state.tasks
                    )
                ),
                command.command_id,
                "dispatched",
            )

        if isinstance(action, StewardCancelDownloadAction):
            download_staleness = download_target_staleness(
                action, downloads=self._effective_downloads()
            )
            if download_staleness is not None:
                raise ValueError(download_staleness)
            command = CancelDownload(
                target_node_id=action.node_id,
                model_id=action.model_id,
                attempt_id=action.attempt_id,
            )
            return [], command.command_id, "approved"

        lifecycle_staleness = lifecycle_target_staleness(
            proposal,
            action,
            instances=self.state.instances,
            node_names=self._steward_node_names(),
            other_proposals=self._ordered_steward_proposals.values(),
            ordered_card=self._ordered_placement_model_card,
        )
        if lifecycle_staleness is not None:
            raise ValueError(lifecycle_staleness)

        delete_command = DeleteInstance(instance_id=action.instance.instance_id)
        if isinstance(action, StewardStopInstanceAction):
            return [], delete_command.command_id, "dispatched"

        assert isinstance(action, StewardRestartInstanceAction)
        replacement_command = replacement_command_for_download_failed_instance(
            action.instance, frozenset()
        )
        self._require_ordered_place_instance_card(replacement_command)
        return [], delete_command.command_id, "approved"

    def _prune_ordered_steward_action_proposals(self) -> None:
        """Bound local proposals without dropping actionable recovery work."""
        active_restart_ids = {
            proposal.proposal_id
            for proposal in self._ordered_steward_proposals.values()
            if proposal.status in {"approved", "dispatched"}
            and isinstance(proposal.action, StewardRestartInstanceAction)
        }
        self._steward_restart_teardown_issued.intersection_update(active_restart_ids)
        dispatched_ids = {
            proposal.proposal_id
            for proposal in self._ordered_steward_proposals.values()
            if proposal.status == "dispatched"
        }
        self._steward_dispatched_effect_issued.intersection_update(dispatched_ids)
        self._steward_reserved_placements = {
            proposal_id: reservation
            for proposal_id, reservation in self._steward_reserved_placements.items()
            if proposal_id in dispatched_ids
        }
        excess = len(self._ordered_steward_proposals) - 128
        if excess <= 0:
            return
        terminal = sorted(
            (
                proposal
                for proposal in self._ordered_steward_proposals.values()
                if steward_action_proposal_is_prunable(
                    proposal, datetime.now(tz=timezone.utc)
                )
            ),
            key=lambda proposal: proposal.created_at,
        )
        for proposal in terminal[:excess]:
            self._ordered_steward_proposals.pop(proposal.proposal_id, None)

    def _expire_steward_action_proposals(
        self, now: datetime
    ) -> list[StewardActionProposalChanged]:
        """Order terminal expiry for pending proposals whose deadline passed."""
        changes: list[StewardActionProposalChanged] = []
        for proposal_id, proposal in tuple(self._ordered_steward_proposals.items()):
            if proposal.status != "pending" or proposal.expires_at > now:
                continue
            expired = proposal.model_copy(
                update={
                    "status": "expired",
                    "decided_at": now,
                    "decided_by": "fabric_expiry",
                    "outcome": "The proposal expired without an operator decision.",
                }
            )
            self._ordered_steward_proposals[proposal_id] = expired
            changes.append(StewardActionProposalChanged(proposal=expired))
        self._prune_ordered_steward_action_proposals()
        return changes

    def _restart_recovery_events(
        self,
        now: datetime,
        *,
        topology_settled: bool,
        connected_node_ids: set[NodeId],
        dying_instance_ids: AbstractSet[InstanceId] = frozenset(),
    ) -> list[Event]:
        """Bring a cold-started cluster back from its record, then close recovery.

        Restore waits for the post-election settling window, so the planner
        sees node information and every returning machine. A cold start that
        has seen several nodes also waits for the record chosen across them.
        It then requests each recorded placement once; completion follows only
        after every placement was requested or reported as unable to come
        back, so no node overwrites its record while placements are still owed.

        Args:
            now: UTC time of this planning pass.
            topology_settled: Whether the settling window has passed.
            connected_node_ids: Nodes in the current topology.
            dying_instance_ids: Instances this pass's dead-node cleanup will
                delete. A master promoted mid-restore must not count one as
                already restored: it would be gone moments later, and the
                model with it.

        Returns:
            Placement, failure, and completion events to order, in order.
        """
        if (
            not self.state.restart_recovery_pending
            or self._restart_recovery_completion_queued
        ):
            return []
        # Both guards apply whatever this node's own record holds: a winner
        # with an empty or missing record must not release peers whose
        # records still carry placements.
        self._latch_restart_recovery_span(connected_node_ids)
        if not topology_settled:
            return []
        if self._restart_recovery_spans_nodes and not self._restart_recovery_chosen:
            # _choose_restart_recovery_record is still waiting for adverts,
            # a fetch, or the recorded machines.
            return []
        events: list[Event] = []
        if not self._restart_recovery_reconciled:
            self._restart_recovery_reconciled = True
            if not self._restart_recovery_restores_placements:
                if self._restart_recovery_remaining:
                    logger.info(
                        "Restart recovery: bringing models back after a restart "
                        f"is turned off in Settings; leaving "
                        f"{len(self._restart_recovery_remaining)} placement(s) unrequested"
                    )
                self._restart_recovery_remaining = []
            self._reconcile_restart_recovery_instances(dying_instance_ids)
            events.extend(
                self._announce_restart_recovery_plan(self._restart_recovery_remaining)
            )
        # Library preparation may keep an intent pending after the initial
        # reconciliation. Credit mounts accepted in that interval before the
        # planner creates another copy, including creations not yet replicated.
        self._reconcile_restart_recovery_instances(dying_instance_ids)
        if self._restart_recovery_remaining:
            events.extend(self._restore_recorded_placements(now, connected_node_ids))
            if self._restart_recovery_remaining:
                # The planner still lacks node information; retry next pass.
                return events
        self._restart_recovery_completion_queued = True
        record = self._restart_recovery_record
        logger.info(
            "Restart recovery complete: requested "
            f"{self._restart_recovery_restored} placement(s), carried "
            f"{len(record.steward_proposals) if record is not None else 0} "
            "steward proposal(s)"
        )
        events.append(
            RestartRecoveryCompleted(
                restored_placements=self._restart_recovery_restored,
                restored_proposals=(
                    len(record.steward_proposals) if record is not None else 0
                ),
            )
        )
        return events

    def _announce_restart_recovery_plan(
        self, intents: Sequence[PlacementIntent]
    ) -> list[Event]:
        """Order what the restore is bringing back, when it changed.

        Replicating the plan itself, not only its size, lets a master promoted
        in the middle of the restore finish it even when the node whose record
        was chosen is gone.

        Returns:
            One ``RestartRecoveryStarted`` when the plan differs from the last
            one announced (or seeded), otherwise nothing.
        """
        plan = tuple(intents)
        if (
            len(plan) == self._restart_recovery_announced
            and plan == self._restart_recovery_announced_intents
        ):
            return []
        self._restart_recovery_announced = len(plan)
        self._restart_recovery_announced_intents = plan
        return [RestartRecoveryStarted(placements=len(plan), intents=plan)]

    def _latch_restart_recovery_span(self, connected_node_ids: set[NodeId]) -> None:
        """Remember that a recovering session has seen more than one node.

        Latched at any point, even inside the settling window: a peer that
        drops out later still made this a multi-node restart, so restore must
        choose the freshest record across nodes rather than use its own. Each
        peer is remembered too, with its install ID once known, so the choice
        can wait for one that left and may hold a fresher record.
        """
        if len(connected_node_ids) > 1:
            self._restart_recovery_spans_nodes = True
        identities = self._telemetry_view.node_identities
        for peer in connected_node_ids - {self.node_id}:
            identity = identities.get(peer)
            install_id = identity.node_install_id if identity is not None else None
            if install_id is not None or peer not in self._restart_recovery_observed:
                self._restart_recovery_observed[peer] = install_id

    def _finish_restored_intent(self) -> None:
        """Retire the current intent; the next one gets its own deadline."""
        self._restart_recovery_remaining.pop(0)
        self._restart_recovery_info_deadline = None

    async def _choose_restart_recovery_record(
        self,
        now: datetime,
        *,
        topology_settled: bool,
        connected_node_ids: set[NodeId],
    ) -> list[Event]:
        """Choose which node's record a multi-node cold start restores from.

        Every node keeps a record; the one most recently confirmed current
        wins, so a node that was offline for days cannot restore an old
        layout. After the settling window this waits (up to two minutes) for
        every connected peer's advert and for the chosen record's machines to
        rejoin, fetching a peer's record over its API when it is the freshest.
        A peer whose record cannot be fetched is skipped for the next freshest.

        Returns:
            Proposal-history events carried from the chosen record when it is
            not this node's own.
        """
        self._latch_restart_recovery_span(connected_node_ids)
        if (
            not self.state.restart_recovery_pending
            or self._restart_recovery_completion_queued
            or self._restart_recovery_chosen
            or not self._restart_recovery_spans_nodes
            or not topology_settled
        ):
            return []
        if self._restart_recovery_settled_at is None:
            self._restart_recovery_settled_at = now
        waited_out = now >= self._restart_recovery_settled_at + timedelta(
            seconds=HOST_WAIT_AFTER_SETTLE_SECONDS
        )
        adverts = self._telemetry_view.node_restart_recovery
        own = self._restart_recovery_record

        def still_waiting() -> bool:
            return not waited_out and bool(
                awaited_peers(
                    self._restart_recovery_observed,
                    adverts,
                    own=own,
                    local_node=self.node_id,
                    connected_node_ids=connected_node_ids,
                    unfetchable=self._restart_recovery_unfetchable,
                    live_install_ids=live_nodes_by_install_id(
                        self._telemetry_view, connected_node_ids
                    ),
                )
            )

        if still_waiting():
            return []
        chosen: ClusterIntentRecord | None = None
        source_label = "no node"
        for source in record_sources(
            own,
            adverts,
            local_node=self.node_id,
            connected_node_ids=connected_node_ids,
            unfetchable=self._restart_recovery_unfetchable,
        ):
            if source.node_id is None:
                chosen, source_label = own, "this node"
                break
            cached = self._restart_recovery_fetched
            if cached is not None and cached[:2] == (source.node_id, source.written_at):
                chosen, source_label = cached[2], f"node {source.node_id}"
                break
            assert source.advert is not None
            fetched = await self._restart_recovery_fetcher(
                source.node_id,
                source.advert,
                self.state.node_network.get(source.node_id),
            )
            if fetched is None:
                logger.warning(
                    f"Restart recovery: could not fetch node {source.node_id}'s "
                    "record; trying the next freshest"
                )
                self._restart_recovery_unfetchable.add(source.node_id)
                # Losing that source may make a departed peer's record the
                # best one left, worth waiting for before settling for less.
                if still_waiting():
                    return []
                continue
            self._restart_recovery_fetched = (
                source.node_id,
                source.written_at,
                fetched,
            )
            chosen, source_label = fetched, f"node {source.node_id}"
            break
        if chosen is not None and not waited_out:
            hosts = {
                install_id
                for placement in chosen.placements
                for install_id in placement.host_install_ids
            }
            live = live_nodes_by_install_id(self._telemetry_view, connected_node_ids)
            if not hosts <= set(live):
                return []
        events: list[Event] = []
        if chosen is not None and chosen is not own:
            events.extend(self._carry_restored_proposals(chosen, now))
        events.extend(
            self._announce_restart_recovery_plan(
                chosen.placements
                if chosen is not None and self._restart_recovery_restores_placements
                else ()
            )
        )
        self._restart_recovery_record = chosen
        self._restart_recovery_remaining = (
            list(chosen.placements) if chosen is not None else []
        )
        self._restart_recovery_chosen = True
        logger.info(
            f"Restart recovery: restoring from {source_label}'s record"
            + (
                f" (current as of {chosen.stamp.written_at.isoformat()}, "
                f"{len(chosen.placements)} placement(s))"
                if chosen is not None
                else ""
            )
        )
        return events

    def _carry_restored_proposals(
        self, record: ClusterIntentRecord, now: datetime
    ) -> list[Event]:
        """Adopt a fresher record's proposal history, all of it terminal."""
        events: list[Event] = []
        for proposal_id, proposal in restored_steward_proposals(
            record, now=now
        ).items():
            if self._ordered_steward_proposals.get(proposal_id) == proposal:
                continue
            self._ordered_steward_proposals[proposal_id] = proposal
            events.append(StewardActionProposalChanged(proposal=proposal))
        if events:
            self._prune_ordered_steward_action_proposals()
        return events

    def _reconcile_restart_recovery_instances(
        self, dying_instance_ids: AbstractSet[InstanceId]
    ) -> None:
        """Credit each surviving accepted placement at most once during restore.

        Rechecking only the remaining intents against all live instances would
        credit earlier restorations twice and lose intentional model copies.
        Include ordered reservations so replication delay cannot duplicate an
        operator mount; dead-node cleanup must never satisfy a missing model.
        """
        current = dict(self.state.instances)
        current.update(self._pending_instance_reservations)
        for reservation in self._steward_reserved_placements.values():
            current.update(reservation)
        new_instances = {
            identifier: instance
            for identifier, instance in current.items()
            if identifier not in dying_instance_ids
            and identifier not in self._restart_recovery_accounted_instances
        }
        previous_first = (
            self._restart_recovery_remaining[0]
            if self._restart_recovery_remaining
            else None
        )
        self._restart_recovery_remaining = unrestored_intents(
            self._restart_recovery_remaining, new_instances
        )
        if (
            not self._restart_recovery_remaining
            or self._restart_recovery_remaining[0] is not previous_first
        ):
            # Filtering preserves the original intent objects. Identity also
            # distinguishes two intentionally identical recorded model copies.
            self._restart_recovery_info_deadline = None
        self._restart_recovery_accounted_instances.update(new_instances)

    def _restore_recorded_placements(
        self, now: datetime, connected_node_ids: set[NodeId]
    ) -> list[Event]:
        """Request each remaining recorded placement through the planner.

        Placements are threaded through one instance map so each sees the
        capacity the previous ones claimed before their creations echo. A
        placement prefers the machines it ran on and falls back to the
        planner's choice; one that cannot be placed is recorded once, and
        restore never stops anything to make room.
        """
        events: list[Event] = []
        current: dict[InstanceId, Instance] = dict(self.state.instances)
        current.update(self._pending_instance_reservations)
        for reservation in self._steward_reserved_placements.values():
            current.update(reservation)
        live = live_nodes_by_install_id(self._telemetry_view, connected_node_ids)
        while self._restart_recovery_remaining:
            intent = self._restart_recovery_remaining[0]
            card = self._ordered_placement_model_card(intent.model_id)
            if card is None:
                events.append(
                    restore_failure_event(
                        intent, "it is no longer in the model catalog.", now=now
                    )
                )
                self._finish_restored_intent()
                continue
            preferred, excluded = intent_nodes(intent, live)
            command = PlaceInstance(
                model_card=card,
                sharding=intent.sharding,
                require_sovereign_copy=intent.require_sovereign_copy,
                instance_meta=intent.instance_meta,
                min_nodes=intent.min_nodes,
                excluded_nodes=sorted(excluded),
                # Keep every stable exclusion, including connected machines:
                # a fresh recorder cannot recover an old peer's install ID
                # after that machine rejoins under a new session identity.
                excluded_install_ids=sorted(intent.excluded_install_ids),
                requested_context_tokens=intent.requested_context_tokens,
            )
            try:
                placement = self._place_restored_intent(
                    command, current, preferred, connected_node_ids
                )
            except PlacementInfoPendingError as error:
                if self._restart_recovery_info_deadline is None:
                    self._restart_recovery_info_deadline = now + timedelta(
                        seconds=INFO_WAIT_AFTER_SETTLE_SECONDS
                    )
                if now < self._restart_recovery_info_deadline:
                    return events
                events.append(
                    restore_failure_event(
                        intent,
                        f"node information did not arrive in time ({error}).",
                        now=now,
                    )
                )
                self._finish_restored_intent()
                continue
            except PlacementError as error:
                events.append(restore_failure_event(intent, str(error), now=now))
                self._finish_restored_intent()
                continue
            events.extend(get_transition_events(current, placement, self.state.tasks))
            self._restart_recovery_accounted_instances.update(
                identifier for identifier in placement if identifier not in current
            )
            current = dict(placement)
            self._restart_recovery_restored += 1
            self._finish_restored_intent()
        return events

    def _place_restored_intent(
        self,
        command: PlaceInstance,
        current: Mapping[InstanceId, Instance],
        preferred: frozenset[NodeId],
        connected_node_ids: set[NodeId],
    ) -> dict[InstanceId, Instance]:
        """Place a restored intent on its old machines, else where it fits.

        The planner has no "prefer these nodes" input, so the first attempt
        excludes every other connected node. Only the operator's own
        exclusions are recorded on the instance: the narrowing is how restore
        steers, not something anyone asked for, and recording it would keep
        repairs and later restores off every other machine for good. If the
        old machines cannot take it now, the second attempt lets the planner
        choose, honoring only the operator's exclusions.
        """
        others = connected_node_ids - preferred
        if preferred and others and len(preferred) >= command.min_nodes:
            narrowed = command.model_copy(
                update={"excluded_nodes": sorted({*command.excluded_nodes, *others})}
            )
            try:
                # The steward helper is the generic "place against this
                # instance map with authoritative inputs" path.
                return self._place_for_steward_action(
                    narrowed,
                    current,
                    stamped_exclusions=set(command.excluded_nodes),
                )
            except PlacementInfoPendingError:
                raise
            except PlacementError as error:
                # Said once per model, so an operator who finds it on another
                # machine after the restart can see why.
                logger.info(
                    f"Restart recovery: {command.model_card.model_id} does not fit on "
                    f"the machines it ran on now ({error}); letting the planner choose"
                )
        return self._place_for_steward_action(command, current)

    def _departed_placement_events(
        self,
        now: datetime,
        *,
        connected_node_ids: set[NodeId],
        timed_out_node_ids: AbstractSet[NodeId],
        dying_instance_ids: AbstractSet[InstanceId],
    ) -> list[Event]:
        """Keep placements whose machine went away, and place them on its return.

        Restart recovery brings models back after the whole cluster starts
        cold. When only one machine restarts, the cluster keeps running, the
        master tears that machine's placements down at the liveness timeout,
        and the machine joins again under a new node ID. This pass connects
        the two: it keeps each ordinary placement this pass tears down for
        node loss, and once every machine the placement ran on is connected
        again it places the model on those machines.

        A placement is placed again once. It is dropped without a placement
        when its machines are not back within ``DEPARTURE_GRACE``, or as soon
        as the model runs more times than when it was torn down (someone
        placed it again, even if they stop that copy later). One that cannot be placed on its machines is tried again
        while the returned machine settles, then reported once as a failure.
        The model is never moved to another machine and nothing is stopped
        to make room. The steward is left to its own placement rule.

        Args:
            now: UTC time of this planning pass.
            connected_node_ids: Nodes in the current topology.
            timed_out_node_ids: Nodes this pass is timing out.
            dying_instance_ids: Instances this pass tears down for node loss.

        Returns:
            Placement and failure events, then one
            ``DepartedPlacementsChanged`` when the waiting list changed.
        """
        if not self._returns_departed_placements:
            if not self._departed_placements:
                return []
            # A carried list nobody will act on must not sit in State.
            self._departed_placements = ()
            return [DepartedPlacementsChanged(departed=())]
        if self.state.restart_recovery_pending:
            # A cold-start restore is bringing the record back; it does its
            # own accounting of what is running.
            return []
        before = self._departed_placements
        events: list[Event] = []
        current: dict[InstanceId, Instance] = dict(self.state.instances)
        current.update(self._pending_instance_reservations)
        for reservation in self._steward_reserved_placements.values():
            current.update(reservation)
        surviving = {
            instance_id: instance
            for instance_id, instance in current.items()
            if instance_id not in dying_instance_ids
        }
        waiting_ids = {entry.instance_id for entry in before}
        torn_down = [
            instance
            for instance_id, instance in self.state.instances.items()
            if instance_id in dying_instance_ids
            and instance_id not in waiting_ids
            and instance_id not in self._departures_noted
        ]
        self._departures_noted = {
            instance_id
            for instance_id in self._departures_noted
            if instance_id in self.state.instances
        } | {instance.instance_id for instance in torn_down}
        new_departures = departures_of(
            torn_down,
            install_ids=self._node_install_ids(),
            surviving_copies=running_copies(surviving),
            now=now,
        )
        for entry in new_departures:
            logger.warning(
                f"{entry.intent.model_id} is torn down because its machine went "
                "away; it will be placed there again if the machine returns "
                f"within {DEPARTURE_GRACE.total_seconds() / 60:.0f} minutes"
            )
        waiting = list(add_departures(before, new_departures))
        live_nodes = connected_node_ids - timed_out_node_ids
        live = live_nodes_by_install_id(self._telemetry_view, live_nodes)
        kept: list[DepartedPlacement] = []
        while waiting:
            entry = waiting.pop(0)
            intent = entry.intent
            if entry.instance_id in self.state.instances:
                # Its teardown has not been applied yet.
                kept.append(entry)
                continue
            if running_copies(surviving)[copy_key(intent)] > entry.other_copies:
                # Checked while the machine is still away too: a copy someone
                # placed and then stopped must not bring the model back later.
                logger.info(
                    f"{intent.model_id} is not placed again when its machine "
                    "returns: it is already running again"
                )
                # That copy stands in for this entry only: the other entries
                # of the model count it as running from now on.
                kept = with_one_more_copy(kept, copy_key(intent))
                waiting = with_one_more_copy(waiting, copy_key(intent))
                continue
            back = hosts_back(intent, live) is not None
            seen_back = entry.instance_id in self._departure_returned_at
            if not (back and seen_back) and (
                now - entry.departed_at >= DEPARTURE_GRACE
            ):
                # The wait ends at the grace for a machine that is away, and
                # for one first seen back only after it.
                self._departure_returned_at.pop(entry.instance_id, None)
                logger.info(
                    f"{intent.model_id} is not placed again: its machine "
                    "did not return in time"
                )
                continue
            if not back:
                self._departure_returned_at.pop(entry.instance_id, None)
                kept.append(entry)
                continue
            returned_at = self._departure_returned_at.setdefault(entry.instance_id, now)
            card = self._ordered_placement_model_card(intent.model_id)
            if card is None:
                events.append(
                    return_failure_event(
                        intent, "it is no longer in the model catalog.", now=now
                    )
                )
                continue
            preferred, excluded = intent_nodes(intent, live)
            command = PlaceInstance(
                model_card=card,
                sharding=intent.sharding,
                require_sovereign_copy=intent.require_sovereign_copy,
                instance_meta=intent.instance_meta,
                min_nodes=intent.min_nodes,
                # Only the machines it ran on are searched: every other node
                # in the topology is left out, a node being timed out too,
                # which stays in the topology until its timeout is applied.
                # The instance records only the exclusions a person made.
                excluded_nodes=sorted({*excluded, *(connected_node_ids - preferred)}),
                excluded_install_ids=sorted(intent.excluded_install_ids),
                requested_context_tokens=intent.requested_context_tokens,
                engine_order=list(entry.engine_order) or None,
            )
            try:
                placement = self._place_for_steward_action(
                    command, surviving, stamped_exclusions=set(excluded)
                )
            except PlacementInfoPendingError as error:
                if now < returned_at + timedelta(seconds=RETURN_INFO_WAIT_SECONDS):
                    kept.append(entry)
                    continue
                events.append(
                    return_failure_event(
                        intent,
                        f"node information did not arrive in time ({error}).",
                        now=now,
                    )
                )
                continue
            except PlacementError as error:
                if now < returned_at + timedelta(seconds=RETURN_SETTLE_SECONDS):
                    kept.append(entry)
                    continue
                events.append(return_failure_event(intent, str(error), now=now))
                continue
            logger.warning(
                f"Placing {intent.model_id} again: the machine it ran on is back"
            )
            events.extend(get_transition_events(surviving, placement, self.state.tasks))
            surviving = dict(placement)
            kept = with_one_more_copy(kept, copy_key(intent))
            waiting = with_one_more_copy(waiting, copy_key(intent))
        self._departed_placements = tuple(kept)
        kept_ids = {entry.instance_id for entry in kept}
        self._departure_returned_at = {
            instance_id: seen
            for instance_id, seen in self._departure_returned_at.items()
            if instance_id in kept_ids
        }
        if self._departed_placements != before:
            events.append(DepartedPlacementsChanged(departed=self._departed_placements))
        return events

    def _node_install_ids(self) -> dict[NodeId, UUID]:
        """Map live node IDs to their machines' stable install IDs, where known.

        Placement uses it to honor exclusions recorded by install ID for
        machines that were absent when they were excluded.
        """
        return {
            node_id: identity.node_install_id
            for node_id, identity in self._telemetry_view.node_identities.items()
            if identity.node_install_id is not None
        }

    def _steward_node_names(self) -> dict[NodeId, str]:
        """Return friendly node names for operator-readable steward reasons."""
        return {
            node_id: identity.friendly_name
            for node_id, identity in self._telemetry_view.node_identities.items()
        }

    def _mark_stale_steward_action_proposals(
        self, now: datetime
    ) -> list[StewardActionProposalChanged]:
        """Order out-of-date status for pending proposals whose target changed.

        Approval already refuses a proposal whose reviewed target moved on;
        checking while it waits means the operator sees that, with the reason,
        before spending attention on it. The checks are the approval checks,
        so a proposal never reads as current here and stale on approval for a
        reason this pass could have seen, with one exception: a download
        attempt that is merely not seen is not marked here, because a master
        change clears live download telemetry until the nodes report again.
        Approval still refuses it. Expired proposals are left to the expiry
        pass so each terminal status keeps one meaning.
        """
        pending = [
            (proposal_id, proposal)
            for proposal_id, proposal in self._ordered_steward_proposals.items()
            if proposal.status == "pending" and proposal.expires_at > now
        ]
        if not pending:
            return []
        changes: list[StewardActionProposalChanged] = []
        node_names = self._steward_node_names()
        effective_downloads = self._effective_downloads()
        for proposal_id, proposal in pending:
            reason = steward_proposal_staleness(
                proposal,
                instances=self.state.instances,
                downloads=effective_downloads,
                node_names=node_names,
                ordered_card=self._ordered_placement_model_card,
                other_proposals=self._ordered_steward_proposals.values(),
                absence_is_evidence=False,
            )
            if reason is None:
                continue
            stale = proposal.model_copy(
                update={
                    "status": "stale",
                    "decided_at": now,
                    "decided_by": "fabric_staleness",
                    "outcome": reason[:1024],
                }
            )
            self._ordered_steward_proposals[proposal_id] = stale
            changes.append(StewardActionProposalChanged(proposal=stale))
        if changes:
            self._prune_ordered_steward_action_proposals()
        return changes

    async def _resume_approved_steward_restarts(self, now: datetime) -> None:
        """Place approved restarts only after teardown and capacity converge."""
        for proposal_id, proposal in tuple(self._ordered_steward_proposals.items()):
            action = proposal.action
            if proposal.status != "approved" or not isinstance(
                action, StewardRestartInstanceAction
            ):
                continue
            replicated_proposal = self.state.steward_action_proposals.get(proposal_id)
            if replicated_proposal is None or replicated_proposal.status != "approved":
                continue
            decided_at = proposal.decided_at
            if decided_at is None:
                failed = proposal.model_copy(
                    update={
                        "status": "failed",
                        "outcome": "Approved restart is missing its decision time.",
                    }
                )
            elif os.getenv("SKULK_FABRIC_CAPABILITIES_DISABLE") == "1":
                failed = proposal.model_copy(
                    update={
                        "status": "failed",
                        "outcome": "Fabric actions are disabled by the global kill switch.",
                    }
                )
            elif now > decided_at + timedelta(minutes=5):
                failed = proposal.model_copy(
                    update={
                        "status": "failed",
                        "outcome": (
                            "Restart capacity did not become available within five minutes."
                        ),
                    }
                )
            elif action.instance.instance_id in self.state.instances:
                current_instance = self.state.instances[action.instance.instance_id]
                if current_instance.system_role is not None:
                    failed = proposal.model_copy(
                        update={
                            "status": "failed",
                            "outcome": (
                                "System placements cannot be changed by steward actions."
                            ),
                        }
                    )
                elif current_instance != action.instance:
                    drift = describe_instance_drift(
                        action.instance,
                        current_instance,
                        node_names=self._steward_node_names(),
                    )
                    failed = proposal.model_copy(
                        update={
                            "status": "failed",
                            "outcome": (
                                "The approved restart was not carried out. "
                                f"{drift or 'The instance changed after approval.'}"
                            )[:1024],
                        }
                    )
                elif proposal_id in self._steward_restart_teardown_issued:
                    continue
                else:
                    replacement_command = (
                        replacement_command_for_download_failed_instance(
                            action.instance, frozenset()
                        )
                    )
                    try:
                        self._require_ordered_place_instance_card(replacement_command)
                    except PlacementModelCardIdentityError as error:
                        failed = proposal.model_copy(
                            update={
                                "status": "failed",
                                "outcome": str(error)[:1024],
                            }
                        )
                        self._ordered_steward_proposals[proposal_id] = failed
                        await self._queue_control_event(
                            StewardActionProposalChanged(proposal=failed)
                        )
                        continue
                    # A promoted master can inherit the durable approval before
                    # inheriting its predecessor's deletion. Reissue the exact
                    # teardown once; its instance identity makes this safe and
                    # preserves forward progress across that failover window.
                    self._record_freed_instance(current_instance)
                    delete_command = DeleteInstance(
                        instance_id=current_instance.instance_id
                    )
                    after_delete = delete_instance(delete_command, self.state.instances)
                    self._steward_restart_teardown_issued.add(proposal_id)
                    for cancel_command in cancel_unnecessary_downloads(
                        after_delete, self._effective_downloads()
                    ):
                        await self.download_command_sender.send(
                            ForwarderDownloadCommand(
                                origin=self._system_id, command=cancel_command
                            )
                        )
                    for event in get_transition_events(
                        self.state.instances, after_delete, self.state.tasks
                    ):
                        await self._queue_control_event(event)
                    continue
            else:
                replace_command = replacement_command_for_download_failed_instance(
                    action.instance, frozenset()
                )
                try:
                    self._require_ordered_place_instance_card(replace_command)
                    ordered_instances = dict(self.state.instances)
                    for reservation in self._steward_reserved_placements.values():
                        ordered_instances.update(reservation)
                    replacement = self._place_for_steward_action(
                        replace_command, ordered_instances
                    )
                    self._steward_reserved_placements[proposal_id] = {
                        instance_id: instance
                        for instance_id, instance in replacement.items()
                        if instance_id not in ordered_instances
                    }
                except PlacementModelCardIdentityError as error:
                    failed = proposal.model_copy(
                        update={
                            "status": "failed",
                            "outcome": str(error)[:1024],
                        }
                    )
                    self._ordered_steward_proposals[proposal_id] = failed
                    await self._queue_control_event(
                        StewardActionProposalChanged(proposal=failed)
                    )
                    continue
                except PlacementError:
                    # Teardown and memory telemetry converge independently. A
                    # normal large model is temporarily unplaceable until the
                    # old runner releases its allocation.
                    continue
                except ValueError as error:
                    failed = proposal.model_copy(
                        update={
                            "status": "failed",
                            "outcome": str(error)[:1024],
                        }
                    )
                    self._ordered_steward_proposals[proposal_id] = failed
                    await self._queue_control_event(
                        StewardActionProposalChanged(proposal=failed)
                    )
                    continue
                for cancel_command in cancel_unnecessary_downloads(
                    replacement, self._effective_downloads()
                ):
                    await self.download_command_sender.send(
                        ForwarderDownloadCommand(
                            origin=self._system_id, command=cancel_command
                        )
                    )
                dispatched = proposal.model_copy(
                    update={
                        "status": "dispatched",
                        "dispatched_at": now,
                        "command_id": replace_command.command_id,
                        "outcome": (
                            "Restart replacement was dispatched after teardown "
                            "capacity became available."
                        ),
                    }
                )
                self._ordered_steward_proposals[proposal_id] = dispatched
                self._steward_restart_teardown_issued.discard(proposal_id)
                self._steward_dispatched_effect_issued.add(proposal_id)
                await self._queue_control_event(
                    StewardActionProposalChanged(proposal=dispatched)
                )
                for event in get_transition_events(
                    ordered_instances, replacement, self.state.tasks
                ):
                    await self._queue_control_event(event)
                continue
            self._ordered_steward_proposals[proposal_id] = failed
            self._steward_restart_teardown_issued.discard(proposal_id)
            await self._queue_control_event(
                StewardActionProposalChanged(proposal=failed)
            )
        self._prune_ordered_steward_action_proposals()

    async def _reconcile_dispatched_steward_actions(self, now: datetime) -> None:
        """Reissue an unreflected dispatched action once after master failover."""
        for proposal_id, reservation in tuple(
            self._steward_reserved_placements.items()
        ):
            if all(instance_id in self.state.instances for instance_id in reservation):
                self._steward_reserved_placements.pop(proposal_id, None)
        for proposal_id, proposal in tuple(self._ordered_steward_proposals.items()):
            if (
                proposal.status != "dispatched"
                or proposal.command_id is None
                or (
                    (
                        dispatch_started_at := proposal.dispatched_at
                        or proposal.decided_at
                    )
                    is None
                )
                or now > dispatch_started_at + timedelta(minutes=5)
                or proposal_id in self._steward_dispatched_effect_issued
            ):
                continue
            replicated_proposal = self.state.steward_action_proposals.get(proposal_id)
            if (
                replicated_proposal is None
                or replicated_proposal.status != "dispatched"
            ):
                continue
            if os.getenv("SKULK_FABRIC_CAPABILITIES_DISABLE") == "1":
                failed = proposal.model_copy(
                    update={
                        "status": "failed",
                        "outcome": (
                            "Fabric action recovery was blocked by the global "
                            "kill switch."
                        ),
                    }
                )
                self._ordered_steward_proposals[proposal_id] = failed
                self._steward_reserved_placements.pop(proposal_id, None)
                self._steward_restart_teardown_issued.discard(proposal_id)
                self._steward_dispatched_effect_issued.add(proposal_id)
                await self._queue_control_event(
                    StewardActionProposalChanged(proposal=failed)
                )
                continue
            action = proposal.action
            events: list[Event] = []
            try:
                if isinstance(action, StewardPlaceModelAction):
                    expected_instance_id = InstanceId(str(proposal.command_id))
                    if expected_instance_id in self.state.instances:
                        continue
                    command = PlaceInstance(
                        command_id=proposal.command_id,
                        model_card=action.model_card,
                        sharding=action.sharding,
                        instance_meta=action.instance_meta,
                        min_nodes=action.min_nodes,
                        excluded_nodes=list(action.excluded_nodes),
                    )
                    ordered_instances = dict(self.state.instances)
                    for reservation in self._steward_reserved_placements.values():
                        ordered_instances.update(reservation)
                    placement = self._place_for_steward_action(
                        command, ordered_instances
                    )
                    self._steward_reserved_placements[proposal_id] = {
                        instance_id: instance
                        for instance_id, instance in placement.items()
                        if instance_id not in ordered_instances
                    }
                    events = list(
                        get_transition_events(
                            ordered_instances, placement, self.state.tasks
                        )
                    )
                elif isinstance(action, StewardCancelDownloadAction):
                    node_downloads = self._effective_downloads().get(action.node_id, ())
                    active_download = any(
                        isinstance(progress, (DownloadPending, DownloadOngoing))
                        and progress.shard_metadata.model_card.model_id
                        == action.model_id
                        and progress.attempt_id == action.attempt_id
                        for progress in node_downloads
                    )
                    if not active_download:
                        if any(
                            isinstance(progress, (DownloadPending, DownloadOngoing))
                            and progress.shard_metadata.model_card.model_id
                            == action.model_id
                            for progress in node_downloads
                        ):
                            raise ValueError(
                                "The approved download attempt has been replaced"
                            )
                        continue
                    self._steward_dispatched_effect_issued.add(proposal_id)
                    await self.download_command_sender.send(
                        ForwarderDownloadCommand(
                            origin=self._system_id,
                            command=CancelDownload(
                                command_id=proposal.command_id,
                                target_node_id=action.node_id,
                                model_id=action.model_id,
                                attempt_id=action.attempt_id,
                            ),
                        )
                    )
                    continue
                elif isinstance(action, StewardStopInstanceAction):
                    instance = self.state.instances.get(action.instance.instance_id)
                    if instance is None:
                        self._steward_dispatched_effect_issued.add(proposal_id)
                        for cancel_command in cancel_unnecessary_downloads(
                            self.state.instances, self._effective_downloads()
                        ):
                            await self.download_command_sender.send(
                                ForwarderDownloadCommand(
                                    origin=self._system_id, command=cancel_command
                                )
                            )
                        continue
                    if instance.system_role is not None:
                        raise ValueError(
                            "System placements cannot be changed by steward actions"
                        )
                    if instance != action.instance:
                        raise ValueError(
                            "The approved stop was not carried out. "
                            + (
                                describe_instance_drift(
                                    action.instance,
                                    instance,
                                    node_names=self._steward_node_names(),
                                )
                                or "The instance changed after approval."
                            )
                        )
                    after_delete = delete_instance(
                        DeleteInstance(
                            command_id=proposal.command_id,
                            instance_id=action.instance.instance_id,
                        ),
                        self.state.instances,
                    )
                    self._steward_dispatched_effect_issued.add(proposal_id)
                    for cancel_command in cancel_unnecessary_downloads(
                        after_delete, self._effective_downloads()
                    ):
                        await self.download_command_sender.send(
                            ForwarderDownloadCommand(
                                origin=self._system_id, command=cancel_command
                            )
                        )
                    events = list(
                        get_transition_events(
                            self.state.instances, after_delete, self.state.tasks
                        )
                    )
                else:
                    assert isinstance(action, StewardRestartInstanceAction)
                    expected_instance_id = InstanceId(str(proposal.command_id))
                    if expected_instance_id in self.state.instances:
                        continue
                    original = self.state.instances.get(action.instance.instance_id)
                    if original is not None:
                        if original.system_role is not None:
                            raise ValueError(
                                "System placements cannot be changed by steward actions"
                            )
                        if original != action.instance:
                            raise ValueError(
                                "The approved restart was not carried out. "
                                + (
                                    describe_instance_drift(
                                        action.instance,
                                        original,
                                        node_names=self._steward_node_names(),
                                    )
                                    or "The instance changed after approval."
                                )
                            )
                        replacement_command = (
                            replacement_command_for_download_failed_instance(
                                action.instance, frozenset()
                            ).model_copy(update={"command_id": proposal.command_id})
                        )
                        self._require_ordered_place_instance_card(replacement_command)
                        if proposal_id in self._steward_restart_teardown_issued:
                            continue
                        after_delete = delete_instance(
                            DeleteInstance(instance_id=original.instance_id),
                            self.state.instances,
                        )
                        self._steward_restart_teardown_issued.add(proposal_id)
                        for cancel_command in cancel_unnecessary_downloads(
                            after_delete, self._effective_downloads()
                        ):
                            await self.download_command_sender.send(
                                ForwarderDownloadCommand(
                                    origin=self._system_id, command=cancel_command
                                )
                            )
                        for event in get_transition_events(
                            self.state.instances, after_delete, self.state.tasks
                        ):
                            await self._queue_control_event(event)
                        continue
                    replacement_command = (
                        replacement_command_for_download_failed_instance(
                            action.instance, frozenset()
                        ).model_copy(update={"command_id": proposal.command_id})
                    )
                    ordered_instances = dict(self.state.instances)
                    for reservation in self._steward_reserved_placements.values():
                        ordered_instances.update(reservation)
                    replacement = self._place_for_steward_action(
                        replacement_command, ordered_instances
                    )
                    self._steward_reserved_placements[proposal_id] = {
                        instance_id: instance
                        for instance_id, instance in replacement.items()
                        if instance_id not in ordered_instances
                    }
                    self._steward_dispatched_effect_issued.add(proposal_id)
                    for cancel_command in cancel_unnecessary_downloads(
                        replacement, self._effective_downloads()
                    ):
                        await self.download_command_sender.send(
                            ForwarderDownloadCommand(
                                origin=self._system_id, command=cancel_command
                            )
                        )
                    events = list(
                        get_transition_events(
                            ordered_instances, replacement, self.state.tasks
                        )
                    )
            except PlacementModelCardIdentityError as error:
                failed = proposal.model_copy(
                    update={"status": "failed", "outcome": str(error)[:1024]}
                )
                self._ordered_steward_proposals[proposal_id] = failed
                await self._queue_control_event(
                    StewardActionProposalChanged(proposal=failed)
                )
                continue
            except PlacementError:
                # Capacity telemetry can lag the state seed after promotion.
                # Retry on a later planning tick within the bounded window.
                continue
            except ValueError as error:
                failed = proposal.model_copy(
                    update={"status": "failed", "outcome": str(error)[:1024]}
                )
                self._ordered_steward_proposals[proposal_id] = failed
                await self._queue_control_event(
                    StewardActionProposalChanged(proposal=failed)
                )
                continue
            self._steward_dispatched_effect_issued.add(proposal_id)
            for event in events:
                await self._queue_control_event(event)
        self._prune_ordered_steward_action_proposals()

    async def _arm_approved_steward_download_cancellations(self) -> None:
        """Persist cancel dispatch intent before forwarding its side effect."""
        for proposal_id, proposal in tuple(self._ordered_steward_proposals.items()):
            if proposal.status != "approved" or not isinstance(
                proposal.action, StewardCancelDownloadAction
            ):
                continue
            replicated_proposal = self.state.steward_action_proposals.get(proposal_id)
            if replicated_proposal is None or replicated_proposal.status != "approved":
                # The local proposal map is updated before its event is indexed.
                # Only arm the cancellation after approval is recoverable from
                # replicated state, including across master promotion.
                continue
            if os.getenv("SKULK_FABRIC_CAPABILITIES_DISABLE") == "1":
                failed = proposal.model_copy(
                    update={
                        "status": "failed",
                        "outcome": (
                            "Fabric actions are disabled by the global kill switch."
                        ),
                    }
                )
                self._ordered_steward_proposals[proposal_id] = failed
                await self._queue_control_event(
                    StewardActionProposalChanged(proposal=failed)
                )
                continue
            dispatched = proposal.model_copy(
                update={
                    "status": "dispatched",
                    "dispatched_at": datetime.now(tz=timezone.utc),
                    "outcome": (
                        "Approved cancellation was durably armed for exact-attempt "
                        "dispatch."
                    ),
                }
            )
            self._ordered_steward_proposals[proposal_id] = dispatched
            await self._queue_control_event(
                StewardActionProposalChanged(proposal=dispatched)
            )
        self._prune_ordered_steward_action_proposals()

    async def _index_seed_event(self) -> None:
        """Index failover or cold-start trust seed as this session's first event.

        Making the carried state an ordinary logged ``StateSnapshotHydrated``
        event gives every consumer exactly one delivery path: followers that
        snapshot-bootstrap after this point receive it inside the snapshot;
        followers that bootstrapped against the momentarily-empty state (the
        promotion race — including this node's own worker) receive it as the
        live event at index 0 and apply it like any other event. A seeded
        snapshot at idx ``-1`` instead looked identical to "fresh empty
        state", which the event router deliberately skips hydrating — the
        first live deployment of the seed lost it to exactly that race on
        the promoted node while a later-bootstrapping follower kept it.
        """
        if self._seed_state is None:
            return
        idx = len(self._event_log)
        seed = self._seed_state.model_copy(update={"last_event_applied_idx": idx})
        # Release the pre-index reference so the seed's object graph can be
        # collected as state evolves past it.
        self._seed_state = None
        indexed = IndexedEvent(event=StateSnapshotHydrated(state=seed), idx=idx)
        self._apply_indexed_event(indexed)
        self._append_event_log(indexed.event)
        await self._send_event(indexed)
        logger.info(
            f"Indexed startup seed as event {idx}: "
            f"{len(seed.instances)} carried instance(s), "
            f"{len(seed.model_trust_approved_remote_code_identities)} "
            "model trust decision(s)"
        )

    async def run(self):
        """Run indexing, commands, state sync, receipts and placement until shutdown.

        Persists the seed before starting concurrent processors. On exit, flushes
        its final snapshot and closes its event log and owned channel endpoints.
        Returns when the owned task group stops; processor failures propagate.
        """
        logger.info("Starting Master")

        try:
            await self._index_seed_event()
            async with self._tg as tg:
                tg.start_soon(self._event_processor)
                tg.start_soon(self._command_processor)
                tg.start_soon(self._state_sync_processor)
                if (
                    self._local_receipt_sender is not None
                    and self._local_receipt_receiver is not None
                ):
                    tg.start_soon(
                        self._local_receipt_processor,
                        self._local_receipt_sender,
                        self._local_receipt_receiver,
                    )
                tg.start_soon(self._plan)
        finally:
            await self._persist_snapshot(force=True)
            self._event_log.close()
            self.global_event_sender.close()
            self.local_event_receiver.close()
            if self._local_receipt_sender is not None:
                self._local_receipt_sender.close()
            if self._local_receipt_receiver is not None:
                self._local_receipt_receiver.close()
            self.command_receiver.close()
            self.state_sync_receiver.close()

    async def shutdown(self):
        logger.info("Stopping Master")
        self._tg.cancel_tasks()

    async def _command_processor(self) -> None:
        with self.command_receiver as commands:
            async for forwarder_command in commands:
                try:
                    logger.info(
                        "Executing command: "
                        f"{summarize_command_for_log(forwarder_command.command)}"
                    )

                    generated_events: list[Event] = []
                    command = forwarder_command.command
                    instance_task_counts: dict[InstanceId, int] = {}
                    match command:
                        case TestCommand():
                            pass
                        case PrepareAudioCpp():
                            if (
                                command.target_node
                                not in self.state.topology.list_nodes()
                            ):
                                generated_events.append(
                                    AudioCppPreparationCompleted(
                                        request_id=command.command_id,
                                        target_node=command.target_node,
                                        owner_node=command.owner_node,
                                        success=False,
                                        error="target node is not a live cluster member",
                                    )
                                )
                            else:
                                generated_events.append(
                                    AudioCppPreparationRequested(
                                        request_id=command.command_id,
                                        target_node=command.target_node,
                                        owner_node=command.owner_node,
                                        variant=command.variant,
                                        expires_at=time.time() + 300,
                                    )
                                )
                        case PrepareDemucs():
                            if (
                                command.target_node
                                not in self.state.topology.list_nodes()
                            ):
                                generated_events.append(
                                    DemucsPreparationCompleted(
                                        request_id=command.command_id,
                                        target_node=command.target_node,
                                        owner_node=command.owner_node,
                                        success=False,
                                        error="target worker is not a live cluster member",
                                    )
                                )
                            else:
                                generated_events.append(
                                    DemucsPreparationRequested(
                                        request_id=command.command_id,
                                        target_node=command.target_node,
                                        owner_node=command.owner_node,
                                        package_sha256=command.package_sha256,
                                        device=command.device,
                                        expires_at=time.time() + 30 * 60,
                                    )
                                )
                        case PrepareAceStep():
                            generated_events.append(
                                ace_step_preparation_event(
                                    self.state, command, now_unix=time.time()
                                )
                            )
                        case TextGeneration():
                            eligible = text_generation_instances(
                                self.state,
                                command.task_params.model,
                                task_params=(
                                    None
                                    if command.target_instance_id is not None
                                    else command.task_params
                                ),
                                node_resources=self._telemetry_view.node_resources,
                            )
                            task_id = TaskId()
                            target_unavailable = False
                            if command.target_instance_id is not None:
                                selected_instance_id = command.target_instance_id
                                target_unavailable = (
                                    selected_instance_id not in eligible
                                )
                            elif eligible:
                                selected_instance_id = eligible[0]
                            else:
                                # Even a vanished/all-failed model needs a terminal
                                # task correlated to its caller. This identifier
                                # does not create or advertise an instance.
                                selected_instance_id = next(
                                    (
                                        instance.instance_id
                                        for instance in self.state.instances.values()
                                        if instance.shard_assignments.model_id
                                        == command.task_params.model
                                    ),
                                    InstanceId(str(command.command_id)),
                                )
                                target_unavailable = True
                            trace_enabled = self.state.tracing_enabled
                            generated_events.append(
                                TaskCreated(
                                    task_id=task_id,
                                    task=TextGenerationTask(
                                        task_id=task_id,
                                        command_id=command.command_id,
                                        # Carry the owning API node onto the task
                                        # so the rank-0 supervisor can address
                                        # output over the Zenoh data plane (#279
                                        # Phase 2).
                                        owner_node=command.owner_node,
                                        instance_id=selected_instance_id,
                                        task_status=(
                                            TaskStatus.Failed
                                            if target_unavailable
                                            else TaskStatus.Pending
                                        ),
                                        task_params=command.task_params,
                                        trace_enabled=trace_enabled,
                                    ),
                                )
                            )

                            self.command_task_mapping[command.command_id] = task_id
                            if target_unavailable:
                                generated_events.append(
                                    TaskFailed(
                                        task_id=task_id,
                                        error_type="instance_unavailable",
                                        error_message=(
                                            "Requested text-generation instance "
                                            "is unavailable, has a terminal runner, "
                                            "or does not serve the requested model"
                                        ),
                                    )
                                )
                        case ImageGeneration():
                            image_events, task_id = _image_generation_events(
                                self.state, command
                            )
                            generated_events.extend(image_events)
                            self.command_task_mapping[command.command_id] = task_id
                        case VideoGeneration():
                            # A video instance is single-host and serves only
                            # the modes its card declares. Placement selects the
                            # least-loaded instance that can serve the resolved
                            # mode; no eligible instance yields a terminal
                            # failed task so the caller's job ends promptly.
                            requested_mode = command.task_params.implied_mode()
                            video_candidates = video_generation_instances(
                                self.state,
                                ModelId(command.task_params.model),
                                requested_mode,
                                command.task_params,
                            )
                            task_id = TaskId()
                            video_unavailable = not video_candidates
                            selected_instance_id = (
                                video_candidates[0]
                                if video_candidates
                                else next(
                                    (
                                        instance.instance_id
                                        for instance in self.state.instances.values()
                                        if instance.shard_assignments.model_id
                                        == command.task_params.model
                                    ),
                                    InstanceId(str(command.command_id)),
                                )
                            )
                            generated_events.append(
                                TaskCreated(
                                    task_id=task_id,
                                    task=VideoGenerationTask(
                                        task_id=task_id,
                                        command_id=command.command_id,
                                        owner_node=command.owner_node,
                                        instance_id=selected_instance_id,
                                        task_status=(
                                            TaskStatus.Failed
                                            if video_unavailable
                                            else TaskStatus.Pending
                                        ),
                                        task_params=command.task_params.model_copy(
                                            update={"mode": requested_mode}
                                        ),
                                        trace_enabled=self.state.tracing_enabled,
                                    ),
                                )
                            )
                            self.command_task_mapping[command.command_id] = task_id
                            if video_unavailable:
                                generated_events.append(
                                    TaskFailed(
                                        task_id=task_id,
                                        error_type="video_mode_unavailable",
                                        error_message=(
                                            "No running instance of "
                                            f"{command.task_params.model} serves "
                                            f"the {requested_mode.value} mode with these controls and installed engine build"
                                        ),
                                    )
                                )
                        case AudioSeparation():
                            admitted, task_id = separation_generation_events(
                                self.state,
                                command,
                                (
                                    *self._pending_native_audio_reservations.values(),
                                    *generated_events,
                                ),
                            )
                            generated_events.extend(admitted)
                            self.command_task_mapping[command.command_id] = task_id
                        case MusicEditing():
                            admitted, task_id = music_editing_events(
                                self.state,
                                command,
                                (
                                    *self._pending_native_audio_reservations.values(),
                                    *generated_events,
                                ),
                                node_resources=self._telemetry_view.node_resources,
                            )
                            generated_events.extend(admitted)
                            self.command_task_mapping[command.command_id] = task_id
                        case MusicGeneration():
                            admitted, task_id = music_generation_events(
                                self.state,
                                command,
                                (
                                    *self._pending_native_audio_reservations.values(),
                                    *generated_events,
                                ),
                                node_resources=self._telemetry_view.node_resources,
                            )
                            generated_events.extend(admitted)
                            self.command_task_mapping[command.command_id] = task_id
                        case ImageEdits():
                            for instance in self.state.instances.values():
                                if (
                                    instance.shard_assignments.model_id
                                    == command.task_params.model
                                ):
                                    task_count = sum(
                                        1
                                        for task in self.state.tasks.values()
                                        if task.instance_id == instance.instance_id
                                    )
                                    instance_task_counts[instance.instance_id] = (
                                        task_count
                                    )

                            if not instance_task_counts:
                                raise ValueError(
                                    f"No instance found for model {command.task_params.model}"
                                )

                            available_instance_ids = sorted(
                                instance_task_counts.keys(),
                                key=lambda instance_id: instance_task_counts[
                                    instance_id
                                ],
                            )

                            task_id = TaskId()
                            selected_instance_id = available_instance_ids[0]
                            trace_enabled = self.state.tracing_enabled
                            generated_events.append(
                                TaskCreated(
                                    task_id=task_id,
                                    task=ImageEditsTask(
                                        task_id=task_id,
                                        command_id=command.command_id,
                                        owner_node=command.owner_node,  # #279 Phase 2
                                        instance_id=selected_instance_id,
                                        task_status=TaskStatus.Pending,
                                        task_params=command.task_params,
                                        trace_enabled=trace_enabled,
                                    ),
                                )
                            )

                            self.command_task_mapping[command.command_id] = task_id
                        case TextEmbedding():
                            for instance in self.state.instances.values():
                                if (
                                    instance.shard_assignments.model_id
                                    == command.task_params.model
                                ):
                                    task_count = sum(
                                        1
                                        for task in self.state.tasks.values()
                                        if task.instance_id == instance.instance_id
                                    )
                                    instance_task_counts[instance.instance_id] = (
                                        task_count
                                    )

                            if not instance_task_counts:
                                raise ValueError(
                                    f"No instance found for model {command.task_params.model}"
                                )

                            available_instance_ids = sorted(
                                instance_task_counts.keys(),
                                key=lambda instance_id: instance_task_counts[
                                    instance_id
                                ],
                            )

                            task_id = TaskId()
                            selected_instance_id = available_instance_ids[0]
                            trace_enabled = self.state.tracing_enabled
                            generated_events.append(
                                TaskCreated(
                                    task_id=task_id,
                                    task=TextEmbeddingTask(
                                        task_id=task_id,
                                        command_id=command.command_id,
                                        owner_node=command.owner_node,  # #279 Phase 2
                                        instance_id=selected_instance_id,
                                        task_status=TaskStatus.Pending,
                                        task_params=command.task_params,
                                        trace_enabled=trace_enabled,
                                    ),
                                )
                            )

                            self.command_task_mapping[command.command_id] = task_id
                        case SpeechSynthesis():
                            if command.task_params.reference_audio_data is not None:
                                raise ValueError(
                                    "Reference audio bytes must not enter commands or State"
                                )
                            for instance in self.state.instances.values():
                                if (
                                    instance.shard_assignments.model_id
                                    == command.task_params.model
                                ):
                                    task_count = sum(
                                        1
                                        for task in self.state.tasks.values()
                                        if task.instance_id == instance.instance_id
                                    )
                                    instance_task_counts[instance.instance_id] = (
                                        task_count
                                    )

                            if (
                                not instance_task_counts
                                and command.target_instance_id is None
                            ):
                                raise ValueError(
                                    f"No instance found for model {command.task_params.model}"
                                )

                            task_id = TaskId()
                            target_unavailable = False
                            if command.target_instance_id is not None:
                                if (
                                    command.target_instance_id
                                    not in instance_task_counts
                                ):
                                    target_unavailable = True
                                selected_instance_id = command.target_instance_id
                            else:
                                available_instance_ids = sorted(
                                    instance_task_counts.keys(),
                                    key=lambda instance_id: instance_task_counts[
                                        instance_id
                                    ],
                                )
                                selected_instance_id = available_instance_ids[0]
                            trace_enabled = self.state.tracing_enabled
                            generated_events.append(
                                TaskCreated(
                                    task_id=task_id,
                                    task=SpeechSynthesisTask(
                                        task_id=task_id,
                                        command_id=command.command_id,
                                        owner_node=command.owner_node,  # #279 Phase 2
                                        instance_id=selected_instance_id,
                                        task_status=(
                                            TaskStatus.Failed
                                            if target_unavailable
                                            else TaskStatus.Pending
                                        ),
                                        task_params=command.task_params,
                                        trace_enabled=trace_enabled,
                                    ),
                                )
                            )

                            self.command_task_mapping[command.command_id] = task_id
                            if target_unavailable:
                                generated_events.append(
                                    TaskFailed(
                                        task_id=task_id,
                                        error_type="instance_unavailable",
                                        error_message=(
                                            "Requested TTS instance is unavailable or "
                                            "does not serve the requested model"
                                        ),
                                    )
                                )
                        case AudioTranscription():
                            for instance in self.state.instances.values():
                                if (
                                    instance.shard_assignments.model_id
                                    == command.task_params.model
                                ):
                                    task_count = sum(
                                        1
                                        for task in self.state.tasks.values()
                                        if task.instance_id == instance.instance_id
                                    )
                                    instance_task_counts[instance.instance_id] = (
                                        task_count
                                    )

                            if not instance_task_counts:
                                raise ValueError(
                                    f"No instance found for model {command.task_params.model}"
                                )

                            available_instance_ids = sorted(
                                instance_task_counts.keys(),
                                key=lambda instance_id: instance_task_counts[
                                    instance_id
                                ],
                            )

                            task_id = TaskId()
                            selected_instance_id = available_instance_ids[0]
                            trace_enabled = self.state.tracing_enabled
                            generated_events.append(
                                TaskCreated(
                                    task_id=task_id,
                                    task=AudioTranscriptionTask(
                                        task_id=task_id,
                                        command_id=command.command_id,
                                        owner_node=command.owner_node,  # #279 Phase 2
                                        instance_id=selected_instance_id,
                                        task_status=TaskStatus.Pending,
                                        task_params=command.task_params,
                                        trace_enabled=trace_enabled,
                                    ),
                                )
                            )

                            self.command_task_mapping[command.command_id] = task_id
                        case RealtimeAudioTranscription():
                            instance = self.state.instances.get(
                                command.target_instance_id
                            )
                            if instance is None:
                                raise ValueError(
                                    "No target instance found for realtime STT "
                                    f"command {command.command_id}"
                                )
                            if (
                                instance.shard_assignments.model_id
                                != command.task_params.model
                            ):
                                raise ValueError(
                                    "Realtime STT target instance model does not "
                                    f"match {command.task_params.model}"
                                )
                            if len(instance.shard_assignments.node_to_runner) != 1:
                                raise ValueError(
                                    "Realtime STT requires a single-host target "
                                    f"instance, got {command.target_instance_id}"
                                )
                            instance_busy = command.target_instance_id in (
                                self._realtime_instance_by_command.values()
                            ) or any(
                                # Runner readiness can precede lifecycle-task
                                # convergence. Only transcription inference
                                # consumes mounted STT capacity once ready.
                                isinstance(
                                    task,
                                    (
                                        AudioTranscriptionTask,
                                        RealtimeAudioTranscriptionTask,
                                    ),
                                )
                                and task.instance_id == command.target_instance_id
                                and task.task_status
                                in (TaskStatus.Pending, TaskStatus.Running)
                                for task in self.state.tasks.values()
                            )

                            task_id = TaskId()
                            generated_events.append(
                                TaskCreated(
                                    task_id=task_id,
                                    task=RealtimeAudioTranscriptionTask(
                                        task_id=task_id,
                                        command_id=command.command_id,
                                        owner_node=command.owner_node,
                                        instance_id=command.target_instance_id,
                                        task_status=(
                                            TaskStatus.Failed
                                            if instance_busy
                                            else TaskStatus.Pending
                                        ),
                                        task_params=command.task_params,
                                        # Realtime STT does not emit trace
                                        # sessions yet. Do not register ranks
                                        # that can never report completion.
                                        trace_enabled=False,
                                    ),
                                )
                            )
                            self.command_task_mapping[command.command_id] = task_id
                            if instance_busy:
                                generated_events.append(
                                    TaskFailed(
                                        task_id=task_id,
                                        error_type="instance_busy",
                                        error_message=(
                                            "Realtime STT target instance is already "
                                            "reserved"
                                        ),
                                    )
                                )
                            else:
                                self._realtime_instance_by_command[
                                    command.command_id
                                ] = command.target_instance_id
                        case SetTracingEnabled():
                            generated_events.append(
                                TracingStateChanged(enabled=command.enabled)
                            )
                        case SetModelTrustApproval():
                            if command.approved:
                                self._model_trust_approvals.add(command.trust_identity)
                            else:
                                self._model_trust_approvals.discard(
                                    command.trust_identity
                                )
                            try:
                                persist_model_trust_config(
                                    resolve_config_path(),
                                    self._model_trust_approvals,
                                )
                            except (OSError, ValueError):
                                # Replicated State is authoritative. A degraded
                                # local disk must not kill the master command
                                # processor; workers gate new runner creation
                                # and loading from that State, while YAML remains
                                # only the durable restart/child-process fallback.
                                logger.exception(
                                    "Master failed to persist model trust locally; "
                                    "continuing with the indexed cluster decision"
                                )
                            generated_events.append(
                                ModelTrustApprovalChanged(
                                    trust_identity=command.trust_identity,
                                    approved=command.approved,
                                )
                            )
                        case (
                            SetModelEngineOrder()
                            | SetModelEngineOptions()
                            | ChangeEnginePackage()
                            | SetEnginePackagePin()
                            | StartEnginePackageOperation()
                            | CancelEnginePackageOperation()
                        ):
                            generated_events.extend(self._order_engine_change(command))
                        case ProposeStewardAction():
                            proposal = command.proposal
                            now = datetime.now(tz=timezone.utc)
                            generated_events.extend(
                                self._expire_steward_action_proposals(now)
                            )
                            existing = self._ordered_steward_proposals.get(
                                proposal.proposal_id
                            )
                            if existing is not None:
                                logger.info(
                                    "Ignoring redelivered steward proposal "
                                    f"{proposal.proposal_id}"
                                )
                            else:
                                if proposal.status != "pending":
                                    raise ValueError(
                                        "A new steward proposal must be pending"
                                    )
                                if proposal.expires_at <= now:
                                    raise ValueError(
                                        "A new steward proposal must not already be expired"
                                    )
                                if proposal.created_at > now + timedelta(seconds=30):
                                    raise ValueError(
                                        "A new steward proposal cannot be future-dated"
                                    )
                                if (
                                    proposal.expires_at - proposal.created_at
                                    > timedelta(minutes=15)
                                ):
                                    raise ValueError(
                                        "Steward proposals may live for at most 15 minutes"
                                    )
                                pending_count = sum(
                                    item.status == "pending"
                                    for item in self._ordered_steward_proposals.values()
                                )
                                if pending_count >= 32:
                                    raise ValueError(
                                        "Too many steward proposals are awaiting approval"
                                    )
                                self._ordered_steward_proposals[
                                    proposal.proposal_id
                                ] = proposal
                                self._prune_ordered_steward_action_proposals()
                                generated_events.append(
                                    StewardActionProposalChanged(proposal=proposal)
                                )
                        case DecideStewardAction():
                            proposal = self._ordered_steward_proposals.get(
                                command.proposal_id
                            )
                            if proposal is None:
                                raise ValueError("Steward proposal not found")
                            if proposal.status != "pending":
                                raise ValueError(
                                    "Steward proposal has already been decided"
                                )
                            now = datetime.now(tz=timezone.utc)
                            if proposal.expires_at <= now:
                                decided = proposal.model_copy(
                                    update={
                                        "status": "expired",
                                        "decided_at": now,
                                        "decided_by": command.decided_by,
                                        "outcome": "Approval arrived after proposal expiry.",
                                    }
                                )
                            elif not command.approved:
                                decided = proposal.model_copy(
                                    update={
                                        "status": "rejected",
                                        "decided_at": now,
                                        "decided_by": command.decided_by,
                                        "outcome": "Rejected by the operator.",
                                    }
                                )
                            elif os.getenv("SKULK_FABRIC_CAPABILITIES_DISABLE") == "1":
                                decided = proposal.model_copy(
                                    update={
                                        "status": "failed",
                                        "decided_at": now,
                                        "decided_by": command.decided_by,
                                        "outcome": "Fabric actions are disabled by the global kill switch.",
                                    }
                                )
                            else:
                                try:
                                    (
                                        action_events,
                                        action_command_id,
                                        action_status,
                                    ) = await self._execute_approved_steward_action(
                                        proposal
                                    )
                                except (PlacementError, ValueError) as error:
                                    decided = proposal.model_copy(
                                        update={
                                            "status": "failed",
                                            "decided_at": now,
                                            "decided_by": command.decided_by,
                                            "outcome": str(error)[:1024],
                                        }
                                    )
                                else:
                                    decided = proposal.model_copy(
                                        update={
                                            "status": action_status,
                                            "decided_at": now,
                                            "dispatched_at": (
                                                now
                                                if action_status == "dispatched"
                                                else None
                                            ),
                                            "decided_by": command.decided_by,
                                            "command_id": action_command_id,
                                            "outcome": (
                                                "Download cancellation was approved and awaits "
                                                "durable dispatch."
                                                if isinstance(
                                                    proposal.action,
                                                    StewardCancelDownloadAction,
                                                )
                                                else "Restart teardown was dispatched; replacement "
                                                "waits for released capacity."
                                                if action_status == "approved"
                                                else "Approved action was dispatched through "
                                                "the typed command path."
                                            ),
                                        }
                                    )
                                    generated_events.extend(action_events)
                            self._ordered_steward_proposals[command.proposal_id] = (
                                decided
                            )
                            self._prune_ordered_steward_action_proposals()
                            generated_events.insert(
                                0, StewardActionProposalChanged(proposal=decided)
                            )
                        case DeleteInstance():
                            # Credit the freed memory back to placement admission
                            # for a short grace window so a back-to-back placement
                            # is not refused on gossip-lagged node memory (#314).
                            deleted_instance = self.state.instances.get(
                                command.instance_id
                            )
                            if deleted_instance is not None:
                                self._record_freed_instance(deleted_instance)
                            placement = delete_instance(command, self.state.instances)
                            transition_events = get_transition_events(
                                self.state.instances, placement, self.state.tasks
                            )
                            for cmd in cancel_unnecessary_downloads(
                                placement, self._effective_downloads()
                            ):
                                await self.download_command_sender.send(
                                    ForwarderDownloadCommand(
                                        origin=self._system_id, command=cmd
                                    )
                                )
                            generated_events.extend(transition_events)
                        case FailInstance():
                            # Failure teardown is deliberately distinct from an
                            # operator stop. Capture model, nodes, and cause while
                            # the instance still exists, then delete it through the
                            # same lifecycle path as an ordinary stop.
                            failed_instance = self.state.instances.get(
                                command.instance_id
                            )
                            if failed_instance is None:
                                logger.info(
                                    "FailInstance for unknown instance "
                                    f"{command.instance_id}; ignoring redelivery"
                                )
                            else:
                                self._record_freed_instance(failed_instance)
                                placement = delete_instance(
                                    DeleteInstance(instance_id=command.instance_id),
                                    self.state.instances,
                                )
                                generated_events.append(
                                    instance_failure_event(
                                        failed_instance,
                                        error_code=command.error_code,
                                        error_message=command.error_message,
                                    )
                                )
                                for cancel_command in cancel_unnecessary_downloads(
                                    placement, self._effective_downloads()
                                ):
                                    await self.download_command_sender.send(
                                        ForwarderDownloadCommand(
                                            origin=self._system_id,
                                            command=cancel_command,
                                        )
                                    )
                                generated_events.extend(
                                    get_transition_events(
                                        self.state.instances,
                                        placement,
                                        self.state.tasks,
                                    )
                                )
                        case RefuseInstancePlacement():
                            # A worker could not fit its shard at load time
                            # (#290). Delete the refused instance and re-place
                            # the model one node wider so each node holds a
                            # smaller share. If even a full-width split will not
                            # fit, place_instance raises PlacementError and we
                            # stop at the deletion — that terminal case bounds
                            # the refuse→re-place loop to the cluster size.
                            #
                            # An engine package's refusal is a different
                            # thing, handled whole by the call below, which
                            # marks the instance as replaced so the memory
                            # path that follows ignores the command. (It is a
                            # call and not a branch here because one more
                            # branch in this match is past what the type
                            # checker can follow.)
                            generated_events.extend(
                                await self._replace_engine_refused_instance(command)
                            )
                            refused = self.state.instances.get(command.instance_id)
                            if (
                                command.instance_id in self._fallback_placed_instances
                                and refused is not None
                            ):
                                # Second recovery hop already used: tear down
                                # and stop. Re-placing again would oscillate
                                # (see _fallback_placed_instances).
                                self._refusal_replaced.add(command.instance_id)
                                logger.error(
                                    "Fallback placement "
                                    f"{command.instance_id} was itself refused "
                                    f"on {command.node_id}; giving up on this "
                                    "placement (two recovery hops used)."
                                )
                                after_delete = delete_instance(
                                    DeleteInstance(instance_id=command.instance_id),
                                    self.state.instances,
                                )
                                await self._queue_control_event(
                                    instance_failure_event(
                                        refused,
                                        error_code="placement_failed",
                                        error_message=(
                                            "Skulk exhausted placement recovery after "
                                            f"a node refused its shard: {command.reason}"
                                        )[:2048],
                                    )
                                )
                                # Same download hygiene as every other delete
                                # path: a rank still mid-download for the
                                # torn-down instance must be cancelled, or it
                                # wastes bandwidth/disk and can re-trigger
                                # wedged-download recovery later.
                                for cancel_cmd in cancel_unnecessary_downloads(
                                    after_delete, self._effective_downloads()
                                ):
                                    await self.download_command_sender.send(
                                        ForwarderDownloadCommand(
                                            origin=self._system_id,
                                            command=cancel_cmd,
                                        )
                                    )
                                for event in get_transition_events(
                                    self.state.instances,
                                    after_delete,
                                    self.state.tasks,
                                ):
                                    await self._queue_control_event(event)
                            elif command.instance_id in self._refusal_replaced:
                                # Another rank of the same instance already
                                # triggered re-placement (self.state lags command
                                # processing, so both ranks can still see the
                                # instance present) — re-place exactly once.
                                logger.info(
                                    "RefuseInstancePlacement for "
                                    f"{command.instance_id} already handled; ignoring"
                                )
                            elif refused is None:
                                # Already gone (operator delete or redelivery) —
                                # no-op.
                                logger.info(
                                    "RefuseInstancePlacement for unknown instance "
                                    f"{command.instance_id}; ignoring"
                                )
                            else:
                                self._refusal_replaced.add(command.instance_id)
                                after_delete = delete_instance(
                                    DeleteInstance(instance_id=command.instance_id),
                                    self.state.instances,
                                )
                                replace_command = (
                                    replacement_command_for_refused_instance(refused)
                                )
                                # Nodes whose download of this model already
                                # failed in a download-failure repair chain stay
                                # out of the refusal's searches too, or the chain
                                # could alternate refusal and download hops
                                # forever (see _download_failure_lineage).
                                lineage_failed = self._download_failure_lineage.pop(
                                    command.instance_id, frozenset()
                                )
                                try:
                                    final_placement = (
                                        self._place_refused_instance_replacement(
                                            replace_command,
                                            refused,
                                            after_delete,
                                            lineage_failed,
                                        )
                                    )
                                    logger.warning(
                                        "Re-placing "
                                        f"{replace_command.model_card.model_id} at "
                                        f"min_nodes={replace_command.min_nodes} after "
                                        f"{command.node_id} refused its shard "
                                        f"({command.reason})"
                                    )
                                except PlacementInfoPendingError as err:
                                    # Telemetry for a needed node has not arrived
                                    # yet (rare during a load-time refusal, since
                                    # the cluster is already running). Distinct
                                    # from a true shortfall: the refused instance
                                    # still can't stay on the node that rejected
                                    # it, so it is torn down, but log the
                                    # transient cause rather than "cannot fit".
                                    final_placement = after_delete
                                    logger.error(
                                        "Cannot re-place "
                                        f"{replace_command.model_card.model_id} after "
                                        f"refusal on {command.node_id}: cluster info "
                                        f"still gossiping ({err}). Torn down."
                                    )
                                except PlacementError as err:
                                    # The wider width can be unsatisfiable by
                                    # construction on a heterogeneous fleet (an
                                    # MLX model refused at the full Mac width
                                    # cannot add an AMD node). Fall back to
                                    # anywhere-but-the-refuser at min_nodes=1:
                                    # the memory fit-check, not the width,
                                    # decides. Only a second failure is
                                    # terminal.
                                    fallback = fallback_command_for_refused_instance(
                                        refused, command.node_id
                                    )
                                    try:
                                        final_placement = (
                                            self._place_refused_instance_replacement(
                                                fallback,
                                                refused,
                                                after_delete,
                                                lineage_failed,
                                            )
                                        )
                                        for new_id in final_placement:
                                            if new_id not in after_delete:
                                                self._fallback_placed_instances.add(
                                                    new_id
                                                )
                                        logger.warning(
                                            "Re-placing "
                                            f"{fallback.model_card.model_id} "
                                            f"excluding refusing node "
                                            f"{command.node_id} (wider width "
                                            f"min_nodes={replace_command.min_nodes} "
                                            f"was unplaceable: {err})"
                                        )
                                    except (
                                        PlacementError,
                                        PlacementInfoPendingError,
                                    ) as fallback_err:
                                        final_placement = after_delete
                                        logger.error(
                                            "Cannot re-place "
                                            f"{replace_command.model_card.model_id} after "
                                            f"refusal on {command.node_id} (tried "
                                            f"min_nodes={replace_command.min_nodes}, then "
                                            f"excluding the refuser: {fallback_err}). "
                                            "Giving up on this placement."
                                        )
                                replacement_created = any(
                                    instance_id not in after_delete
                                    for instance_id in final_placement
                                )
                                if lineage_failed:
                                    for new_id in final_placement:
                                        if new_id not in after_delete:
                                            self._download_failure_lineage[new_id] = (
                                                lineage_failed
                                            )
                                generated_events.append(
                                    instance_failure_event(
                                        refused,
                                        error_code="placement_failed",
                                        error_message=(
                                            (
                                                (
                                                    "Skulk replaced this placement "
                                                    "after a node refused its shard: "
                                                )
                                                if replacement_created
                                                else (
                                                    "Skulk could not recover a "
                                                    "placement after a node refused "
                                                    "its shard: "
                                                )
                                            )
                                            + command.reason
                                        )[:2048],
                                    )
                                )
                                transition_events = get_transition_events(
                                    self.state.instances,
                                    final_placement,
                                    self.state.tasks,
                                )
                                for cmd in cancel_unnecessary_downloads(
                                    final_placement, self._effective_downloads()
                                ):
                                    await self.download_command_sender.send(
                                        ForwarderDownloadCommand(
                                            origin=self._system_id, command=cmd
                                        )
                                    )
                                generated_events.extend(transition_events)
                        case PlaceInstance():
                            await self._reread_store_for_placement_card(command)
                            placement = self._place_requested_instance(command)
                            transition_events = get_transition_events(
                                self.state.instances, placement, self.state.tasks
                            )
                            generated_events.extend(transition_events)
                        case CreateInstance():
                            await self._reread_store_for_placement_card(command)
                            placement = self._create_requested_instance(command)
                            transition_events = get_transition_events(
                                self.state.instances, placement, self.state.tasks
                            )
                            generated_events.extend(transition_events)
                        case SendInputChunk():
                            logger.warning(
                                "Rejected legacy payload input command; media must "
                                "use a node-addressed data transport"
                            )
                        case TaskCancelled():
                            self._realtime_instance_by_command.pop(
                                command.cancelled_command_id, None
                            )
                            if (
                                task_id := self.command_task_mapping.get(
                                    command.cancelled_command_id
                                )
                            ) is not None:
                                generated_events.append(
                                    TaskStatusUpdated(
                                        task_status=TaskStatus.Cancelled,
                                        task_id=task_id,
                                    )
                                )
                            else:
                                logger.warning(
                                    f"Nonexistent command {command.cancelled_command_id} cancelled"
                                )
                        case TaskFinished():
                            self._realtime_instance_by_command.pop(
                                command.finished_command_id, None
                            )
                            if (
                                task_id := self.command_task_mapping.pop(
                                    command.finished_command_id, None
                                )
                            ) is not None:
                                generated_events.append(TaskDeleted(task_id=task_id))
                            else:
                                logger.warning(
                                    f"Finished command {command.finished_command_id} finished"
                                )

                        case AddCustomModelCard():
                            if (
                                event := self._order_custom_model_card_add(command)
                            ) is not None:
                                generated_events.append(event)
                        case DeleteCustomModelCard():
                            if (
                                event := self._order_custom_model_card_delete(command)
                            ) is not None:
                                generated_events.append(event)
                        case EvictStagedModel():
                            # Broadcast a fleet-wide eviction of the store-deleted
                            # model: apply() drops its download entries; workers
                            # remove their staged copies on disk (#427).
                            generated_events.append(
                                StagedModelEvicted(model_id=command.model_id)
                            )
                        case RequestEventLog():
                            self._schedule_event_log_replay(command.since_idx)
                    for event in generated_events:
                        await self._queue_control_event(event)
                except PlacementError as error:
                    if (
                        isinstance(forwarder_command.command, CreateInstance)
                        and forwarder_command.command.instance.instance_id
                        not in self._placement_reservations(self.state.instances)
                    ):
                        # Exact-create acknowledgements precede master admission.
                        # Retain failure identity so controllers can clean up a
                        # refused placement instead of waiting for a missing runner.
                        await self._queue_control_event(
                            instance_failure_event(
                                forwarder_command.command.instance,
                                error_code="placement_failed",
                                error_message="Exact placement failed current admission checks.",
                            )
                        )
                    elif isinstance(forwarder_command.command, PlaceInstance):
                        # Quick-launch preflight also precedes ordered admission.
                        # Its acknowledged instance ID is derived from the command,
                        # even when no concrete placement could be constructed.
                        refused = forwarder_command.command
                        instance_id = InstanceId(str(refused.command_id))
                        if instance_id not in self._placement_reservations(
                            self.state.instances
                        ):
                            await self._queue_control_event(
                                InstanceFailureRecorded(
                                    failure=InstanceFailure(
                                        instance_id=instance_id,
                                        model_id=refused.model_card.model_id,
                                        system_role=refused.system_role,
                                        error_code="placement_failed",
                                        error_message="Quick placement failed current admission checks.",
                                        recorded_at=datetime.now(tz=timezone.utc),
                                    )
                                )
                            )
                    logger.opt(exception=error).warning("Placement command refused")
                except ValueError as e:
                    logger.opt(exception=e).warning("Error in command processor")

    def _report_heartbeat_gap_changes(self, *, now: datetime) -> None:
        """Log dedicated-heartbeat degradation and recovery once per transition."""
        current_nodes = set(self.state.last_seen)
        gap_nodes = compute_heartbeat_gap_nodes(
            self.state.last_seen,
            self._telemetry_view.node_last_heartbeat,
            now=now,
        )
        # Once absence has produced a warning, only an actual heartbeat receipt
        # clears it. A later control event grants initial grace to a new node but
        # must not masquerade as heartbeat recovery.
        gap_nodes |= {
            node_id
            for node_id in self._heartbeat_gap_warned_nodes & current_nodes
            if node_id not in self._telemetry_view.node_last_heartbeat
        }
        observations = compute_node_timeout_evidence(
            self.state.last_seen,
            self._telemetry_view.node_last_heartbeat,
            self._telemetry_view.node_last_telemetry,
            now=now,
        )
        for node_id in sorted(gap_nodes - self._heartbeat_gap_warned_nodes, key=str):
            evidence = observations[node_id]
            logger.bind(
                liveness_event="heartbeat_gap",
                node_id=str(node_id),
                heartbeat_age_seconds=evidence.heartbeat_age_seconds,
                fallback_telemetry_age_seconds=(
                    evidence.fallback_telemetry_age_seconds
                ),
                last_logged_event_age_seconds=(evidence.last_logged_event_age_seconds),
            ).warning(
                f"Dedicated heartbeat from node {node_id} is late or absent; "
                "ordinary telemetry and logged events remain liveness fallbacks"
            )
        recovered_nodes = (self._heartbeat_gap_warned_nodes - gap_nodes) & current_nodes
        for node_id in sorted(recovered_nodes, key=str):
            heartbeat_at = self._telemetry_view.node_last_heartbeat[node_id]
            logger.bind(
                liveness_event="heartbeat_recovered",
                node_id=str(node_id),
                heartbeat_age_seconds=_signal_age_seconds(
                    now=now, seen_at=heartbeat_at
                ),
            ).info(f"Dedicated heartbeat from node {node_id} recovered")
        self._heartbeat_gap_warned_nodes = gap_nodes

    # These plan loops are the cracks showing in our event sourcing architecture - more things could be commands
    async def _plan(self) -> None:
        while True:
            connected_node_ids = set(self.state.topology.list_nodes())
            now = datetime.now(tz=timezone.utc)
            for expiry_event in self._expire_steward_action_proposals(now):
                await self._queue_control_event(expiry_event)
            for stale_event in self._mark_stale_steward_action_proposals(now):
                await self._queue_control_event(stale_event)
            self._report_heartbeat_gap_changes(now=now)
            # ALL liveness-based action is suppressed while this session's
            # topology is still settling (#273): a failover-seeded master
            # carries instances but rebuilds topology and last_seen from
            # live gossip, so for the first probe cycles every carried node
            # looks "disconnected" — acting on that view would delete
            # exactly the placements the seed preserved. The suppression
            # must cover timed_out_node_ids too, not just the instance
            # pruning: NodeTimedOut's apply removes the node's instances
            # AND their tasks outright, and the TaskFailed-before-removal
            # invariant (#223/#224) is only upheld when the corresponding
            # dying_instance_ids pass ran in the same tick — a NodeTimedOut
            # emitted during the grace would strand in-flight API requests
            # without a terminal chunk (review catch on #274). After the
            # grace, absence means absence and cleanup proceeds normally.
            topology_settled = (
                time.monotonic() - self._started_monotonic
                >= TOPOLOGY_SETTLE_GRACE_SECONDS
            )
            timeout_evidence = (
                compute_node_timeout_evidence(
                    self.state.last_seen,
                    self._telemetry_view.node_last_heartbeat,
                    self._telemetry_view.node_last_telemetry,
                    now=now,
                )
                if topology_settled
                else {}
            )
            timed_out_node_ids = _timed_out_nodes_from_evidence(timeout_evidence)
            dying_instance_ids: set[InstanceId] = (
                instances_on_dead_nodes(
                    self.state, connected_node_ids, timed_out_node_ids
                )
                if topology_settled
                else set()
            )
            # Read before anything below waits: it describes the instances the
            # dead-node cleanup further down is about to remove.
            departure_events = (
                self._departed_placement_events(
                    now,
                    connected_node_ids=connected_node_ids,
                    timed_out_node_ids=timed_out_node_ids,
                    dying_instance_ids=dying_instance_ids,
                )
                if topology_settled
                else []
            )
            for departure_event in departure_events:
                await self._queue_control_event(departure_event)
            for recovery_event in await self._choose_restart_recovery_record(
                now,
                topology_settled=topology_settled,
                connected_node_ids=connected_node_ids,
            ):
                await self._queue_control_event(recovery_event)
            # Restore runs before the dead-node cleanup below, so it is told
            # which instances that cleanup is about to delete.
            for recovery_event in self._restart_recovery_events(
                now,
                topology_settled=topology_settled,
                connected_node_ids=connected_node_ids,
                dying_instance_ids=dying_instance_ids,
            ):
                await self._queue_control_event(recovery_event)

            # Fail in-flight API tasks stranded by a dead or dying instance
            # so open HTTP requests terminate with an error instead of
            # hanging (#223). Emitted BEFORE InstanceDeleted/NodeTimedOut so
            # TaskFailed indexes ahead of the applies that remove the task
            # from state (NodeTimedOut deletes its instances' tasks
            # outright). TaskFailed flips task_status to Failed on apply, so
            # each task is emitted at most once across passes.
            for task_failed in orphaned_task_failure_events(
                self.state, dying_instance_ids
            ):
                logger.warning(
                    f"Failing orphaned task {task_failed.task_id}: "
                    f"{task_failed.error_message}"
                )
                await self._queue_control_event(task_failed)

            # Reap lifecycle tasks whose executor died with its old node
            # identity (#647): grace-based because instance deletion already
            # removed the task-to-node attribution. Suppressed during the
            # topology-settle grace like every liveness-derived action.
            if topology_settled:
                for task_failed in stale_lifecycle_task_failures(
                    self.state,
                    self._orphaned_lifecycle_first_seen,
                    now=time.monotonic(),
                ):
                    logger.warning(
                        f"Failing stale lifecycle task {task_failed.task_id}: "
                        f"{task_failed.error_message}"
                    )
                    await self._queue_control_event(task_failed)

            # Retain the failure before either InstanceDeleted or NodeTimedOut
            # removes the placement. Timed-out nodes may still be present in
            # topology, so this must use the same combined liveness truth as
            # dying_instance_ids rather than topology absence alone.
            if topology_settled:
                for failure_event in dead_node_instance_failure_events(
                    self.state, connected_node_ids, timed_out_node_ids
                ):
                    await self._queue_control_event(failure_event)

            # Kill instances whose assigned node has already left topology.
            # NodeTimedOut below owns teardown for timed-out-but-still-present
            # nodes, preventing duplicate deletion events.
            if topology_settled:
                for instance_id, instance in self.state.instances.items():
                    for node_id in instance.shard_assignments.node_to_runner:
                        if node_id not in connected_node_ids:
                            await self._queue_control_event(
                                InstanceDeleted(instance_id=instance_id)
                            )
                            break

            # time out dead nodes
            for node_id in timed_out_node_ids:
                evidence = timeout_evidence[node_id]
                logger.bind(
                    liveness_event="node_timed_out",
                    node_id=str(node_id),
                    last_logged_event_age_seconds=(
                        evidence.last_logged_event_age_seconds
                    ),
                    heartbeat_age_seconds=evidence.heartbeat_age_seconds,
                    fallback_telemetry_age_seconds=(
                        evidence.fallback_telemetry_age_seconds
                    ),
                    effective_age_seconds=evidence.effective_age_seconds,
                    timeout_seconds=evidence.timeout_seconds,
                ).warning(
                    f"Removing node {node_id}: all liveness signals exceeded "
                    f"the {evidence.timeout_seconds:.0f}s timeout"
                )
                await self._queue_control_event(
                    NodeTimedOut(node_id=node_id, evidence=evidence)
                )

            # Recover instances wedged because a rank's download failed (#381).
            # Suppressed during the settle grace for the same reason as the
            # liveness passes above: a freshly seeded master sees stale download
            # state until live gossip refreshes it. A terminal DownloadFailed on
            # a not-yet-ready instance can never clear on its own, so fail the
            # instance (surfacing the cause to any waiting request) and re-place
            # it excluding the failed node(s). Deduped so it acts once per wedged
            # instance, not every tick while the events round-trip.
            if topology_settled:
                await self._recover_download_failed_instances()

            # Intelligent fabric (steward) invariant: while the mode is
            # enabled, exactly one steward system placement exists. Behind
            # the settle grace so a freshly failed-over master does not act
            # on a stale seeded view; because this runs on every planning
            # tick, a new master re-establishes the steward after election
            # without any dedicated failover machinery.
            if topology_settled:
                await self._reconcile_dispatched_steward_actions(now)
                await self._arm_approved_steward_download_cancellations()
                await self._resume_approved_steward_restarts(now)
                await self._maintain_steward_placement()

            await anyio.sleep(10)

    async def _replace_engine_refused_instance(
        self, command: RefuseInstancePlacement
    ) -> list[Event]:
        """Place a model again after an engine package refused to load it.

        The refused instance is deleted and the model is placed at the same
        width with the refusing build, and every build that refused earlier in
        the same repair lineage, taken off offer, so the model's engine order
        picks the next engine. The nodes the refused instance was on are tried
        first: the model's files are already there and the person may have
        chosen them. Only when they have no other engine for the model is the
        rest of the cluster searched.

        One refusal is handled once, whichever rank reports it and however
        often it is delivered. When no other engine can take the model the
        instance is torn down with a failure record that says so.

        A memory refusal (no ``engine_refusal_code``) is not this method's:
        it returns nothing and leaves the command to the caller. An engine
        refusal is always consumed here: the instance is marked as replaced
        and taken out of the memory path's own bookkeeping, so the caller's
        memory handling sees a command that was already dealt with.

        Args:
            command: The worker's report.

        Returns:
            The failure record for the refused instance and the transition to
            the placement without it, with its replacement when one was found;
            nothing for a memory refusal or a refusal already handled.
        """
        code = command.engine_refusal_code
        if code is None:
            return []
        refused = self.state.instances.get(command.instance_id)
        handled = command.instance_id in self._refusal_replaced
        self._refusal_replaced.add(command.instance_id)
        self._fallback_placed_instances.discard(command.instance_id)
        if refused is None or handled:
            logger.info(
                f"Engine refusal for {command.instance_id} already handled or "
                "its instance is gone"
            )
            return []
        model_id = refused.shard_assignments.model_id
        after_delete = delete_instance(
            DeleteInstance(instance_id=command.instance_id), self.state.instances
        )
        refusing_builds = engine_package_builds_of(refused)
        refused_builds = (
            self._engine_refusal_lineage.pop(command.instance_id, frozenset())
            | refusing_builds
        )
        final_placement = after_delete
        outcome = "no engine package build was stamped on the refused placement"
        if refusing_builds:
            offered = without_engine_builds(
                self._telemetry_view.node_resources, refused_builds
            )
            same_nodes = set(refused.shard_assignments.node_to_runner)
            for required_nodes in (same_nodes, None):
                try:
                    replace_command = replacement_command_for_engine_refused_instance(
                        refused
                    )
                    repair_memory, repair_vram = self._reserved_placement_inputs(
                        self._telemetry_view.node_memory,
                        self._placement_reservations(after_delete),
                    )
                    final_placement = place_instance(
                        replace_command,
                        self.state.topology,
                        after_delete,
                        repair_memory,
                        self.state.node_network,
                        required_nodes=required_nodes,
                        download_status=self._effective_downloads(),
                        excluded_nodes=set(replace_command.excluded_nodes),
                        stamped_exclusions=set(refused.excluded_nodes),
                        node_install_ids=self._node_install_ids(),
                        node_resources=offered,
                        node_vram=repair_vram,
                        unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
                            self._telemetry_view.node_system,
                            self._telemetry_view.node_resources,
                            node_memory=repair_memory,
                        ),
                        approved_remote_code_identities=self._model_trust_approvals,
                        model_engine_orders=self._model_engine_orders,
                        model_engine_options=getattr(self, "_model_engine_options", {}),
                        engine_package_pins=self._effective_engine_package_pins(),
                        served_context_default=self._served_context_default(),
                        native_music_commitments=self._native_music_placement_commitments(
                            replace_command, after_delete
                        ),
                        package_needs=self.state.engine_package_needs,
                        shared_gpu_memory=self._shared_gpu_memory_for_placement(
                            repair_memory,
                            repair_vram,
                            after_delete,
                            offered,
                        ),
                    )
                except (PlacementError, PlacementInfoPendingError) as err:
                    outcome = str(err)
                    continue
                self._engine_refusal_lineage[
                    InstanceId(str(replace_command.command_id))
                ] = refused_builds
                while len(self._engine_refusal_lineage) > ENGINE_REFUSAL_LINEAGE_LIMIT:
                    del self._engine_refusal_lineage[
                        next(iter(self._engine_refusal_lineage))
                    ]
                break
        replaced = final_placement is not after_delete
        if replaced:
            logger.warning(
                f"Re-placing {model_id} on another engine after an engine "
                f"package on {command.node_id} refused to load it ({code})"
            )
        else:
            logger.error(
                f"Cannot re-place {model_id} after an engine package on "
                f"{command.node_id} refused to load it ({code}): {outcome}. "
                "Torn down."
            )
        events: list[Event] = [
            instance_failure_event(
                refused,
                error_code="placement_failed",
                error_message=engine_refusal_failure_message(
                    model_id, code, None if replaced else outcome
                ),
            )
        ]
        events.extend(
            get_transition_events(
                self.state.instances, final_placement, self.state.tasks
            )
        )
        for cancel_command in cancel_unnecessary_downloads(
            final_placement, self._effective_downloads()
        ):
            await self.download_command_sender.send(
                ForwarderDownloadCommand(origin=self._system_id, command=cancel_command)
            )
        return events

    async def _recover_download_failed_instances(self) -> None:
        """Fail and re-place instances stuck because a rank's download failed (#381).

        See :func:`instances_wedged_by_download_failure`. For each newly-detected
        wedged instance: fail any in-flight API task bound to it (so an open
        request gets a clean error instead of hanging), tear the instance down,
        and re-place the model at the same width excluding the failed node(s),
        reusing the #290 placement machinery. If no healthy node set can host the
        width, placement raises and we stop at the teardown, which bounds
        recovery to the available nodes instead of looping. Each hop also
        excludes every node that already failed earlier in the same repair
        lineage (see ``_download_failure_lineage``), so the bound holds when
        the failure repeats on every node.
        """
        self._download_failure_lineage, self._download_failure_lineage_seen = (
            retire_download_failure_lineages(
                self._download_failure_lineage,
                self._download_failure_lineage_seen,
                self.state,
            )
        )
        wedged = instances_wedged_by_download_failure(self.state)
        for instance_id, (failed_nodes, cause) in wedged.items():
            if instance_id in self._download_failure_recovered:
                continue
            instance = self.state.instances.get(instance_id)
            if instance is None:
                continue
            self._download_failure_recovered.add(instance_id)
            lineage_failed = (
                self._download_failure_lineage.pop(instance_id, frozenset())
                | failed_nodes
            )
            failed_list = sorted(str(node_id) for node_id in failed_nodes)
            logger.error(
                f"Instance {instance_id} wedged: a rank's download failed on "
                f"{failed_list} ({cause}). Failing it and re-placing without the "
                "failed node(s)."
            )
            # Fail any in-flight API task bound to this instance before the
            # teardown events index (the TaskFailed-before-removal invariant,
            # #223): get_transition_events below emits InstanceDeleted, whose
            # apply drops the instance's tasks.
            for task_failed in orphaned_task_failure_events(self.state, {instance_id}):
                await self._queue_control_event(task_failed)
            after_delete = delete_instance(
                DeleteInstance(instance_id=instance_id), self.state.instances
            )
            final_placement = after_delete
            try:
                replace_command = replacement_command_for_download_failed_instance(
                    instance, lineage_failed
                )
                repair_memory, repair_vram = self._reserved_placement_inputs(
                    self._telemetry_view.node_memory,
                    self._placement_reservations(after_delete),
                )
                final_placement = place_instance(
                    replace_command,
                    self.state.topology,
                    after_delete,
                    repair_memory,
                    self.state.node_network,
                    download_status=self._effective_downloads(),
                    excluded_nodes=set(replace_command.excluded_nodes),
                    stamped_exclusions=set(instance.excluded_nodes),
                    node_install_ids=self._node_install_ids(),
                    node_resources=self._telemetry_view.node_resources,
                    node_vram=repair_vram,
                    unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
                        self._telemetry_view.node_system,
                        self._telemetry_view.node_resources,
                        node_memory=repair_memory,
                    ),
                    approved_remote_code_identities=self._model_trust_approvals,
                    model_engine_orders=self._model_engine_orders,
                    model_engine_options=getattr(self, "_model_engine_options", {}),
                    engine_package_pins=self._effective_engine_package_pins(),
                    served_context_default=self._served_context_default(),
                    native_music_commitments=self._native_music_placement_commitments(
                        replace_command, after_delete
                    ),
                    package_needs=self.state.engine_package_needs,
                    shared_gpu_memory=self._shared_gpu_memory_for_placement(
                        repair_memory,
                        repair_vram,
                        after_delete,
                        self._telemetry_view.node_resources,
                    ),
                )
                self._download_failure_lineage[
                    InstanceId(str(replace_command.command_id))
                ] = lineage_failed
                logger.warning(
                    f"Re-placing {replace_command.model_card.model_id} excluding "
                    f"{sorted(str(node_id) for node_id in lineage_failed)} after "
                    "a download failure"
                )
            except (PlacementError, PlacementInfoPendingError) as err:
                final_placement = after_delete
                logger.error(
                    f"Cannot re-place {instance_id}'s model after a download "
                    f"failure on {failed_list}: {err}. Torn down."
                )
            transition_events = get_transition_events(
                self.state.instances, final_placement, self.state.tasks
            )
            await self._queue_control_event(
                instance_failure_event(
                    instance,
                    error_code="download_failed",
                    error_message=(
                        "A node could not stage the model, so Skulk tore down "
                        "this placement and attempted recovery. Inspect cluster "
                        "logs for the underlying storage or transport error."
                    ),
                )
            )
            for cmd in cancel_unnecessary_downloads(
                final_placement, self._effective_downloads()
            ):
                await self.download_command_sender.send(
                    ForwarderDownloadCommand(origin=self._system_id, command=cmd)
                )
            for event in transition_events:
                await self._queue_control_event(event)
            # Recovery CONSUMES the terminal failure record: reset each failed
            # node's download status for this model back to Pending. Without
            # this, the stale DownloadFailed lingers in session state and this
            # same scan condemns EVERY future placement of the model that
            # touches the node, long after the cause (disk full, network blip)
            # is gone -- one transient failure permanently poisoned the model
            # on that node until a whole-fleet restart (observed live: an
            # ENOSPC during a pooled placement kept killing fresh placements
            # an hour after the disk was freed). This recovery pass already
            # acted on the failure (teardown + re-place excluding the node);
            # if the cause persists, the next download fails afresh and
            # recovery repeats, so nothing is lost by clearing history.
            for node_id in failed_nodes:
                runner_id = instance.shard_assignments.node_to_runner.get(node_id)
                shard = (
                    instance.shard_assignments.runner_to_shard.get(runner_id)
                    if runner_id is not None
                    else None
                )
                if shard is None:
                    continue
                await self._queue_control_event(
                    NodeDownloadProgress(
                        download_progress=DownloadPending(
                            node_id=node_id,
                            shard_metadata=shard,
                            model_directory="",
                            attempt_id=DownloadAttemptId(),
                        )
                    )
                )
                logger.info(
                    f"Reset stale DownloadFailed for "
                    f"{shard.model_card.model_id} on {node_id} (consumed by "
                    "recovery)"
                )

    async def _maintain_steward_placement(self) -> None:
        """Re-establish the intelligent-fabric steward placement invariant.

        While ``intelligent_fabric.enabled`` is set in the cluster config,
        exactly one instance carrying ``system_role="steward"`` must exist.
        This pass places the first card from the configured preference list
        the cluster can serve, tears down accidental duplicates (possible
        across master handoffs), and does nothing while a steward exists.
        Node loss needs no special handling here: the dead steward's
        instance is torn down by the liveness pass and this invariant
        re-places it on the next tick. Attempts are paced to one per minute
        so an unplaceable steward logs calmly instead of spamming. While a
        cold restart's recovery is pending, nothing is placed or upgraded:
        the operator's recorded models come back first.
        """
        try:
            config = load_skulk_config()
        except Exception:
            # An unreadable config never breaks the planning loop; the mode
            # simply stays off until the config loads again.
            return
        fabric = config.intelligent_fabric if config is not None else None
        stewards = sorted(
            (
                instance_id
                for instance_id, instance in self.state.instances.items()
                if instance.system_role == "steward"
            ),
            key=str,
        )
        if fabric is None or not fabric.enabled:
            # Disable is a lifecycle transition, not a shrug: a steward left
            # behind would keep occupying memory while hidden from every
            # ordinary instance surface. Symmetric with enable.
            if stewards:
                logger.info(
                    "Intelligent fabric is disabled; removing the steward "
                    f"placement(s) {[str(s) for s in stewards]}"
                )
                await self._teardown_steward_instances(stewards)
            self._reset_steward_upgrade()
            return

        if len(stewards) > 1:
            # Duplicate stewards can appear when two masters each placed one
            # around a failover window. Keep the lowest id (stable across
            # replicas), tear down the rest.
            extras = stewards[1:]
            logger.warning(
                f"Removing duplicate steward placement(s) "
                f"{[str(e) for e in extras]} (keeping {stewards[0]})"
            )
            await self._teardown_steward_instances(extras)
            return
        if self.state.restart_recovery_pending:
            # A cold restart is bringing the operator's own models back. The
            # steward is not in that record (it has this rule), so placing it
            # now would let it take the memory a recorded model needs: a
            # recovered 31B model once found its machine already holding the
            # steward and failed to return. Recovery is bounded (advert wait,
            # per-intent deadlines), so the steward only waits, and is placed
            # around whatever recovery brought back. An upgrade waits too: its
            # staged successor would claim the same memory.
            if not self._steward_waiting_for_restart_recovery:
                self._steward_waiting_for_restart_recovery = True
                logger.info(
                    "Steward placement waits for restart recovery to bring "
                    "the recorded models back first"
                )
            return
        self._steward_waiting_for_restart_recovery = False
        if stewards:
            await self._maintain_steward_upgrade(
                stewards[0], tuple(fabric.steward_models)
            )
            return

        if self._steward_upgrade_replacing_instance is not None:
            # The old placement has now left replicated state. Make the
            # already-staged successor eligible immediately instead of waiting
            # behind the ordinary one-minute no-placement retry pace.
            self._steward_upgrade_replacing_instance = None
            self._steward_last_attempt_monotonic = 0.0

        now = time.monotonic()
        if now - self._steward_last_attempt_monotonic < 60:
            return
        self._steward_last_attempt_monotonic = now

        # The card cache is lazily filled; a fresh master process may not
        # have loaded it yet.
        await get_model_cards()
        for model_ref in fabric.steward_models:
            try:
                final_placement = await self._place_steward_model(
                    model_ref, self.state.instances
                )
            except (PlacementError, PlacementInfoPendingError) as err:
                logger.warning(
                    f"Steward placement with {model_ref} not possible yet: {err}"
                )
                continue
            if final_placement is None:
                continue
            logger.info(
                f"Establishing steward placement with {model_ref} (intelligent fabric)"
            )
            for event in get_transition_events(
                self.state.instances, final_placement, self.state.tasks
            ):
                await self._queue_control_event(event)
            return
        logger.warning(
            "Intelligent fabric is enabled but no configured steward model "
            "can be placed on the current topology; will retry"
        )

    async def _place_steward_model(
        self,
        model_ref: str,
        current_instances: Mapping[InstanceId, Instance],
        node_memory: Mapping[NodeId, MemoryUsage] | None = None,
        node_vram: Mapping[NodeId, Memory] | None = None,
    ) -> dict[InstanceId, Instance] | None:
        """Return a steward placement for one exact brain, without emitting it."""
        await get_model_cards()
        card = get_card(ModelId(model_ref))
        if card is None:
            logger.warning(f"Steward model {model_ref} has no model card; skipping")
            return None
        # Both steward walks (the exactly-one placement and the best-brain
        # upgrade) place candidates only through here, so this one check
        # keeps either walk from committing a steward that cannot answer.
        if not steward_candidate_is_servable(card):
            if model_ref not in self._steward_unservable_warned:
                self._steward_unservable_warned.add(model_ref)
                logger.warning(
                    f"Steward model {model_ref} is not a tool-calling text "
                    "model; skipping it as a steward candidate"
                )
            return None
        command = PlaceInstance(
            model_card=card,
            sharding=Sharding.Pipeline,
            instance_meta=InstanceMeta.MlxRing,
            min_nodes=1,
            system_role="steward",
        )
        if node_vram is not None:
            # A caller handing in both maps (the replacement snapshot) has
            # already reserved them.
            placement_memory = node_memory or self._telemetry_view.node_memory
            placement_vram = node_vram
        else:
            placement_memory, placement_vram = self._reserved_placement_inputs(
                node_memory or self._telemetry_view.node_memory,
                self._placement_reservations(current_instances),
            )
        return place_instance(
            command,
            self.state.topology,
            current_instances,
            placement_memory,
            self.state.node_network,
            download_status=self._effective_downloads(),
            node_resources=self._telemetry_view.node_resources,
            node_vram=placement_vram,
            unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
                self._telemetry_view.node_system,
                self._telemetry_view.node_resources,
                node_memory=placement_memory,
            ),
            approved_remote_code_identities=self._model_trust_approvals,
            model_engine_orders=self._model_engine_orders,
            model_engine_options=getattr(self, "_model_engine_options", {}),
            engine_package_pins=self._effective_engine_package_pins(),
            served_context_default=self._served_context_default(),
            native_music_commitments=self._native_music_placement_commitments(
                command, current_instances
            ),
            package_needs=self.state.engine_package_needs,
            shared_gpu_memory=self._shared_gpu_memory_for_placement(
                placement_memory,
                placement_vram,
                current_instances,
                self._telemetry_view.node_resources,
                include_reservations=node_vram is None,
            ),
        )

    def _steward_replacement_memory_inputs(
        self, current: Instance
    ) -> tuple[Mapping[NodeId, MemoryUsage], Mapping[NodeId, Memory]]:
        """Build hypothetical RAM and VRAM with only the steward reclaimed.

        The snapshot is used only to decide whether replacement shards are
        worth prestaging. Actual post-teardown placement still uses observed
        telemetry, avoiding optimistic admission while a worker releases the
        outgoing model asynchronously.
        """
        credit: dict[NodeId, int] = {}
        assignments = current.shard_assignments
        for node_id, runner_id in assignments.node_to_runner.items():
            shard = assignments.runner_to_shard.get(runner_id)
            if shard is None:
                continue
            fraction = shard_fraction_of_model(shard)
            if fraction is None or fraction <= 0.0:
                continue
            footprint = estimate_shard_footprint(
                shard.model_card,
                fraction,
                resolved_backend=shard.resolved_backend,
                llama_server_settings=shard.llama_server_settings,
            )
            credit[node_id] = credit.get(node_id, 0) + footprint.in_bytes
        memory = {
            node_id: (
                usage.model_copy(
                    update={
                        "ram_available": Memory.from_bytes(
                            min(
                                usage.ram_total.in_bytes,
                                usage.ram_available.in_bytes + credit[node_id],
                            )
                        )
                    }
                )
                if node_id in credit
                else usage
            )
            for node_id, usage in self._telemetry_view.node_memory.items()
        }
        unified_nodes = unified_memory_gpu_node_ids(
            self._telemetry_view.node_system,
            self._telemetry_view.node_resources,
            node_memory=memory,
        )
        remaining = {
            identifier: instance
            for identifier, instance in self.state.instances.items()
            if identifier != current.instance_id
        }
        # The other placements' system RAM is spoken for in this snapshot
        # too; reserve it before the GPU pool is derived from the memory.
        observed = memory
        gb10_nodes = gb10_node_ids(self._telemetry_view.node_system, observed)
        membership = usable_vram_by_node(
            self._telemetry_view.node_system,
            self._telemetry_view.node_resources,
            node_memory=observed,
        )
        carve_first_nodes = carve_first_gpu_node_ids(
            self._telemetry_view.node_system,
            self._telemetry_view.node_resources,
            node_memory=observed,
        )
        unreflected = self._unreflected_placements(remaining)

        def reserved(*, gb10_pool_input: bool) -> dict[NodeId, MemoryUsage]:
            return reserve_system_ram_usage(
                observed,
                remaining,
                membership,
                unified_memory_gpu_nodes=unified_nodes,
                carve_first_nodes=carve_first_nodes,
                unreflected=unreflected,
                gb10_nodes=gb10_nodes,
                gb10_pool_input=gb10_pool_input,
                node_resources=self._telemetry_view.node_resources,
                package_needs=self.state.engine_package_needs,
            )

        memory = reserved(gb10_pool_input=False)
        pool_memory = reserved(gb10_pool_input=True) if gb10_nodes else memory
        vram = dict(
            usable_vram_by_node(
                self._telemetry_view.node_system,
                self._telemetry_view.node_resources,
                node_memory=pool_memory,
            )
        )
        for node_id, reclaimed_bytes in credit.items():
            if node_id in unified_nodes or node_id not in vram:
                continue
            accelerator = getattr(
                self._telemetry_view.node_system.get(node_id), "accelerator", None
            )
            total_bytes = getattr(accelerator, "vram_total_bytes", None)
            credited_bytes = vram[node_id].in_bytes + reclaimed_bytes
            if isinstance(total_bytes, int) and total_bytes > 0:
                credited_bytes = min(total_bytes, credited_bytes)
            vram[node_id] = Memory.from_bytes(credited_bytes)
        return memory, reserve_instance_vram(
            vram,
            self._telemetry_view.node_system,
            remaining,
            unified_memory_gpu_nodes=unified_nodes,
            node_resources=self._telemetry_view.node_resources,
            package_needs=self.state.engine_package_needs,
        )

    def _reset_steward_upgrade(self) -> None:
        """Forget one in-progress best-brain convergence attempt."""
        self._steward_upgrade_model = None
        self._steward_upgrade_stable_since = None
        self._steward_upgrade_prestaged_model = None
        self._steward_upgrade_idle_since = None

    def _steward_model_download_completed(
        self, node_id: NodeId, shard_metadata: ShardMetadata
    ) -> bool:
        """Whether one node reports this exact completed steward shard."""
        return any(
            isinstance(progress, DownloadCompleted)
            and progress.node_id == node_id
            and progress.shard_metadata == shard_metadata
            for progress in self._effective_downloads().get(node_id, ())
        )

    async def _maintain_steward_upgrade(
        self,
        steward_id: InstanceId,
        preference: tuple[str, ...],
    ) -> None:
        """Converge an existing steward upward without creating a standby.

        A better brain must remain placeable for five minutes. Its exact target
        shards are then staged while the current steward keeps serving. Once
        staging is complete and the current steward has been idle/Ready for
        thirty seconds, the old placement is removed; the ordinary exactly-one
        invariant places the already-staged successor on the following tick.
        """
        if self._steward_upgrade_replacing_instance == steward_id:
            return
        now = time.monotonic()
        if now < self._steward_upgrade_retry_after:
            return
        current = self.state.instances.get(steward_id)
        if current is None:
            self._reset_steward_upgrade()
            return
        current_model = str(current.shard_assignments.model_id)
        try:
            current_index = preference.index(current_model)
        except ValueError:
            current_index = len(preference)

        candidate_model: ModelId | None = None
        candidate_instance: Instance | None = None
        instances_without_steward = {
            instance_id: instance
            for instance_id, instance in self.state.instances.items()
            if instance_id != steward_id
        }
        replacement_memory, replacement_vram = self._steward_replacement_memory_inputs(
            current
        )
        for model_ref in preference[:current_index]:
            try:
                placed = await self._place_steward_model(
                    model_ref,
                    instances_without_steward,
                    replacement_memory,
                    replacement_vram,
                )
            except (PlacementError, PlacementInfoPendingError):
                continue
            if placed is None:
                continue
            new_instances = [
                instance
                for instance_id, instance in placed.items()
                if instance_id not in instances_without_steward
            ]
            if len(new_instances) != 1:
                continue
            candidate_model = ModelId(model_ref)
            candidate_instance = new_instances[0]
            break

        if candidate_model is None or candidate_instance is None:
            self._reset_steward_upgrade()
            return
        if self._steward_upgrade_model != candidate_model:
            self._reset_steward_upgrade()
            self._steward_upgrade_model = candidate_model
            self._steward_upgrade_stable_since = now
            logger.info(
                f"Better steward brain {candidate_model} is placeable; "
                "waiting for topology stability before staging"
            )
            return
        stable_since = self._steward_upgrade_stable_since
        if (
            stable_since is None
            or now - stable_since < STEWARD_UPGRADE_STABILITY_SECONDS
        ):
            return

        required_shards: list[tuple[NodeId, ShardMetadata]] = []
        for (
            node_id,
            runner_id,
        ) in candidate_instance.shard_assignments.node_to_runner.items():
            shard = candidate_instance.shard_assignments.runner_to_shard[runner_id]
            if isinstance(shard, RpcDonorShardMetadata):
                continue
            required_shards.append((node_id, shard))
        if self._steward_upgrade_prestaged_model != candidate_model:
            for node_id, shard in required_shards:
                if self._steward_model_download_completed(node_id, shard):
                    continue
                await self.download_command_sender.send(
                    ForwarderDownloadCommand(
                        origin=self._system_id,
                        command=StartDownload(
                            target_node_id=node_id,
                            shard_metadata=shard,
                        ),
                    )
                )
            self._steward_upgrade_prestaged_model = candidate_model
            logger.info(f"Prestaging better steward brain {candidate_model}")
            return
        if any(
            not self._steward_model_download_completed(node_id, shard)
            for node_id, shard in required_shards
        ):
            return

        runner_ids = current.shard_assignments.node_to_runner.values()
        idle_ready = bool(current.shard_assignments.node_to_runner) and all(
            isinstance(self.state.runners.get(runner_id), RunnerReady)
            for runner_id in runner_ids
        )
        if idle_ready:
            idle_ready = not any(
                getattr(task, "instance_id", None) == steward_id
                and getattr(task, "task_status", None)
                in (TaskStatus.Pending, TaskStatus.Running)
                for task in self.state.tasks.values()
            )
        if not idle_ready:
            self._steward_upgrade_idle_since = None
            return
        if self._steward_upgrade_idle_since is None:
            self._steward_upgrade_idle_since = now
            return
        if now - self._steward_upgrade_idle_since < STEWARD_UPGRADE_IDLE_SECONDS:
            return

        logger.info(
            f"Replacing steward {current_model} with staged better brain "
            f"{candidate_model}"
        )
        self._steward_upgrade_replacing_instance = steward_id
        self._steward_upgrade_retry_after = now + STEWARD_UPGRADE_RETRY_COOLDOWN_SECONDS
        await self._teardown_steward_instances([steward_id])
        self._reset_steward_upgrade()

    async def _teardown_steward_instances(
        self, instance_ids: Sequence[InstanceId]
    ) -> None:
        """Tear down steward placements with full lifecycle hygiene.

        Fails any in-flight tasks first (the TaskFailed-before-removal
        invariant), emits the deletion transition events, and forwards
        download cancellations so an in-flight steward-model download does
        not keep occupying disk and bandwidth after its instance is gone —
        the same steps the ordinary DeleteInstance path performs.
        """
        for task_failed in orphaned_task_failure_events(self.state, set(instance_ids)):
            await self._queue_control_event(task_failed)
        survivors = dict(self.state.instances)
        for instance_id in instance_ids:
            survivors = delete_instance(
                DeleteInstance(instance_id=instance_id), survivors
            )
        for cmd in cancel_unnecessary_downloads(survivors, self._effective_downloads()):
            await self.download_command_sender.send(
                ForwarderDownloadCommand(origin=self._system_id, command=cmd)
            )
        for event in get_transition_events(
            self.state.instances, survivors, self.state.tasks
        ):
            await self._queue_control_event(event)

    async def _event_processor(self) -> None:
        with self.local_event_receiver as local_events:
            async for local_event in local_events:
                # Discard all events not from our session
                if local_event.session != self.session_id:
                    continue
                if not is_persistable_control_event(local_event.event):
                    if self._should_warn_for_non_control_event(
                        local_event.origin,
                        type(local_event.event),
                        now=time.monotonic(),
                    ):
                        # Envelope events (NodeGatheredInfo and friends) all
                        # share one event name; without the payload type the
                        # warning cannot identify WHICH reading keeps landing
                        # on the wrong plane (#633).
                        rejected = local_event.event
                        payload: object | None = None
                        if isinstance(rejected, NodeGatheredInfo):
                            payload = rejected.info
                        elif isinstance(rejected, NodeDownloadProgress):
                            payload = rejected.download_progress
                        payload_note = (
                            f" carrying {type(payload).__name__}"
                            if payload is not None
                            else ""
                        )
                        logger.warning(
                            "Rejected non-control event before ordering/indexing: "
                            f"{type(local_event.event).__name__}{payload_note} "
                            f"from {local_event.origin}"
                        )
                    self._multi_buffer.skip(local_event.origin_idx, local_event.origin)
                else:
                    self._multi_buffer.ingest(
                        local_event.origin_idx,
                        local_event.event,
                        local_event.origin,
                    )
                for incoming in self._multi_buffer.drain():
                    event = _order_text_cancellation(self.state, incoming)
                    if event is None:
                        continue
                    if isinstance(event, TaskDeleted):
                        for command_id in self.command_task_mapping.pop_task(
                            event.task_id
                        ):
                            self._realtime_instance_by_command.pop(command_id, None)

                    if isinstance(event, TaskFailed) or (
                        isinstance(event, TaskStatusUpdated)
                        and event.task_status
                        not in (TaskStatus.Pending, TaskStatus.Running)
                    ):
                        for command_id in self.command_task_mapping.commands_for_task(
                            event.task_id
                        ):
                            # Terminal task state is authoritative even if
                            # the owning API disappears before TaskFinished.
                            # Preserve command mapping for eventual deletion.
                            self._realtime_instance_by_command.pop(command_id, None)

                    # Refuse to index task-lifecycle events that are state
                    # no-ops (the task is already gone). Without this cap a
                    # single misbehaving emitter could mint unbounded
                    # status/delete events for dead tasks — each one indexed,
                    # persisted, and broadcast cluster-wide — drowning
                    # replicas and starving liveness into election churn
                    # (#278; observed at ~800 events/s, 12k+ events for one
                    # task). Ordering makes this safe: TaskCreated is always
                    # indexed before any follower can reference the task, so
                    # an unknown task_id here is necessarily stale. The
                    # command-mapping sweep above still runs — it is
                    # in-memory hygiene, not amplification.
                    if (
                        isinstance(event, (TaskStatusUpdated, TaskDeleted, TaskFailed))
                        and event.task_id not in self.state.tasks
                    ):
                        logger.debug(
                            f"Dropping no-op task event for unknown task: "
                            f"{type(event).__name__}({event.task_id})"
                        )
                        continue

                    logger.opt(lazy=True).debug(
                        "Master indexing event: {}", lambda _e=event: str(_e)[:100]
                    )
                    indexed = IndexedEvent(event=event, idx=len(self._event_log))
                    self._apply_indexed_event(indexed)

                    event._master_time_stamp = datetime.now(tz=timezone.utc)  # pyright: ignore[reportPrivateUsage]
                    if isinstance(event, NodeGatheredInfo):
                        event.when = str(datetime.now(tz=timezone.utc))

                    self._append_event_log(event)
                    await self._send_event(indexed)
                    await self._persist_snapshot()
                    while self._pending_pin_events:
                        await self._queue_control_event(self._pending_pin_events.pop(0))

                # drain() advances ordering before its events have been applied.
                # Publish consumption only after the entire batch has completed,
                # including persistence and intentionally skipped no-op updates.
                previous_consumed = self._consumed_local_indices
                self._consumed_local_indices = {
                    source: buffer.next_idx_to_release - 1
                    for source, buffer in self._multi_buffer.stores.items()
                }
                if self._local_event_consumed is not None:
                    for source, through_idx in self._consumed_local_indices.items():
                        if through_idx > previous_consumed.get(source, -1):
                            # Self-master no-ops must retire even while the
                            # remote receipt actor/topic is blocked in egress.
                            # This in-process effect performs no network send.
                            await self._local_event_consumed(
                                source, through_idx, len(self._event_log)
                            )

    async def _local_receipt_processor(
        self,
        sender: Sender[LocalEventReceipt],
        receiver: Receiver[tuple[str | None, LocalEventReceipt]],
    ) -> None:
        """Answer bounded retry probes without indexing stale task updates.

        Requests are authenticated to their requesting peer. Responses carry
        only consumed ordering metadata and use a separate backpressured actor
        so a blocked reply cannot stall the master's event processor.
        """
        with receiver as requests:
            async for origin, request in requests:
                if (
                    request.kind != "request"
                    or request.session_id != self.session_id
                    or not (
                        origin == str(request.requester)
                        or (origin is None and request.requester == self.node_id)
                    )
                ):
                    continue
                consumed = self._consumed_local_indices.get(request.source, -1)
                if consumed < 0:
                    continue
                await sender.send(
                    LocalEventReceipt(
                        kind="response",
                        requester=request.requester,
                        source=request.source,
                        session_id=self.session_id,
                        through_idx=consumed,
                        next_global_idx=len(self._event_log),
                    )
                )

    def _schedule_event_log_replay(self, since_idx: int) -> None:
        """Coalesce replay requests onto one paced background worker."""

        active_next = self._active_replay_next_idx
        active_end = self._active_replay_end_idx
        if (
            active_next is not None
            and active_end is not None
            and active_next <= since_idx < active_end
        ):
            # The active replay has not sent this index yet, so its existing pass
            # will satisfy the request without another broadcast of the same tail.
            return
        if self._pending_replay_start_idx is None:
            self._pending_replay_start_idx = since_idx
        else:
            self._pending_replay_start_idx = min(
                self._pending_replay_start_idx, since_idx
            )
        if self._replay_worker_running:
            return
        self._replay_worker_running = True
        self._tg.start_soon(self._drain_event_log_replays)

    async def _drain_event_log_replays(self) -> None:
        """Serve coalesced replay requests without blocking command processing."""

        try:
            while self._pending_replay_start_idx is not None:
                requested_start = self._pending_replay_start_idx
                self._pending_replay_start_idx = None
                await self._serve_event_log_replay(requested_start)
        finally:
            self._active_replay_next_idx = None
            self._active_replay_end_idx = None
            self._replay_worker_running = False

    async def _serve_event_log_replay(self, requested_start: int) -> None:
        """Broadcast one retained replay tail in bounded, paced chunks."""

        retained_start = max(requested_start, self._event_log.start_idx)
        replay_start = min(retained_start, len(self._event_log))
        if requested_start < self._event_log.start_idx:
            logger.warning(
                "Requested replay index predates retained master tail; "
                f"serving from {replay_start} instead of {requested_start}"
            )
        elif requested_start > len(self._event_log):
            logger.debug(
                "Requested replay index is beyond the current master tail; "
                f"serving an empty range at {replay_start}"
            )
        replay_end = min(
            replay_start + EVENT_LOG_REPLAY_BATCH_SIZE,
            len(self._event_log),
        )
        self._active_replay_next_idx = replay_start
        self._active_replay_end_idx = replay_end
        replayed = 0
        for idx, event in enumerate(
            self._event_log.read_range(replay_start, replay_end),
            start=replay_start,
        ):
            await self._send_event(IndexedEvent(idx=idx, event=event))
            replayed += 1
            self._active_replay_next_idx = idx + 1
            if replayed % EVENT_LOG_REPLAY_CHUNK_SIZE == 0 and idx + 1 < replay_end:
                await anyio.sleep(EVENT_LOG_REPLAY_CHUNK_INTERVAL_SECONDS)
        logger.info(
            "Served paced event-log replay "
            f"(start={replay_start}, end={replay_end}, events={replayed})"
        )

    def _append_event_log(self, event: Event) -> None:
        """Append one decision and warn on sustained idle-state log growth."""

        self._event_log.append(event)
        active_download = any(
            isinstance(progress, DownloadOngoing)
            for progress_values in self._effective_downloads().values()
            for progress in progress_values
        )
        idle = not self.state.tasks and not active_download
        rate = self._event_log_growth_monitor.observe(
            now=time.monotonic(),
            idle=idle,
        )
        if rate is not None:
            logger.warning(
                "Event log is growing during an idle cluster state "
                f"({rate:.1f} events/min over "
                f"{self._event_log_growth_monitor.window_seconds:.0f}s); "
                "inspect periodic control-plane event sources before replay pressure accumulates"
            )

    # This function is re-entrant, take care!
    async def _send_event(self, event: IndexedEvent):
        # Convenience method since this line is ugly
        await self.global_event_sender.send(
            GlobalForwarderEvent(
                origin=self.node_id,
                origin_idx=event.idx,
                session=self.session_id,
                event=event.event,
            )
        )

    async def _state_sync_processor(self) -> None:
        with self.state_sync_receiver as messages:
            async for message in messages:
                if message.kind != "request":
                    continue
                if message.session_id != self.session_id:
                    continue

                config_yaml = self._load_state_sync_config_yaml()
                logger.info(
                    f"Serving state snapshot to {message.requester}: "
                    f"{len(self.state.instances)} instance(s), "
                    f"last_event_applied_idx={self.state.last_event_applied_idx}"
                )
                await self.state_sync_sender.send(
                    StateSyncMessage(
                        kind="response",
                        requester=message.requester,
                        session_id=self.session_id,
                        snapshot=StateSnapshot(
                            session_id=self.session_id,
                            last_event_applied_idx=self.state.last_event_applied_idx,
                            state=self.state,
                        ),
                        config_yaml=config_yaml,
                    )
                )

    def _load_state_sync_config_yaml(self) -> str | None:
        """Return a config payload for bootstrap responses.

        ``hf_token`` rides along: a node joining the fleet adopts the elected
        master's token so downloads work everywhere without per-node token
        entry (the fabric is PSK-encrypted and trusted by doctrine). A blank
        token is dropped so it can never clobber a joining node's real one.
        ``model_trust`` remains stripped as deprecated compatibility state.
        Read/parse failures are treated as non-fatal so bootstrap requests
        cannot crash master coordination.
        """

        config_path = resolve_config_path()
        if not config_path.exists():
            return None

        try:
            config_text = config_path.read_text()
            decoded_config = cast(object, yaml.safe_load(config_text))
        except Exception as exc:
            logger.opt(exception=exc).warning(
                "Failed to read local config for state-sync response"
            )
            return None

        if decoded_config is None:
            return None

        if not isinstance(decoded_config, dict):
            logger.warning(
                "Ignoring non-object config while preparing state-sync response"
            )
            return None

        raw_config = cast(dict[object, object], decoded_config)
        sanitized_config: JsonObject = {
            str(key): copy.deepcopy(value) for key, value in raw_config.items()
        }
        from skulk.store.config import normalized_hf_token

        if normalized_hf_token(sanitized_config.get("hf_token")) is None:
            sanitized_config.pop("hf_token", None)
        sanitized_config.pop("model_trust", None)
        model_store = sanitized_config.get("model_store")
        from skulk.store.config import node_matches_store_host

        # The address was resolved when this master started. Advertise it only
        # while the settings still name this node as the store host: a fresh
        # master that has since adopted the cluster's configured settings must
        # not send joiners to its own first-start store.
        if (
            self._state_sync_store_http_host is not None
            and isinstance(model_store, dict)
            and node_matches_store_host(
                str(cast("dict[str, object]", model_store).get("store_host", "")),
                str(self.node_id),
            )
        ):
            model_store["store_http_host"] = self._state_sync_store_http_host
        from skulk.store.config import (
            local_config_is_first_start,
            mark_first_start_config,
        )

        payload = yaml.safe_dump(
            sanitized_config,
            default_flow_style=False,
            sort_keys=False,
        )
        # Settings nobody configured travel marked, so a joining node with
        # configured settings keeps them (see refuses_first_start_config).
        # Judged like the store-host broadcast: by this node's own file, so a
        # first-start file an earlier release wrote without its header is
        # marked too.
        return (
            mark_first_start_config(payload)
            if local_config_is_first_start(config_path)
            else payload
        )

    async def _persist_snapshot(self, force: bool = False) -> None:
        snapshot_idx = self.state.last_event_applied_idx
        if snapshot_idx < 0:
            return
        if not force and (
            snapshot_idx - self._last_snapshot_idx < self._snapshot_event_cadence
        ):
            return
        if snapshot_idx == self._last_snapshot_idx:
            return

        snapshot = StateSnapshot(
            session_id=self.session_id,
            last_event_applied_idx=snapshot_idx,
            state=self.state,
        )
        try:
            self._snapshot_store.write(snapshot)
        except Exception as exc:
            logger.opt(exception=exc).warning("Failed to persist state snapshot")
            return

        # Keep a bounded overlap after the latest durable snapshot so a
        # follower that bootstrapped from a recently served snapshot can still
        # replay the missing tail even if another snapshot is persisted before
        # its replay request arrives.
        keep_from_idx = max(
            snapshot.last_event_applied_idx + 1 - REPLAY_TAIL_RETENTION_EVENTS,
            0,
        )
        self._event_log.compact(keep_from_idx)
        self._last_snapshot_idx = snapshot.last_event_applied_idx
