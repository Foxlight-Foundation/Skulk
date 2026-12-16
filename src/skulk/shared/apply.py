import copy
from collections.abc import Mapping, Sequence
from datetime import datetime

from loguru import logger

from skulk.shared.backends import package_engine_of
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_pins import put_engine_package_pin
from skulk.shared.types.events import (
    AceStepPreparationCompleted,
    AceStepPreparationRequested,
    AudioCppPreparationCompleted,
    AudioCppPreparationRequested,
    ChunkGenerated,
    CustomModelCardAdded,
    CustomModelCardDeleted,
    DemucsPreparationCompleted,
    DemucsPreparationRequested,
    DepartedPlacementsChanged,
    EnginePackageChangeCompleted,
    EnginePackageChangeRequested,
    EnginePackageNeedStated,
    EnginePackageOperationCancelRequested,
    EnginePackageOperationCompleted,
    EnginePackageOperationRequested,
    EnginePackagePinRefused,
    EnginePackagePinSet,
    Event,
    IndexedEvent,
    InputChunkReceived,
    InstanceCreated,
    InstanceDeleted,
    InstanceFailureRecorded,
    ModelEngineOptionsSet,
    ModelEngineOrderChanged,
    ModelTrustApprovalChanged,
    NodeDownloadProgress,
    NodeGatheredInfo,
    NodeTimedOut,
    RestartRecoveryCompleted,
    RestartRecoveryStarted,
    RunnerStatusUpdated,
    StagedModelEvicted,
    StateSnapshotHydrated,
    StewardActionProposalChanged,
    TaskAcknowledged,
    TaskCreated,
    TaskDeleted,
    TaskFailed,
    TaskStatusUpdated,
    TestEvent,
    TopologyEdgeCreated,
    TopologyEdgeDeleted,
    TracesCollected,
    TracesMerged,
    TracingStateChanged,
)
from skulk.shared.types.profiling import (
    NodeNetworkInfo,
    NodeResources,
    NodeThunderboltInfo,
    ThunderboltBridgeStatus,
)
from skulk.shared.types.state import State
from skulk.shared.types.steward_actions import steward_action_proposal_is_prunable
from skulk.shared.types.tasks import Task, TaskId, TaskStatus
from skulk.shared.types.topology import Connection, RDMAConnection
from skulk.shared.types.worker.downloads import (
    DownloadCompleted,
    DownloadFailed,
    DownloadOngoing,
    DownloadPending,
    DownloadProgress,
)
from skulk.shared.types.worker.instances import (
    INSTANCE_FAILURE_HISTORY_LIMIT,
    Instance,
    InstanceId,
)
from skulk.shared.types.worker.runners import RunnerId, RunnerShutdown, RunnerStatus
from skulk.utils.info_gatherer.info_gatherer import (
    LinuxGpuMetrics,
    MacmonMetrics,
    MacThunderboltConnections,
    MacThunderboltIdentifiers,
    MactopMetrics,
    MemoryUsage,
    MiscData,
    NodeCapabilities,
    NodeCapabilityNodes,
    NodeConfig,
    NodeDiskUsage,
    NodeHeartbeat,
    NodeNetworkInterfaces,
    NodePairingGateway,
    RdmaCtlStatus,
    StaticNodeInformation,
    ThunderboltBridgeInfo,
)


def event_apply(event: Event, state: State) -> State:
    """Apply an event to state."""
    match event:
        case (
            TestEvent()
            | AudioCppPreparationRequested()
            | AudioCppPreparationCompleted()
            | DemucsPreparationRequested()
            | DemucsPreparationCompleted()
            | AceStepPreparationRequested()
            | AceStepPreparationCompleted()
            | EnginePackageChangeRequested()
            | EnginePackageChangeCompleted()
            | EnginePackagePinRefused()
            | EnginePackageOperationRequested()
            | EnginePackageOperationCancelRequested()
            | EnginePackageOperationCompleted()
            | ChunkGenerated()
            | TaskAcknowledged()
            | InputChunkReceived()
            | TracesCollected()
            | TracesMerged()
            | CustomModelCardAdded()
            | CustomModelCardDeleted()
        ):  # Pass-through events that don't modify state
            return state
        case InstanceCreated():
            return apply_instance_created(event, state)
        case InstanceFailureRecorded():
            return apply_instance_failure_recorded(event, state)
        case InstanceDeleted():
            return apply_instance_deleted(event, state)
        case NodeTimedOut():
            return apply_node_timed_out(event, state)
        case NodeDownloadProgress():
            return apply_node_download_progress(event, state)
        case StagedModelEvicted():
            return apply_staged_model_evicted(event, state)
        case NodeGatheredInfo():
            return apply_node_gathered_info(event, state)
        case RunnerStatusUpdated():
            return apply_runner_status_updated(event, state)
        case EnginePackageNeedStated():
            return apply_engine_package_need_stated(event, state)
        case TaskCreated():
            return apply_task_created(event, state)
        case TaskDeleted():
            return apply_task_deleted(event, state)
        case TaskFailed():
            return apply_task_failed(event, state)
        case TaskStatusUpdated():
            return apply_task_status_updated(event, state)
        case TopologyEdgeCreated():
            return apply_topology_edge_created(event, state)
        case TopologyEdgeDeleted():
            return apply_topology_edge_deleted(event, state)
        case TracingStateChanged():
            return state.model_copy(update={"tracing_enabled": event.enabled})
        case ModelEngineOrderChanged():
            return apply_model_engine_order_changed(event, state)
        case ModelEngineOptionsSet():
            return apply_model_engine_options_set(event, state)
        case EnginePackagePinSet():
            return apply_engine_package_pin_set(event, state)
        case ModelTrustApprovalChanged():
            approvals = set(state.model_trust_approved_remote_code_identities)
            if event.approved:
                approvals.add(event.trust_identity)
            else:
                approvals.discard(event.trust_identity)
            return state.model_copy(
                update={
                    "model_trust_approved_remote_code_identities": tuple(
                        sorted(approvals)
                    )
                }
            )
        case StewardActionProposalChanged():
            proposals = dict(state.steward_action_proposals)
            proposals[event.proposal.proposal_id] = event.proposal
            # Retain the newest bounded audit window without discarding work
            # that a promoted master can still recover.
            if len(proposals) > 128:
                as_of = (
                    event.proposal.dispatched_at
                    or event.proposal.decided_at
                    or event.proposal.created_at
                )
                terminal = sorted(
                    (
                        proposal
                        for proposal in proposals.values()
                        if steward_action_proposal_is_prunable(proposal, as_of)
                    ),
                    key=lambda proposal: proposal.created_at,
                )
                for proposal in terminal[: len(proposals) - 128]:
                    proposals.pop(proposal.proposal_id, None)
            return state.model_copy(update={"steward_action_proposals": proposals})
        case RestartRecoveryStarted():
            update: dict[str, object] = {
                "restart_recovery_placements": event.placements
            }
            if event.intents is not None:
                update["restart_recovery_intents"] = event.intents
            return state.model_copy(update=update)
        case DepartedPlacementsChanged():
            return state.model_copy(update={"departed_placements": event.departed})
        case RestartRecoveryCompleted():
            return state.model_copy(
                update={
                    "restart_recovery_pending": False,
                    "restart_recovery_placements": None,
                    "restart_recovery_intents": None,
                }
            )
        case StateSnapshotHydrated():
            return _sanitize_snapshot_downloads(event.state)


def _sanitize_snapshot_downloads(snapshot: State) -> State:
    """Remove legacy transient download progress from one durable snapshot."""

    downloads = {
        node_id: [
            progress
            for progress in progresses
            if isinstance(progress, (DownloadCompleted, DownloadFailed))
        ]
        for node_id, progresses in snapshot.downloads.items()
    }
    downloads = {
        node_id: progresses for node_id, progresses in downloads.items() if progresses
    }
    return snapshot.model_copy(update={"downloads": downloads})


def apply_instance_failure_recorded(
    event: InstanceFailureRecorded, state: State
) -> State:
    """Apply one retained instance failure without mutating existing state.

    Args:
        event: Persisted terminal failure to add to recent operator history.
        state: Immutable cluster state to copy.

    Returns:
        A copied state with the failure first, any older record for the same
        instance removed, and the history constrained to its fixed bound.
    """
    retained = (
        failure
        for failure in state.instance_failures
        if failure.instance_id != event.failure.instance_id
    )
    return state.model_copy(
        update={
            "instance_failures": (event.failure, *retained)[
                :INSTANCE_FAILURE_HISTORY_LIMIT
            ],
        }
    )


def apply(state: State, event: IndexedEvent) -> State:
    if isinstance(event.event, StateSnapshotHydrated):
        assert event.event.state.last_event_applied_idx == event.idx
        return _sanitize_snapshot_downloads(event.event.state)

    # Just to test that events are only applied in correct order
    if state.last_event_applied_idx != event.idx - 1:
        logger.warning(
            f"Expected event {state.last_event_applied_idx + 1} but received {event.idx}"
        )
    assert state.last_event_applied_idx == event.idx - 1
    new_state: State = event_apply(event.event, state)
    return new_state.model_copy(update={"last_event_applied_idx": event.idx})


def apply_node_download_progress(event: NodeDownloadProgress, state: State) -> State:
    """Apply only durable download outcomes to event-sourced state.

    ``DownloadOngoing`` is accepted solely for replay compatibility with older
    logs and has no state effect. ``DownloadPending`` represents a rare durable
    reset/start decision and removes an older terminal outcome. Current progress
    itself lives in ``TelemetryView``.
    """
    dp = event.download_progress
    node_id = dp.node_id

    current = list(state.downloads.get(node_id, ()))

    if isinstance(dp, DownloadOngoing):
        return state
    if isinstance(dp, DownloadPending):
        retained = [
            existing_dp
            for existing_dp in current
            if existing_dp.shard_metadata.model_card.model_id
            != dp.shard_metadata.model_card.model_id
        ]
        if len(retained) == len(current):
            return state
        new_downloads = dict(state.downloads)
        if retained:
            new_downloads[node_id] = retained
        else:
            new_downloads.pop(node_id, None)
        return state.model_copy(update={"downloads": new_downloads})
    assert isinstance(dp, (DownloadCompleted, DownloadFailed))

    replaced = False
    for i, existing_dp in enumerate(current):
        # TODO(ciaran): deduplicate by model_id for now. Will need to use
        # shard_metadata again when pipeline and tensor downloads differ.
        # For now this is fine
        if (
            existing_dp.shard_metadata.model_card.model_id
            == dp.shard_metadata.model_card.model_id
        ):
            current[i] = dp
            replaced = True
            break

    if not replaced:
        current.append(dp)

    new_downloads: Mapping[NodeId, Sequence[DownloadProgress]] = {
        **state.downloads,
        node_id: current,
    }
    return state.model_copy(update={"downloads": new_downloads})


def apply_staged_model_evicted(event: StagedModelEvicted, state: State) -> State:
    """Drop a store-deleted model's download entries from every node (#427).

    The model's staged copies are being removed from worker disk; dropping every
    download entry for the model (any ``DownloadProgress`` variant, keyed by
    model id) keeps State honest so the planner re-stages on a future placement
    instead of dispatching a load at deleted files. Nodes that had no copy are
    untouched; a node left with no downloads drops its key, matching how an empty
    download set is otherwise represented.
    """
    removed = False
    new_downloads: dict[NodeId, Sequence[DownloadProgress]] = {}
    for node_id, progresses in state.downloads.items():
        kept = [
            dp
            for dp in progresses
            if dp.shard_metadata.model_card.model_id != event.model_id
        ]
        if len(kept) != len(progresses):
            removed = True
        if kept:
            new_downloads[node_id] = kept
    if not removed:
        return state
    return state.model_copy(update={"downloads": new_downloads})


def apply_task_created(event: TaskCreated, state: State) -> State:
    new_tasks: Mapping[TaskId, Task] = {**state.tasks, event.task_id: event.task}
    return state.model_copy(update={"tasks": new_tasks})


def apply_task_deleted(event: TaskDeleted, state: State) -> State:
    new_tasks: Mapping[TaskId, Task] = {
        tid: task for tid, task in state.tasks.items() if tid != event.task_id
    }
    return state.model_copy(update={"tasks": new_tasks})


def apply_task_status_updated(event: TaskStatusUpdated, state: State) -> State:
    if event.task_id not in state.tasks:
        # maybe should raise
        return state

    update: dict[str, TaskStatus | None] = {
        "task_status": event.task_status,
    }
    if event.task_status != TaskStatus.Failed:
        update["error_type"] = None
        update["error_message"] = None

    updated_task = state.tasks[event.task_id].model_copy(update=update)
    new_tasks: Mapping[TaskId, Task] = {**state.tasks, event.task_id: updated_task}
    return state.model_copy(update={"tasks": new_tasks})


def apply_task_failed(event: TaskFailed, state: State) -> State:
    if event.task_id not in state.tasks:
        # maybe should raise
        return state

    # Failed is terminal: the runner supervisor's terminal-status set and the
    # master's orphaned-task sweep both rely on a failed task not being
    # re-processed — without the status flip the sweep would re-emit
    # TaskFailed for a lingering task every plan pass.
    updated_task = state.tasks[event.task_id].model_copy(
        update={
            "task_status": TaskStatus.Failed,
            "error_type": event.error_type,
            "error_message": event.error_message,
        }
    )
    new_tasks: Mapping[TaskId, Task] = {**state.tasks, event.task_id: updated_task}
    return state.model_copy(update={"tasks": new_tasks})


def apply_instance_created(event: InstanceCreated, state: State) -> State:
    instance = event.instance
    new_instances: Mapping[InstanceId, Instance] = {
        **state.instances,
        instance.instance_id: instance,
    }
    return state.model_copy(update={"instances": new_instances})


def apply_instance_deleted(event: InstanceDeleted, state: State) -> State:
    new_instances: Mapping[InstanceId, Instance] = {
        iid: inst for iid, inst in state.instances.items() if iid != event.instance_id
    }
    # Drop the deleted instance's runner records too. Runner records are
    # otherwise only removed by a terminal RunnerStatusUpdated(RunnerShutdown),
    # but that final status is unreliably delivered: the worker's Shutdown
    # handler cancels the supervisor's event forwarder (runner.shutdown()) as
    # soon as the Shutdown task completes/times out, often before the runner
    # process's RunnerShutdown is forwarded — and on a master-failover teardown
    # the forwarder is torn down outright. Every instance delete therefore
    # leaked one RunnerShuttingDown record per rank, growing State.runners
    # without bound. Cleaning them here makes deletion atomic and independent of
    # that handshake (mirrors apply_node_timed_out, which already prunes an
    # affected instance's runners). The actual process teardown is driven
    # separately by the Shutdown task, so dropping the status record early is
    # safe.
    deleted = state.instances.get(event.instance_id)
    update: dict[str, object] = {"instances": new_instances}
    if deleted is not None:
        doomed_runner_ids = set(deleted.shard_assignments.runner_to_shard.keys())
        if doomed_runner_ids:
            update["runners"] = {
                rid: rs
                for rid, rs in state.runners.items()
                if rid not in doomed_runner_ids
            }
            if not doomed_runner_ids.isdisjoint(state.engine_package_needs):
                update["engine_package_needs"] = {
                    rid: need
                    for rid, need in state.engine_package_needs.items()
                    if rid not in doomed_runner_ids
                }
    return state.model_copy(update=update)


def apply_runner_status_updated(event: RunnerStatusUpdated, state: State) -> State:
    if isinstance(event.runner_status, RunnerShutdown):
        new_runners: Mapping[RunnerId, RunnerStatus] = {
            rid: rs for rid, rs in state.runners.items() if rid != event.runner_id
        }
        return state.model_copy(update={"runners": new_runners})
    # Don't resurrect a record for a runner that no longer belongs to any
    # instance. During teardown the worker emits a RunnerShuttingDown status that
    # races behind InstanceDeleted; without this guard it re-adds a runner record
    # that then never receives its terminal RunnerShutdown (that final status is
    # routinely lost when the supervisor's event forwarder is cancelled on
    # shutdown), so State.runners grows without bound. A status update for a live
    # runner always has its instance present (CreateRunner is planned only after
    # the instance exists, and events apply in order), so this only drops the
    # post-deletion stragglers.
    runner_belongs_to_an_instance = any(
        event.runner_id in instance.shard_assignments.runner_to_shard
        for instance in state.instances.values()
    )
    if not runner_belongs_to_an_instance:
        return state
    new_runners = {
        **state.runners,
        event.runner_id: event.runner_status,
    }
    return state.model_copy(update={"runners": new_runners})


def apply_engine_package_need_stated(
    event: EnginePackageNeedStated, state: State
) -> State:
    """Record what an engine package said one placed load takes.

    The figure is kept only for a runner that belongs to a current placement
    and is served by an engine package. A figure that arrives after its
    placement was removed, or names a built-in engine's runner, is dropped,
    so memory accounting for built-in engines can never be changed this way.
    A later figure for the same runner replaces the earlier one.
    """
    shard = next(
        (
            instance.shard_assignments.runner_to_shard[event.runner_id]
            for instance in state.instances.values()
            if event.runner_id in instance.shard_assignments.runner_to_shard
        ),
        None,
    )
    if shard is None or package_engine_of(shard.resolved_backend or "") is None:
        return state
    if state.engine_package_needs.get(event.runner_id) == event.need_bytes:
        return state
    return state.model_copy(
        update={
            "engine_package_needs": {
                **state.engine_package_needs,
                event.runner_id: event.need_bytes,
            }
        }
    )


def apply_model_engine_order_changed(
    event: ModelEngineOrderChanged, state: State
) -> State:
    """Set or clear one model's person-set engine order.

    An empty order is treated as a clear, so State never holds a model with
    an order that ranks nothing.
    """
    orders = dict(state.model_engine_orders)
    if event.engine_order:
        orders[event.model_id] = tuple(event.engine_order)
    else:
        orders.pop(event.model_id, None)
    return state.model_copy(update={"model_engine_orders": orders})


def apply_model_engine_options_set(event: ModelEngineOptionsSet, state: State) -> State:
    """Set or clear stored engine package options for ``(model_id, backend_key)``."""
    options = {
        model_id: {key: copy.deepcopy(val) for key, val in per_backend.items()}
        for model_id, per_backend in state.model_engine_options.items()
    }
    if event.engine_options:
        per_backend = options.setdefault(event.model_id, {})
        per_backend[event.backend_key] = copy.deepcopy(dict(event.engine_options))
    else:
        per_backend = options.get(event.model_id)
        if per_backend is not None:
            per_backend.pop(event.backend_key, None)
            if not per_backend:
                options.pop(event.model_id, None)
    return state.model_copy(update={"model_engine_options": options})


def apply_engine_package_pin_set(event: EnginePackagePinSet, state: State) -> State:
    """Apply a revisioned pin or explicit unpin tombstone monotonically."""
    pins = put_engine_package_pin(state.engine_package_pins, event.pin)
    if pins == state.engine_package_pins:
        return state
    return state.model_copy(update={"engine_package_pins": pins})


def apply_node_timed_out(event: NodeTimedOut, state: State) -> State:
    topology = state.topology.copy()
    topology.remove_node(event.node_id)
    affected_instance_ids = {
        instance_id
        for instance_id, instance in state.instances.items()
        if event.node_id in instance.shard_assignments.node_to_runner
    }
    affected_runner_ids = {
        runner_id
        for instance_id in affected_instance_ids
        for runner_id in state.instances[instance_id].shard_assignments.runner_to_shard
    }
    instances = {
        instance_id: instance
        for instance_id, instance in state.instances.items()
        if instance_id not in affected_instance_ids
    }
    runners = {
        runner_id: runner_status
        for runner_id, runner_status in state.runners.items()
        if runner_id not in affected_runner_ids
    }
    engine_package_needs = {
        runner_id: need
        for runner_id, need in state.engine_package_needs.items()
        if runner_id not in affected_runner_ids
    }
    tasks = {
        task_id: task
        for task_id, task in state.tasks.items()
        if task.instance_id not in affected_instance_ids
    }
    last_seen = {
        key: value for key, value in state.last_seen.items() if key != event.node_id
    }
    downloads = {
        key: value for key, value in state.downloads.items() if key != event.node_id
    }
    # Clean up the connectivity mappings still held in State. The telemetry-plane
    # readings (node_memory/node_system since slice 2; node_identities/node_disk/
    # node_rdma_ctl since slice 3) are pruned from TelemetryView via
    # record_membership_from_event, not here.
    node_network = {
        key: value for key, value in state.node_network.items() if key != event.node_id
    }
    node_thunderbolt = {
        key: value
        for key, value in state.node_thunderbolt.items()
        if key != event.node_id
    }
    node_thunderbolt_bridge = {
        key: value
        for key, value in state.node_thunderbolt_bridge.items()
        if key != event.node_id
    }
    # Only recompute cycles if the leaving node had TB bridge enabled
    leaving_node_status = state.node_thunderbolt_bridge.get(event.node_id)
    leaving_node_had_tb_enabled = (
        leaving_node_status is not None and leaving_node_status.enabled
    )
    thunderbolt_bridge_cycles = (
        topology.get_thunderbolt_bridge_cycles(node_thunderbolt_bridge, node_network)
        if leaving_node_had_tb_enabled
        else [list(cycle) for cycle in state.thunderbolt_bridge_cycles]
    )
    return state.model_copy(
        update={
            "instances": instances,
            "runners": runners,
            "engine_package_needs": engine_package_needs,
            "tasks": tasks,
            "downloads": downloads,
            "topology": topology,
            "last_seen": last_seen,
            "node_network": node_network,
            "node_thunderbolt": node_thunderbolt,
            "node_thunderbolt_bridge": node_thunderbolt_bridge,
            "thunderbolt_bridge_cycles": thunderbolt_bridge_cycles,
        }
    )


def apply_node_gathered_info(event: NodeGatheredInfo, state: State) -> State:
    info = event.info
    topology = state.topology
    # Only discovery and RDMA replacement write to the graph. Even an empty
    # connections report can remove previously advertised RDMA edges.
    if not topology.contains_node(event.node_id) or isinstance(
        info, MacThunderboltConnections
    ):
        topology = topology.copy()
        topology.add_node(event.node_id)

    # Build update dict with only the mappings that change
    update: dict[str, object] = {
        "last_seen": {
            **state.last_seen,
            event.node_id: datetime.fromisoformat(event.when),
        },
        "topology": topology,
    }

    match info:
        # Memory and the system profile moved to the telemetry plane (#279
        # slice 2): workers now gossip them on the TELEMETRY topic into the
        # TelemetryView, off the event log. These cases stay only to keep the
        # match exhaustive and to no-op a legacy event from an un-upgraded
        # worker during a rolling upgrade (its readings ride telemetry once it
        # restarts on the new binary). last_seen is still bumped above.
        case MactopMetrics() | MacmonMetrics() | LinuxGpuMetrics():
            # GPU/SoC readings ride the telemetry plane (#279 / accelerator
            # telemetry), not the event log; applied to TelemetryView, not State.
            # Kept as explicit no-op cases so the GatheredInfo match stays
            # exhaustive and a stray log-path delivery is harmless.
            pass
        case MemoryUsage():
            pass
        case NodeDiskUsage():
            # Telemetry plane since #279 slice 3 — applied to TelemetryView, not
            # State. A NodeGatheredInfo still bumps last_seen above, but the
            # reading no longer rides the event log (workers fork it to the
            # TELEMETRY topic; a legacy event from an un-upgraded worker no-ops).
            pass
        case NodeConfig():
            pass
        case NodeCapabilities():
            # Telemetry-plane only (fabric-citizenship): extension-advertised
            # capability tags ride the TELEMETRY topic into the TelemetryView,
            # never the event log. No-op here so the GatheredInfo match stays
            # exhaustive; a stray log-path delivery is harmless.
            pass
        case NodeCapabilityNodes():
            # Same plane, same reasoning: capability-node summaries feed the
            # topology from the TelemetryView and never enter State.
            pass
        case NodePairingGateway():
            # Same plane: which node holds the phone-pairing relay route lives
            # in the TelemetryView and never enters State.
            pass
        case NodeHeartbeat():
            # Dedicated liveness belongs only in TelemetryView. This legacy
            # event path remains a no-op so the GatheredInfo union is exhaustive.
            pass
        case MiscData():
            # Telemetry plane since #279 slice 3 (identity friendly-name).
            pass
        case StaticNodeInformation():
            # Telemetry plane since #279 slice 3 (identity static info).
            pass
        case NodeNetworkInterfaces():
            update["node_network"] = {
                **state.node_network,
                event.node_id: NodeNetworkInfo(interfaces=info.ifaces),
            }
        case MacThunderboltIdentifiers():
            update["node_thunderbolt"] = {
                **state.node_thunderbolt,
                event.node_id: NodeThunderboltInfo(interfaces=info.idents),
            }
        case MacThunderboltConnections():
            conn_map = {
                tb_ident.domain_uuid: (nid, tb_ident.rdma_interface)
                for nid in state.node_thunderbolt
                for tb_ident in state.node_thunderbolt[nid].interfaces
            }
            as_rdma_conns = [
                Connection(
                    source=event.node_id,
                    sink=conn_map[tb_conn.sink_uuid][0],
                    edge=RDMAConnection(
                        source_rdma_iface=conn_map[tb_conn.source_uuid][1],
                        sink_rdma_iface=conn_map[tb_conn.sink_uuid][1],
                    ),
                )
                for tb_conn in info.conns
                if tb_conn.source_uuid in conn_map
                if tb_conn.sink_uuid in conn_map
            ]
            topology.replace_all_out_rdma_connections(event.node_id, as_rdma_conns)
        case ThunderboltBridgeInfo():
            new_tb_bridge: dict[NodeId, ThunderboltBridgeStatus] = {
                **state.node_thunderbolt_bridge,
                event.node_id: info.status,
            }
            update["node_thunderbolt_bridge"] = new_tb_bridge
            # Only recompute cycles if the enabled status changed
            old_status = state.node_thunderbolt_bridge.get(event.node_id)
            old_enabled = old_status.enabled if old_status else False
            new_enabled = info.status.enabled
            if old_enabled != new_enabled:
                update["thunderbolt_bridge_cycles"] = (
                    topology.get_thunderbolt_bridge_cycles(
                        new_tb_bridge, state.node_network
                    )
                )
        case RdmaCtlStatus():
            # Telemetry plane since #279 slice 3 (rdma-ctl status).
            pass
        case NodeResources():
            # NodeResources travels the telemetry plane (#279), not the event
            # log — the worker routes it to the TELEMETRY topic and it lands in
            # TelemetryView, never here. Kept as an explicit no-op so the match
            # over GatheredInfo stays exhaustive and a stray log-path delivery
            # is harmless rather than a crash.
            pass

    return state.model_copy(update=update)


def apply_topology_edge_created(event: TopologyEdgeCreated, state: State) -> State:
    topology = state.topology.copy()
    topology.add_connection(event.conn)
    return state.model_copy(update={"topology": topology})


def apply_topology_edge_deleted(event: TopologyEdgeDeleted, state: State) -> State:
    topology = state.topology.copy()
    topology.remove_connection(event.conn)
    # TODO: Clean up removing the reverse connection
    # An edge can be the first state event mentioning a peer (a session edge
    # for a connection that authenticated before the peer ever published
    # NodeGatheredInfo), and add_connection mints a topology node for it. If
    # that peer dies before its first publish it never stamps last_seen, so
    # the master's timeout loop can never reap it and it would linger as a
    # floating phantom member. When the last edge POINTING AT such a
    # never-a-member node is deleted, drop the node itself: in-edges are
    # what live observers maintain toward the peer, while any out-edges are
    # the dead peer's own emissions that nobody remains to delete (they
    # would otherwise pin the phantom forever) and removal clears them.
    # Real members always carry last_seen and are reaped by NodeTimedOut
    # instead (#671).
    # Reap seeds with both endpoints and cascades: removing a phantom
    # clears its dangling out-edges, which can orphan further never-member
    # nodes those edges pointed at, including nodes that are not endpoints
    # of this event at all. Reaping a node here is safe even if it is
    # actually alive: session-edge EMISSION is membership-gated on the
    # worker side, so a node without last_seen has no legitimate live edges
    # in state to lose, and a live node whose entry was removed wrongly is
    # re-added by its NodeGatheredInfo and re-edged by its peers' self-heal
    # sweeps within seconds (PR #674 review rounds).
    candidates: list[NodeId] = [event.conn.sink, event.conn.source]
    while candidates:
        candidate = candidates.pop()
        if (
            candidate in state.last_seen
            or not topology.contains_node(candidate)
            or not topology.node_has_no_incoming_edges(candidate)
        ):
            continue
        unblocked = [conn.sink for conn in topology.out_edges(candidate)]
        topology.remove_node(candidate)
        candidates.extend(unblocked)
    return state.model_copy(update={"topology": topology})
