import random
import re
import time
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from copy import deepcopy
from typing import ClassVar, Final, Literal, Sequence, TypeAlias
from uuid import UUID

from pydantic import JsonValue

from skulk.engines.compatibility import (
    evaluate_card_descriptor_compatibility,
    model_artifact_identity,
    model_primary_operation,
    node_conditions_for_backend,
    node_descriptors_by_build,
    selected_package_build_for_tag,
)
from skulk.engines.descriptor import (
    EngineOptionsError,
    EnginePackageDescriptor,
    canonical_options_digest,
    resolve_engine_options,
    verify_stamped_engine_options,
)
from skulk.engines.dialect import negotiated_chat_features
from skulk.engines.load_results import scoped_refusal_matches
from skulk.master.placement_utils import (
    SPEECH_CPU_LANE,
    Cycle,
    CycleMemoryDiagnostics,
    filter_cycles_by_memory,
    get_llama_rpc_donor_endpoints,
    get_mlx_jaccl_coordinators,
    get_mlx_jaccl_devices_matrix,
    get_mlx_ring_hosts_by_node,
    get_shard_assignments,
    get_shard_assignments_for_llama_rpc,
    get_single_host_native_music_shard_assignments,
    get_single_host_separation_shard_assignments,
    get_single_host_video_shard_assignments,
    get_smallest_cycles,
)
from skulk.provisioning.ace_step_inventory import ACE_STEP_PACKAGES
from skulk.shared.backends import (
    ACE_STEP_COMPUTE_BACKENDS,
    EngineType,
    backend_hardware_present,
    describe_backend_hardware,
    engine_of,
    engine_supports_multi_node,
    expand_engine_backends,
    memory_settings_key,
    package_engine_of,
    platform_compatible_backends,
    resolve_node_backend,
    runtime_backends_for_builds,
)
from skulk.shared.data_plane_health import zenoh_isolated_nodes
from skulk.shared.models.capabilities import (
    family_predates_in_process_llama_cpp,
    resolve_model_capability_profile,
)
from skulk.shared.models.engine_memory_settings import EngineMemorySettings
from skulk.shared.models.memory_estimate import (
    KV_CONTEXT_BUDGET_TOKENS,
    MAX_REQUESTED_CONTEXT_TOKENS,
    MIN_REQUESTED_CONTEXT_TOKENS,
    backend_offloads_to_vram,
    estimate_shard_footprint,
    gpu_working_set_ceiling,
    instance_context_token_limit,
    shard_fraction_of_model,
    shard_preallocates_kv_upfront,
)
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelId,
    card_serves_embeddings,
    card_serves_speech,
    model_engine_requirements,
    registry_compatible_backends_for_node,
    same_authorized_model_card,
)
from skulk.shared.models.native_music_admission import (
    NativeMusicPlacementAssessment,
    assess_native_music_placement,
)
from skulk.shared.models.package_residency import (
    RESERVATION_READER,
    file_reservation,
    reservations_enabled,
)
from skulk.shared.models.remote_code_approval import (
    remote_code_approval_required,
    remote_code_trust_identity,
)
from skulk.shared.topology import Topology
from skulk.shared.types.commands import (
    CancelDownload,
    CreateInstance,
    DeleteInstance,
    DownloadCommand,
    PlaceInstance,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_options import (
    ModelEngineOptionsMap,
    model_engine_options_for_backend,
)
from skulk.shared.types.engine_orders import (
    layered_engine_order,
    model_engine_order,
)
from skulk.shared.types.engine_pins import EnginePackagePinMap
from skulk.shared.types.events import (
    Event,
    InstanceCreated,
    InstanceDeleted,
    TaskStatusUpdated,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import (
    MemoryUsage,
    NodeNetworkInfo,
    NodeResources,
)
from skulk.shared.types.tasks import Task, TaskId, TaskStatus
from skulk.shared.types.worker.downloads import (
    DownloadCompleted,
    DownloadFailed,
    DownloadOngoing,
    DownloadPending,
    DownloadProgress,
)
from skulk.shared.types.worker.instances import (
    Instance,
    InstanceId,
    InstanceMeta,
    LlamaRpcInstance,
    MlxJacclInstance,
    MlxRingInstance,
    instance_meta_of,
)
from skulk.shared.types.worker.runners import RunnerId, ShardAssignments
from skulk.shared.types.worker.shards import (
    RpcDonorShardMetadata,
    Sharding,
    ShardMetadata,
    TensorShardMetadata,
)

# Ring/coordinator/donor listener ports are drawn from a band BELOW every
# OS's default ephemeral range: macOS assigns outgoing-connection local ports
# from 49152-65535 and Linux from 32768-60999, so the band must sit under
# 32768 to be safe on a heterogeneous fleet. Picking listener ports inside
# the ephemeral range made bind collisions a background hazard: any outgoing
# socket on the placement node (store transfers run exactly when placements
# happen) could hold the chosen port, the port is immutable on the instance,
# so every runner retry failed with EADDRINUSE until the crash breaker gave
# up (observed live in the e2e battery: [ring] Couldn't bind socket
# (error: 48) on a node that was mid store-download). In this band the only
# possible collisions are other Skulk listeners, which the caller excludes
# via live-instance ports.
_PLACEMENT_PORT_RANGE: Final = (24000, 31999)


def random_ephemeral_port(
    in_use_ports: AbstractSet[int] | None = None,
) -> int:
    """Pick a listener port for a placement, avoiding known in-use ports.

    ``in_use_ports`` should carry every live instance's ports so concurrent
    placements cannot collide with each other; the band itself keeps OS
    outgoing sockets out of play. Random probing first (cheap, no bias), then
    a deterministic scan under pressure. A truly exhausted band (8k live
    listener ports, beyond any real deployment) raises PlacementError rather
    than knowingly returning an in-use port.
    """
    low, high = _PLACEMENT_PORT_RANGE
    for _ in range(64):
        port = random.randint(low, high)
        if not in_use_ports or port not in in_use_ports:
            return port
    assert in_use_ports is not None  # 64 misses require a non-empty set
    for port in range(low, high + 1):
        if port not in in_use_ports:
            return port
    raise PlacementError(
        f"No free placement listener port in {low}-{high}: "
        f"{len(in_use_ports)} ports are claimed by live instances."
    )


def _listener_ports_in_use(
    instances: Mapping[InstanceId, Instance],
) -> set[int]:
    """Every listener port claimed by live (or just-minted) instances.

    Fed to :func:`random_ephemeral_port` so concurrent placements cannot
    collide with each other inside the reserved placement port band.
    """
    ports: set[int] = set()
    for existing in instances.values():
        if isinstance(existing, MlxRingInstance):
            ports.add(existing.ephemeral_port)
            continue
        endpoints = (
            existing.jaccl_coordinators.values()
            if isinstance(existing, MlxJacclInstance)
            else existing.donor_endpoints.values()
        )
        for endpoint in endpoints:
            _, _, port_text = endpoint.rpartition(":")
            if port_text.isdigit():
                ports.add(int(port_text))
    return ports


def served_context_window(
    assignments: ShardAssignments,
    ceiling: int | None,
    *,
    requested: int | None,
    served_default: int | None,
) -> int | None:
    """Context window to stamp on a placement, given its memory-fit ceiling.

    ``ceiling`` is the largest window the placement can hold (memory fit,
    card maximum, engine caps). A caller's ``requested`` window is honored
    exactly when it fits and refused when it does not, so an operator never
    gets a silently different window than the one asked for. Without a
    request, an engine that reserves its whole window at load
    (``shard_preallocates_kv_upfront``) takes ``served_default`` so it does
    not commit memory for the card's full context; MLX, which grows its
    cache per request, keeps the full ceiling.

    Raises:
        PlacementError: The requested window exceeds what the placement holds.
    """
    if requested is not None:
        if ceiling is not None and requested > ceiling:
            raise PlacementError(
                f"The requested context of {requested} tokens exceeds the "
                f"{ceiling} tokens this placement can hold; request at most "
                f"{ceiling} or place on nodes with more free memory"
            )
        return requested
    if served_default is not None and any(
        shard_preallocates_kv_upfront(shard)
        for shard in assignments.runner_to_shard.values()
    ):
        return served_default if ceiling is None else min(ceiling, served_default)
    return ceiling


def _vllm_placement_build(backend: str, resources: NodeResources) -> str | None:
    """Bind either public placement path to the advertised installed/first-use recipe."""
    build = resources.engine_builds.get(
        backend
    ) or resources.installable_engine_builds.get(backend)
    if build is None and backend in resources.on_demand_backends:
        raise PlacementError("vLLM placement lacks its installable runtime recipe")
    return build


def _speech_placement_build(backend: str, resources: NodeResources) -> str | None:
    """Return the audio.cpp speech build a lane runs, or would install."""
    return resources.engine_builds.get(backend) or (
        resources.installable_engine_builds.get(backend)
        if backend in resources.on_demand_backends
        else None
    )


def _resolve_bare_speech_shard(
    shard: ShardMetadata,
    resources: NodeResources | None,
    engine_order: tuple[str, ...],
) -> ShardMetadata:
    """Give an exact speech shard that names only the engine a lane and build.

    The bare engine names no compute lane, so nothing could bind a build to
    it or admit its memory, while the runner would start the best lane the
    node has. It is resolved here the way an unstamped shard is, among the
    speech lanes only, so the later footprint check sees the lane that runs.

    Raises:
        PlacementError: The node has no speech lane for the card, or the
            shard names a build other than that lane's.
    """
    lane = (
        None
        if resources is None
        else resolve_node_backend(
            frozenset(
                tag
                for tag in _card_platform_backends(shard.model_card, resources)
                if engine_of(tag) == "audio_cpp_speech"
            ),
            engine_order,
            resources.backends,
        )
    )
    if resources is None or lane is None or lane == "audio_cpp_speech":
        raise PlacementError(
            "Exact speech placement names no compute lane this node has"
        )
    build = _speech_placement_build(lane, resources)
    if build is None or shard.resolved_engine_build not in (None, build):
        raise PlacementError(
            "Exact speech placement lacks a verified engine build for its lane"
        )
    return shard.model_copy(
        update={"resolved_backend": lane, "resolved_engine_build": build}
    )


def _comfy_placement_build(
    card: ModelCard, backend: str, resources: NodeResources
) -> str | None:
    """Bind new LTX instances to an issued overlay while retaining ordinary base use."""
    from skulk.provisioning.comfy_extension import extension_for_build

    installed = resources.engine_builds.get(backend) or resources.engine_builds.get(
        "comfy"
    )
    offered = resources.installable_engine_builds.get(backend)
    if card.family == "ltx-2.5":
        if extension_for_build(offered) is not None:
            return offered
        return installed or offered
    # A base-only family has no reason to acquire the LTX node wheel merely
    # because another instance installed it on the same physical node.
    return (
        installed.partition("/extension@sha256:")[0] if installed is not None else None
    )


def _effective_vram_for_resolved_backends(
    node_vram: Mapping[NodeId, Memory] | None,
    shared_gpu_memory: Mapping[NodeId, Memory] | None,
    resolved_backends: Mapping[NodeId, str | None],
) -> Mapping[NodeId, Memory] | None:
    # A node placed on the speech engine's CPU lane loads into system RAM,
    # whatever GPU its other engines use, so it leaves the VRAM map here as
    # it does in the cycle filter.
    host_lanes = {
        node_id
        for node_id, backend in resolved_backends.items()
        if backend == SPEECH_CPU_LANE
    }
    if host_lanes and node_vram:
        node_vram = {
            node_id: memory
            for node_id, memory in node_vram.items()
            if node_id not in host_lanes
        }
    if not shared_gpu_memory:
        return node_vram
    merged: dict[NodeId, Memory] = dict(node_vram or {})
    added = False
    for node_id, backend in resolved_backends.items():
        if (
            node_id not in merged
            and node_id in shared_gpu_memory
            and backend_offloads_to_vram(backend)
        ):
            merged[node_id] = shared_gpu_memory[node_id]
            added = True
    return merged if added else node_vram


def add_instance_to_placements(
    command: CreateInstance,
    topology: Topology,
    current_instances: Mapping[InstanceId, Instance],
    node_memory: Mapping[NodeId, MemoryUsage],
    node_vram: Mapping[NodeId, Memory] | None = None,
    unified_memory_gpu_nodes: AbstractSet[NodeId] | None = None,
    approved_remote_code_identities: AbstractSet[str] | None = None,
    node_resources: Mapping[NodeId, NodeResources] | None = None,
    native_music_commitments: Mapping[InstanceId, Instance] | None = None,
    model_engine_orders: Mapping[ModelId, Sequence[str]] | None = None,
    package_needs: Mapping[RunnerId, int] | None = None,
    shared_gpu_memory: Mapping[NodeId, Memory] | None = None,
    engine_package_pins: EnginePackagePinMap | None = None,
    *,
    model_engine_options: ModelEngineOptionsMap | None = None,
    engine_options: Mapping[str, JsonValue] | None = None,
    engine_descriptors: Mapping[str, EnginePackageDescriptor] | None = None,
) -> Mapping[InstanceId, Instance]:
    """Validate and add one caller-specified exact instance placement.

    Args:
        command: Exact instance creation request.
        topology: Current cluster topology.
        current_instances: Existing authoritative placements.
        node_memory: Current node memory observations.
        node_vram: Current discrete-GPU memory observations.
        unified_memory_gpu_nodes: Nodes whose GPU allocations use system RAM.
        approved_remote_code_identities: Deprecated legacy approval set retained
            for compatibility with older call sites.
        node_resources: Advertised engines used to resolve unstamped exact shards.
        native_music_commitments: Complete deduplicated pending and committed
            native-admission owners; generic node_memory is already reserved.
        package_needs: What an engine package said a placed load takes, by
            runner (``State.engine_package_needs``). Native music admission
            reads raw observations, so it charges these itself.
        model_engine_orders: Each person-set engine order by model name. It
            ranks the engine for a shard that names none; a stamped shard
            keeps the engine it names.

    Returns:
        Existing placements plus the validated, memory-stamped instance.

    Raises:
        PlacementModelCardIdentityError: If a shard card identifies a model
            other than the assignment alias.
    """
    # TODO: validate against topology

    # Stamp the memory-derived context-admission ceiling, same as the
    # place_instance path (#279 slice 2). A client-supplied exact placement
    # usually omits contextTokenLimit; without this it would get only the
    # card-limit backfill (BaseInstance validator), and since runners now trust
    # the stamped value instead of recomputing from per-node RAM, a prompt that
    # fits the card but not the hosting node could reach MLX instead of a clean
    # context_length_exceeded. instance_context_token_limit falls back to the
    # card's advertised context_length whenever ANY hosting node's ram_total is
    # still unknown, so a transient missing reading yields the card guard rather
    # than None (review catch on #292).
    assignments = command.instance.shard_assignments
    launch_order = command.instance.engine_order or None
    require_instance_model_card_identity(command.instance)
    music_instance = any(
        shard.model_card.music is not None
        for shard in assignments.runner_to_shard.values()
    )
    native_music_instance = any(
        shard.model_card.music is not None and shard.model_card.music.native is not None
        for shard in assignments.runner_to_shard.values()
    )
    separation_instance = any(
        shard.model_card.separation is not None
        for shard in assignments.runner_to_shard.values()
    )
    if separation_instance and (
        len(assignments.node_to_runner) != 1
        or len(assignments.runner_to_shard) != 1
        or isinstance(command.instance, LlamaRpcInstance)
    ):
        raise PlacementError(
            "Source separation requires one complete single-host model runner"
        )
    if separation_instance and any(
        shard.world_size != 1
        or shard.device_rank != 0
        or shard.start_layer != 0
        or shard.end_layer != shard.model_card.n_layers
        or shard.n_layers != shard.model_card.n_layers
        for shard in assignments.runner_to_shard.values()
    ):
        raise PlacementError("Source separation cannot load a partial model shard")
    if len(assignments.node_to_runner) != 1 and music_instance:
        raise PlacementError("Music instances require exactly one node")
    if music_instance and isinstance(command.instance, LlamaRpcInstance):
        raise PlacementError("Music instances cannot use llama.cpp RPC placement")
    if music_instance and len(assignments.runner_to_shard) != 1:
        raise PlacementError("Music instances require exactly one runner shard")
    if native_music_instance and any(
        shard.world_size != 1
        or shard.device_rank != 0
        or shard.start_layer != 0
        or shard.end_layer != shard.model_card.n_layers
        or shard.n_layers != shard.model_card.n_layers
        for shard in assignments.runner_to_shard.values()
    ):
        raise PlacementError("Native music requires one complete model shard")
    require_instance_model_code_approval(
        command.instance,
        approved_remote_code_identities,
    )
    if node_resources is not None and engine_package_pins:
        node_resources = with_engine_package_pins(node_resources, engine_package_pins)
    if node_resources is not None:
        node_resources = _profile_ready_resources(
            topology, node_resources, engine_package_pins
        )
    if not isinstance(command.instance, LlamaRpcInstance):
        resolved_shards = dict(assignments.runner_to_shard)
        for node_id, runner_id in assignments.node_to_runner.items():
            shard = resolved_shards[runner_id]
            resources = (node_resources or {}).get(node_id)
            if (
                shard.model_card.music is not None
                and shard.model_card.music.native is not None
            ):
                assessment = _assess_native_music_node(
                    shard.model_card,
                    node_id,
                    resources,
                    current_instances
                    if native_music_commitments is None
                    else native_music_commitments,
                    explicit_backend=shard.resolved_backend,
                    node_is_unified=node_id in (unified_memory_gpu_nodes or ()) or None,
                    engine_order=_engine_order(
                        shard.model_card, model_engine_orders, launch_order
                    ),
                    package_needs=package_needs,
                )
                build = "ace_step@sha256:" + assessment.policy.payload_sha256
                if (
                    shard.resolved_engine_build is not None
                    and shard.resolved_engine_build != build
                ):
                    raise PlacementError(
                        "Explicit native music build differs from live verified resources"
                    )
                if (
                    shard.native_music_policy is not None
                    and shard.native_music_policy != assessment.policy
                ):
                    raise PlacementError(
                        "Explicit native music policy differs from the current card/library"
                    )
                resolved_shards[runner_id] = shard.model_copy(
                    update={
                        "resolved_backend": assessment.policy.backend,
                        "resolved_engine_build": build,
                        "native_music_policy": assessment.policy,
                    }
                )
                continue
            if shard.model_card.separation is not None:
                if resources is None:
                    raise PlacementInfoPendingError(
                        "Verified native separation backend telemetry is required before placement"
                    )
                ready = _card_platform_backends(shard.model_card, resources)
                backend = shard.resolved_backend or resolve_node_backend(
                    ready,
                    _engine_order(shard.model_card, model_engine_orders, launch_order),
                    resources.backends,
                )
                if backend is None or backend not in ready:
                    raise PlacementInfoPendingError(
                        "Prepare a compatible native separation package before placement"
                    )
                build = resources.engine_builds.get(backend)
                assert build is not None
                if (
                    shard.resolved_engine_build is not None
                    and shard.resolved_engine_build != build
                ):
                    raise PlacementError(
                        "Explicit native separation build differs from live verified resources"
                    )
                resolved_shards[runner_id] = shard.model_copy(
                    update={
                        "resolved_backend": backend,
                        "resolved_engine_build": build,
                    }
                )
                continue
            if shard.model_card.music is not None:
                if resources is None:
                    raise PlacementError(
                        "Ready audio.cpp backend telemetry is required for exact music placement"
                    )
                supported = _card_platform_backends(shard.model_card, resources)
                if not supported or (
                    shard.resolved_backend is not None
                    and shard.resolved_backend not in supported
                ):
                    raise PlacementError(
                        "Exact music placement requires a ready audio.cpp build for the requested lane"
                    )
            if shard.resolved_backend == "audio_cpp_speech":
                resolved_shards[runner_id] = _resolve_bare_speech_shard(
                    shard,
                    resources,
                    _engine_order(shard.model_card, model_engine_orders, launch_order),
                )
                continue
            if shard.resolved_backend is not None:
                if shard.model_card.music is not None:
                    assert resources is not None
                    build = resources.engine_builds.get(shard.resolved_backend)
                    if build is None:
                        raise PlacementError(
                            "Exact music placement lacks a verified engine build"
                        )
                    resolved_shards[runner_id] = shard.model_copy(
                        update={"resolved_engine_build": build}
                    )
                elif (
                    engine_of(shard.resolved_backend) == "vllm"
                    and shard.resolved_engine_build is None
                ):
                    # An exact backend chosen by the client still needs the
                    # same immutable first-use binding as automatic placement.
                    if resources is None:
                        raise PlacementError(
                            "Backend telemetry is required for exact vLLM placement"
                        )
                    build = _vllm_placement_build(shard.resolved_backend, resources)
                    if build is not None:
                        resolved_shards[runner_id] = shard.model_copy(
                            update={"resolved_engine_build": build}
                        )
                elif (
                    engine_of(shard.resolved_backend) == "audio_cpp_speech"
                    and shard.resolved_engine_build is None
                ):
                    # The runner starts only the build its shard names, and an
                    # on-demand install needs it to pick the wheel.
                    build = (
                        _speech_placement_build(shard.resolved_backend, resources)
                        if resources is not None
                        else None
                    )
                    if build is None:
                        raise PlacementError(
                            "Exact speech placement lacks a verified engine build "
                            "for the requested lane"
                        )
                    resolved_shards[runner_id] = shard.model_copy(
                        update={"resolved_engine_build": build}
                    )
                elif (
                    engine_of(shard.resolved_backend) == "comfy"
                    and shard.resolved_engine_build is None
                ):
                    if resources is None:
                        raise PlacementError(
                            "Backend telemetry is required for exact Comfy placement"
                        )
                    build = _comfy_placement_build(
                        shard.model_card, shard.resolved_backend, resources
                    )
                    if build is not None:
                        resolved_shards[runner_id] = shard.model_copy(
                            update={"resolved_engine_build": build}
                        )
                elif package_engine_of(shard.resolved_backend) is not None:
                    if resources is None:
                        raise PlacementError(
                            "Backend telemetry is required for exact engine package placement"
                        )
                    build = resources.engine_builds.get(shard.resolved_backend) or (
                        resources.installable_engine_builds.get(shard.resolved_backend)
                        if shard.resolved_backend in resources.on_demand_backends
                        else None
                    )
                    if build is None:
                        raise PlacementError(
                            "Exact engine package placement lacks a usable or pinned build on the target node"
                        )
                    if (
                        shard.resolved_engine_build is not None
                        and shard.resolved_engine_build != build
                    ):
                        raise PlacementError(
                            f"Engine package {shard.resolved_backend} on {node_id} "
                            f"requires the selected build {build[:12]}"
                        )
                    if shard.resolved_engine_build is None:
                        resolved_shards[runner_id] = shard.model_copy(
                            update={"resolved_engine_build": build}
                        )
                continue
            if resources is None:
                # Production callers always supply resources. Retain the legacy
                # standalone RAM-only helper contract, but never infer a safe
                # CPU engine for a known GPU or a missing production observation.
                if node_resources is not None or node_id in (node_vram or {}):
                    raise PlacementError(
                        "Backend telemetry is required for unresolved exact placement"
                    )
                continue
            # A shard that names no engine is not given a build that refused
            # its model/artifact/operation/options/conditions scope as
            # unsupported. One that names its engine keeps it.
            filtered_for_node, _ = without_scoped_unsupporting_builds(
                {node_id: resources},
                shard.model_card,
                all_node_resources=node_resources or {},
                model_engine_options=model_engine_options,
                launch_overrides=engine_options,
                engine_descriptors=engine_descriptors,
            )
            resources = filtered_for_node[node_id]
            backend = resolve_node_backend(
                _card_platform_backends(shard.model_card, resources)
                if engine_descriptors is None
                else _card_platform_backends(
                    shard.model_card,
                    resources,
                    engine_descriptors=engine_descriptors,
                ),
                _engine_order(shard.model_card, model_engine_orders, launch_order),
                resources.backends,
            )
            if backend is None:
                raise PlacementError("No compatible backend for exact placement")
            # Stamp before deriving context and checking the footprint: otherwise
            # the worker can pick a GPU after admission charged only system RAM.
            updates: dict[str, str] = {"resolved_backend": backend}
            if shard.model_card.music is not None:
                build = resources.engine_builds.get(backend)
                if build is None:
                    raise PlacementError(
                        "Exact music placement lacks a verified engine build"
                    )
                updates["resolved_engine_build"] = build
            if engine_of(backend) == "vllm" and shard.resolved_engine_build is None:
                build = _vllm_placement_build(backend, resources)
                if build is not None:
                    updates["resolved_engine_build"] = build
            if (
                engine_of(backend) == "audio_cpp_speech"
                and shard.resolved_engine_build is None
            ):
                build = _speech_placement_build(backend, resources)
                if build is None:
                    raise PlacementError(
                        "Exact speech placement lacks a verified engine build"
                    )
                updates["resolved_engine_build"] = build
            if engine_of(backend) == "comfy" and shard.resolved_engine_build is None:
                build = _comfy_placement_build(shard.model_card, backend, resources)
                if build is not None:
                    updates["resolved_engine_build"] = build
            if (
                package_engine_of(backend) is not None
                and shard.resolved_engine_build is None
            ):
                build = resources.engine_builds.get(backend) or (
                    resources.installable_engine_builds.get(backend)
                    if backend in resources.on_demand_backends
                    else None
                )
                if build is None:
                    raise PlacementError(
                        "Engine package placement lacks its exact package build"
                    )
                updates["resolved_engine_build"] = build
            resolved_shards[runner_id] = shard.model_copy(update=updates)
        assignments = assignments.model_copy(
            update={"runner_to_shard": resolved_shards}
        )
    if node_resources and len(assignments.node_to_runner) == 1:
        assigned_node, assigned_runner = next(iter(assignments.node_to_runner.items()))
        only_shard = assignments.runner_to_shard[assigned_runner]
        if assigned_node in node_resources and only_shard.world_size == 1:
            node_resources = dict(node_resources)
            node_resources[assigned_node] = _file_settings(
                node_resources[assigned_node],
                only_shard.model_card,
                command.instance.context_token_limit
                if _can_stamp_reservations(topology, node_resources)
                else None,
                model_engine_options,
                engine_options
                if engine_options is not None
                else only_shard.engine_options or None,
            )
    assignments = _stamp_llama_server_settings(assignments, node_resources or {})
    assignments = _stamp_separation_policy(assignments)
    assignments = _stamp_engine_package_options(
        assignments,
        model_engine_options=model_engine_options,
        launch_overrides=engine_options,
        descriptors_by_build=_collect_cluster_descriptors(
            node_resources, engine_descriptors
        ),
    )
    fixed_memory_by_node: dict[NodeId, Memory] = {}
    first_shard = next(iter(assignments.runner_to_shard.values()), None)
    if first_shard is not None:
        card = first_shard.model_card
        projector_size = card.vision.projector_size if card.vision is not None else None
        if projector_size is not None:
            projector_memory = Memory.from_bytes(projector_size)
            if isinstance(command.instance, LlamaRpcInstance):
                fixed_memory_by_node[command.instance.driver_node] = projector_memory
            elif len(assignments.node_to_runner) == 1:
                fixed_memory_by_node[next(iter(assignments.node_to_runner))] = (
                    projector_memory
                )
    ceiling = instance_context_token_limit(
        assignments,
        {
            node_id: node_memory[node_id].ram_total
            for node_id in assignments.node_to_runner
            if node_id in node_memory
        },
        node_vram=_effective_vram_for_resolved_backends(
            node_vram,
            shared_gpu_memory,
            {
                node_id: assignments.runner_to_shard[runner_id].resolved_backend
                for node_id, runner_id in assignments.node_to_runner.items()
            },
        ),
        unified_memory_gpu_nodes=unified_memory_gpu_nodes,
        fixed_memory_by_node=fixed_memory_by_node,
        node_ram_available={
            node_id: node_memory[node_id].ram_available
            for node_id in assignments.node_to_runner
            if node_id in node_memory
        },
    )
    requested_limit = command.instance.context_token_limit
    if requested_limit is not None:
        if requested_limit <= 0:
            raise PlacementError("The requested context token limit must be positive")
        # Exact placement callers may intentionally budget a smaller window than
        # the preview maximum. Raising it silently can multiply load-time KV
        # allocation and defeat the caller's resource plan.
        ceiling = requested_limit if ceiling is None else min(ceiling, requested_limit)
    # An exact placement names its window in contextTokenLimit, not as a
    # request; record the stamped window as the repair intent so a refusal
    # or download-failure re-placement rebuilds the same window instead of
    # falling back to the fleet default. A value outside the request bounds
    # (a tiny memory-limited fit) is left unrecorded; repair then re-derives.
    repair_intent = command.instance.requested_context_tokens
    if (
        repair_intent is None
        and ceiling is not None
        and MIN_REQUESTED_CONTEXT_TOKENS <= ceiling <= MAX_REQUESTED_CONTEXT_TOKENS
    ):
        repair_intent = ceiling
    assignments = _authorize_profiles(
        assignments, ceiling, topology, node_resources or {}
    )
    instance = command.instance.model_copy(
        update={
            "context_token_limit": ceiling,
            "shard_assignments": assignments,
            "requested_context_tokens": repair_intent,
        }
    )
    if not isinstance(instance, LlamaRpcInstance):
        for node_id, runner_id in assignments.node_to_runner.items():
            shard = assignments.runner_to_shard[runner_id]
            if (
                shard.model_card.music is not None
                and shard.model_card.music.native is not None
            ):
                # The raw actual three-pool assessment above already admitted
                # the full model and future workspace. Generic RAM/VRAM inputs
                # are reserved and must not charge that same footprint again.
                continue
            fraction = shard_fraction_of_model(shard)
            _check_file_settings(shard, ceiling)
            uses_vram = backend_offloads_to_vram(shard.resolved_backend)
            # A served speech model on its CPU lane carries a working reserve
            # beyond its weights, like a music model, so it is checked against
            # system memory here too.
            speech_host_lane = shard.resolved_backend == SPEECH_CPU_LANE
            if (
                not uses_vram
                and not music_instance
                and not separation_instance
                and not speech_host_lane
                and not (
                    shard.memory_settings and shard.memory_settings.file_reservation
                )
            ):
                continue
            available = (
                (
                    vram
                    if (vram := (node_vram or {}).get(node_id)) is not None
                    else (shared_gpu_memory or {}).get(node_id)
                )
                if uses_vram
                else (
                    (
                        memory.ram_available
                        if separation_instance
                        and shard.resolved_backend == "demucs-cpu"
                        else min(
                            memory.ram_available,
                            gpu_working_set_ceiling(memory.ram_total),
                        )
                    )
                    if (memory := node_memory.get(node_id)) is not None
                    else None
                )
            )
            if available is None or fraction is None:
                pool = "GPU" if uses_vram else "System"
                raise PlacementError(
                    f"{pool} memory telemetry and a concrete shard are required for exact placement"
                )
            # A context ceiling alone is not a weights admission check: it can
            # become zero, or fall back to the card when KV geometry is absent.
            # Exact placements must not bypass the already-committed GPU budget.
            footprint = estimate_shard_footprint(
                shard.model_card,
                fraction,
                context_budget=ceiling
                if ceiling is not None
                else KV_CONTEXT_BUDGET_TOKENS,
                resolved_backend=shard.resolved_backend,
                llama_server_settings=shard.llama_server_settings,
                memory_settings=shard.memory_settings,
                cache_layer_count=shard.end_layer - shard.start_layer,
            )
            if ceiling == 0 or footprint > available:
                pool = "GPU memory" if uses_vram else "system memory"
                raise PlacementError(f"Insufficient {pool} for the exact placement")
    return {**current_instances, instance.instance_id: instance}


def _assess_native_music_node(
    card: ModelCard,
    node: NodeId,
    resources: NodeResources | None,
    commitments: Mapping[InstanceId, Instance],
    *,
    explicit_backend: str | None = None,
    node_is_unified: bool | None = None,
    engine_order: tuple[str, ...] | None = None,
    package_needs: Mapping[RunnerId, int] | None = None,
) -> NativeMusicPlacementAssessment:
    """Choose a genuinely ready native lane with complete shared fit policy.

    Installed package and actual memory are technical requirements; empirical
    qualification is never a hardware permission list. All candidates use the
    raw native observation rather than generic already-reserved pool inputs.
    ``engine_order`` ranks the ready lanes; without one the card's order does.
    """
    preference = _engine_order(card) if engine_order is None else engine_order
    if resources is None or resources.participation != "full":
        raise PlacementInfoPendingError(
            "Prepare and publish native music resources before placement"
        )
    ready = (
        _card_platform_backends(card, resources)
        & resources.backends - resources.on_demand_backends
    )
    if explicit_backend is not None:
        if explicit_backend not in ready:
            raise PlacementError(
                "Explicit native music backend is not ready or compatible"
            )
        ready = frozenset({explicit_backend})
    reasons: list[str] = []
    refresh_needed = False
    while ready:
        backend = resolve_node_backend(ready, preference, ready)
        assert backend is not None
        try:
            assessed = assess_native_music_placement(
                card,
                backend,
                node,
                resources,
                commitments,
                now_unix_ms=int(time.time() * 1000),
                node_is_unified=node_is_unified,
                package_needs=package_needs,
            )
        except ValueError as error:
            reasons.append(str(error))
        else:
            if assessed.refusal is None:
                return assessed
            reasons.append(assessed.refusal)
            sampled_age = int(time.time() * 1000) - assessed.capacity.sampled_at_unix_ms
            refresh_needed |= (
                assessed.capacity.sampled_at_unix_ms <= 0
                or sampled_age > 120_000
                or sampled_age < -30_000
            )
        ready = ready - {backend}
    if reasons:
        if refresh_needed:
            raise PlacementInfoPendingError(
                "Native music resources need refresh through mount preparation before placement/repair: "
                + "; ".join(dict.fromkeys(reasons))
            )
        raise PlacementError(
            "Native music cannot fit this configuration: "
            + "; ".join(dict.fromkeys(reasons))
        )
    raise PlacementInfoPendingError(
        "Prepare a compatible native music package before placement"
    )


def _stamp_separation_policy(assignments: ShardAssignments) -> ShardAssignments:
    """Bind actual native execution policy; explicit stale policy needs replanning."""
    from skulk.shared.models.separation_runtime import resolve_demucs_policy

    shards = dict(assignments.runner_to_shard)
    for runner_id, shard in shards.items():
        if shard.model_card.separation is None:
            continue
        if shard.resolved_backend is None:
            raise PlacementError("Native separation needs an explicit prepared backend")
        try:
            policy = resolve_demucs_policy(shard.model_card, shard.resolved_backend)
        except ValueError as error:
            raise PlacementError(str(error)) from error
        if shard.separation_policy is not None and shard.separation_policy != policy:
            raise PlacementError(
                "Native separation policy changed; replan before loading"
            )
        shards[runner_id] = shard.model_copy(update={"separation_policy": policy})
    return assignments.model_copy(update={"runner_to_shard": shards})


def _check_file_settings(shard: ShardMetadata, context: int | None) -> None:
    """Decline a changed window or option set after final resolution."""
    bounds = shard.memory_settings.file_reservation if shard.memory_settings else None
    if bounds and (
        context != bounds.profile.context
        or shard.engine_options_digest != bounds.profile.options
    ):
        raise PlacementError("Disk-backed placement changed context or options")


def _profile_ready_resources(
    topology: Topology,
    resources: Mapping[NodeId, NodeResources],
    pins: EnginePackagePinMap | None,
) -> Mapping[NodeId, NodeResources]:
    """Keep built-ins and legacy packages available on mixed-reader clusters."""
    from skulk.engines.compatibility_profiles import has_profile_requirement
    from skulk.engines.profile_authority import readers_ready

    ready = readers_ready(topology, resources)
    filtered = dict(resources)
    for node, row in resources.items():
        descriptors = node_descriptors_by_build(row)
        from skulk.engines.profile_authority import acknowledged_package

        blocked = {
            tag
            for tag in row.backends | row.on_demand_backends
            if (build := selected_package_build_for_tag(row, tag))
            and (descriptor := descriptors.get(build))
            and has_profile_requirement(descriptor, "chat")
            and (not ready or not acknowledged_package(node, row, tag, build, pins))
        }
        if blocked:
            filtered[node] = row.model_copy(
                update={
                    "backends": row.backends - blocked,
                    "on_demand_backends": row.on_demand_backends - blocked,
                    "engine_builds": {
                        k: v for k, v in row.engine_builds.items() if k not in blocked
                    },
                    "installable_engine_builds": {
                        k: v
                        for k, v in row.installable_engine_builds.items()
                        if k not in blocked
                    },
                }
            )
    return filtered


def _authorize_profiles(
    assignments: ShardAssignments,
    context: int | None,
    topology: Topology,
    resources: Mapping[NodeId, NodeResources],
) -> ShardAssignments:
    from skulk.engines.compatibility_profiles import has_profile_requirement
    from skulk.engines.profile_authority import profile_stamp, readers_ready

    shards = dict(assignments.runner_to_shard)
    for node, runner in assignments.node_to_runner.items():
        shard = shards[runner]
        tag = shard.resolved_backend or ""
        build = shard.resolved_engine_build
        info = resources.get(node)
        descriptor = (
            node_descriptors_by_build(info).get(build) if info and build else None
        )
        if descriptor is None or not has_profile_requirement(descriptor, "chat"):
            if shard.engine_profile is not None:
                raise PlacementError("Profile authority cannot apply to this build")
            continue
        if not info or not readers_ready(topology, resources):
            raise PlacementError("Engine profile requires all current readers")
        rows = [
            row
            for row in info.engine_packages
            if row.backend_tag == tag and row.build == build
        ]
        if len(rows) != 1 or rows[0].overhead_bytes is None:
            raise PlacementError("Missing exact engine package report")
        row = rows[0]
        try:
            stamp, _ = profile_stamp(
                shard,
                descriptor,
                context,
                node_id=str(node),
                conditions=node_conditions_for_backend(info, tag),
                pin_revision=row.pin_revision,
                pinned_build=row.pinned_build,
                overhead_bytes=rows[0].overhead_bytes,
            )
        except (ValueError, OSError, EngineOptionsError) as error:
            raise PlacementError("Engine profile authorization unavailable") from error
        if shard.engine_profile is not None and shard.engine_profile != stamp:
            raise PlacementError("Engine profile authorization changed")
        if any(
            refusal.artifact_identity == "profile:" + stamp.digest
            and scoped_refusal_matches(
                refusal,
                model_id=str(shard.model_card.model_id),
                build=build,
                operation="chat",
                options_digest=shard.engine_options_digest,
                node_conditions=stamp.conditions,
            )
            for refusal in row.unsupported_models
        ):
            raise _RefusedProfileError(node, tag)
        shards[runner] = shard.model_copy(update={"engine_profile": stamp})
    return (
        assignments.model_copy(update={"runner_to_shard": shards})
        if shards != assignments.runner_to_shard
        else assignments
    )


def _can_stamp_reservations(
    topology: Topology, resources: Mapping[NodeId, NodeResources]
) -> bool:
    """Require every current reader to understand the replicated reservation."""
    return reservations_enabled() and all(
        node in resources and RESERVATION_READER in resources[node].hardware_classes
        for node in topology.list_nodes()
    )


def _file_settings(
    resources: NodeResources,
    card: ModelCard,
    context: int | None,
    model_options: ModelEngineOptionsMap | None,
    overrides: Mapping[str, JsonValue] | None,
) -> NodeResources:
    """Bind signed bounds to a single candidate without editing node telemetry."""
    settings = dict(resources.engine_memory_settings)
    # A reservation is a derived placement fact, never accepted from telemetry.
    for tag, policy in settings.items():
        if policy.file_reservation is not None:
            settings[tag] = policy.model_copy(update={"file_reservation": None})
    if (
        context
        and {"platform:darwin", RESERVATION_READER} <= resources.hardware_classes
    ):
        for package in resources.engine_packages:
            tag, build = package.backend_tag, package.build
            policy = settings.get(tag)
            if (
                package.status != "active"
                or not build
                or resources.engine_builds.get(tag) != build
                or package.lane != "metal"
                or policy is None
                or policy.package_overhead_bytes is None
                or not package.descriptor
                or tag in resources.on_demand_backends
            ):
                continue
            descriptor = node_descriptors_by_build(resources).get(build)
            options = _effective_options_digest_for_scope(
                card,
                tag,
                descriptor,
                model_engine_options=model_options,
                launch_overrides=overrides,
            )
            bounds = file_reservation(
                descriptor,
                card,
                backend=tag,
                build=build,
                context=context,
                options=options,
            )
            if bounds is not None:
                settings[tag] = policy.model_copy(update={"file_reservation": bounds})
    if settings == resources.engine_memory_settings:
        return resources
    return resources.model_copy(update={"engine_memory_settings": settings})


def _stamp_llama_server_settings(
    assignments: ShardAssignments, resources_by_node: Mapping[NodeId, NodeResources]
) -> ShardAssignments:
    shards = dict(assignments.runner_to_shard)
    has_rpc_donors = any(
        isinstance(shard, RpcDonorShardMetadata) for shard in shards.values()
    )
    for node_id, runner_id in assignments.node_to_runner.items():
        shard = shards[runner_id]
        resources = resources_by_node.get(node_id)
        backend = shard.resolved_backend or ""
        # A package shard is stamped too, so reservations and the worker's
        # load guard count the memory its build declares.
        if engine_of(backend) is not None or package_engine_of(backend) is not None:
            settings = (
                resources.engine_memory_settings.get(
                    memory_settings_key(backend), EngineMemorySettings()
                )
                if resources is not None
                else EngineMemorySettings()
            )
            if "TextGeneration" not in shard.model_card.tasks:
                settings = EngineMemorySettings()
            if settings.file_reservation is not None and (
                len(assignments.node_to_runner) != 1
                or settings.file_reservation.build != shard.resolved_engine_build
            ):
                raise PlacementError(
                    "Whole-file reservation requires one matching engine build"
                )
            if shard.memory_settings is not None and shard.memory_settings != settings:
                raise PlacementError(
                    "Engine/cache settings changed since this exact placement; refresh resources and retry"
                )
            shard = shard.model_copy(update={"memory_settings": settings})
            shards[runner_id] = shard
        if isinstance(shard, RpcDonorShardMetadata):
            # Donors provide memory to the driver's one context; they do not
            # launch a served instance with their own parallel-slot controls.
            continue
        if (
            shard.resolved_backend is None
            and shard.model_card.gguf_cache_geometry is not None
            and not has_rpc_donors
        ):
            # A worker may resolve this shard to a served engine after telemetry
            # catches up. Default or caller-supplied slots cannot authorize that
            # later process's recurrent allocation.
            raise PlacementError(
                "Backend telemetry is required for recurrent memory admission"
            )
        if not has_rpc_donors and (
            shard.resolved_backend is None
            or not shard.resolved_backend.startswith("llama_server")
        ):
            continue
        resources = resources_by_node.get(node_id)
        settings = resources.llama_server_settings if resources is not None else None
        if settings is None and shard.model_card.gguf_cache_geometry is not None:
            raise PlacementError(
                "Serving settings are required for recurrent memory admission"
            )
        # Exact requests cannot substitute client-supplied slot settings for the
        # node's observation. The worker verifies this stamp before spawning.
        shards[runner_id] = shard.model_copy(update={"llama_server_settings": settings})
    return assignments.model_copy(update={"runner_to_shard": shards})


def stamp_shard_engine_options(
    shard: ShardMetadata,
    *,
    descriptor: EnginePackageDescriptor | None = None,
    model_options: Mapping[str, JsonValue] | None = None,
    launch_overrides: Mapping[str, JsonValue] | None = None,
) -> ShardMetadata:
    """Resolve, validate, and stamp engine package options + digest onto ``shard``."""
    try:
        existing_digest = verify_stamped_engine_options(
            shard.engine_options, shard.engine_options_digest
        )
    except EngineOptionsError as error:
        raise PlacementSettingsInvalidError(
            f"Invalid stamped engine options ({error.code}): {error.message}"
        ) from None

    if descriptor is not None:
        base_model_options = (
            model_options
            if model_options is not None
            else (shard.engine_options if shard.engine_options else None)
        )
        try:
            resolved = resolve_engine_options(
                descriptor,
                model_options=base_model_options,
                launch_overrides=launch_overrides,
            )
        except EngineOptionsError as error:
            raise PlacementSettingsInvalidError(
                f"Invalid engine package options ({error.code}): {error.message}"
            ) from None
        if (
            shard.engine_options_digest is not None
            and model_options is None
            and launch_overrides is None
            and shard.engine_options_digest != resolved.options_digest
        ):
            raise PlacementError(
                "Explicit engine_options_digest differs from resolved descriptor options"
            )
        return shard.model_copy(
            update={
                "engine_options": resolved.options,
                "engine_options_digest": resolved.options_digest,
            }
        )

    if model_options is not None or launch_overrides is not None:
        merged: dict[str, JsonValue] = deepcopy(dict(shard.engine_options))
        if model_options is not None:
            merged.update(deepcopy(dict(model_options)))
        if launch_overrides is not None:
            merged.update(deepcopy(dict(launch_overrides)))
        try:
            digest = canonical_options_digest(merged)
        except EngineOptionsError as error:
            raise PlacementSettingsInvalidError(
                f"Invalid engine package options ({error.code}): {error.message}"
            ) from None
        return shard.model_copy(
            update={
                "engine_options": merged,
                "engine_options_digest": digest,
            }
        )

    if existing_digest is not None and shard.engine_options_digest != existing_digest:
        return shard.model_copy(update={"engine_options_digest": existing_digest})
    return shard


def _collect_cluster_descriptors(
    node_resources: Mapping[NodeId, NodeResources] | None,
    explicit: Mapping[str, EnginePackageDescriptor] | None = None,
) -> dict[str, EnginePackageDescriptor]:
    """Merge verified per-build descriptors from cluster telemetry and explicit args."""
    descriptors: dict[str, EnginePackageDescriptor] = {}
    if node_resources:
        for resources in node_resources.values():
            descriptors.update(node_descriptors_by_build(resources))
    if explicit:
        descriptors.update(explicit)
    return descriptors


def _stamp_engine_package_options(
    assignments: ShardAssignments,
    *,
    model_engine_options: ModelEngineOptionsMap | None = None,
    model_options: Mapping[str, JsonValue] | None = None,
    launch_overrides: Mapping[str, JsonValue] | None = None,
    descriptors_by_build: Mapping[str, EnginePackageDescriptor] | None = None,
) -> ShardAssignments:
    shards = dict(assignments.runner_to_shard)
    changed = False
    for runner_id, shard in list(shards.items()):
        backend = shard.resolved_backend or ""
        is_package = package_engine_of(backend) is not None
        if not is_package:
            if shard.engine_options or shard.engine_options_digest is not None:
                try:
                    _ = verify_stamped_engine_options(
                        shard.engine_options, shard.engine_options_digest
                    )
                except EngineOptionsError as error:
                    raise PlacementSettingsInvalidError(
                        f"Invalid stamped engine options ({error.code}): {error.message}"
                    ) from None
            continue
        descriptor = (
            descriptors_by_build.get(shard.resolved_engine_build)
            if descriptors_by_build is not None
            and shard.resolved_engine_build is not None
            else None
        )
        explicit_shard_options = bool(
            shard.engine_options or shard.engine_options_digest is not None
        )
        resolved_model_options = (
            model_options
            if model_options is not None
            else None
            if explicit_shard_options and launch_overrides is None
            else model_engine_options_for_backend(
                model_engine_options, shard.model_card.model_id, backend
            )
        )
        stamped = stamp_shard_engine_options(
            shard,
            descriptor=descriptor,
            model_options=resolved_model_options,
            launch_overrides=launch_overrides,
        )
        if descriptor is not None:
            chat_features = tuple(sorted(negotiated_chat_features(descriptor)))
            if stamped.engine_chat_features != chat_features:
                stamped = stamped.model_copy(
                    update={"engine_chat_features": chat_features}
                )
        if stamped != shard:
            shards[runner_id] = stamped
            changed = True
    if not changed:
        return assignments
    return assignments.model_copy(update={"runner_to_shard": shards})


def _get_node_download_fraction(
    node_id: NodeId,
    model_id: ModelId,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> float:
    """Return the download fraction (0.0–1.0) for a model on a given node."""
    for progress in download_status.get(node_id, []):
        if progress.shard_metadata.model_card.model_id != model_id:
            continue
        match progress:
            case DownloadCompleted():
                return 1.0
            case DownloadOngoing():
                total = progress.download_progress.total.in_bytes
                return (
                    progress.download_progress.downloaded.in_bytes / total
                    if total > 0
                    else 0.0
                )
            case DownloadPending():
                total = progress.total.in_bytes
                return progress.downloaded.in_bytes / total if total > 0 else 0.0
            case DownloadFailed():
                return 0.0
    return 0.0


def _cycle_download_score(
    cycle: Cycle,
    model_id: ModelId,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> float:
    """Sum of download fractions across all nodes in a cycle."""
    return sum(
        _get_node_download_fraction(node_id, model_id, download_status)
        for node_id in cycle
    )


def _cycle_engine_ready_score(
    cycle: Cycle,
    node_resources: Mapping[NodeId, NodeResources],
    compatible_backends: frozenset[str],
) -> int:
    """Prefer a cycle whose nodes already have the model's engine installed.

    A node that installs an engine on demand can serve the model, but its
    first placement waits for a multi-gigabyte install, so a node with the
    engine ready wins when nothing more important separates them. Nodes
    without a resources entry are not counted against the cycle.
    """

    def ready(resources: NodeResources) -> bool:
        installed = resources.backends - resources.on_demand_backends
        # A card may name an engine package by its bare name, which a node
        # advertises only as a lane tag.
        return bool(installed & compatible_backends) or any(
            package_engine_of(tag) in compatible_backends for tag in installed
        )

    return int(
        all(
            ready(resources)
            for node_id in cycle
            if (resources := node_resources.get(node_id)) is not None
        )
    )


def _cycle_backend_preference_score(
    cycle: Cycle,
    node_resources: Mapping[NodeId, NodeResources],
    backend_preference: Sequence[str],
) -> int:
    """Rank a cycle by how well its nodes satisfy the card's backend preference.

    ``backend_preference`` is an ordered list of backend tags (most preferred
    first). The score is ``len(backend_preference) - i`` for the earliest index ``i``
    whose tag is advertised by every node in the cycle that has a resources
    entry, or ``0`` when no preferred tag is satisfiable (and when there is no
    preference at all). Higher is better, so a cycle that can serve the top
    preference outranks one that can only serve a fallback, which in turn
    outranks one that serves none (graceful degradation by construction).

    This is a SOFT signal: ``compatible_backends`` has already hard-filtered the
    candidates, so every cycle here is runnable; this only orders them. Nodes
    without a resources entry yet (gossip warming up) are not counted against a
    preference, matching the optimistic eligibility default elsewhere.

    A built-in engine is advertised under its bare name as well as its
    compute tags, so a preference for the bare name matches by membership. An
    engine package is advertised only under its compute tags, so a preference
    for a package's bare name matches a node that holds any lane of it.
    """
    for index, tag in enumerate(backend_preference):
        names_package = package_engine_of(tag) == tag
        if all(
            tag in (backends := node_resources[node_id].backends)
            or (
                names_package
                and any(package_engine_of(held) == tag for held in backends)
            )
            for node_id in cycle
            if node_id in node_resources
        ):
            return len(backend_preference) - index
    return 0


def _engine_order(
    card: ModelCard,
    model_engine_orders: Mapping[ModelId, Sequence[str]] | None = None,
    launch_order: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """The order that ranks a card's engines for one placement.

    An order given for this launch comes first, then the person's order for
    the model, then the card's own default. Every placement read of the
    card's preference goes through here, so eligibility scoring, memory
    admission and the backend stamped on each shard rank engines the same
    way. With no order given this is exactly the card's preference.
    """
    return layered_engine_order(
        card.placement.backend_preference,
        model_engine_order(model_engine_orders, card.model_id),
        launch_order,
    )


UNSUPPORTED_BY_ENGINE_BUILD_REFUSAL: Final = (
    "An add-on engine refused to load this model as unsupported, and no "
    "other engine on a machine that could take it can run it. The engine is "
    "asked again after that machine restarts or the engine is updated."
)
"""Start of the refusal for a model whose remaining engines all said no."""


def engine_builds_unsupporting(
    node_resources: Mapping[NodeId, NodeResources],
    model_id: ModelId,
    *,
    artifact_identity: str | None = None,
    operation: str | None = None,
    options_digest: str | None = None,
    node_conditions: str | None = None,
) -> frozenset[str]:
    """The engine package builds that refused ``model_id`` as unsupported.

    When scoped fields are present on the refusal and supplied by the caller,
    only refusals matching the exact ``(build, artifact_identity, operation,
    options_digest, node_conditions)`` scope are returned (``CM4``).
    """
    named = str(model_id)[:256]
    return frozenset(
        refusal.build
        for resources in node_resources.values()
        for package in resources.engine_packages
        for refusal in package.unsupported_models
        if scoped_refusal_matches(
            refusal,
            model_id=named,
            artifact_identity=artifact_identity,
            operation=operation,
            options_digest=options_digest,
            node_conditions=node_conditions,
        )
    )


def _effective_options_digest_for_scope(
    card: ModelCard,
    backend_tag: str,
    descriptor: EnginePackageDescriptor | None,
    *,
    model_engine_options: ModelEngineOptionsMap | None,
    launch_overrides: Mapping[str, JsonValue] | None,
) -> str | None:
    """Compute canonical resolved options digest for negative-cache lookup.

    Returns ``None`` when options violate schema bounds so placement proceeds
    to the authoritative ``settings_invalid`` refusal instead of silently
    treating invalid options as a cached incompatibility.
    """
    per_model = model_engine_options_for_backend(
        model_engine_options, card.model_id, backend_tag
    )
    if descriptor is not None:
        try:
            return resolve_engine_options(
                descriptor,
                model_options=per_model,
                launch_overrides=launch_overrides,
            ).options_digest
        except EngineOptionsError:
            return None
    merged: dict[str, JsonValue] = {}
    if per_model:
        merged.update(deepcopy(per_model))
    if launch_overrides:
        merged.update(deepcopy(dict(launch_overrides)))
    try:
        return canonical_options_digest(merged)
    except EngineOptionsError:
        return None


def without_scoped_unsupporting_builds(
    target_node_resources: Mapping[NodeId, NodeResources],
    card: ModelCard,
    *,
    all_node_resources: Mapping[NodeId, NodeResources] | None = None,
    operation: str | None = None,
    model_engine_options: ModelEngineOptionsMap | None = None,
    launch_overrides: Mapping[str, JsonValue] | None = None,
    engine_descriptors: Mapping[str, EnginePackageDescriptor] | None = None,
) -> tuple[Mapping[NodeId, NodeResources], frozenset[str]]:
    """Drop only engine package tags whose exact scope was refused as unsupported.

    Evaluates the full ``CM4`` tuple ``(build, artifact_identity, operation,
    options_digest, node_conditions)`` per node and lane, so a refusal for one
    artifact revision, quantization, build, operation, option set, or node
    condition never poisons another.
    """
    source_resources = (
        all_node_resources if all_node_resources is not None else target_node_resources
    )
    all_refusals = tuple(
        refusal
        for resources in source_resources.values()
        for package in resources.engine_packages
        for refusal in package.unsupported_models
    )
    if not all_refusals:
        return target_node_resources, frozenset()
    artifact_identity = model_artifact_identity(card)
    resolved_op = (
        operation
        if operation is not None
        else (model_primary_operation(card) or "chat")
    )
    cluster_descriptors = _collect_cluster_descriptors(
        source_resources, engine_descriptors
    )
    named = str(card.model_id)[:256]
    changed: dict[NodeId, NodeResources] = {}
    dropped_builds: set[str] = set()
    for node_id, resources in target_node_resources.items():
        dropped_tags: set[str] = set()
        for tag in resources.backends | resources.on_demand_backends:
            if package_engine_of(tag) is None:
                continue
            build = selected_package_build_for_tag(resources, tag)
            if build is None:
                continue
            descriptor = cluster_descriptors.get(build)
            if descriptor is not None:
                from skulk.engines.compatibility_profiles import has_profile_requirement

                if has_profile_requirement(descriptor, "chat"):
                    # The exact profile scope includes the context actually
                    # admitted below. Legacy model-wide negatives do not apply.
                    continue
            options_digest = _effective_options_digest_for_scope(
                card,
                tag,
                descriptor,
                model_engine_options=model_engine_options,
                launch_overrides=launch_overrides,
            )
            if options_digest is None:
                continue
            conditions = node_conditions_for_backend(resources, tag)
            if any(
                scoped_refusal_matches(
                    refusal,
                    model_id=named,
                    build=build,
                    artifact_identity=artifact_identity,
                    operation=resolved_op,
                    options_digest=options_digest,
                    node_conditions=conditions,
                )
                for refusal in all_refusals
            ):
                dropped_tags.add(tag)
                dropped_builds.add(build)
        if dropped_tags:
            changed[node_id] = resources.model_copy(
                update={
                    "backends": resources.backends - dropped_tags,
                    "on_demand_backends": resources.on_demand_backends - dropped_tags,
                }
            )
    if not changed:
        return target_node_resources, frozenset()
    return {**target_node_resources, **changed}, frozenset(dropped_builds)


def without_engine_builds(
    node_resources: Mapping[NodeId, NodeResources], builds: AbstractSet[str]
) -> Mapping[NodeId, NodeResources]:
    """Return ``node_resources`` with the named engine package builds not on offer.

    A node's backend tag for one of ``builds``, held or installable, is taken
    out of the backends it advertises, so every placement read (eligibility,
    engine ranking, admission, the backend stamped on a shard) sees the node
    as it is without that build. Built-in engines are never touched. With no
    build named, or none of them on any node, the mapping is returned as it
    came.
    """
    if not builds:
        return node_resources
    changed: dict[NodeId, NodeResources] = {}
    for node_id, resources in node_resources.items():
        dropped = {
            tag
            for known in (resources.engine_builds, resources.installable_engine_builds)
            for tag, build in known.items()
            if build in builds and package_engine_of(tag) is not None
        } & (resources.backends | resources.on_demand_backends)
        if dropped:
            changed[node_id] = resources.model_copy(
                update={
                    "backends": resources.backends - dropped,
                    "on_demand_backends": resources.on_demand_backends - dropped,
                }
            )
    return {**node_resources, **changed} if changed else node_resources


def without_engine_packages(
    node_resources: Mapping[NodeId, NodeResources],
) -> Mapping[NodeId, NodeResources]:
    """Return ``node_resources`` with no engine package on offer.

    Every engine package tag, held or installable, is taken out of the
    backends each node advertises. Built-in engines are never touched, and a
    cluster with no package gets back the mapping it passed.
    """
    changed: dict[NodeId, NodeResources] = {}
    for node_id, resources in node_resources.items():
        dropped = {
            tag
            for tag in resources.backends | resources.on_demand_backends
            if package_engine_of(tag) is not None
        }
        if dropped:
            changed[node_id] = resources.model_copy(
                update={
                    "backends": resources.backends - dropped,
                    "on_demand_backends": resources.on_demand_backends - dropped,
                }
            )
    return {**node_resources, **changed} if changed else node_resources


def with_engine_package_pins(
    node_resources: Mapping[NodeId, NodeResources],
    engine_package_pins: EnginePackagePinMap | None,
) -> Mapping[NodeId, NodeResources]:
    """Constrain advertised engine package builds on each node to active pins."""
    if not engine_package_pins:
        return node_resources
    from skulk.engines.on_demand import constrain_resources_to_pins

    changed: dict[NodeId, NodeResources] = {}
    for node_id, resources in node_resources.items():
        pins_for_node = engine_package_pins.get(node_id)
        if not pins_for_node:
            continue
        constrained = constrain_resources_to_pins(resources, pins_for_node)
        if constrained is not resources:
            changed[node_id] = constrained
    return {**node_resources, **changed} if changed else node_resources


def _cycle_built_in_engine_score(
    cycle: Cycle,
    card: ModelCard,
    node_resources: Mapping[NodeId, NodeResources],
    preference: tuple[str, ...],
    *,
    engine_descriptors: Mapping[str, EnginePackageDescriptor] | None = None,
) -> int:
    """Prefer a cycle that does not fall back to an installed engine package.

    With no preference that applies, a node serves a model on a built-in
    engine when it has a compatible one. A node whose only compatible engine
    is an installed package resolves to that package, and nobody chose it.
    Such a cycle scores ``0`` and every other cycle ``1``, so a model goes to
    a package-only node when no node with a built-in engine can take it, and
    installing a package never draws a model away from one that can. A
    package that ``preference`` names was chosen, by the person or by the
    card's author, and scores ``1``. A cluster with no package scores every
    cycle ``1``, which leaves the ranking as it was.
    """
    for node_id in cycle:
        resources = node_resources.get(node_id)
        if resources is None:
            continue
        resolved = resolve_node_backend(
            _card_platform_backends(card, resources)
            if engine_descriptors is None
            else _card_platform_backends(
                card, resources, engine_descriptors=engine_descriptors
            ),
            preference,
            resources.backends,
        )
        if resolved is None or package_engine_of(resolved) is None:
            continue
        if resolved in preference or package_engine_of(resolved) in preference:
            continue
        return 0
    return 1


def _descriptor_incompatibilities_for_node(
    card: ModelCard,
    node_resources: NodeResources,
    *,
    engine_descriptors: Mapping[str, EnginePackageDescriptor] | None = None,
    operation: str | None = None,
) -> list[str]:
    """Return human-readable scoped incompatibility explanations for Schema 2 packages."""
    descriptors = node_descriptors_by_build(node_resources, engine_descriptors)
    reasons: list[str] = []
    for tag in sorted(node_resources.backends):
        if package_engine_of(tag) is None:
            continue
        build = selected_package_build_for_tag(node_resources, tag)
        descriptor = descriptors.get(build) if build is not None else None
        if descriptor is None:
            continue
        verdict = evaluate_card_descriptor_compatibility(
            card, descriptor, operation=operation
        )
        if verdict.result == "incompatible":
            code = verdict.reason_code or "incompatible"
            detail = verdict.detail or code
            reasons.append(f"{tag}: {code} ({detail})")
    return reasons


def _card_platform_backends(
    card: ModelCard,
    node_resources: NodeResources | None = None,
    *,
    engine_descriptors: Mapping[str, EnginePackageDescriptor] | None = None,
    operation: str | None = None,
) -> frozenset[str]:
    """The card's compatible backends minus current platform limitations.

    Cards declare MODEL truth (what the model and its artifacts can do); which
    of those capabilities our runner implementations can currently exploit is
    PLATFORM truth and lives in code (``platform_compatible_backends``), so a
    platform gap is never encoded on a card. For Schema 2 engine packages,
    broad package-descriptor matching (``BC1``–``BC5``, ``CM1``–``CM3``) admits
    ``compatible`` and ``unknown`` verdicts directly from verified artifact
    facts without requiring any curated registry row or qualification record,
    while rejecting scoped technical ``incompatible`` contradictions.
    """
    compatible = set(expand_engine_backends(model_engine_requirements(card)))
    descriptor_covered_tags: set[str] = set()
    descriptor_incompatible_tags: set[str] = set()
    if node_resources is not None:
        compatible.update(
            registry_compatible_backends_for_node(
                card,
                node_backends=node_resources.backends,
            )
        )
        descriptors = node_descriptors_by_build(node_resources, engine_descriptors)
        for tag in sorted(node_resources.backends):
            pkg_engine = package_engine_of(tag)
            if pkg_engine is None:
                continue
            build = selected_package_build_for_tag(node_resources, tag)
            descriptor = descriptors.get(build) if build is not None else None
            if descriptor is None:
                continue
            descriptor_covered_tags.add(tag)
            verdict = evaluate_card_descriptor_compatibility(
                card, descriptor, operation=operation
            )
            # An authenticated selection can have incomplete technical facts.
            # Without a selection the worker cannot authorize even an unknown
            # load. Leave the other eligible lanes in the automatic order.
            if (
                verdict.result in ("compatible", "unknown")
                and verdict.reason_code != "profile_selection_unavailable"
            ):
                compatible.add(tag)
            else:
                descriptor_incompatible_tags.add(tag)
                compatible.discard(tag)
                # Drop any bare package-engine tag so resolve_node_backend does
                # not re-expand it back onto this incompatible build lane.
                compatible.discard(pkg_engine)
    profile = resolve_model_capability_profile(card.model_id, model_card=card)
    filtered = platform_compatible_backends(
        frozenset(compatible),
        card_serves_vision=card.vision is not None,
        card_serves_speech=card_serves_speech(card),
        card_serves_music=card.music is not None,
        card_has_native_music_profile=(
            card.music is not None and card.music.native is not None
        ),
        card_serves_separation=card.separation is not None,
        card_serves_embeddings=card_serves_embeddings(card),
        card_has_native_image_profile=card.image is not None,
        card_has_pinned_projector=(
            card.vision is not None and card.vision.has_pinned_projector
        ),
        card_supports_tool_calling=profile.supports_tool_calling,
        card_vllm_tool_call_parser=(
            card.runtime.vllm_tool_call_parser if card.runtime is not None else None
        ),
        card_family_predates_in_process_binding=(
            family_predates_in_process_llama_cpp(card)
        ),
    )
    if descriptor_incompatible_tags:
        filtered = frozenset(
            tag for tag in filtered if tag not in descriptor_incompatible_tags
        )
    if node_resources is not None:
        if (
            card.music is not None
            or card.separation is not None
            or card.image is not None
            or card.video is not None
            or card_serves_speech(card)
            or card_serves_embeddings(card)
        ):
            # Schema 1 engine packages declare no operation vocabulary and serve
            # text generation only; Schema 2 packages are governed by their
            # negotiated descriptor operation above.
            filtered = frozenset(
                tag
                for tag in filtered
                if package_engine_of(tag) is None
                or tag not in node_resources.backends
                or tag in descriptor_covered_tags
            )
        filtered = frozenset(
            tag
            for tag in filtered
            if "TextGeneration" not in card.tasks
            or (
                policy := node_resources.engine_memory_settings.get(
                    engine_of(tag) or ""
                )
            )
            is None
            or policy.configuration_error is None
        )
        if card.separation is not None:
            # Installable package pins are preparation candidates, not ready
            # engines. Only the node's verified live inventory admits placement.
            filtered = frozenset(
                tag
                for tag in filtered
                if tag in node_resources.backends
                and tag not in node_resources.on_demand_backends
                and re.fullmatch(
                    r"demucs@sha256:[a-f0-9]{64}",
                    node_resources.engine_builds.get(tag, ""),
                )
                is not None
            )
        if card.music is not None and card.music.native is not None:
            filtered = frozenset(
                tag
                for tag in filtered
                if tag in ACE_STEP_COMPUTE_BACKENDS
                and tag in node_resources.backends
                and tag not in node_resources.on_demand_backends
                and (probe := node_resources.native_music_probes.get(tag)) is not None
                and node_resources.engine_builds.get(tag)
                == "ace_step@sha256:" + probe.payload_sha256
                and any(
                    package.payload_sha256 == probe.payload_sha256
                    and (
                        package.variant == probe.device
                        or package.variant == "cpu"
                        and probe.device == "mps"
                        and package.platform_tag.startswith("macosx_")
                    )
                    for package in ACE_STEP_PACKAGES
                )
            )
    return (
        filtered
        if node_resources is None
        else runtime_backends_for_builds(
            filtered,
            {
                **node_resources.installable_engine_builds,
                **node_resources.engine_builds,
            },
            node_resources.hardware_classes,
            image_family=card.image.family if card.image is not None else None,
            native_image_families=node_resources.native_image_families,
        )
    )


def model_platform_backends(
    card: ModelCard, resources: NodeResources
) -> frozenset[str]:
    """Return runtime-compatible backends for this artifact on a node.

    Shares normal placement's engine, package and implemented-runner requirements
    with read-only workload consumers. This grants no placement authority.
    """
    return _card_platform_backends(card, resources) & resources.backends


def _cycle_common_multi_node_engines(
    cycle: Cycle,
    card: ModelCard,
    node_resources: Mapping[NodeId, NodeResources],
) -> set[EngineType]:
    """Multi-node-capable engines advertised by EVERY node in the cycle.

    A multi-node placement runs ONE engine across the whole cycle, so a cycle
    is only viable for a card when some single engine is both (a) present in
    the intersection of the card's ``compatible_backends`` with every node's
    advertised backends and (b) multi-node capable. Checking per node
    independently instead (the pre-#414 behavior) admits a mixed cycle for a
    hybrid card — e.g. an MLX-only Mac plus a llama.cpp-only AMD node, two
    engines that cannot form one ring.

    A node with no resources entry yet (gossip warming up) is treated as
    advertising the ``NodeResources`` default (``{"mlx"}``), matching the
    optimistic eligibility default elsewhere: MLX cards keep placing during
    warmup, while engine-specific multi-node shapes (llama_server RPC) wait
    until the node's real advertisement arrives.
    """
    # Every embedding runner is single-node: the transformers runner and the
    # dedicated llama-server --embeddings (which takes no RPC donors).
    if card_serves_embeddings(card):
        return set()
    common: set[EngineType] | None = None
    for node_id in cycle.node_ids:
        resources = node_resources.get(node_id)
        backends = resources.backends if resources is not None else frozenset({"mlx"})
        card_backends = _card_platform_backends(card, resources)
        node_engines: set[EngineType] = {
            engine
            for tag in backends & card_backends
            if (engine := engine_of(tag)) is not None
        }
        common = node_engines if common is None else (common & node_engines)
        if not common:
            return set()
    return {
        engine for engine in (common or set()) if engine_supports_multi_node(engine)
    }


def _is_llama_rpc_cycle(
    cycle: Cycle,
    card: ModelCard,
    node_resources: Mapping[NodeId, NodeResources],
) -> bool:
    """Whether a multi-node cycle would serve this card via the RPC shape (#328).

    True when ``llama_server`` is a common multi-node engine of the cycle and
    ``mlx`` is not: the proven MLX shapes keep priority whenever they are an
    option (in practice the sets never overlap, since no node advertises both).
    Single-node cycles are never RPC (the served engine runs standalone there).
    """
    if len(cycle) <= 1:
        return False
    engines = _cycle_common_multi_node_engines(cycle, card, node_resources)
    return "llama_server" in engines and "mlx" not in engines


def _common_served_accelerator_tags(
    cycle: Cycle,
    card: ModelCard,
    node_resources: Mapping[NodeId, NodeResources],
) -> frozenset[str]:
    """Return exact served accelerator tags shared by every node in a cycle.

    Vision RPC is qualified only when all ranks execute one homogeneous
    llama.cpp accelerator backend. Bare and CPU tags are intentionally absent:
    donors do not execute the image path, but mixed accelerator builds have not
    yet been qualified for multimodal RPC.
    """

    allowed_suffixes = ("-cuda", "-rocm", "-vulkan")
    common: set[str] | None = None
    for node_id in cycle.node_ids:
        resources = node_resources.get(node_id)
        if resources is None:
            return frozenset()
        tags = {
            tag
            for tag in resources.backends & _card_platform_backends(card, resources)
            if tag.startswith("llama_server-") and tag.endswith(allowed_suffixes)
        }
        common = tags if common is None else common & tags
        if not common:
            return frozenset()
    return frozenset(common or set())


PlacementFailureCode: TypeAlias = Literal[
    "no_valid_placement",
    "placement_info_pending",
    "model_code_approval_required",
    "model_card_identity_mismatch",
    "settings_invalid",
]


class PlacementError(ValueError):
    """Placement is impossible for the requested command and current state.

    Subclasses ``ValueError`` so existing callers that catch ``ValueError``
    (the API preview endpoint, the master command processor) keep working.
    """

    code: ClassVar[PlacementFailureCode] = "no_valid_placement"


class _RefusedProfileError(PlacementError):
    def __init__(self, node: NodeId, tag: str) -> None:
        super().__init__(f"Engine package {tag} refused this exact load")
        self.node = node
        self.tag = tag


class PlacementInfoPendingError(PlacementError):
    """Placement cannot be judged yet because cluster info is still arriving.

    Covers both phases of the cluster-startup window: connection edges lag
    node identities by a few gossip rounds (enough nodes exist but no
    connected cycle is known yet), and per-node memory info lags the edges
    (a cycle exists but a node's first NodeGatheredInfo event has not
    arrived). Both are retry-shortly conditions — distinct from a real
    topology gap or memory shortfall so callers can wait instead of
    reporting a false error.
    """

    code: ClassVar[PlacementFailureCode] = "placement_info_pending"


class PlacementNoCapableMachineError(PlacementError):
    """No machine in the cluster has the hardware this model's engines need.

    Distinct from a memory or topology shortfall: more capacity of the kind the
    cluster already has cannot help, so the message names the missing hardware
    instead of engine tags. The placement preview also returns it as the card's
    compatibility detail, which the dashboard shows beneath the model.
    """


class PlacementModelCodeApprovalError(PlacementError):
    """Legacy error retained for placement wire compatibility."""

    code: ClassVar[PlacementFailureCode] = "model_code_approval_required"


class PlacementModelCardIdentityError(PlacementError):
    """A caller-specified shard embeds a card for a different model alias."""

    code: ClassVar[PlacementFailureCode] = "model_card_identity_mismatch"


class PlacementSettingsInvalidError(PlacementError):
    """Engine package options violated the build's declarative options schema."""

    code: ClassVar[PlacementFailureCode] = "settings_invalid"


def require_instance_model_card_identity(
    instance: Instance,
    authorized_card: ModelCard | None = None,
) -> None:
    """Require embedded shard cards to match the assignment and catalog truth.

    Args:
        instance: Caller-specified exact placement containing shard cards.
        authorized_card: Effective card loaded from the authorized local catalog.
            When supplied, every embedded card must match it exactly.

    Raises:
        PlacementModelCardIdentityError: If a shard identifies another model or
            differs from the authorized catalog card.
    """

    expected_model_id = instance.shard_assignments.model_id
    mismatched_model_ids = sorted(
        {
            str(shard.model_card.model_id)
            for shard in instance.shard_assignments.runner_to_shard.values()
            if shard.model_card.model_id != expected_model_id
        }
    )
    if mismatched_model_ids:
        mismatches = ", ".join(mismatched_model_ids)
        raise PlacementModelCardIdentityError(
            "Exact placement model-card identity mismatch: assignment model "
            f"{expected_model_id} contains shard card(s) for {mismatches}."
        )
    if authorized_card is None:
        return
    if authorized_card.model_id != expected_model_id:
        raise PlacementModelCardIdentityError(
            "Exact placement catalog identity mismatch: assignment model "
            f"{expected_model_id} resolved to {authorized_card.model_id}."
        )
    if any(
        not same_authorized_model_card(shard.model_card, authorized_card)
        for shard in instance.shard_assignments.runner_to_shard.values()
    ):
        raise PlacementModelCardIdentityError(
            "Exact placement embeds model-card content that does not match the "
            f"authorized catalog card for {expected_model_id}. Recompute the "
            "placement from the current catalog before retrying."
        )


def _raise_model_code_approval_error(card: ModelCard) -> None:
    """Raise the stable actionable placement error for one exact card."""

    trust_identity = remote_code_trust_identity(card)
    raise PlacementModelCodeApprovalError(
        "The cluster operator has not approved repository code for immutable "
        f"model-card identity {trust_identity}. Approve this model in Settings "
        "before placing it."
    )


def require_instance_model_code_approval(
    instance: Instance,
    approved_remote_code_identities: AbstractSet[str] | None = None,
) -> None:
    """Apply the legacy model-approval hook to every embedded card.

    Current publication/addition authorization makes this a no-op for valid
    cards. The hook and error type remain during rolling compatibility with
    older callers and response schemas.

    Args:
        instance: Caller-specified exact placement containing shard cards.
        approved_remote_code_identities: Deprecated legacy approval set.

    Raises:
        PlacementModelCodeApprovalError: If any distinct shard card is blocked.
    """

    checked_identities: set[str] = set()
    for shard in instance.shard_assignments.runner_to_shard.values():
        card = shard.model_card
        trust_identity = remote_code_trust_identity(card)
        if trust_identity in checked_identities:
            continue
        checked_identities.add(trust_identity)
        if remote_code_approval_required(card, approved_remote_code_identities):
            _raise_model_code_approval_error(card)


def place_instance(
    command: PlaceInstance,
    topology: Topology,
    current_instances: Mapping[InstanceId, Instance],
    node_memory: Mapping[NodeId, MemoryUsage],
    node_network: Mapping[NodeId, NodeNetworkInfo],
    required_nodes: set[NodeId] | None = None,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]] | None = None,
    excluded_nodes: set[NodeId] | None = None,
    node_resources: Mapping[NodeId, NodeResources] | None = None,
    node_vram: Mapping[NodeId, Memory] | None = None,
    unified_memory_gpu_nodes: AbstractSet[NodeId] | None = None,
    stamped_exclusions: set[NodeId] | None = None,
    approved_remote_code_identities: AbstractSet[str] | None = None,
    served_context_default: int | None = None,
    node_install_ids: Mapping[NodeId, UUID] | None = None,
    native_music_commitments: Mapping[InstanceId, Instance] | None = None,
    model_engine_orders: Mapping[ModelId, Sequence[str]] | None = None,
    package_needs: Mapping[RunnerId, int] | None = None,
    shared_gpu_memory: Mapping[NodeId, Memory] | None = None,
    engine_package_pins: EnginePackagePinMap | None = None,
    *,
    model_engine_options: ModelEngineOptionsMap | None = None,
    engine_options: Mapping[str, JsonValue] | None = None,
    engine_descriptors: Mapping[str, EnginePackageDescriptor] | None = None,
) -> dict[InstanceId, Instance]:
    """Plan a launch against the supplied topology, resources and current placements.

    Apply node constraints, effective engine policy and memory admission.
    Return the target instance map, including any new shard authorizations,
    without dispatching work. Raise PlacementInfoPendingError when observations
    are incomplete or PlacementError when the request cannot be placed.
    """
    # One order ranks this placement's engines everywhere below: an order given
    # for this launch, then the person's order for the model, then the card's
    # default.
    backend_preference = _engine_order(
        command.model_card, model_engine_orders, command.engine_order
    )
    effective_launch_options = (
        engine_options if engine_options is not None else command.engine_options
    )
    unsupporting_builds: frozenset[str] = frozenset()
    if node_resources is not None:
        if engine_package_pins:
            node_resources = with_engine_package_pins(
                node_resources, engine_package_pins
            )
        node_resources = _profile_ready_resources(
            topology, node_resources, engine_package_pins
        )
        # An engine package build that refused this exact model/artifact/
        # operation/options/conditions scope as unsupported is not on offer
        # for it, so the next engine in the order is chosen (CM4).
        node_resources, unsupporting_builds = without_scoped_unsupporting_builds(
            node_resources,
            command.model_card,
            model_engine_options=model_engine_options,
            launch_overrides=effective_launch_options,
            engine_descriptors=engine_descriptors,
        )
        if command.system_role is not None:
            # A system placement runs every turn with tools, and the chat
            # dialect of an engine package carries none. A card, an order or
            # a signed registry entry may make a package eligible for the
            # model; none of them makes it able to serve this role.
            node_resources = without_engine_packages(node_resources)
    native_music = (
        command.model_card.music is not None
        and command.model_card.music.native is not None
    )
    if native_music and command.sharding != Sharding.Pipeline:
        raise PlacementError("Native music requires single-host pipeline placement")
    if command.model_card.image is not None and (
        command.min_nodes != 1 or command.sharding != Sharding.Pipeline
    ):
        raise PlacementError(
            "Native image instances require single-node pipeline sharding"
        )
    if command.model_card.music is not None and command.min_nodes != 1:
        raise PlacementError("Music instances require exactly one node")
    if command.model_card.separation is not None and (
        command.min_nodes != 1 or command.sharding != Sharding.Pipeline
    ):
        raise PlacementError(
            "Source separation requires single-host pipeline placement"
        )
    if remote_code_approval_required(
        command.model_card, approved_remote_code_identities
    ):
        _raise_model_code_approval_error(command.model_card)

    single_node_only = (
        command.model_card.music is not None
        or command.model_card.image is not None
        or command.model_card.separation is not None
    )
    if single_node_only:
        # Single-host model families never use multi-node cycles; skipping
        # ``rx.simple_cycles`` avoids super-exponential graph enumeration on meshes.
        candidate_cycles = (
            topology.get_singleton_cycles() if command.min_nodes <= 1 else []
        )
    else:
        cycles = topology.get_cycles()
        candidate_cycles = list(filter(lambda it: len(it) >= command.min_nodes, cycles))
    if command.model_card.separation is not None:
        observations = node_resources or {}
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if (resources := observations.get(cycle.node_ids[0])) is not None
            and _card_platform_backends(command.model_card, resources)
        ]
        if not candidate_cycles:
            raise PlacementInfoPendingError(
                "Prepare and publish verified native separation resources before placement"
            )
    if native_music:
        observations = node_resources or {}
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if (resources := observations.get(cycle.node_ids[0])) is not None
            and _card_platform_backends(command.model_card, resources)
        ]
        if not candidate_cycles:
            raise PlacementInfoPendingError(
                "Native ACE placement/repair requires mount preparation and published verified library resources; an installable package is not ready"
            )
    if not candidate_cycles:
        if command.model_card.music is not None:
            raise PlacementError(
                "No single-node placement is available for this music model"
            )
        known_nodes = sum(1 for _ in topology.list_nodes())
        if known_nodes >= command.min_nodes:
            # Enough nodes exist for this placement — they just aren't
            # bidirectionally connected (yet). Right after cluster formation
            # the connection edges lag the node identities by a few gossip
            # rounds, so this is usually a retry-shortly condition rather
            # than a network problem.
            raise PlacementInfoPendingError(
                f"The topology knows {known_nodes} node(s) but none form a "
                f"connected cycle of at least {command.min_nodes} node(s) yet. "
                "Connection info may still be gossiping (typical right after "
                "cluster formation) — retry shortly. If this persists, check "
                "network connectivity between the nodes."
            )
        raise PlacementError(
            f"The topology has only {known_nodes} node(s); a placement with "
            f"min_nodes={command.min_nodes} is impossible. Multi-node "
            "placement requires bidirectional connectivity between the nodes."
        )

    # Drop any cycle that touches an operator-excluded node. Exclusion is the
    # operator's "don't pick this node for new placements" signal — already
    # placed instances on the excluded node remain unaffected (they live in
    # current_instances, which this function never mutates), but the planner
    # treats the excluded node as if it were absent from the topology when
    # scoring fresh placements.
    #
    # Machines excluded by install ID (absent when the exclusion was made) are
    # excluded under whatever node ID they run as now. They only narrow the
    # search: the instance records them as install IDs, never as node IDs.
    search_exclusions = set(excluded_nodes or ())
    if command.excluded_install_ids and node_install_ids:
        excluded_machines = set(command.excluded_install_ids)
        search_exclusions |= {
            node_id
            for node_id, install_id in node_install_ids.items()
            if install_id in excluded_machines
        }
    if search_exclusions:
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if not (set(cycle.node_ids) & search_exclusions)
        ]
        if not candidate_cycles:
            raise PlacementError(
                f"All cycles of at least {command.min_nodes} node(s) touch an "
                f"excluded node ({len(search_exclusions)} node(s) excluded). "
                "Check the excluded_nodes list — node IDs change when a "
                "cluster session restarts."
            )

    # A healthy control-plane topology does not prove that generated tokens can
    # return from every candidate node. When telemetry positively reports a
    # live Zenoh node with zero peers, exclude every cycle touching it so the
    # planner cannot create a runner that loads successfully but never delivers
    # output. Unknown peer counts remain eligible during startup.
    if node_resources:
        isolated_nodes = zenoh_isolated_nodes(
            live_nodes=set(topology.list_nodes()),
            node_resources=node_resources,
        )
        if isolated_nodes:
            candidate_cycles = [
                cycle
                for cycle in candidate_cycles
                if not (set(cycle.node_ids) & isolated_nodes)
            ]
            if not candidate_cycles:
                raise PlacementError(
                    f"All cycles of at least {command.min_nodes} node(s) touch "
                    "a node whose Zenoh inference data plane is isolated. "
                    "Restore data-plane connectivity or exclude the affected "
                    "node before placing the model."
                )

    # Hard-filter on node participation and backend compatibility (#149/#845).
    # Repository-code trust is an operator decision for the exact model-card
    # identity and was checked once above; it is deliberately not a node axis.
    # A node is ineligible for an inference shard of THIS model when it
    # declares a non-``full`` participation role (e.g. a ``management`` /
    # edge node that serves the API but never joins a ring), or when its
    # advertised backends do not intersect the card's compatible_backends.
    # Nodes with no resources entry yet (gossip still warming up) retain the
    # legacy optimistic behavior only when the card has a static projection.
    # A card without a declared engine needs node resources to resolve its
    # upstream compatibility mapping instead of guessing a default engine.
    allow_profile = (
        command.sharding == Sharding.Pipeline
        and command.min_nodes == 1
        and _can_stamp_reservations(topology, node_resources or {})
    )
    resolved_node_resources = {
        node: _file_settings(
            res,
            command.model_card,
            command.requested_context_tokens if allow_profile else None,
            model_engine_options,
            effective_launch_options,
        )
        for node, res in (node_resources or {}).items()
    }
    matrix_only = not command.model_card.placement.compatible_backends
    pending_matrix_nodes: set[NodeId] = set()
    ineligible_nodes: set[NodeId] = set()
    compatible_backend_summary: set[str] = set()
    # Nodes advertising one of the model's engines whatever their role.
    backend_capable_nodes: set[NodeId] = set()
    # Nodes whose engines alone cannot show the hardware is absent: one that
    # has not reported yet, one that does not participate (management nodes
    # advertise no engines at all), or one whose hardware classes show the
    # machine the model needs. Any of them keeps the detailed message.
    unjudged_nodes: set[NodeId] = set()
    descriptor_incompatibilities: list[str] = []
    for node_id in topology.list_nodes():
        resources = resolved_node_resources.get(node_id)
        if resources is None:
            unjudged_nodes.add(node_id)
            if matrix_only:
                pending_matrix_nodes.add(node_id)
            continue
        compatible_backends = (
            _card_platform_backends(command.model_card, resources)
            if engine_descriptors is None
            else _card_platform_backends(
                command.model_card, resources, engine_descriptors=engine_descriptors
            )
        )
        compatible_backend_summary.update(compatible_backends)
        if resources.backends & compatible_backends:
            backend_capable_nodes.add(node_id)
        else:
            descriptor_incompatibilities.extend(
                _descriptor_incompatibilities_for_node(
                    command.model_card,
                    resources,
                    engine_descriptors=engine_descriptors,
                )
            )
        if resources.participation != "full" or backend_hardware_present(
            command.model_card.placement.compatible_backends,
            resources.hardware_classes,
        ):
            unjudged_nodes.add(node_id)
        if resources.participation != "full" or not (
            resources.backends & compatible_backends
        ):
            ineligible_nodes.add(node_id)
    excluded_for_compatibility = ineligible_nodes | pending_matrix_nodes
    if excluded_for_compatibility:
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if not (set(cycle.node_ids) & excluded_for_compatibility)
        ]
        if not candidate_cycles:
            if pending_matrix_nodes:
                raise PlacementInfoPendingError(
                    "Runtime availability has not been gossiped for a model "
                    "without a declared engine. Retry shortly."
                )
            if unsupporting_builds:
                # Saying the cluster lacks the hardware would be wrong: a node
                # has an engine for this model, and that engine said no.
                raise PlacementError(
                    UNSUPPORTED_BY_ENGINE_BUILD_REFUSAL
                    + f" Engines this model can use: {sorted(compatible_backend_summary)}."
                )
            if descriptor_incompatibilities:
                reasons = "; ".join(sorted(set(descriptor_incompatibilities)))
                raise PlacementError(
                    f"No compatible engine package can serve this model: {reasons}."
                )
            # Name the hardware only when every node has reported and none
            # could be the machine the model needs.
            required_hardware = (
                describe_backend_hardware(
                    command.model_card.placement.compatible_backends
                )
                if not backend_capable_nodes and not unjudged_nodes
                else None
            )
            if required_hardware is not None:
                raise PlacementNoCapableMachineError(
                    "No machine in this cluster can run this model: it needs "
                    f"{required_hardware}."
                )
            raise PlacementError(
                f"All cycles of at least {command.min_nodes} node(s) touch a "
                f"node ineligible for this model: either a non-participating "
                f"(management/edge) node or one whose exact backend support does "
                f"not match ({sorted(compatible_backend_summary)})."
            )

    # Common-engine cycle rule. A multi-node placement runs ONE engine across
    # the whole cycle, so a multi-node cycle is admissible only when some
    # single engine is advertised by every node (within the card's
    # compatible_backends) AND that engine can shard across nodes
    # (`engine_supports_multi_node`: mlx via ring/jaccl, llama_server via the
    # RPC driver+donors shape, #328). This subsumes two prior checks in one
    # place: the single-node engine guard (a card whose only engine is the
    # in-process llama.cpp gets no multi-node cycles, since llama_cpp is never
    # multi-node capable) and the #414 mixed-engine hole (a hybrid card no
    # longer admits a cycle mixing an MLX-only node with a llama.cpp-only
    # node, which the per-node any() check used to allow). Single-node cycles
    # are untouched -- the per-node participation/backend filter above already
    # covers them. Cards with no declared backends (legacy) skip the rule.
    backend_constrained = bool(command.model_card.placement.compatible_backends) or (
        command.model_card.registry_card_id is not None
    )
    if backend_constrained:
        multi_node_candidate_cycles = [
            cycle for cycle in candidate_cycles if len(cycle) > 1
        ]
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if len(cycle) == 1
            or _cycle_common_multi_node_engines(
                cycle, command.model_card, resolved_node_resources
            )
        ]
        if not candidate_cycles:
            # A node with no NodeResources entry yet defaults to mlx in the
            # common-engine rule, so a served-only cycle evaluated during the
            # telemetry warm-up window is dropped for the WRONG reason. When
            # backends telemetry was provided but is missing for multi-node
            # candidates, surface the retry-shortly signal instead of a hard
            # error the caller would treat as terminal (observed live: a
            # pooled placement right after fleet bring-up 400s once, then
            # succeeds on retry).
            if node_resources is not None:
                resources_pending_nodes = {
                    node_id
                    for cycle in multi_node_candidate_cycles
                    for node_id in cycle.node_ids
                    if node_id not in resolved_node_resources
                }
                if resources_pending_nodes:
                    raise PlacementInfoPendingError(
                        "Backend info has not been gossiped yet for node(s) "
                        f"[{', '.join(str(n) for n in sorted(resources_pending_nodes))}] "
                        "— the cluster may still be starting up. Retry shortly."
                    )
            raise PlacementError(
                "No candidate cycle can serve this model: multi-node placement "
                "requires one engine common to every node in the cycle that "
                "supports sharding (MLX, or llama_server via RPC), and no "
                "single-node cycle is available/eligible. Place it on one "
                "node, or free a node that advertises a compatible backend."
            )

    # The RPC shape is Pipeline-shaped by construction (llama.cpp layer-splits
    # across the pooled devices); a Tensor request cannot be honored on an RPC
    # cycle, so those cycles drop out of a Tensor placement's candidates.
    if command.sharding == Sharding.Tensor:
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if not _is_llama_rpc_cycle(
                cycle, command.model_card, resolved_node_resources
            )
        ]
        if not candidate_cycles:
            raise PlacementError(
                "Requested Tensor sharding, but every candidate cycle would "
                "serve this model via multi-node llama.cpp (RPC), which is "
                "pipeline-only."
            )

    pinned_projector_size = (
        command.model_card.vision.projector_size
        if command.model_card.vision is not None
        else None
    )
    projector_memory = (
        Memory.from_bytes(pinned_projector_size)
        if pinned_projector_size is not None
        else Memory()
    )
    if projector_memory.in_bytes > 0:
        vision_rpc_candidates = [
            cycle
            for cycle in candidate_cycles
            if _is_llama_rpc_cycle(cycle, command.model_card, resolved_node_resources)
        ]
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if cycle not in vision_rpc_candidates
            or _common_served_accelerator_tags(
                cycle, command.model_card, resolved_node_resources
            )
        ]
        if not candidate_cycles:
            raise PlacementError(
                "Served vision RPC requires one exact llama_server accelerator "
                "backend tag (CUDA, ROCm, or Vulkan) shared by every node in "
                "the cycle. Mixed-backend multimodal RPC is not qualified."
            )

    # Filter to cycles containing all required nodes (subset matching)
    if required_nodes:
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if required_nodes.issubset(cycle.node_ids)
        ]
        if not candidate_cycles:
            raise PlacementError(
                "No candidate cycle contains all required nodes "
                f"[{', '.join(str(n) for n in required_nodes)}]."
            )
    # Memory admission. RPC cycles (multi-node llama.cpp) admit against the
    # same UMA-aware usable-GPU figure as single-node placements: on a
    # unified-memory APU the BIOS VRAM carve is not an allocation boundary
    # (the GPU maps system RAM through GTT), so a carve-only figure refuses
    # placements that load and serve fine. Proven live on the Strix pair:
    # pooled gpt-oss-120b, refused by the carve figure, loaded 40.6G/22.8G
    # and served at 44 tok/s once admitted against unified memory. RPC still
    # goes through its own filter call because its missing-telemetry
    # semantics differ (see below).
    standard_candidates = [
        cycle
        for cycle in candidate_cycles
        if not _is_llama_rpc_cycle(cycle, command.model_card, resolved_node_resources)
    ]
    rpc_candidates = [
        cycle
        for cycle in candidate_cycles
        if _is_llama_rpc_cycle(cycle, command.model_card, resolved_node_resources)
    ]
    cycles_with_sufficient_memory: list[Cycle] = []
    cycle_resource_overrides: dict[
        tuple[NodeId, ...], Mapping[NodeId, NodeResources]
    ] = {}
    native_assessments: dict[NodeId, NativeMusicPlacementAssessment] = {}
    native_pending_reasons: list[str] = []
    memory_diagnostics = CycleMemoryDiagnostics()
    # Filter with the requested workload before ranking. A fixed 8k floor can
    # pick a small host that later refuses a larger window while another fits,
    # or reject a valid smaller requested window before it is considered.
    for standard_cycle in standard_candidates:
        if native_music:
            node = standard_cycle.node_ids[0]
            try:
                native_assessments[node] = _assess_native_music_node(
                    command.model_card,
                    node,
                    resolved_node_resources.get(node),
                    current_instances
                    if native_music_commitments is None
                    else native_music_commitments,
                    node_is_unified=node in (unified_memory_gpu_nodes or ()) or None,
                    engine_order=backend_preference,
                    package_needs=package_needs,
                )
            except PlacementInfoPendingError as error:
                memory_diagnostics.pending_info_node_ids.append(node)
                native_pending_reasons.append(str(error))
            except PlacementError as error:
                memory_diagnostics.rejection_reasons.append(str(error))
            else:
                cycles_with_sufficient_memory.append(standard_cycle)
            continue
        standard_fixed = (
            {standard_cycle.node_ids[0]: projector_memory}
            if len(standard_cycle) == 1 and projector_memory.in_bytes > 0
            else {}
        )
        cycle_resolved_backends = {
            node_id: resolve_node_backend(
                _card_platform_backends(command.model_card, resources)
                if engine_descriptors is None
                else _card_platform_backends(
                    command.model_card,
                    resources,
                    engine_descriptors=engine_descriptors,
                ),
                backend_preference,
                resources.backends,
            )
            for node_id in standard_cycle.node_ids
            if (resources := resolved_node_resources.get(node_id)) is not None
        }
        standard_fit, standard_diagnostics = filter_cycles_by_memory(
            [standard_cycle],
            node_memory,
            command.model_card,
            command.sharding,
            context_budget=command.requested_context_tokens or KV_CONTEXT_BUDGET_TOKENS,
            node_vram=node_vram,
            shared_gpu_memory=shared_gpu_memory,
            fixed_memory_by_node=standard_fixed,
            resolved_backends=cycle_resolved_backends,
            engine_memory_settings={
                node_id: resources.engine_memory_settings
                for node_id, resources in resolved_node_resources.items()
            },
            llama_server_settings={
                node_id: resources.llama_server_settings
                for node_id in standard_cycle.node_ids
                if (resources := resolved_node_resources.get(node_id)) is not None
            },
        )
        if not standard_fit and shared_gpu_memory:
            cpu_fallback_resources: dict[NodeId, NodeResources] = {}
            for node_id in standard_cycle.node_ids:
                resources = resolved_node_resources.get(node_id)
                chosen = cycle_resolved_backends.get(node_id)
                if (
                    resources is not None
                    and chosen is not None
                    and backend_offloads_to_vram(chosen)
                    and node_id not in (node_vram or {})
                    and node_id in shared_gpu_memory
                ):
                    non_gpu_backends = frozenset(
                        tag
                        for tag in resources.backends
                        if not backend_offloads_to_vram(tag)
                    )
                    if (
                        _card_platform_backends(
                            command.model_card,
                            resources.model_copy(update={"backends": non_gpu_backends}),
                        )
                        if engine_descriptors is None
                        else _card_platform_backends(
                            command.model_card,
                            resources.model_copy(update={"backends": non_gpu_backends}),
                            engine_descriptors=engine_descriptors,
                        )
                    ) & non_gpu_backends:
                        cpu_fallback_resources[node_id] = resources.model_copy(
                            update={"backends": non_gpu_backends}
                        )
            if cpu_fallback_resources:
                merged_resources = {
                    **resolved_node_resources,
                    **cpu_fallback_resources,
                }
                fallback_fit, _ = filter_cycles_by_memory(
                    [standard_cycle],
                    node_memory,
                    command.model_card,
                    command.sharding,
                    context_budget=(
                        command.requested_context_tokens or KV_CONTEXT_BUDGET_TOKENS
                    ),
                    node_vram=node_vram,
                    shared_gpu_memory=shared_gpu_memory,
                    fixed_memory_by_node=standard_fixed,
                    resolved_backends={
                        node_id: resolve_node_backend(
                            _card_platform_backends(command.model_card, resources)
                            if engine_descriptors is None
                            else _card_platform_backends(
                                command.model_card,
                                resources,
                                engine_descriptors=engine_descriptors,
                            ),
                            backend_preference,
                            resources.backends,
                        )
                        for node_id in standard_cycle.node_ids
                        if (resources := merged_resources.get(node_id)) is not None
                    },
                    engine_memory_settings={
                        node_id: resources.engine_memory_settings
                        for node_id, resources in merged_resources.items()
                    },
                    llama_server_settings={
                        node_id: resources.llama_server_settings
                        for node_id in standard_cycle.node_ids
                        if (resources := merged_resources.get(node_id)) is not None
                    },
                )
                if fallback_fit:
                    cycle_resource_overrides[tuple(standard_cycle.node_ids)] = (
                        merged_resources
                    )
                    standard_fit = fallback_fit
        cycles_with_sufficient_memory.extend(standard_fit)
        memory_diagnostics.pending_info_node_ids.extend(
            node_id
            for node_id in standard_diagnostics.pending_info_node_ids
            if node_id not in memory_diagnostics.pending_info_node_ids
        )
        memory_diagnostics.rejection_reasons.extend(
            standard_diagnostics.rejection_reasons
        )
    rpc_driver_by_cycle: dict[tuple[NodeId, ...], NodeId] = {}
    resolved_download_status = download_status or {}
    if rpc_candidates:
        rpc_vram_map: Mapping[NodeId, Memory] = {
            **(shared_gpu_memory or {}),
            **(node_vram or {}),
        }
        # A cycle node missing from the usable-GPU map (telemetry warm-up:
        # NodeResources arrived, node_system's accelerator reading not yet)
        # must surface as info-pending, NOT fall back to system RAM inside
        # the memory filter — that would size the split off the wrong figure,
        # and the RPC path deliberately bypasses the worker's local fit guard.
        vram_pending_nodes = {
            node_id
            for cycle in rpc_candidates
            for node_id in cycle.node_ids
            if node_id not in rpc_vram_map
        }
        vram_known_rpc_candidates = [
            cycle
            for cycle in rpc_candidates
            if all(node_id in rpc_vram_map for node_id in cycle.node_ids)
        ]
        for rpc_cycle in vram_known_rpc_candidates:
            driver = max(
                rpc_cycle.node_ids,
                key=lambda node_id: (
                    max(
                        0,
                        rpc_vram_map[node_id].in_bytes - projector_memory.in_bytes,
                    ),
                    _get_node_download_fraction(
                        node_id,
                        command.model_card.model_id,
                        resolved_download_status,
                    ),
                ),
            )
            rpc_fixed = (
                {driver: projector_memory} if projector_memory.in_bytes > 0 else {}
            )
            rpc_fit, rpc_diagnostics = filter_cycles_by_memory(
                [rpc_cycle],
                node_memory,
                command.model_card,
                Sharding.Pipeline,
                context_budget=command.requested_context_tokens
                or KV_CONTEXT_BUDGET_TOKENS,
                node_vram=rpc_vram_map,
                exact_pipeline_layers=False,
                fixed_memory_by_node=rpc_fixed,
                resolved_backends={
                    node_id: "llama_server" for node_id in rpc_cycle.node_ids
                },
                engine_memory_settings={
                    node_id: resources.engine_memory_settings
                    for node_id, resources in resolved_node_resources.items()
                },
                llama_server_settings={
                    node_id: (
                        resources.llama_server_settings
                        if (resources := resolved_node_resources.get(driver))
                        is not None
                        else None
                    )
                    for node_id in rpc_cycle.node_ids
                },
            )
            cycles_with_sufficient_memory.extend(rpc_fit)
            if rpc_fit:
                rpc_driver_by_cycle[tuple(rpc_cycle.node_ids)] = driver
            memory_diagnostics.pending_info_node_ids.extend(
                node_id
                for node_id in rpc_diagnostics.pending_info_node_ids
                if node_id not in memory_diagnostics.pending_info_node_ids
            )
            memory_diagnostics.rejection_reasons.extend(
                rpc_diagnostics.rejection_reasons
            )
        memory_diagnostics.pending_info_node_ids.extend(
            node_id
            for node_id in sorted(vram_pending_nodes)
            if node_id not in memory_diagnostics.pending_info_node_ids
        )
    if len(cycles_with_sufficient_memory) == 0:
        if memory_diagnostics.pending_info_node_ids:
            if native_music and native_pending_reasons:
                raise PlacementInfoPendingError(
                    "; ".join(dict.fromkeys(native_pending_reasons))[:2048]
                )
            raise PlacementInfoPendingError(
                "Memory info has not been gathered yet for node(s) "
                f"[{', '.join(str(n) for n in memory_diagnostics.pending_info_node_ids)}] "
                "— the cluster may still be starting up. Retry shortly."
            )
        detail = (
            "; ".join(memory_diagnostics.rejection_reasons)
            if memory_diagnostics.rejection_reasons
            else "no candidate cycles to evaluate"
        )
        raise PlacementError(
            f"No candidate cycle fits {command.model_card.model_id} "
            f"({command.model_card.storage_size.in_gb:.1f}GB of weights): {detail}"
        )

    if command.sharding == Sharding.Tensor:
        if not command.model_card.supports_tensor:
            raise PlacementError(
                f"Requested Tensor sharding but this model does not support tensor parallelism: {command.model_card.model_id}"
            )
        # TODO: the condition here for tensor parallel is not correct, but it works good enough for now.
        kv_heads = command.model_card.num_key_value_heads
        cycles_with_sufficient_memory = [
            cycle
            for cycle in cycles_with_sufficient_memory
            if command.model_card.hidden_size % len(cycle) == 0
            and (kv_heads is None or kv_heads % len(cycle) == 0)
        ]
        if not cycles_with_sufficient_memory:
            raise PlacementError(
                f"No tensor sharding found for model with "
                f"hidden_size={command.model_card.hidden_size}"
                f"{f', num_key_value_heads={kv_heads}' if kv_heads is not None else ''}"
                f" across candidate cycles"
            )
    if command.sharding == Sharding.Pipeline and command.model_card.model_id == ModelId(
        "mlx-community/DeepSeek-V3.1-8bit"
    ):
        raise PlacementError(
            "Pipeline parallelism is not supported for DeepSeek V3.1 (8-bit)"
        )

    smallest_cycles = get_smallest_cycles(cycles_with_sufficient_memory)

    smallest_rdma_cycles = [
        cycle for cycle in smallest_cycles if topology.is_rdma_cycle(cycle)
    ]

    if command.instance_meta == InstanceMeta.MlxJaccl:
        if not smallest_rdma_cycles:
            raise PlacementError(
                "Requested RDMA (MlxJaccl) but no RDMA-connected cycles available"
            )
        smallest_cycles = smallest_rdma_cycles

    cycles_with_leaf_nodes: list[Cycle] = [
        cycle
        for cycle in smallest_cycles
        if any(topology.node_is_leaf(node_id) for node_id in cycle)
    ]

    candidate_cycles = (
        cycles_with_leaf_nodes if cycles_with_leaf_nodes != [] else smallest_cycles
    )

    # Prefer a cycle that can serve the model's preferred backend (soft, ordered;
    # compatible_backends has already hard-filtered, so this only ranks). This
    # dominates the download/memory tie-breakers because serving a model on its
    # faster backend is the whole point of the preference; among cycles with the
    # same preference rank, a built-in engine ahead of an installed engine
    # package nobody chose, then download locality, then an engine that is
    # already installed (rather than installed on demand), then free memory
    # decide.
    selected_cycle = max(
        candidate_cycles,
        key=lambda cycle: (
            _cycle_backend_preference_score(
                cycle,
                cycle_resource_overrides.get(
                    tuple(cycle.node_ids), resolved_node_resources
                ),
                backend_preference,
            ),
            _cycle_built_in_engine_score(
                cycle,
                command.model_card,
                cycle_resource_overrides.get(
                    tuple(cycle.node_ids), resolved_node_resources
                ),
                backend_preference,
                engine_descriptors=engine_descriptors,
            ),
            _cycle_download_score(
                cycle, command.model_card.model_id, resolved_download_status
            ),
            _cycle_engine_ready_score(
                cycle,
                cycle_resource_overrides.get(
                    tuple(cycle.node_ids), resolved_node_resources
                ),
                command.model_card.placement.compatible_backends,
            ),
            sum(
                (node_memory[node_id].ram_available for node_id in cycle),
                start=Memory(),
            ),
        ),
    )
    if (
        selected_override := cycle_resource_overrides.get(
            tuple(selected_cycle.node_ids)
        )
    ) is not None:
        resolved_node_resources = dict(selected_override)

    # Single-node: force Pipeline/Ring (Tensor and Jaccl require multi-node)
    if len(selected_cycle) == 1:
        command.instance_meta = InstanceMeta.MlxRing
        command.sharding = Sharding.Pipeline

    # The selected cycle's engine decides the instance shape. A multi-node
    # GGUF cycle (llama_server common, mlx not) resolves to the RPC
    # driver-plus-donors shape regardless of the requested instance_meta,
    # mirroring the single-node coercion above: instance_meta is an MLX-shape
    # vocabulary and the served engine has exactly one multi-node form.
    selected_is_rpc = _is_llama_rpc_cycle(
        selected_cycle, command.model_card, resolved_node_resources
    )
    single_node_backend: str | None = None
    if (
        len(selected_cycle) == 1
        and (
            single_resources := resolved_node_resources.get(selected_cycle.node_ids[0])
        )
        is not None
    ):
        single_node_backend = resolve_node_backend(
            _card_platform_backends(command.model_card, single_resources)
            if engine_descriptors is None
            else _card_platform_backends(
                command.model_card,
                single_resources,
                engine_descriptors=engine_descriptors,
            ),
            backend_preference,
            single_resources.backends,
        )
    if native_music:
        single_node_backend = native_assessments[
            selected_cycle.node_ids[0]
        ].policy.backend
    if command.instance_meta == InstanceMeta.LlamaRpc and not selected_is_rpc:
        raise PlacementError(
            "Requested a multi-node llama.cpp (RPC) placement, but the "
            "selected cycle does not serve this model via llama_server on "
            "every node."
        )

    driver_node: NodeId | None = None
    selected_rpc_backend: str | None = None
    if selected_is_rpc:
        # Driver = the node with the largest usable VRAM (most layers land
        # locally, minimizing cross-network boundaries), tie-broken by which
        # node already has the model on disk (only the driver reads the GGUF).
        driver_node = rpc_driver_by_cycle.get(tuple(selected_cycle.node_ids))
        if driver_node is None:
            raise PlacementError(
                "The selected RPC cycle has no memory-qualified driver. Retry "
                "after accelerator telemetry converges."
            )
        common_tags = _common_served_accelerator_tags(
            selected_cycle,
            command.model_card,
            resolved_node_resources,
        )
        if projector_memory.in_bytes > 0:
            selected_rpc_backend = resolve_node_backend(
                common_tags,
                backend_preference,
                common_tags,
            )
        shard_assignments = get_shard_assignments_for_llama_rpc(
            command.model_card, selected_cycle, driver_node
        )
    elif native_music:
        shard_assignments = get_single_host_native_music_shard_assignments(
            command.model_card, selected_cycle.node_ids[0]
        )
    elif command.model_card.separation is not None:
        # The cycle filter admitted the complete native workload on the actual
        # backend's memory pool. Generic text layer allocation would reinterpret
        # a CPU placement through an unrelated (possibly exhausted) GPU pool.
        shard_assignments = get_single_host_separation_shard_assignments(
            command.model_card, selected_cycle.node_ids[0]
        )
    elif single_node_backend == "mlx_video-metal":
        shard_assignments = get_single_host_video_shard_assignments(
            command.model_card, selected_cycle.node_ids[0]
        )
    else:
        selected_resolved_backends = {
            node_id: resolve_node_backend(
                _card_platform_backends(command.model_card, resources)
                if engine_descriptors is None
                else _card_platform_backends(
                    command.model_card,
                    resources,
                    engine_descriptors=engine_descriptors,
                ),
                backend_preference,
                resources.backends,
            )
            for node_id in selected_cycle.node_ids
            if (resources := resolved_node_resources.get(node_id)) is not None
        }
        eligible_bytes = 0
        if len(selected_cycle) == 1:
            only_node = selected_cycle.node_ids[0]
            only_resources = resolved_node_resources.get(only_node)
            if only_resources is not None:
                policy = only_resources.engine_memory_settings.get(
                    selected_resolved_backends.get(only_node) or ""
                )
                if policy and policy.file_reservation:
                    eligible_bytes = policy.file_reservation.eligible
        shard_assignments = get_shard_assignments(
            command.model_card,
            selected_cycle,
            command.sharding,
            node_memory,
            _effective_vram_for_resolved_backends(
                node_vram, shared_gpu_memory, selected_resolved_backends
            ),
            # The lane each node will be stamped with below, resolved the same
            # way the cycle filter resolved it, so both memory checks count
            # the same resident weights.
            resolved_backends=selected_resolved_backends,
            eligible_bytes=eligible_bytes,
        )

    # Persist the per-node resolved backend tag on each shard (#330). The worker
    # then dispatches its runner from this replicated value instead of
    # re-probing its own backends at spawn time, which also lets a card resolve
    # to different engines per node on a heterogeneous cycle. Resolution uses the
    # same resolve_node_backend the worker would, against the master's telemetry
    # view of each node's advertised backends. A node absent from node_resources
    # leaves resolved_backend=None, and the worker falls back to its local probe.
    # An RPC placement restricts resolution to the llama_server tags: the whole
    # cycle runs the served RPC machinery by construction, and a card that also
    # allows in-process llama_cpp (with it earlier in preference or alphabetical
    # order) must not stamp the driver with a tag that would dispatch the
    # single-node in-process runner.
    stamped_runner_to_shard = dict(shard_assignments.runner_to_shard)
    for node_id, runner_id in shard_assignments.node_to_runner.items():
        resources = resolved_node_resources.get(node_id)
        compatible_backends = (
            _card_platform_backends(command.model_card, resources)
            if engine_descriptors is None
            else _card_platform_backends(
                command.model_card, resources, engine_descriptors=engine_descriptors
            )
        )
        if selected_is_rpc:
            compatible_backends = (
                frozenset({selected_rpc_backend})
                if selected_rpc_backend is not None
                else frozenset(
                    tag
                    for tag in compatible_backends
                    if engine_of(tag) == "llama_server"
                )
            )
        resolved_backend = (
            resolve_node_backend(
                compatible_backends, backend_preference, resources.backends
            )
            if resources is not None
            else None
        )
        if native_music:
            resolved_backend = native_assessments[node_id].policy.backend
        if resolved_backend is not None:
            shard = stamped_runner_to_shard[runner_id]
            updates: dict[str, object] = {"resolved_backend": resolved_backend}
            if native_music:
                updates["native_music_policy"] = native_assessments[node_id].policy
            if (
                command.model_card.music is not None
                or command.model_card.separation is not None
                or engine_of(resolved_backend)
                in {"stable_diffusion_cpp", "mlx_video", "audio_cpp_speech"}
            ):
                assert resources is not None
                build = resources.engine_builds.get(resolved_backend) or (
                    resources.installable_engine_builds.get(resolved_backend)
                    if resolved_backend in resources.on_demand_backends
                    else None
                )
                if build is None:
                    raise PlacementError(
                        "Native placement lacks its exact engine build"
                    )
                updates["resolved_engine_build"] = build
            if package_engine_of(resolved_backend) is not None:
                # The runner finds an engine package's generation by its
                # manifest digest. Without it a later activation could move
                # this placement onto a build it was never admitted for.
                assert resources is not None
                # A package the node will install first is stamped with the
                # build its package list offers; the worker installs exactly
                # that build or gives the instance up.
                build = resources.engine_builds.get(resolved_backend) or (
                    resources.installable_engine_builds.get(resolved_backend)
                    if resolved_backend in resources.on_demand_backends
                    else None
                )
                if build is None:
                    raise PlacementError(
                        "Engine package placement lacks its exact package build"
                    )
                updates["resolved_engine_build"] = build
            if engine_of(resolved_backend) == "vllm" and resources is not None:
                build = _vllm_placement_build(resolved_backend, resources)
                if build is not None:
                    updates["resolved_engine_build"] = build
            if engine_of(resolved_backend) == "comfy" and resources is not None:
                build = _comfy_placement_build(
                    command.model_card, resolved_backend, resources
                )
                if build is not None:
                    updates["resolved_engine_build"] = build
            stamped_runner_to_shard[runner_id] = shard.model_copy(update=updates)
    shard_assignments = ShardAssignments(
        model_id=shard_assignments.model_id,
        runner_to_shard=stamped_runner_to_shard,
        node_to_runner=shard_assignments.node_to_runner,
    )

    shard_assignments = _stamp_llama_server_settings(
        shard_assignments, resolved_node_resources
    )
    shard_assignments = _stamp_separation_policy(shard_assignments)
    shard_assignments = _stamp_engine_package_options(
        shard_assignments,
        model_engine_options=model_engine_options,
        launch_overrides=effective_launch_options,
        descriptors_by_build=_collect_cluster_descriptors(
            resolved_node_resources, engine_descriptors
        ),
    )

    # Stamp the context-admission ceiling into the placement decision (#279
    # slice 2). Computed once here, so every rank reads the identical value off
    # replicated state rather than recomputing from the (telemetry-plane,
    # last-write-wins) node memory. The live ram_available handed in is the
    # figure this placement was just admitted against (the master hands in
    # memory already net of placements telemetry may not show yet, see
    # reserve_system_ram_usage); it sizes the served window of a fixed-window
    # engine whose KV lands in system RAM.
    context_token_limit = instance_context_token_limit(
        shard_assignments,
        {
            node_id: node_memory[node_id].ram_total
            for node_id in selected_cycle.node_ids
        },
        node_vram=_effective_vram_for_resolved_backends(
            node_vram,
            shared_gpu_memory,
            {
                node_id: shard_assignments.runner_to_shard[runner_id].resolved_backend
                for node_id, runner_id in shard_assignments.node_to_runner.items()
            },
        ),
        unified_memory_gpu_nodes=unified_memory_gpu_nodes,
        node_ram_available={
            node_id: node_memory[node_id].ram_available
            for node_id in selected_cycle.node_ids
        },
        fixed_memory_by_node=(
            {driver_node: projector_memory}
            if driver_node is not None and projector_memory.in_bytes > 0
            else (
                {selected_cycle.node_ids[0]: projector_memory}
                if len(selected_cycle) == 1 and projector_memory.in_bytes > 0
                else {}
            )
        ),
    )
    context_token_limit = served_context_window(
        shard_assignments,
        context_token_limit,
        requested=command.requested_context_tokens,
        served_default=served_context_default,
    )

    try:
        shard_assignments = _authorize_profiles(
            shard_assignments, context_token_limit, topology, node_resources or {}
        )
    except _RefusedProfileError as refused:
        # Retry automatic selection with just this exact node/lane removed.
        # The admitted context is known only after resolving the full placement.
        if (
            node_resources is None
            or refused.tag not in node_resources[refused.node].backends
        ):
            raise
        prior = node_resources[refused.node]
        reduced = prior.model_copy(
            update={
                "backends": prior.backends - {refused.tag},
                "on_demand_backends": prior.on_demand_backends - {refused.tag},
            }
        )
        return place_instance(
            command,
            topology,
            current_instances,
            node_memory,
            node_network,
            required_nodes=required_nodes,
            download_status=download_status,
            excluded_nodes=excluded_nodes,
            node_resources={**node_resources, refused.node: reduced},
            node_vram=node_vram,
            unified_memory_gpu_nodes=unified_memory_gpu_nodes,
            stamped_exclusions=stamped_exclusions,
            approved_remote_code_identities=approved_remote_code_identities,
            served_context_default=served_context_default,
            node_install_ids=node_install_ids,
            native_music_commitments=native_music_commitments,
            model_engine_orders=model_engine_orders,
            package_needs=package_needs,
            shared_gpu_memory=shared_gpu_memory,
            engine_package_pins=engine_package_pins,
            model_engine_options=model_engine_options,
            engine_options=engine_options,
            engine_descriptors=engine_descriptors,
        )
    for assigned in shard_assignments.runner_to_shard.values():
        _check_file_settings(assigned, context_token_limit)

    cycle_digraph: Topology = topology.get_subgraph_from_nodes(selected_cycle.node_ids)

    # The accepted command identity is also the resulting placement identity.
    # This lets API clients correlate an acknowledgement with exactly one
    # runtime without guessing from model name or observation order. Repair
    # commands receive fresh command IDs, so replacement placements remain
    # independently identifiable.
    instance_id = InstanceId(str(command.command_id))
    # Persist the CALLER'S per-placement exclusions on the instance (#658):
    # repair re-placements reconstruct intent from the instance, and without
    # this record they widened eligibility back to the full topology. Repair
    # callers pass ``stamped_exclusions`` (the original intent) separately
    # from ``excluded_nodes`` (intent plus their own transiently failed
    # nodes), so one transient failure is not laundered into permanent
    # operator intent across repair generations (PR #667 review). Sorted so
    # the replicated placement event is deterministic.
    stamp_source = (
        stamped_exclusions if stamped_exclusions is not None else excluded_nodes
    )
    stamped_exclusions_list = sorted(stamp_source) if stamp_source else []
    # Which machine each node is, so a later master can recognize one that
    # comes back under a new node ID.
    host_install_ids = {
        node_id: node_install_ids[node_id]
        for node_id in shard_assignments.node_to_runner
        if node_install_ids is not None and node_id in node_install_ids
    }
    target_instances = dict(deepcopy(current_instances))

    if selected_is_rpc:
        assert driver_node is not None
        # Donor endpoints are chosen once here and stamped on the instance:
        # the donor binds exactly this address and the driver dials it, so the
        # two sides can never disagree. Address selection reuses the ring's
        # observed-connection prioritiser (Thunderbolt first, VPN last, #265).
        used_ports = _listener_ports_in_use(target_instances)
        donor_ports: dict[NodeId, int] = {}
        for donor_node_id in selected_cycle.node_ids:
            if donor_node_id == driver_node:
                continue
            picked = random_ephemeral_port(used_ports)
            used_ports.add(picked)
            donor_ports[donor_node_id] = picked
        donor_endpoints = get_llama_rpc_donor_endpoints(
            selected_cycle=selected_cycle,
            driver_node=driver_node,
            cycle_digraph=cycle_digraph,
            node_network=node_network,
            donor_ports=donor_ports,
        )
        target_instances[instance_id] = LlamaRpcInstance(
            instance_id=instance_id,
            shard_assignments=shard_assignments,
            context_token_limit=context_token_limit,
            requested_context_tokens=command.requested_context_tokens,
            excluded_nodes=stamped_exclusions_list,
            excluded_install_ids=sorted(command.excluded_install_ids),
            host_install_ids=host_install_ids,
            system_role=command.system_role,
            engine_order=list(command.engine_order or ()),
            driver_node=driver_node,
            donor_endpoints=donor_endpoints,
        )
        return target_instances

    match command.instance_meta:
        case InstanceMeta.LlamaRpc:
            # Unreachable: an explicit LlamaRpc request either resolved to the
            # RPC shape (returned above) or raised when the cycle cannot serve
            # it. Kept for match exhaustiveness.
            raise PlacementError(
                "Requested a multi-node llama.cpp (RPC) placement, but the "
                "selected cycle does not serve this model via llama_server."
            )
        case InstanceMeta.MlxJaccl:
            # TODO(evan): shard assignments should contain information about ranks, this is ugly
            def get_device_rank(node_id: NodeId) -> int:
                runner_id = shard_assignments.node_to_runner[node_id]
                shard_metadata = shard_assignments.runner_to_shard.get(runner_id)
                assert shard_metadata is not None
                return shard_metadata.device_rank

            zero_node_ids = [
                node_id
                for node_id in selected_cycle.node_ids
                if get_device_rank(node_id) == 0
            ]
            assert len(zero_node_ids) == 1
            coordinator_node_id = zero_node_ids[0]

            mlx_jaccl_devices = get_mlx_jaccl_devices_matrix(
                [node_id for node_id in selected_cycle],
                cycle_digraph,
            )
            mlx_jaccl_coordinators = get_mlx_jaccl_coordinators(
                coordinator=coordinator_node_id,
                coordinator_port=random_ephemeral_port(
                    _listener_ports_in_use(target_instances)
                ),
                cycle_digraph=cycle_digraph,
                node_network=node_network,
            )
            target_instances[instance_id] = MlxJacclInstance(
                instance_id=instance_id,
                shard_assignments=shard_assignments,
                context_token_limit=context_token_limit,
                requested_context_tokens=command.requested_context_tokens,
                excluded_nodes=stamped_exclusions_list,
                excluded_install_ids=sorted(command.excluded_install_ids),
                host_install_ids=host_install_ids,
                system_role=command.system_role,
                engine_order=list(command.engine_order or ()),
                jaccl_devices=mlx_jaccl_devices,
                jaccl_coordinators=mlx_jaccl_coordinators,
            )
        case InstanceMeta.MlxRing:
            ephemeral_port = random_ephemeral_port(
                _listener_ports_in_use(target_instances)
            )
            hosts_by_node = get_mlx_ring_hosts_by_node(
                selected_cycle=selected_cycle,
                cycle_digraph=cycle_digraph,
                ephemeral_port=ephemeral_port,
                node_network=node_network,
            )
            target_instances[instance_id] = MlxRingInstance(
                instance_id=instance_id,
                shard_assignments=shard_assignments,
                context_token_limit=context_token_limit,
                requested_context_tokens=command.requested_context_tokens,
                excluded_nodes=stamped_exclusions_list,
                excluded_install_ids=sorted(command.excluded_install_ids),
                host_install_ids=host_install_ids,
                system_role=command.system_role,
                engine_order=list(command.engine_order or ()),
                hosts_by_node=hosts_by_node,
                ephemeral_port=ephemeral_port,
            )

    return target_instances


def _placement_intent_from_instance(
    instance: Instance,
) -> tuple[ModelCard, Sharding, InstanceMeta, int]:
    """Recover the placement intent (model, sharding, backend, width) of an instance.

    The model card, sharding family, and instance backend are read back off the
    instance's shards so a recovery re-placement reproduces the original intent.
    Returns the width (node count) too. Raises :class:`PlacementError` if the
    instance carries no shards (a structurally-allowed empty ``ShardAssignments``
    has no model to re-place), letting callers tear the husk down on the same
    path they use for a genuine no-fit rather than crashing.
    """
    shards = list(instance.shard_assignments.runner_to_shard.values())
    if not shards:
        raise PlacementError(
            f"Cannot re-place instance {instance.instance_id}: it has no shards"
        )
    # All shards of an instance share one model card.
    model_card = shards[0].model_card
    sharding = (
        Sharding.Tensor
        if any(isinstance(shard, TensorShardMetadata) for shard in shards)
        else Sharding.Pipeline
    )
    instance_meta = instance_meta_of(instance)
    width = len(instance.shard_assignments.node_to_runner)
    return model_card, sharding, instance_meta, width


def fallback_command_for_refused_instance(
    instance: Instance, refusing_node: NodeId
) -> PlaceInstance:
    """Build the anywhere-but-the-refuser fallback for a memory-refused instance.

    The primary #290 recovery re-places one node WIDER so every shard shrinks,
    but on a heterogeneous fleet the wider width can be unsatisfiable by
    construction: an MLX model refused at the full Mac width cannot add an AMD
    node, so the wider attempt raises and recovery used to give up even though
    a narrower cycle EXCLUDING the memory-constrained refuser would fit
    (observed live: a 3-Mac placement refused on the 16GB node dead-ended at
    min_nodes=4 while the 24GB node could serve the model alone). This
    fallback re-places at ``min_nodes=1`` with the refusing node excluded,
    letting the planner pick the best remaining cycle; the memory fit-check,
    not the width, decides. The caller treats a second failure as terminal.
    """
    model_card, sharding, instance_meta, _width = _placement_intent_from_instance(
        instance
    )
    return PlaceInstance(
        model_card=model_card,
        sharding=sharding,
        instance_meta=instance_meta,
        min_nodes=1,
        # The refusing node plus the instance's original per-placement
        # exclusions (#658): the anywhere-fallback still may not land on
        # nodes the caller excluded.
        excluded_nodes=sorted({*instance.excluded_nodes, refusing_node}),
        excluded_install_ids=sorted(instance.excluded_install_ids),
        # System-role marker (intelligent-fabric steward): repair
        # re-placements re-stamp it so the flag survives node loss.
        system_role=instance.system_role,
        requested_context_tokens=instance.requested_context_tokens,
        # A launch that picked its engine keeps the pick through a repair.
        engine_order=list(instance.engine_order) or None,
    )


def replacement_command_for_refused_instance(instance: Instance) -> PlaceInstance:
    """Build a *wider* placement command to recover a memory-refused instance.

    When a worker refuses its shard for lack of GPU-wireable memory at load
    time (#290), the master re-places the same model one node wider so every
    node holds a smaller share. The placement intent (model card, sharding
    family, instance backend, per-placement node exclusions) is recovered
    from the instance itself; the caller's original exclusions are stamped
    on the instance at placement time (#658), so the wider re-placement
    keeps honoring them instead of searching the full topology.

    ``min_nodes`` is the refused width plus one. Raising it past the cluster
    size makes :func:`place_instance` raise :class:`PlacementError`, which the
    caller treats as the terminal "cannot fit anywhere" outcome — this bounds
    the refuse→re-place loop to at most ``cluster_size`` iterations.

    Raises :class:`PlacementError` if the instance carries no shards.
    """
    model_card, sharding, instance_meta, width = _placement_intent_from_instance(
        instance
    )
    return PlaceInstance(
        model_card=model_card,
        sharding=sharding,
        instance_meta=instance_meta,
        min_nodes=width + 1,
        # The instance's original per-placement exclusions (#658); the wider
        # re-placement keeps honoring the caller's intent.
        excluded_nodes=sorted(instance.excluded_nodes),
        excluded_install_ids=sorted(instance.excluded_install_ids),
        # System-role marker (intelligent-fabric steward): repair
        # re-placements re-stamp it so the flag survives node loss.
        system_role=instance.system_role,
        requested_context_tokens=instance.requested_context_tokens,
        # A launch that picked its engine keeps the pick through a repair.
        engine_order=list(instance.engine_order) or None,
        engine_options=_instance_engine_options(instance),
    )


def _instance_engine_options(instance: Instance) -> dict[str, JsonValue] | None:
    """Return stamped non-empty package options from an instance's shards, if any."""
    for shard in instance.shard_assignments.runner_to_shard.values():
        if shard.engine_options:
            return dict(shard.engine_options)
    return None


def replacement_command_for_engine_refused_instance(
    instance: Instance,
) -> PlaceInstance:
    """Build a *same-width* re-placement for a model an engine package refused.

    The engine's refusal says nothing about the node or its memory, so the
    width, the exclusions and the engine order are the instance's own. What
    changes is which engines are on offer: the caller passes
    :func:`place_instance` node resources without the build that refused
    (:func:`without_engine_builds`), and the order then picks the next engine.

    Raises :class:`PlacementError` if the instance carries no shards.
    """
    model_card, sharding, instance_meta, width = _placement_intent_from_instance(
        instance
    )
    return PlaceInstance(
        model_card=model_card,
        sharding=sharding,
        instance_meta=instance_meta,
        min_nodes=width,
        excluded_nodes=sorted(instance.excluded_nodes),
        excluded_install_ids=sorted(instance.excluded_install_ids),
        system_role=instance.system_role,
        requested_context_tokens=instance.requested_context_tokens,
        engine_order=list(instance.engine_order) or None,
    )


def replacement_command_for_download_failed_instance(
    instance: Instance, excluded_nodes: AbstractSet[NodeId]
) -> PlaceInstance:
    """Build a *same-width* re-placement that avoids the download-failed nodes (#381).

    When a rank's model download terminally fails (disk full, transient HF or
    network error), the instance can never become ready. Recovery keeps the
    same world size but excludes the node(s) whose download failed, forcing the
    planner onto healthy nodes. If too few nodes remain to host the width,
    :func:`place_instance` raises :class:`PlacementError`, which the caller
    treats as the terminal "cannot recover" outcome and stops at the teardown —
    bounding recovery to the available healthy nodes rather than looping.

    The excluded set must be passed to :func:`place_instance` as well; it is
    carried on the command only as a record of intent.

    Raises :class:`PlacementError` if the instance carries no shards.
    """
    model_card, sharding, instance_meta, width = _placement_intent_from_instance(
        instance
    )
    return PlaceInstance(
        model_card=model_card,
        sharding=sharding,
        instance_meta=instance_meta,
        min_nodes=width,
        # The union of the instance's original per-placement exclusions
        # (#658) and the newly failed node(s): repair must not land on
        # nodes the caller excluded, nor on the nodes that just failed.
        excluded_nodes=sorted({*instance.excluded_nodes, *excluded_nodes}),
        excluded_install_ids=sorted(instance.excluded_install_ids),
        # System-role marker (intelligent-fabric steward): repair
        # re-placements re-stamp it so the flag survives node loss.
        system_role=instance.system_role,
        requested_context_tokens=instance.requested_context_tokens,
        # A launch that picked its engine keeps the pick through a repair.
        engine_order=list(instance.engine_order) or None,
        engine_options=_instance_engine_options(instance),
    )


def delete_instance(
    command: DeleteInstance,
    current_instances: Mapping[InstanceId, Instance],
) -> dict[InstanceId, Instance]:
    target_instances = dict(deepcopy(current_instances))
    if command.instance_id in target_instances:
        del target_instances[command.instance_id]
        return target_instances
    raise ValueError(f"Instance {command.instance_id} not found")


def get_transition_events(
    current_instances: Mapping[InstanceId, Instance],
    target_instances: Mapping[InstanceId, Instance],
    tasks: Mapping[TaskId, Task],
) -> Sequence[Event]:
    events: list[Event] = []

    # find instances to create
    for instance_id, instance in target_instances.items():
        if instance_id not in current_instances:
            events.append(
                InstanceCreated(
                    instance=instance,
                )
            )

    # find instances to delete
    for instance_id in current_instances:
        if instance_id not in target_instances:
            for task in tasks.values():
                if task.instance_id == instance_id and task.task_status in [
                    TaskStatus.Pending,
                    TaskStatus.Running,
                ]:
                    events.append(
                        TaskStatusUpdated(
                            task_status=TaskStatus.Cancelled,
                            task_id=task.task_id,
                        )
                    )

            events.append(
                InstanceDeleted(
                    instance_id=instance_id,
                )
            )

    return events


def cancel_unnecessary_downloads(
    instances: Mapping[InstanceId, Instance],
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> Sequence[DownloadCommand]:
    commands: list[DownloadCommand] = []
    currently_downloading = [
        (k, v.shard_metadata.model_card.model_id)
        for k, vs in download_status.items()
        for v in vs
        if isinstance(v, (DownloadOngoing))
    ]
    active_models = set(
        (
            node_id,
            instance.shard_assignments.runner_to_shard[runner_id].model_card.model_id,
        )
        for instance in instances.values()
        for node_id, runner_id in instance.shard_assignments.node_to_runner.items()
    )
    for pair in currently_downloading:
        if pair not in active_models:
            commands.append(CancelDownload(target_node_id=pair[0], model_id=pair[1]))

    return commands
