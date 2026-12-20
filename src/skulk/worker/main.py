import base64
import hashlib
import io
import ipaddress
import math
import mimetypes
import os
import shutil
import sys
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable, Container, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, Literal, cast, final

import anyio
from anyio import (
    BrokenResourceError,
    ClosedResourceError,
    WouldBlock,
    fail_after,
    from_thread,
    to_thread,
)
from anyio.lowlevel import checkpoint, checkpoint_if_cancelled
from loguru import logger
from packaging.tags import platform_tags
from pydantic import JsonValue

from skulk.download.download_utils import (
    MODEL_FILES_INCOMPLETE_MARKER,
    build_model_path,
    companion_download_specs,
    installed_artifact_in_path,
    resolve_native_music_source_directory,
)
from skulk.engines.compatibility import (
    model_artifact_identity,
    model_primary_operation,
    node_conditions_for_backend,
)
from skulk.engines.descriptor import EngineOptionsError, canonical_options_digest
from skulk.engines.estimate import NormalizedEngineEstimate
from skulk.engines.load_results import (
    PROCESS_ENGINE_LOAD_RESULTS,
    EngineLoadResults,
    with_load_results,
)
from skulk.engines.updates import (
    PROCESS_ENGINE_UPDATES,
    EngineUpdateService,
)
from skulk.provisioning.ace_step_inventory import (
    ACE_STEP_PACKAGES,
    select_ace_step_package,
)
from skulk.provisioning.ace_step_manager import AceStepRuntimeManager
from skulk.provisioning.demucs_inventory import DEMUCS_PACKAGES, select_demucs_package
from skulk.provisioning.demucs_manager import DemucsRuntimeManager
from skulk.provisioning.demucs_runtime import (
    DemucsBuildMismatchError,
    DemucsStorageError,
)
from skulk.provisioning.engine_install import InstalledEngine
from skulk.routing.connection_message import ConnectionMessage
from skulk.routing.output_media import OutputMediaPacket
from skulk.routing.realtime_audio import RealtimeAudioPacket
from skulk.routing.router import TelemetrySender
from skulk.routing.speech_media import SpeechMediaPacket
from skulk.routing.trace_data import TraceDataPacket
from skulk.routing.vision_media import VisionMediaPacket
from skulk.routing.zenoh_status import ZenohPeerSampler
from skulk.shared.apply import apply
from skulk.shared.backends import (
    ENGINE_LOAD_REFUSED_FAILURE_MARKER,
    ENGINE_UNAVAILABLE_FAILURE_MARKER,
    ENGINE_UNKNOWN_FAILURE_MARKER,
    engine_load_refusal_code,
    engine_of,
    package_engine_of,
)
from skulk.shared.constants import (
    SKULK_ENGINES_DIR,
    SKULK_IMAGE_TRANSPORT_DEBUG,
    SKULK_MAX_CHUNK_SIZE,
    SKULK_MUSIC_OUTPUT_DIR,
    SKULK_NATIVE_MUSIC_INPUT_DIR,
    SKULK_NATIVE_MUSIC_OUTPUT_DIR,
    SKULK_SEPARATION_INPUT_DIR,
    SKULK_SEPARATION_OUTPUT_DIR,
    SKULK_VIDEO_INPUT_DIR,
    SKULK_VIDEO_OUTPUT_DIR,
)
from skulk.shared.log_summaries import summarize_task_for_log
from skulk.shared.models.engine_memory_settings import (
    backend_engine_memory_settings,
    observe_engine_memory_settings,
)
from skulk.shared.models.memory_estimate import (
    GPU_VRAM_WORKING_SET_FRACTION,
    LOAD_FIT_TOLERANCE,
    UMA_GPU_OS_HEADROOM,
    amd_unified_memory_limit,
    backend_offloads_to_vram,
    estimate_shard_footprint,
    gb10_unified_memory_pool,
    gb10_working_set_ceiling,
    gpu_working_set_ceiling,
    is_gb10_accelerator,
    shard_admission_context_tokens,
    shard_preallocates_kv_upfront,
    vulkan_fills_carve_first,
)
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelId,
    add_to_card_cache,
    delete_custom_card,
    get_current_registry_card,
    record_custom_card_mutation_applied,
    register_installed_card_record,
)
from skulk.shared.models.native_music_admission import assess_native_music_placement
from skulk.shared.models.remote_code_approval import (
    MODEL_TRUST_FAILURE_MARKER,
    require_remote_code_approval,
)
from skulk.shared.types.audio import RealtimeAudioInputFrame
from skulk.shared.types.capability_nodes import CapabilityNodeSummary
from skulk.shared.types.chunks import (
    DataChunk,
    InputImageChunk,
    MusicChunk,
    MusicEditingChunk,
    SeparationChunk,
    VideoChunk,
)
from skulk.shared.types.commands import (
    FailInstance,
    ForwarderCommand,
    ForwarderDownloadCommand,
    RefuseInstancePlacement,
    RetryDownload,
    StartDownload,
    TaskCancelled,
)
from skulk.shared.types.common import CommandId, NodeId, SystemId
from skulk.shared.types.diagnostics import (
    RunnerSupervisorDiagnostics,
    RunnerTaskCancelResponse,
    VisionMediaIngressDiagnostics,
)
from skulk.shared.types.engine_packages import (
    UNSUPPORTED_MODEL_CODE,
    EnginePackageOperation,
    NodeEngineLoadResult,
)
from skulk.shared.types.engine_pins import (
    EnginePackagePinMap,
    active_pinned_build,
    engine_package_pin,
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
    EnginePackageChangeCompleted,
    EnginePackageChangeRequested,
    EnginePackageNeedStated,
    EnginePackageOperationCancelRequested,
    EnginePackageOperationCompleted,
    EnginePackageOperationRequested,
    EnginePackagePinSet,
    Event,
    IndexedEvent,
    ModelTrustApprovalChanged,
    NodeDownloadProgress,
    NodeGatheredInfo,
    NodeTimedOut,
    RunnerStatusUpdated,
    StagedModelEvicted,
    StateSnapshotHydrated,
    TaskCreated,
    TaskDeleted,
    TaskFailed,
    TaskStatusUpdated,
    TopologyEdgeCreated,
    TopologyEdgeDeleted,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.multiaddr import Multiaddr
from skulk.shared.types.music import MusicOutputManifest
from skulk.shared.types.profiling import MemoryUsage, NodeDataTransport, NodeResources
from skulk.shared.types.state import State
from skulk.shared.types.tasks import (
    AudioSeparation,
    AudioTranscription,
    CancelTask,
    CreateRunner,
    DownloadModel,
    ImageEdits,
    InstallEngine,
    LoadModel,
    MusicEditing,
    MusicGeneration,
    RealtimeAudioTranscription,
    Shutdown,
    SpeechSynthesis,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
    VideoGeneration,
)
from skulk.shared.types.telemetry import (
    TELEMETRY_PLANE_INFO,
    NodeTelemetry,
    TelemetryView,
    record_membership_from_event,
)
from skulk.shared.types.topology import Connection, SocketConnection
from skulk.shared.types.video import (
    VIDEO_OUTPUT_FILENAME,
    VIDEO_THUMBNAIL_FILENAME,
    VideoOutputManifest,
    VideoReferenceSpec,
)
from skulk.shared.types.worker.downloads import (
    DownloadAttemptId,
    DownloadCompleted,
    DownloadOngoing,
    DownloadPending,
    DownloadProgress,
)
from skulk.shared.types.worker.instances import (
    Instance,
    InstanceFailureCode,
    InstanceId,
    LlamaRpcInstance,
    MlxRingInstance,
)
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerId,
    RunnerReady,
    RunnerStatus,
)
from skulk.shared.types.worker.shards import (
    PipelineShardMetadata,
    RpcDonorShardMetadata,
    ShardMetadata,
    TensorShardMetadata,
)
from skulk.store.config import (
    StagingNodeConfig,
    persist_model_trust_config,
    resolve_config_path,
)
from skulk.store.installed_cards import (
    refresh_registry_installed_card_if_same_artifact,
    require_registry_installed_artifact,
)
from skulk.store.model_store_client import ModelStoreClient
from skulk.store.staging_eviction import (
    MINIMUM_STAGING_FREE_DISK_BYTES,
    STARTUP_RECENT_USE_GRACE_SECONDS,
    StagingCapacityError,
    StagingEvictionReport,
    enforce_staging_budget,
    staging_directory_name,
    touch_last_used,
)
from skulk.utils.channels import Receiver, Sender, channel
from skulk.utils.crash_window import CrashWindow
from skulk.utils.info_gatherer.info_gatherer import (
    GatheredInfo,
    InfoGatherer,
)
from skulk.utils.info_gatherer.net_profile import check_reachable
from skulk.utils.keyed_backoff import KeyedBackoff
from skulk.utils.runtime_files import RuntimeLock
from skulk.utils.task_group import TaskGroup
from skulk.worker.ace_step_preparation import AceStepPreparationController
from skulk.worker.demucs_preparation import DemucsPreparationController
from skulk.worker.native_music_media import (
    NativeMusicMediaOwner,
    local_native_music_task,
)
from skulk.worker.native_music_output import NativeMusicTask
from skulk.worker.plan import awaited_engine_package, plan
from skulk.worker.runner.ace_step.context import NativeMusicRunnerContext
from skulk.worker.runner.ace_step.resources import NativeMusicHostGuard
from skulk.worker.runner.bootstrap import WEDGE_FAILURE_MARKER
from skulk.worker.runner.comfy.orphan_sweep import sweep_orphaned_comfy_servers
from skulk.worker.runner.demucs.context import SeparationRunnerContext
from skulk.worker.runner.demucs.source_fence import (
    SourceReadFence,
    acquire_source_read_fence,
)
from skulk.worker.runner.runner_supervisor import RunnerSupervisor
from skulk.worker.runner.vllm.orphan_sweep import sweep_orphaned_vllm_engines
from skulk.worker.separation_custody import (
    SeparationSourceCustody,
    separation_reader_key,
)
from skulk.worker.separation_input import (
    SeparationInputReceiver,
    local_separation_input_task,
    separation_file_effect,
)
from skulk.worker.separation_output import SeparationOutputProducer
from skulk.worker.separation_sources import SeparationSourceStore

_STALE_RESET_MAX_WAIT_TICKS = 300
"""How many ~100ms planning ticks to hold planning while stale download
resets round-trip through the master (~30s). The deadline exists so a
masterless interval cannot freeze the worker forever - past it, planning
resumes and the download coordinator's missing-directory self-heal covers
the residual risk."""

_IN_USE_MARKER_REFRESH_SECONDS = 60.0
"""How often the recency markers of in-use staged models are refreshed, so
they stay well inside ``STARTUP_RECENT_USE_GRACE_SECONDS`` while serving."""


_RUNNER_CRASH_THRESHOLD = 3
"""Runner failures (crashes + local fit-refusals) for one instance within
``_RUNNER_CRASH_WINDOW_SECONDS`` before the worker gives up and deletes it."""

_RUNNER_CRASH_WINDOW_SECONDS = 60.0
"""Rolling window for ``_RUNNER_CRASH_THRESHOLD`` (see CrashWindow)."""


_LOAD_FIT_TOLERANCE = LOAD_FIT_TOLERANCE
"""Fraction by which a shard's estimated footprint may exceed live usable memory
before the pre-load guard refuses (#383). Shared with the estimator, which
leaves the same headroom when it sizes a live-RAM served window.

The footprint from ``estimate_shard_footprint`` already bakes in the engine
overhead factor (1.30 for MLX), a full ``KV_CONTEXT_BUDGET_TOKENS`` KV
reservation, and a flat floor, so it overstates the real resident need. The
master admits on the same padded estimate but against a *gossiped* usable
figure, while this guard re-measures *live*; on a borderline multi-node split
the live reading can sit a few hundred MB below the gossiped one (staging churn,
telemetry lag), so requiring ``usable >= footprint`` exactly flips a placement
the master already admitted into a refusal on a sub-GB jitter, observed as a
0.2GB / 2% miss refusing Devstral-24B at the LoadModel re-check across the
3-kite ring (#383, Phase 0). Allowing the footprint to exceed usable by this
margin absorbs that jitter (the 30% pad means actual resident still fits) while
a *gross* shortfall (a node that genuinely loaded another model since admission)
still refuses, preserving the leak-on-OOM guard (#290/#239)."""

_REALTIME_AUDIO_PENDING_FRAMES = 256
_REALTIME_AUDIO_PENDING_BYTES = 16 * 1024 * 1024
_REALTIME_AUDIO_PENDING_TTL_SECONDS = 30.0
_REALTIME_FINISHED_COMMANDS = 1024
_SPEECH_MEDIA_PENDING_FRAMES = 32
_SPEECH_MEDIA_PENDING_BYTES = 25 * 1024 * 1024
_SPEECH_MEDIA_PENDING_TTL_SECONDS = 30.0
_VISION_MEDIA_PENDING_STREAMS = 64
_VISION_MEDIA_PENDING_FRAMES = 64
_VISION_MEDIA_PENDING_BYTES = 32 * 1024 * 1024
# Video reference media (clips, audio, keyframes) is far larger than an image
# edit input. It shares the ingress machinery with its own per-stream bounds
# and a larger shared total so one render's attachments cannot starve images.
_REFERENCE_MEDIA_PENDING_FRAMES = 512
_REFERENCE_MEDIA_PENDING_BYTES = 256 * 1024 * 1024
_VISION_MEDIA_PENDING_TOTAL_BYTES = 1024 * 1024 * 1024
# Finished video containers stream back to the owning API in bounded raw
# chunks; the API acknowledges verification before the worker deletes its copy.
_OUTPUT_MEDIA_ACK_TIMEOUT_SECONDS = 5 * 60.0
_OUTPUT_MEDIA_SEND_TIMEOUT_SECONDS = 30.0
_VISION_MEDIA_PENDING_TTL_SECONDS = 5 * 60.0
_VISION_MEDIA_ACK_SEND_TIMEOUT_SECONDS = 2.0


_PLAN_POLL_SECONDS = 0.1

_RUNNER_FIRST_REPORT_DEADLINE_SECONDS = 120.0
"""How long a spawned runner has to report its first status before the worker
gives up on its instance (#272). A runner frozen between spawn and its first
report (SIGSTOP, a hang in early import, a stuck device init) otherwise stalls
pre-init coordination forever: ``_init_distributed_backend`` only plans
``ConnectToGroup`` once every rank has reported, and the crash breaker never
trips because the process is alive. Generous enough to cover slow Python imports
and weight mmaps, far under an indefinite hang."""

_INSTANCE_FAILURE_MESSAGE_LIMIT = 2048


def download_start_command(
    node_id: NodeId, shard: ShardMetadata, *, first_for_instance: bool
) -> StartDownload:
    """Build the download request a worker sends its own node for a placement.

    A node remembers a failed download and replays it for ordinary starts, so
    the planner's repeats cannot turn one failure into a download loop. That
    memory outlived its cause: a model whose download failed once (disk full,
    no token, network down) failed again at once on every later launch until
    the node restarted. So the first request a placement makes is a retry: it
    consumes a failure remembered for the same artifact and downloads again.
    Every later request for the same placement is an ordinary start, because
    the planner can ask again before a fresh failure has reached cluster state.

    Args:
        node_id: This node.
        shard: The shard the placement needs on disk.
        first_for_instance: Whether this placement has not asked before.

    Returns:
        ``RetryDownload`` for a placement's first request, else
        ``StartDownload``. Both leave an active or completed download as it is.
    """
    if first_for_instance:
        return RetryDownload(target_node_id=node_id, shard_metadata=shard)
    return StartDownload(target_node_id=node_id, shard_metadata=shard)


def already_present_download_events(
    *,
    node_id: NodeId,
    shard: ShardMetadata,
    model_directory: str,
) -> tuple[NodeDownloadProgress, NodeDownloadProgress]:
    """Build the events announcing a model that is already staged on disk.

    This path never reaches the download coordinator, so nothing applies the
    attempt stamping that `DownloadCoordinator._prepare_status` gives
    coordinator-routed statuses. An unattributed terminal outcome is treated as
    an unorderable legacy replay by `TelemetryView.record_download_event` and
    ignored whenever a live attempt exists, which leaves the live `Pending`
    overlaying the durable completion forever: the planner never sees the model
    as downloaded and re-issues `DownloadModel` every tick while the instance
    sits idle.

    So this opens an attempt and closes it under one identity, which is exactly
    the documented contract of the two events: a `Pending` establishes the
    attempt subsequent telemetry belongs to, and a terminal outcome carrying
    that attempt retires it.

    Returns:
        The pending and completed events, in the order they must be sent.
    """

    attempt_id = DownloadAttemptId()
    return (
        NodeDownloadProgress(
            download_progress=DownloadPending(
                node_id=node_id,
                shard_metadata=shard,
                model_directory=model_directory,
                attempt_id=attempt_id,
            )
        ),
        NodeDownloadProgress(
            download_progress=DownloadCompleted(
                node_id=node_id,
                shard_metadata=shard,
                model_directory=model_directory,
                total=shard.model_card.storage_size,
                read_only=True,
                attempt_id=attempt_id,
            )
        ),
    )


def _instance_failure_message(reason: str) -> str:
    """Return bounded classified failure text suitable for replicated state.

    ``RunnerFailed.error_message`` is deliberately excluded: it originates in
    raw exception text and may contain local paths, URLs, or payload-derived
    details. Those diagnostics remain transient log evidence, while durable
    operator truth retains only the worker-authored safe reason.
    """
    normalized = " ".join(reason.split())
    return normalized[:_INSTANCE_FAILURE_MESSAGE_LIMIT]


def _model_files_incomplete_instance_failure_message(model_id: ModelId) -> str:
    """Return safe operator guidance for model files missing at load."""
    return _instance_failure_message(
        f"runner for {model_id} found the model's files incomplete on this node; "
        "not retrying until the model is downloaded again. If a file the model "
        "lists is missing from its published repository, its catalog card "
        "needs fixing."
    )


def _engine_install_failure_message(step: str | None, engine: str = "comfy") -> str:
    """Return safe operator guidance for a failed on-demand engine install."""
    if package_engine_of(engine) == engine:
        return _instance_failure_message(
            f"Could not install the {engine} engine package on this node: "
            f"{step or 'the install'} failed. Check the node's internet "
            "connection and free disk space, then place the model again. The "
            "reason is in the node's log."
        )
    if engine == "vllm":
        return _instance_failure_message(
            f"Could not install the vLLM runtime on this node: {step or 'the install'} failed. "
            "Check GPU driver/runtime prerequisites, internet access and free disk space, "
            "then place the model again."
        )
    if engine == "audio_cpp_speech":
        return _instance_failure_message(
            f"Could not install the speech engine on this node: {step or 'the install'} failed. "
            "Check the node's internet connection and free disk space, then place the model again. "
            "The reason is in the node's log."
        )
    if engine == "mlx_video":
        return _instance_failure_message(
            f"Could not prepare the Apple video engine: {step or 'the install'} failed. "
            "Check Metal compatibility, network access, and free disk space, then place the model again."
        )
    if engine == "stable_diffusion_cpp":
        return _instance_failure_message(
            f"Could not prepare the native image engine: {step or 'the install'} failed. "
            "Check GPU compatibility, network access, and free disk space, then place the model again."
        )
    return _instance_failure_message(
        f"Could not install the video engine on this node: {step or 'the install'} "
        "failed. Check the node's internet connection and free disk space, then "
        "place the model again; `skulk doctor --fix` installs the engine without "
        "placing a model."
    )


def _engine_unavailable_instance_failure_message(model_id: ModelId) -> str:
    """Return safe operator guidance for a runner that found no engine installed."""
    return _instance_failure_message(
        f"runner for {model_id} started without its video engine installed on "
        "this node; not retrying. Place the model again to install the engine."
    )


def _engine_unknown_instance_failure_message(model_id: ModelId) -> str:
    """Return safe operator guidance for a placement this node's build cannot run."""
    return _instance_failure_message(
        f"runner for {model_id} was placed on an engine this node does not "
        "have: it is neither built into its Skulk build nor installed as an "
        "engine package; not retrying."
    )


def _engine_load_refused_reason(model_id: ModelId, code: str) -> str:
    """Return the payload-safe reason for a load an engine package refused.

    Only the engine's typed code is kept. Its own explanation may name local
    paths, so it stays in this node's log.
    """
    return (
        f"the engine package refused to load {model_id} ({code}); the engine's "
        "own reason is in the node's log"
    )


_ENGINE_PACKAGE_LIST_FIRST_REFRESH_SECONDS: Final = 60.0
"""Wait after worker start before first asking the store for the package
list, so it never competes with start-up."""

_ENGINE_PACKAGE_LIST_REFRESH_SECONDS: Final = 3600.0
"""How often a worker asks the store for a newer package list."""

_ENGINE_PACKAGE_SETTINGS_CHECK_SECONDS: Final = 60.0
"""How often a worker re-reads its saved settings for engine packages: which
builds the cluster follows and whether packages are on. No network access."""


@dataclass
class _EngineInstallJob:
    """One on-demand engine install shared by every instance waiting for it."""

    engine: str
    resolved_backend: str | None = None
    expected_build: str | None = None
    waiters: dict[InstanceId, TaskId] = field(default_factory=dict)
    finished: bool = False
    succeeded: bool = False


def _model_trust_instance_failure_message(model_id: ModelId) -> str:
    """Return safe operator guidance for a terminal model-trust rejection."""
    return _instance_failure_message(
        f"runner for {model_id} was refused by immutable model trust policy; "
        "not retrying until the card approval or installed artifact identity changes."
    )


def _wedged_live_instances(
    runners: Mapping[RunnerId, "RunnerSupervisor"],
    live_instances: Container[InstanceId],
) -> list[tuple[InstanceId, ModelId]]:
    """Local supervisors whose runner died wedge-marked while the instance lives.

    These never get a planner ``Shutdown`` (``plan._kill_runner`` only fires
    when the instance is gone or a PEER failed), so the worker must give the
    instance up directly on observation - otherwise a single-node wedge
    strands a dead runner behind a live instance forever.
    """
    return [
        (
            supervisor.bound_instance.instance.instance_id,
            supervisor.shard_metadata.model_card.model_id,
        )
        for supervisor in runners.values()
        if supervisor.bound_instance.instance.instance_id in live_instances
        and _runner_failed_wedged(supervisor.status)
    ]


def model_files_incomplete_live_instances(
    runners: Mapping[RunnerId, "RunnerSupervisor"],
    live_instances: Container[InstanceId],
) -> list[tuple[InstanceId, ModelId, str]]:
    """Return live instances whose runner found the model's files incomplete.

    Like a trust denial, the files on disk do not change when the same runner
    is spawned again, so the caller gives these instances up at once instead
    of looping through relaunches.
    """
    incomplete: list[tuple[InstanceId, ModelId, str]] = []
    for supervisor in runners.values():
        instance_id = supervisor.bound_instance.instance.instance_id
        status = supervisor.status
        if (
            instance_id in live_instances
            and isinstance(status, RunnerFailed)
            and status.error_message is not None
            and MODEL_FILES_INCOMPLETE_MARKER in status.error_message
        ):
            incomplete.append(
                (
                    instance_id,
                    supervisor.shard_metadata.model_card.model_id,
                    status.error_message,
                )
            )
    return incomplete


def engine_unavailable_live_instances(
    runners: Mapping[RunnerId, "RunnerSupervisor"],
    live_instances: Container[InstanceId],
) -> list[tuple[InstanceId, ModelId, str]]:
    """Return live instances whose runner started without its on-demand engine.

    The worker normally holds the load until the engine is installed; this
    catches a runner that reached its engine anyway (an install removed by
    hand, say), so the instance is given up once instead of relaunched.
    """
    unavailable: list[tuple[InstanceId, ModelId, str]] = []
    for supervisor in runners.values():
        instance_id = supervisor.bound_instance.instance.instance_id
        status = supervisor.status
        if (
            instance_id in live_instances
            and isinstance(status, RunnerFailed)
            and status.error_message is not None
            and ENGINE_UNAVAILABLE_FAILURE_MARKER in status.error_message
        ):
            unavailable.append(
                (
                    instance_id,
                    supervisor.shard_metadata.model_card.model_id,
                    status.error_message,
                )
            )
    return unavailable


def engine_unknown_live_instances(
    runners: Mapping[RunnerId, "RunnerSupervisor"],
    live_instances: Container[InstanceId],
) -> list[tuple[InstanceId, ModelId, str]]:
    """Return live instances whose runner was placed on an engine this build lacks.

    The runner refuses such a placement before it chooses a runner type.
    Relaunching cannot change the build, so the instance is given up once.
    """
    unknown: list[tuple[InstanceId, ModelId, str]] = []
    for supervisor in runners.values():
        instance_id = supervisor.bound_instance.instance.instance_id
        status = supervisor.status
        if (
            instance_id in live_instances
            and isinstance(status, RunnerFailed)
            and status.error_message is not None
            and ENGINE_UNKNOWN_FAILURE_MARKER in status.error_message
        ):
            unknown.append(
                (
                    instance_id,
                    supervisor.shard_metadata.model_card.model_id,
                    status.error_message,
                )
            )
    return unknown


def engine_load_refused_live_instances(
    runners: Mapping[RunnerId, "RunnerSupervisor"],
    live_instances: Container[InstanceId],
) -> list[tuple[InstanceId, ModelId, str, str]]:
    """Return live instances whose engine package refused to load their model.

    A refusal is the engine's answer for one build and one checkpoint, so the
    instance is reported once and never relaunched here. Each entry is the
    instance, its model, the engine's typed code and the full failure message
    for the log.
    """
    refused: list[tuple[InstanceId, ModelId, str, str]] = []
    for supervisor in runners.values():
        instance_id = supervisor.bound_instance.instance.instance_id
        status = supervisor.status
        if (
            instance_id in live_instances
            and isinstance(status, RunnerFailed)
            and status.error_message is not None
            and ENGINE_LOAD_REFUSED_FAILURE_MARKER in status.error_message
        ):
            refused.append(
                (
                    instance_id,
                    supervisor.shard_metadata.model_card.model_id,
                    engine_load_refusal_code(status.error_message) or "load_refused",
                    status.error_message,
                )
            )
    return refused


def engine_package_load_results(
    runners: Mapping[RunnerId, "RunnerSupervisor"],
    *,
    node_resources: NodeResources | None = None,
) -> list[tuple[str, NodeEngineLoadResult]]:
    """Return how each engine package runner's model load ended, by backend tag.

    Only a runner stamped with an engine package's backend tag and build is
    read; a built-in engine's load is not part of the engines report. Reading
    is repeatable: the same runner yields the same result every time.
    """
    results: list[tuple[str, NodeEngineLoadResult]] = []
    for supervisor in runners.values():
        observed = supervisor.load_observation
        shard = supervisor.shard_metadata
        tag, build = shard.resolved_backend, shard.resolved_engine_build
        if (
            observed is None
            or not isinstance(tag, str)
            or not isinstance(build, str)
            or package_engine_of(tag) is None
            or len(build) != 64
            or not set(build) <= set("0123456789abcdef")
        ):
            continue
        include_scope = node_resources is not None or (
            observed.outcome == "refused" and observed.code == UNSUPPORTED_MODEL_CODE
        )
        raw_card: object = getattr(shard, "model_card", None)
        artifact_identity = (
            model_artifact_identity(raw_card)
            if include_scope and isinstance(raw_card, ModelCard)
            else None
        )
        operation = (
            (model_primary_operation(raw_card) or "chat")
            if include_scope and isinstance(raw_card, ModelCard)
            else None
        )
        options_digest: str | None = None
        if include_scope:
            raw_digest = getattr(shard, "engine_options_digest", None)
            options_digest = raw_digest if isinstance(raw_digest, str) else None
            if options_digest is None:
                raw_options = getattr(shard, "engine_options", None)
                if isinstance(raw_options, dict):
                    try:
                        options_digest = canonical_options_digest(
                            cast("dict[str, JsonValue]", raw_options)
                        )
                    except EngineOptionsError:
                        options_digest = None
        conditions: str | None = None
        if node_resources is not None:
            conditions = node_conditions_for_backend(node_resources, tag)
        elif include_scope:
            from skulk.engines.compatibility import node_conditions_fingerprint
            from skulk.facts import hardware_class_inventory, known_node_facts
            from skulk.utils.info_gatherer.system_info import host_architecture

            facts = known_node_facts()
            lane = tag.rsplit("-", 1)[-1] if "-" in tag else None
            conditions = node_conditions_fingerprint(
                lane=lane,
                architecture=host_architecture(),
                hardware_classes=(
                    hardware_class_inventory(facts)
                    if facts is not None
                    else frozenset()
                ),
            )
        if (
            isinstance(shard, (PipelineShardMetadata, TensorShardMetadata))
            and shard.engine_profile
        ):
            artifact_identity = "profile:" + shard.engine_profile.digest
            conditions = shard.engine_profile.conditions
        results.append(
            (
                tag,
                NodeEngineLoadResult(
                    build=build,
                    outcome=observed.outcome,
                    code=observed.code,
                    model_id=str(shard.model_card.model_id)[:256],
                    at_unix_ms=observed.at_unix_ms,
                    artifact_identity=artifact_identity,
                    operation=operation,
                    options_digest=options_digest,
                    node_conditions=conditions,
                ),
            )
        )
    return results


@final
class _EveryBuild:
    """Stands for every build of a lane, when a runner does not say which it uses."""

    def __contains__(self, build: object) -> bool:
        return True


def engine_package_builds_in_use(
    runners: Mapping[RunnerId, "RunnerSupervisor"], backend_tag: str
) -> Container[str]:
    """Return the builds of one engine package lane that a runner here is on.

    A runner counts from the moment the worker holds it, whatever its status,
    because its engine process may be using the build's files. A runner with
    no stamped build runs on whichever build was active when it started, so
    every build is then treated as in use.
    """
    builds: set[str] = set()
    for supervisor in runners.values():
        shard = supervisor.shard_metadata
        if shard.resolved_backend != backend_tag:
            continue
        if shard.resolved_engine_build is None:
            return _EveryBuild()
        builds.add(shard.resolved_engine_build)
    return frozenset(builds)


def model_trust_failed_live_instances(
    runners: Mapping[RunnerId, "RunnerSupervisor"],
    live_instances: Container[InstanceId],
) -> list[tuple[InstanceId, ModelId, str]]:
    """Return live instances with a deterministic model-trust denial.

    Unlike a transient engine crash, a missing approval or mismatched installed
    identity cannot heal by spawning the same runner again. The caller deletes
    these instances immediately, preserving the actionable failure message and
    preventing an endless create/fail loop.
    """
    failed: list[tuple[InstanceId, ModelId, str]] = []
    for supervisor in runners.values():
        instance_id = supervisor.bound_instance.instance.instance_id
        status = supervisor.status
        if (
            instance_id in live_instances
            and isinstance(status, RunnerFailed)
            and status.error_message is not None
            and MODEL_TRUST_FAILURE_MARKER in status.error_message
        ):
            failed.append(
                (
                    instance_id,
                    supervisor.shard_metadata.model_card.model_id,
                    status.error_message,
                )
            )
    return failed


async def _require_installed_artifact_for_load(
    model_directory: Path, model_card: ModelCard
) -> None:
    """Verify the copy the runner will open against the exact signed card.

    A node can hold more than one copy of one artifact revision, such as a
    store host's canonical copy beside an older staged copy. The download path
    adopts a replacement signed card for unchanged bytes in the copy it finds,
    but the runner opens the copy ``build_model_path`` resolves, which may still
    carry the previous card's sidecar. When the requested card is the current
    signed catalog card, adopt it for that copy under the same proof the
    download path uses (same repository, revision and selected files, covered
    by its verified manifest), so the verified copy is the loaded copy.
    Adoption only ever moves a copy to current signed truth: a load stamped
    with a superseded card, an adoption the proof cannot cover, and a sidecar
    that cannot be persisted all keep the original terminal refusal.

    Args:
        model_directory: Artifact directory the runner resolves for this card.
        model_card: Exact signed shard card about to load.

    Raises:
        FileNotFoundError: If the directory holds no installed record.
        PermissionError: If the installed artifact does not match the card.

    Side effects:
        May atomically replace the directory's installed-card sidecar and
        register the refreshed record. Verification and adoption run in a
        worker thread because a detached record can require a full hash pass.
    """
    try:
        await to_thread.run_sync(
            require_registry_installed_artifact, model_directory, model_card
        )
    except PermissionError as refusal:
        current = get_current_registry_card(model_card.model_id)
        if current is None or current.registry_card_id != model_card.registry_card_id:
            raise
        try:
            refreshed = await to_thread.run_sync(
                refresh_registry_installed_card_if_same_artifact,
                model_directory,
                model_card,
            )
        except OSError:
            # The copy still names the previous card; refusing is the honest
            # outcome, and an unhandled OSError would end the task loop.
            refreshed = None
        if refreshed is None:
            raise refusal
        register_installed_card_record(refreshed)
        logger.info(
            "Worker: adopted the current signed card for unchanged local bytes "
            f"of {model_card.model_id} before load"
        )
        await to_thread.run_sync(
            require_registry_installed_artifact, model_directory, model_card
        )


def _model_files_incomplete_message(error: FileNotFoundError) -> str:
    """Return a terminal runner failure for model files missing at load.

    Kept apart from trust refusals: the cause is the bytes on disk, not the
    card's authorization, and the remedy is a fresh download.
    """
    return (
        f"{MODEL_FILES_INCOMPLETE_MARKER}: {error} The download finished but a "
        "file the model needs is missing, so the runner cannot load it; "
        "download the model again."
    )


def _model_load_trust_failure_message(error: Exception) -> str:
    """Return a terminal runner failure for a pre-load trust rejection."""
    return (
        f"{MODEL_TRUST_FAILURE_MARKER}: Model load refused before repository "
        f"code execution: {error}. Re-download the exact signed artifact so "
        "its installed-card sidecar and pinned revision can be verified."
    )


def _require_worker_model_execution_identity(card: ModelCard, state: State) -> None:
    """Validate immutable repository-code identity before runner creation.

    Publication or explicit model addition already authorizes execution. The
    retained State argument preserves the rolling-upgrade call contract; its
    legacy approval values do not participate in the decision.

    Args:
        card: Exact shard card the worker is about to create or load.
        state: Current replicated cluster State, retained for compatibility.

    Raises:
        PermissionError: If signed executable repository content is mutable.
    """

    require_remote_code_approval(
        card,
        frozenset(state.model_trust_approved_remote_code_identities),
    )


def runners_never_reported(
    runners: Mapping[RunnerId, "RunnerSupervisor"],
    live_instances: Container[InstanceId],
    now_monotonic: float,
    deadline_seconds: float,
) -> list[tuple[InstanceId, ModelId]]:
    """Live instances whose spawned runner never reported a status in time (#272).

    A runner frozen between spawn and its first status report stalls pre-init
    coordination forever: the group-init gate only plans ``ConnectToGroup`` once
    every rank has reported, and the crash breaker never trips because the
    process is alive. Returns ``(instance_id, model_id)`` for each live-instance
    supervisor older than ``deadline_seconds`` that has not yet reported. Pure for
    testability.
    """
    stalled: list[tuple[InstanceId, ModelId]] = []
    for supervisor in runners.values():
        instance_id = supervisor.bound_instance.instance.instance_id
        if instance_id not in live_instances:
            continue
        if supervisor.has_reported_status:
            continue
        if supervisor.seconds_since_created(now_monotonic) >= deadline_seconds:
            stalled.append((instance_id, supervisor.shard_metadata.model_card.model_id))
    return stalled


def footprint_exceeds_usable(
    footprint: Memory, usable: Memory, tolerance: float
) -> bool:
    """Whether a shard footprint exceeds usable memory beyond the fit tolerance.

    Pure for testability (#383). The footprint is already padded (engine overhead
    factor + KV reservation + floor), so a marginal excess is within that pad and
    within live-vs-gossip jitter; only a shortfall beyond ``tolerance`` (a
    fraction of usable) is treated as a real refusal.
    """
    return footprint.in_bytes > usable.in_bytes * (1 + tolerance)


def _runner_failed_wedged(status: RunnerStatus | None) -> bool:
    """Whether a dead runner's last gossiped status marks a GPU wedge.

    The supervisor embeds ``WEDGE_FAILURE_MARKER`` in the failure message
    when the runner exited with the deadline watchdog's ``WEDGE_EXIT_CODE``.
    Wedge deaths must never be retried: each wedge-exit leaks wired GPU
    memory that only a reboot reclaims (measured 2026-06-09, ~5GB/attempt).
    """
    return (
        isinstance(status, RunnerFailed)
        and status.error_message is not None
        and WEDGE_FAILURE_MARKER in status.error_message
    )


def _local_windows_usable_vram() -> Memory | None:
    """Usable discrete-GPU VRAM on a Windows node, or ``None`` for UMA / CPU-only."""
    from skulk.shared.backends import probe_node_backends
    from skulk.utils.info_gatherer.nvidia_gpu import (
        has_nvidia_gpu,
        load_nvml,
        prefer_nvidia_telemetry,
    )
    from skulk.utils.info_gatherer.nvidia_gpu import (
        read_accelerator_metrics as read_nvidia_accelerator_metrics,
    )
    from skulk.utils.info_gatherer.windows_gpu import (
        dxgi_accelerator_metrics,
        dxgi_vendor,
        is_unified_dxgi_adapter,
        preferred_gpu_telemetry_vendor,
        read_dxgi_adapters,
        select_primary_dxgi_adapter,
    )

    backends = probe_node_backends()
    if not any(backend_offloads_to_vram(tag) for tag in backends):
        return None
    vendor_preference = preferred_gpu_telemetry_vendor()
    primary_dxgi = select_primary_dxgi_adapter(
        read_dxgi_adapters(), preferred_vendor=vendor_preference
    )
    accelerator = None
    if (
        prefer_nvidia_telemetry()
        or primary_dxgi is None
        or (
            dxgi_vendor(primary_dxgi.vendor_id) == "nvidia"
            and not is_unified_dxgi_adapter(primary_dxgi)
        )
    ):
        nvml = load_nvml()
        if nvml is not None and has_nvidia_gpu(nvml):
            accelerator = read_nvidia_accelerator_metrics(nvml)
    if accelerator is None and primary_dxgi is not None:
        accelerator = dxgi_accelerator_metrics(primary_dxgi)
    if accelerator is None or accelerator.vendor not in ("amd", "nvidia", "intel"):
        return None
    if accelerator.vendor == "intel" and accelerator.unified_memory is True:
        return None
    if is_gb10_accelerator(accelerator):
        return gb10_unified_memory_pool(
            accelerator, MemoryUsage.from_local_gpu_wireable()
        )
    total = accelerator.vram_total_bytes
    if not total or total <= 0:
        return None
    available = max(0, total - (accelerator.vram_used_bytes or 0))
    ceiling = int(total * GPU_VRAM_WORKING_SET_FRACTION)
    return Memory.from_bytes(min(available, ceiling))


def _local_usable_vram() -> Memory | None:
    """Usable discrete-GPU VRAM on THIS node, or ``None`` if it has no discrete GPU.

    The worker counterpart of the master's ``usable_vram_by_node``: a GPU-offload
    node (AMD/NVIDIA/Intel on Linux or Windows) allocates a shard from its VRAM
    pool, not system RAM, so the local pre-spawn fit guard must size against VRAM
    or it would falsely refuse a placement the VRAM-aware master correctly
    admitted. Reads local sysfs/NVML on Linux and NVML/DXGI on Windows (passive,
    the same sources as the telemetry collectors). It mirrors
    the master's two architectures so the two checks agree:

    * Discrete GPU: ``min(vram_total - vram_used, GPU_VRAM_WORKING_SET_FRACTION x
      vram_total)``.
    * Unified-memory APU (e.g. Strix Halo, classified by the shared
      ``amd_unified_memory_limit``):
      ``min(vram_avail, GPU_VRAM_WORKING_SET_FRACTION x vram_total) +
      min(max(0, local_ram_available - UMA_GPU_OS_HEADROOM), addressable)`` so
      the system RAM the GPU can address (the TTM limit) counts toward the pool.
      The live GPU-wireable snapshot matches the ceiling the master derives from
      gossiped telemetry.

    NVIDIA GB10 nodes use the CUDA-memory fallback when NVML lacks memory and
    bound their shared pool by current host RAM. Other NVIDIA GPUs take the
    discrete-GPU path from NVML readings.
    Returns ``None`` on Apple unified-memory nodes and Windows UMA iGPUs, which
    keep the system-RAM path. The master is the backend authority that decides a
    shard belongs on this GPU node in the first place.
    """
    if sys.platform == "win32":
        return _local_windows_usable_vram()
    # Linux collectors only below; bail before any import attempt so macOS
    # shard-fit checks never pay repeated pynvml import probes.
    if sys.platform != "linux":
        return None

    from skulk.utils.info_gatherer.linux_accelerator import reported_amd_gpu_device
    from skulk.utils.info_gatherer.linux_gpu import read_accelerator_metrics
    from skulk.utils.info_gatherer.nvidia_gpu import (
        has_nvidia_gpu,
        load_nvml,
    )
    from skulk.utils.info_gatherer.nvidia_gpu import (
        read_accelerator_metrics as read_nvidia_accelerator_metrics,
    )

    # One rule for the node's GPU, shared with telemetry: on a node with AMD
    # integrated graphics and an NVIDIA card this is the card.
    device = reported_amd_gpu_device()
    if device is None:
        # NVIDIA fallthrough (rented CUDA nodes): same discrete-VRAM sizing so
        # the worker's last-minute guard agrees with the master's admission.
        # NVIDIA reports no UMA/GTT signature, so the discrete path applies.
        # Require an advertised GPU offload lane: pynvml can be present even
        # when every ready engine is CPU-only, in which case the master admits
        # against system RAM.
        from skulk.shared.backends import probe_node_backends

        # Use the same offload classifier as placement so a standalone
        # audio.cpp CUDA or Vulkan lane can use its NVIDIA VRAM budget.
        backends = probe_node_backends()
        if not any(backend_offloads_to_vram(tag) for tag in backends):
            return None
        nvml = load_nvml()
        if nvml is None or not has_nvidia_gpu(nvml):
            return None
        nvidia = read_nvidia_accelerator_metrics(nvml)
        if is_gb10_accelerator(nvidia):
            return gb10_unified_memory_pool(
                nvidia, MemoryUsage.from_local_gpu_wireable()
            )
        if not nvidia.vram_total_bytes or nvidia.vram_total_bytes <= 0:
            return None
        nvidia_available = max(
            0, nvidia.vram_total_bytes - (nvidia.vram_used_bytes or 0)
        )
        nvidia_ceiling = int(nvidia.vram_total_bytes * GPU_VRAM_WORKING_SET_FRACTION)
        return Memory.from_bytes(min(nvidia_available, nvidia_ceiling))
    accelerator = read_accelerator_metrics(device)
    total = accelerator.vram_total_bytes
    if not total or total <= 0:
        return None
    used = accelerator.vram_used_bytes or 0
    available = max(0, total - used)
    ceiling = int(total * GPU_VRAM_WORKING_SET_FRACTION)
    vram_usable = min(available, ceiling)
    local_memory = MemoryUsage.from_local_gpu_wireable()
    # Same classifier as the master's ``usable_vram_by_node``, so the local
    # guard cannot refuse a shard the master admitted on the same reading.
    unified_limit = amd_unified_memory_limit(accelerator, local_memory)
    if unified_limit is not None:
        # UMA APU: the GPU maps host RAM beyond the BIOS VRAM carve-out, so
        # count current free system RAM (minus OS headroom, capped by what the
        # GPU can address). The VRAM portion keeps its working-set headroom.
        sys_for_gpu = min(
            max(0, local_memory.ram_available.in_bytes - UMA_GPU_OS_HEADROOM.in_bytes),
            unified_limit,
        )
        return Memory.from_bytes(vram_usable + sys_for_gpu)
    return Memory.from_bytes(vram_usable)


def _local_unified_memory_gpu() -> bool:
    """Whether this node's GPU pool shares physical memory with host RAM.

    AMD APUs qualify by the shared ``amd_unified_memory_limit``. NVIDIA GB10
    qualifies when CUDA and host memory measurements confirm one shared pool.
    A fixed-window engine's KV allocation takes host pages on either device,
    so its stamped window must also fit current host RAM.
    """
    if sys.platform != "linux":
        return False
    from skulk.utils.info_gatherer.linux_accelerator import reported_amd_gpu_device
    from skulk.utils.info_gatherer.linux_gpu import read_accelerator_metrics

    device = reported_amd_gpu_device()
    if device is None:
        from skulk.utils.info_gatherer.nvidia_gpu import (
            has_nvidia_gpu,
            load_nvml,
        )
        from skulk.utils.info_gatherer.nvidia_gpu import (
            read_accelerator_metrics as read_nvidia_accelerator_metrics,
        )

        nvml = load_nvml()
        if nvml is None or not has_nvidia_gpu(nvml):
            return False
        accelerator = read_nvidia_accelerator_metrics(nvml)
        return (
            gb10_unified_memory_pool(accelerator, MemoryUsage.from_local_gpu_wireable())
            is not None
        )
    accelerator = read_accelerator_metrics(device)
    return (
        amd_unified_memory_limit(accelerator, MemoryUsage.from_local_gpu_wireable())
        is not None
    )


def _local_gb10_shared_pool() -> bool:
    """Whether this node is an NVIDIA GB10 with a measured shared pool.

    The same test the master's ``gb10_node_ids`` applies, so the worker's
    fixed-window host check uses the ceiling placement admitted against.
    """
    if sys.platform != "linux":
        return False
    from skulk.utils.info_gatherer.nvidia_gpu import (
        has_nvidia_gpu,
        load_nvml,
    )
    from skulk.utils.info_gatherer.nvidia_gpu import (
        read_accelerator_metrics as read_nvidia_accelerator_metrics,
    )

    nvml = load_nvml()
    if nvml is None or not has_nvidia_gpu(nvml):
        return False
    return (
        gb10_unified_memory_pool(
            read_nvidia_accelerator_metrics(nvml),
            MemoryUsage.from_local_gpu_wireable(),
        )
        is not None
    )


def _local_carve_first_gpu() -> bool:
    """Whether this node is a unified-memory AMD APU that reports its carve usage.

    On such a node a Vulkan engine fills the BIOS VRAM carve before it takes
    host pages, so the combined pool (free carve plus host share) bounds its
    load. GB10 has no carve and is excluded, as is an AMD node whose carve
    usage is unreported, since the pool would then read the carve as empty.
    """
    if sys.platform != "linux":
        return False
    from skulk.utils.info_gatherer.linux_accelerator import reported_amd_gpu_device
    from skulk.utils.info_gatherer.linux_gpu import read_accelerator_metrics

    device = reported_amd_gpu_device()
    if device is None:
        return False
    accelerator = read_accelerator_metrics(device)
    return (
        accelerator.vram_used_bytes is not None
        and amd_unified_memory_limit(accelerator, MemoryUsage.from_local_gpu_wireable())
        is not None
    )


def _summarize_worker_task(task: Task) -> str:
    """Return a compact task summary for worker lifecycle logs."""
    return summarize_task_for_log(task)


def _staged_model_ids_for(shard: ShardMetadata) -> frozenset[str]:
    """Return the staged repo IDs this node reads for ``shard``.

    An RPC donor lends memory to the driver and never reads the model, so a
    donor shard needs nothing staged here.
    """
    if isinstance(shard, RpcDonorShardMetadata):
        return frozenset()
    return _staging_model_ids(shard.model_card)


def _staging_model_ids(card: ModelCard) -> frozenset[str]:
    """Return the base and companion repo IDs a card needs while loading."""
    model_ids = {str(card.model_id)}
    model_ids.update(
        str(companion.model_card.model_id)
        for companion, _allow_patterns, _required in companion_download_specs(card)
    )
    return frozenset(model_ids)


def _inject_assembled_image_edit(task: ImageEdits, assembled_image: str) -> ImageEdits:
    """Return the ImageEdits task with the reassembled image injected.

    Uses ``model_copy`` so every other field is preserved - in particular
    ``owner_node``, which the Zenoh data plane needs to address generation output
    back to the owning API node (#279 Phase 2). Rebuilding the task field-by-field
    here previously dropped ``owner_node`` (and would silently drop any future
    field), causing the supervisor to stamp ``owner_node=None`` and the Router to
    publish output to a Zenoh key no node subscribes to (#310 review).
    """
    return task.model_copy(
        update={
            "task_params": task.task_params.model_copy(
                update={"image_data": assembled_image}
            )
        }
    )


def _realtime_input_cleanup_command_id(
    event: Event,
    previous_tasks: Mapping[TaskId, Task],
    current_tasks: Mapping[TaskId, Task],
) -> CommandId | None:
    """Return the realtime STT command whose live input route can close."""

    task: Task | None = None
    if isinstance(event, TaskDeleted):
        task = previous_tasks.get(event.task_id)
    elif isinstance(event, TaskStatusUpdated) and event.task_status in {
        TaskStatus.Cancelled,
        TaskStatus.Complete,
        TaskStatus.Failed,
        TaskStatus.TimedOut,
    }:
        task = current_tasks.get(event.task_id) or previous_tasks.get(event.task_id)
    if isinstance(task, RealtimeAudioTranscription):
        return task.command_id
    return None


def _speech_media_cleanup_command_id(
    event: Event,
    previous_tasks: Mapping[TaskId, Task],
    current_tasks: Mapping[TaskId, Task],
) -> CommandId | None:
    """Return the speech command whose ephemeral input can be released."""

    task: Task | None = None
    if isinstance(event, TaskDeleted):
        task = previous_tasks.get(event.task_id)
    elif isinstance(event, TaskStatusUpdated) and event.task_status in {
        TaskStatus.Cancelled,
        TaskStatus.Complete,
        TaskStatus.Failed,
        TaskStatus.TimedOut,
    }:
        task = current_tasks.get(event.task_id) or previous_tasks.get(event.task_id)
    if isinstance(task, (SpeechSynthesis, AudioTranscription)):
        return task.command_id
    return None


def _vision_media_cleanup_command_id(
    event: Event,
    previous_tasks: Mapping[TaskId, Task],
    current_tasks: Mapping[TaskId, Task],
) -> CommandId | None:
    """Return the vision command whose ephemeral input can be released.

    ``TaskFailed`` is a terminal event in its own right (the master emits it,
    for example, when no instance serves a video mode), so staged or written
    media for that command must not wait for a later status update.
    """

    task: Task | None = None
    if isinstance(event, TaskDeleted):
        task = previous_tasks.get(event.task_id)
    elif isinstance(event, TaskFailed) or (
        isinstance(event, TaskStatusUpdated)
        and event.task_status
        in {
            TaskStatus.Cancelled,
            TaskStatus.Complete,
            TaskStatus.Failed,
            TaskStatus.TimedOut,
        }
    ):
        task = current_tasks.get(event.task_id) or previous_tasks.get(event.task_id)
    if isinstance(task, (TextGeneration, ImageEdits, VideoGeneration)):
        return task.command_id
    return None


def _media_frame_limit(packet: VisionMediaPacket) -> int:
    """Per-stream frame bound for the packet's payload family."""

    if packet.payload == "reference_media":
        return _REFERENCE_MEDIA_PENDING_FRAMES
    return _VISION_MEDIA_PENDING_FRAMES


def _media_byte_limit(packet: VisionMediaPacket) -> int:
    """Per-stream byte bound for the packet's payload family."""

    if packet.payload == "reference_media":
        return _REFERENCE_MEDIA_PENDING_BYTES
    return _VISION_MEDIA_PENDING_BYTES


def _write_reference_media(
    directory: Path,
    expected: Mapping[int, VideoReferenceSpec],
    slots: Mapping[int, bytes],
) -> None:
    """Write verified attachment bytes to task-local files, atomically per slot."""

    directory.mkdir(parents=True, exist_ok=True)
    for slot, spec in expected.items():
        target = directory / f"{slot}{_reference_media_extension(spec)}"
        staging = target.with_suffix(target.suffix + ".part")
        staging.write_bytes(slots[slot])
        staging.replace(target)


async def _provision_test_video_engine() -> None:
    """Give the test video engine its stand-in weights and card when advertised."""

    from skulk.shared.backends import probe_node_backends

    if "test_video" not in probe_node_backends():
        return
    from skulk.worker.runner.test_video.provision import (
        install_test_video_card,
        provision_test_video_model,
    )

    directory = provision_test_video_model()
    card = await install_test_video_card()
    logger.info(
        f"test video engine advertised; stand-in model at {directory}, "
        f"card {card.model_id} registered"
    )


def _purge_stale_video_directories() -> None:
    """Delete task-local video media left behind by an earlier worker process."""

    for root in (SKULK_VIDEO_INPUT_DIR, SKULK_VIDEO_OUTPUT_DIR, SKULK_MUSIC_OUTPUT_DIR):
        try:
            entries = list(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)


def _verify_file_digest(path: Path, sha256: str) -> int:
    """Return the file size when its digest matches, else -1."""

    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return size if digest.hexdigest() == sha256 else -1


_REFERENCE_MEDIA_EXTENSIONS: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/heic": ".heic",
    "image/heif": ".heif",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
}


def _reference_media_extension(spec: VideoReferenceSpec) -> str:
    """Pick a file extension a runner can hand to a media decoder.

    The common types are mapped explicitly so every node names files the same
    way; the platform ``mimetypes`` table differs between hosts and is only a
    fallback.
    """

    known = _REFERENCE_MEDIA_EXTENSIONS.get(spec.media_type)
    if known is not None:
        return known
    guessed = mimetypes.guess_extension(spec.media_type)
    if guessed:
        return guessed
    return {"image": ".img", "video": ".video", "audio": ".audio", "data": ".json"}[
        spec.kind
    ]


def _inject_reference_paths(
    task: VideoGeneration, paths: Mapping[int, Path]
) -> VideoGeneration:
    """Return the task with worker-local attachment paths filled in."""

    references = tuple(
        spec.model_copy(update={"local_path": str(paths[spec.slot])})
        for spec in task.task_params.references
    )
    return task.model_copy(
        update={
            "task_params": task.task_params.model_copy(
                update={"references": references}
            )
        }
    )


def _log_image_transport(message: str) -> None:
    """Emit image transport logs only at INFO when explicitly requested.

    Multimodal traffic can be large and frequent, so the default path keeps
    these diagnostics at DEBUG. Operators can opt in with
    ``SKULK_IMAGE_TRANSPORT_DEBUG=true`` (or the legacy ``SKULK_*`` alias) when
    they need end-to-end payload fingerprints.
    """
    if SKULK_IMAGE_TRANSPORT_DEBUG:
        logger.info(message)
    else:
        logger.debug(message)


def _log_image_payload_debug(
    source: str,
    image_index: int,
    image_b64: str,
    *,
    expected_b64_sha256: str | None = None,
) -> None:
    """Log stable fingerprints for an image payload crossing worker boundaries."""
    b64_sha256 = hashlib.sha256(image_b64.encode("ascii")).hexdigest()
    message = (
        f"{source} image {image_index}: b64_chars={len(image_b64)} "
        f"b64_sha256={b64_sha256[:12]}..."
    )
    if expected_b64_sha256 is not None:
        message += (
            f" expected_b64_sha256={expected_b64_sha256[:12]}..."
            f" matches_expected={b64_sha256 == expected_b64_sha256}"
        )

    if SKULK_IMAGE_TRANSPORT_DEBUG:
        try:
            from PIL import Image

            raw_bytes = base64.b64decode(image_b64)
            raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            with Image.open(io.BytesIO(raw_bytes)) as pil_image:
                message += (
                    f" raw_bytes={len(raw_bytes)} raw_sha256={raw_sha256[:12]}..."
                    f" decoded={pil_image.width}x{pil_image.height}"
                    f" mode={pil_image.mode}"
                )
        except Exception as exc:
            message += f" decode_failed={type(exc).__name__}: {exc}"

    _log_image_transport(message)


def resolve_cached_vlm_images(
    image_cache: dict[str, str],
    image_hashes: dict[int, str],
) -> tuple[dict[int, str], list[tuple[int, str]]]:
    """Resolve cached VLM image hashes without treating cache misses as fatal."""
    by_index: dict[int, str] = {}
    missing: list[tuple[int, str]] = []
    for image_index, image_hash in image_hashes.items():
        cached_image = image_cache.get(image_hash)
        if cached_image is None:
            missing.append((image_index, image_hash))
            continue
        by_index[image_index] = cached_image
        _log_image_payload_debug(
            "Worker resolved cached VLM",
            image_index,
            cached_image,
            expected_b64_sha256=image_hash,
        )
    return by_index, missing


class Worker:
    def __init__(
        self,
        node_id: NodeId,
        *,
        event_receiver: Receiver[IndexedEvent],
        event_sender: Sender[Event],
        # This is for requesting updates. It doesn't need to be a general command sender right now,
        # but I think it's the correct way to be thinking about commands
        command_sender: Sender[ForwarderCommand],
        download_command_sender: Sender[ForwarderDownloadCommand],
        telemetry_sender: TelemetrySender | Sender[NodeTelemetry] | None = None,
        telemetry_view: TelemetryView | None = None,
        api_available: bool = True,
        data_transport: NodeDataTransport = "gossipsub",
        zenoh_peer_sampler: ZenohPeerSampler | None = None,
        data_sender: Sender[DataChunk] | None = None,
        trace_data_sender: Sender[TraceDataPacket] | None = None,
        realtime_audio_receiver: Receiver[RealtimeAudioInputFrame] | None = None,
        realtime_audio_packet_receiver: Receiver[RealtimeAudioPacket] | None = None,
        speech_media_packet_receiver: Receiver[SpeechMediaPacket] | None = None,
        vision_media_packet_sender: Sender[VisionMediaPacket] | None = None,
        vision_media_packet_receiver: Receiver[VisionMediaPacket] | None = None,
        output_media_packet_sender: Sender[OutputMediaPacket] | None = None,
        output_media_packet_receiver: Receiver[OutputMediaPacket] | None = None,
        connection_message_receiver: Receiver[ConnectionMessage] | None = None,
        session_connection_snapshot: (
            Callable[[], dict[str, tuple[str, int, int]]] | None
        ) = None,
        store_client: ModelStoreClient | None = None,
        staging_config: StagingNodeConfig | None = None,
    ):
        self.node_id: NodeId = node_id
        self.event_receiver = event_receiver
        self.event_sender = event_sender
        self.command_sender = command_sender
        self.download_command_sender = download_command_sender
        self._telemetry_sender = telemetry_sender
        self._demucs_platforms = frozenset(platform_tags())
        self._demucs_manager = DemucsRuntimeManager(
            SKULK_ENGINES_DIR / "demucs",
            DEMUCS_PACKAGES,
            self._demucs_platforms,
        )
        self._demucs_preparation = DemucsPreparationController(self._demucs_manager)
        self._ace_step_platforms = frozenset(platform_tags())
        self._ace_step_manager = AceStepRuntimeManager(
            SKULK_ENGINES_DIR / "ace-step", ACE_STEP_PACKAGES, self._ace_step_platforms
        )
        self._ace_step_preparation = AceStepPreparationController(
            self._ace_step_manager
        )
        # A verified library must stay current until its runner owns the exact
        # context. Bound waiting owners as well as the active preparation.
        self._native_music_preparation_lock = anyio.Lock()
        self._native_music_preparation_capacity = anyio.CapacityLimiter(4)
        self._api_available = api_available
        self._data_transport: NodeDataTransport = data_transport
        # Data-plane connectivity sampler threaded into the InfoGatherer so
        # NodeResources advertisements carry live Zenoh peer counts (#680).
        self._zenoh_peer_sampler: ZenohPeerSampler | None = zenoh_peer_sampler
        # Data plane (#279 Phase 2): per-token output chunks stream direct to the
        # owning API node via this sender (DATA topic), bypassing the master's
        # event log. Threaded into each RunnerSupervisor. A missing sender is a
        # local wiring failure: generated payload is logged and dropped rather
        # than crossing onto the control event sender.
        self._data_sender = data_sender
        self._trace_data_sender = trace_data_sender
        self._realtime_audio_receiver = realtime_audio_receiver
        self._realtime_audio_packet_receiver = realtime_audio_packet_receiver
        self._speech_media_packet_receiver = speech_media_packet_receiver
        self._vision_media_packet_sender = vision_media_packet_sender
        self._vision_media_packet_receiver = vision_media_packet_receiver
        self._output_media_packet_sender = output_media_packet_sender
        self._output_media_packet_receiver = output_media_packet_receiver
        self._connection_message_receiver = connection_message_receiver
        self._session_connection_snapshot = session_connection_snapshot
        # Live-session bookkeeping shared between the session-edge ingress
        # (which maintains it) and the probe sweep's self-heal pass (which
        # re-emits any live session edge missing from replicated state; a
        # state-side reap can misjudge a pre-membership node as dead, and
        # without re-emission that node would float edgeless forever, #671).
        self._session_edge_counts: dict[NodeId, int] = {}
        self._session_emitted_edges: dict[NodeId, SocketConnection] = {}
        # Shared, Node-owned telemetry view (#279). The worker prunes a node's
        # telemetry here when it sees NodeTimedOut, because the worker runs on
        # EVERY node regardless of role - so a --no-api node (or a --no-api
        # master placing off this view) still drops dead nodes, where an
        # API-only prune hook would leak unbounded across churn.
        self._telemetry_view = telemetry_view
        self._store_client = store_client
        self._staging_config = staging_config

        self.state: State = State()
        # Event-log-bound readings (connectivity) confirmed indexed by the
        # master. The reliable event router owns retries, so unchanged pending
        # readings also coalesce instead of occupying its bounded outbox once
        # per poll during a partition. All coalescing is invalidated when its
        # event-log membership context is replaced or our node times out.
        self._confirmed_forwarded_info: dict[type[GatheredInfo], GatheredInfo] = {}
        self._pending_forwarded_info: dict[type[GatheredInfo], GatheredInfo] = {}
        # At most one latest value per typed reading kind waits outside the
        # reliable outbox. Control admission must never block the telemetry
        # consumer, whose heartbeats keep otherwise healthy placements alive.
        self._queued_forwarded_info: dict[type[GatheredInfo], GatheredInfo] = {}
        self._control_info_wakeup = anyio.Event()
        self._plan_wakeup = anyio.Event()
        self.runners: dict[RunnerId, RunnerSupervisor] = {}
        # Staging DIRECTORY NAMES (forward-sanitized) of models evicted by
        # startup reconciliation whose DownloadCompleted entries may still
        # be replicating in; countered lazily by
        # plan_step once state carries them. Names stay in the pending set
        # until the reset has APPLIED (state stops advertising the stale
        # entry) - discarding on send would reopen the plan gate while the
        # event is still round-tripping through the master.
        self._stale_downloads_pending_reset: set[str] = set()
        self._stale_resets_sent: set[str] = set()
        # Runtime capacity eviction can remove a just-completed transfer in
        # the short interval before its DownloadCompleted event reaches this
        # worker. Keep those directory names long enough to counter a delayed
        # completion, while eventually expiring companion directories that
        # are never advertised independently.
        self._stale_downloads_awaiting_completion: dict[str, int] = {}
        self._stale_reset_wait_ticks: int = 0
        # Monotonic time the in-use staged models' recency markers were last
        # refreshed; None until the first planning tick refreshes them.
        self._in_use_markers_refreshed_at: float | None = None
        # Runtime eviction takes a filesystem snapshot on the event loop and
        # deletes from a worker thread. Keep that whole interval atomic with
        # stale-state reconciliation plus CreateRunner planning/registration:
        # otherwise a newly planned runner can begin lazy-loading a directory
        # that the already-snapshotted eviction pass still considers idle.
        self._staging_runner_transition_lock = anyio.Lock()
        self._tg: TaskGroup = TaskGroup()
        # Elections can retire a queued worker or interrupt off-loop startup
        # before its task group exists. Own cancellation for the entire run,
        # then join cleanup before the replacement worker can take over.
        self._run_scope: anyio.CancelScope | None = None
        self._shutdown_requested = False

        self._system_id = SystemId()

        # Buffer for input image chunks (for image editing)
        self.input_chunk_buffer: dict[CommandId, dict[int, InputImageChunk]] = {}
        self.input_chunk_counts: dict[CommandId, int] = {}
        self._speech_media_chunks: dict[CommandId, dict[int, SpeechMediaPacket]] = {}
        self._speech_media_completed: dict[CommandId, SpeechMediaPacket] = {}
        self._speech_media_ready: set[CommandId] = set()
        self._speech_media_pending_bytes: dict[CommandId, int] = {}
        self._speech_media_pending_since: dict[CommandId, float] = {}
        self._vision_media_chunks: dict[CommandId, dict[int, VisionMediaPacket]] = {}
        self._vision_media_opened: dict[CommandId, VisionMediaPacket] = {}
        self._vision_media_completed: dict[CommandId, VisionMediaPacket] = {}
        self._vision_media_verified: dict[CommandId, VisionMediaPacket] = {}
        self._vision_media_verified_chunks: dict[
            CommandId, dict[int, InputImageChunk]
        ] = {}
        self._vision_media_accepted: set[CommandId] = set()
        self._vision_media_ack_inflight: set[CommandId] = set()
        self._vision_media_failures: dict[CommandId, str] = {}
        self._vision_media_failure_since: dict[CommandId, float] = {}
        self._vision_media_pending_bytes: dict[CommandId, int] = {}
        self._vision_media_pending_total_bytes = 0
        self._vision_media_pending_since: dict[CommandId, float] = {}
        self._vision_media_completed_streams = 0
        self._vision_media_rejected_streams = 0
        self._vision_media_expired_streams = 0
        # Verified raw attachment bytes per slot for video renders, held only
        # until they are written to task-local files and the plan gate opens.
        self._reference_media_verified: dict[CommandId, dict[int, bytes]] = {}
        self._reference_media_ready: set[CommandId] = set()
        # When a video task with attachments was first observed without its
        # media; the janitor fails tasks whose owning API never delivers.
        self._reference_media_awaited: dict[CommandId, float] = {}
        # Finished containers awaiting the owning API's verification, with the
        # artifact purposes still unacknowledged.
        self._output_media_pending: dict[CommandId, tuple[NodeId, float, set[str]]] = {}
        self._output_media_aborted: set[CommandId] = set()
        self._realtime_audio_pending: dict[
            CommandId, list[RealtimeAudioInputFrame]
        ] = {}
        self._realtime_audio_pending_bytes: dict[CommandId, int] = {}
        self._realtime_audio_pending_since: dict[CommandId, float] = {}
        self._realtime_runner_by_command: dict[CommandId, RunnerSupervisor] = {}
        self._realtime_finished_order: deque[CommandId] = deque()
        self._realtime_finished_commands: set[CommandId] = set()
        self.image_cache: dict[str, str] = {}

        self._download_backoff: KeyedBackoff[ModelId] = KeyedBackoff(base=0.5, cap=10.0)
        # Placements that have already asked this node for their download; see
        # download_start_command. Entries leave with their placement.
        self._download_requested_instances: set[InstanceId] = set()
        # Crash circuit breaker: stop relaunching an instance whose runner keeps
        # failing (e.g. OOM on load). Each abnormal Metal termination can leak
        # wired GPU memory reclaimable only by reboot, so an unbounded relaunch
        # loop compounds the damage (the GLM-4.7-Flash incident, 2026-06-08).
        self._crash_breaker: CrashWindow[InstanceId] = CrashWindow(
            _RUNNER_CRASH_THRESHOLD, _RUNNER_CRASH_WINDOW_SECONDS
        )
        # Instances already given up for a deterministic load failure (a
        # trust denial or incomplete model files), so each is failed once.
        self._terminal_load_failures_handled: set[InstanceId] = set()
        # The video engine installs on demand. These track the backends this
        # node advertises but has not installed (cached from the facts
        # snapshot so planning never waits on the facts lock), the install
        # task each waiting instance was given, and one shared job per engine.
        self._on_demand_backends: frozenset[str] = frozenset()
        self._engine_install_tasks: dict[InstanceId, TaskId] = {}
        self._demucs_creations: dict[InstanceId, CreateRunner] = {}
        self._native_music_creations: dict[InstanceId, CreateRunner] = {}
        self._native_music_creation_requests: dict[InstanceId, CommandId] = {}
        self._native_music_creation_scopes: dict[InstanceId, anyio.CancelScope] = {}
        self._separation_sources: SeparationSourceStore | None = None
        self._separation_inputs: SeparationInputReceiver | None = None
        self._separation_init_lock = anyio.Lock()
        self._separation_readers: dict[CommandId, tuple[RunnerId, Path]] = {}
        self._separation_rendered: set[CommandId] = set()
        self._separation_outputs = SeparationOutputProducer(
            self.node_id,
            self._send_separation_output_packet,
            self._fail_separation,
        )
        self._native_music_media = NativeMusicMediaOwner(
            self.node_id,
            lambda: self.state,
            SKULK_NATIVE_MUSIC_INPUT_DIR,
            SKULK_NATIVE_MUSIC_OUTPUT_DIR,
            self._send_native_music_source_packet,
            self._send_separation_output_packet,
            self._fail_native_music,
            self._native_music_reader_drained,
        )
        self._engine_install_jobs: dict[
            str | tuple[str, str | None, str | None], _EngineInstallJob
        ] = {}
        # Process-wide, so what this node learned about its engine package
        # builds survives the worker being replaced at an election change.
        self._engine_load_results: EngineLoadResults = PROCESS_ENGINE_LOAD_RESULTS
        # A replicated placement exists before the first load. Only a local
        # success can distinguish runner recreation from a delayed launch.
        self._loaded_profiles: dict[InstanceId, Instance] = {}
        self._last_node_resources: NodeResources | None = None
        self._engine_updates: EngineUpdateService = PROCESS_ENGINE_UPDATES
        self._engine_packages_root: Path | None = None
        self._stopped: anyio.Event = anyio.Event()

    def _worker_engine_package_pins(self) -> EnginePackagePinMap:
        try:
            return self.state.engine_package_pins
        except AttributeError:
            return {}

    def _worker_engine_packages_root(self) -> Path | None:
        try:
            return self._engine_packages_root
        except AttributeError:
            return None

    def _note_engine_package_loads(
        self, node_resources: NodeResources | None = None
    ) -> bool:
        """Record how the engine package loads this worker can see ended.

        Returns:
            Whether a load ended that this node has not reported yet.
        """
        effective_resources = (
            node_resources
            if node_resources is not None
            else getattr(self, "_last_node_resources", None)
        )
        changed = False
        for supervisor in self.runners.values():
            shard = supervisor.shard_metadata
            observed = supervisor.load_observation
            if (
                isinstance(shard, (PipelineShardMetadata, TensorShardMetadata))
                and shard.engine_profile is not None
                and observed is not None
                and observed.outcome == "loaded"
            ):
                bound = supervisor.bound_instance
                instance = bound.instance
                if (
                    bound.bound_node_id == self.node_id
                    and bound.bound_shard is shard
                    and self.state.instances.get(instance.instance_id) is instance
                ):
                    self._loaded_profiles[instance.instance_id] = instance
        for tag, result in engine_package_load_results(
            self.runners, node_resources=effective_resources
        ):
            changed = self._engine_load_results.record(tag, result) or changed
        return changed

    async def _report_engine_package_loads(self) -> None:
        """Advertise this node's resources after an engine package load ended.

        The report is a courtesy to a person reading the engines page. A
        failure to gather or send it must never reach the planning loop, and
        the routine reading carries the same facts a little later.
        """
        try:
            await self._publish_fresh_node_resources()
        except Exception as error:  # noqa: BLE001 - optional report, never fatal
            logger.warning(
                f"Engine package load result not reported yet: {type(error).__name__}"
            )

    async def _gather_node_resources(self) -> NodeResources:
        """Compose current facts with this worker's verified native observations.

        Preparation and periodic telemetry use the same owner. An installable
        package is candidate metadata only and never becomes a ready backend.
        """
        peers = (
            await self._zenoh_peer_sampler.advertised_count()
            if self._zenoh_peer_sampler is not None
            else None
        )
        resources = await NodeResources.gather(
            api_available=self._api_available,
            data_transport=self._data_transport,
            zenoh_connected_peers=peers,
        )
        self._last_node_resources = resources
        self._note_engine_package_loads(resources)
        ready = self._demucs_preparation.engine_builds()
        # Derive builds from one locked probe snapshot. Separate build/probe
        # reads could straddle a concurrent withdrawal or successful prepare.
        native_probes = self._ace_step_preparation.library_probes()
        for supervisor in self.runners.values():
            bound = supervisor.bound_instance
            if self.state.instances.get(bound.instance.instance_id) != bound.instance:
                continue
            observation = supervisor.native_music_memory_snapshot()
            policy = bound.bound_shard.native_music_policy
            if observation is None or policy is None:
                continue
            probe = native_probes.get(policy.backend)
            original = probe.memory_capacity if probe is not None else None
            capacity = observation.capacity
            if (
                probe is None
                or original is None
                or observation.payload_sha256 != probe.payload_sha256
                or observation.device != probe.device
                or capacity.sampled_at_unix_ms <= original.sampled_at_unix_ms
                or any(
                    getattr(capacity, field) != getattr(original, field)
                    for field in (
                        "host_total_bytes",
                        "device_index",
                        "device_memory_kind",
                        "device_total_bytes",
                        "shared_total_bytes",
                    )
                )
            ):
                continue
            # Refresh only actual free capacity of the same physical pools.
            # Native RSS/allocator observations never become allocation credit,
            # and no sample can restore a withdrawn library or change its math.
            native_probes[policy.backend] = probe.model_copy(
                update={"memory_capacity": capacity}
            )
        ready.update(
            {
                lane: "ace_step@sha256:" + probe.payload_sha256
                for lane, probe in native_probes.items()
            }
        )
        installable: dict[str, str] = {}
        devices: tuple[Literal["cpu", "mps"], ...] = ("cpu", "mps")
        for device in devices:
            lane = "demucs-metal" if device == "mps" else "demucs-cpu"
            try:
                package = select_demucs_package(self._demucs_platforms, device=device)
            except ValueError:
                continue
            installable[lane] = package.build_identity
        native_devices: tuple[Literal["cpu", "mps", "cuda", "rocm"], ...] = (
            "cpu",
            "mps",
            "cuda",
            "rocm",
        )
        for device in native_devices:
            lane = "ace_step-metal" if device == "mps" else f"ace_step-{device}"
            try:
                native_package = select_ace_step_package(
                    self._ace_step_platforms, device=device
                )
            except ValueError:
                continue
            installable[lane] = native_package.build_identity
        assembled = resources.model_copy(
            update={
                "backends": frozenset(
                    lane
                    for lane in resources.backends
                    if not lane.startswith(("demucs", "ace_step"))
                )
                | frozenset(ready),
                "on_demand_backends": frozenset(
                    lane
                    for lane in resources.on_demand_backends
                    if not lane.startswith(("demucs", "ace_step"))
                ),
                "engine_builds": {
                    **{
                        lane: build
                        for lane, build in resources.engine_builds.items()
                        if not lane.startswith(("demucs", "ace_step"))
                    },
                    **ready,
                },
                "installable_engine_builds": {
                    **{
                        lane: build
                        for lane, build in resources.installable_engine_builds.items()
                        if not lane.startswith(("demucs", "ace_step"))
                    },
                    **installable,
                },
                "native_music_probes": native_probes,
                "engine_packages": with_load_results(
                    resources.engine_packages, self._engine_load_results
                ),
                "engine_package_operations": self._engine_updates.list_operations(
                    node_id=str(self.node_id)
                ),
            }
        )
        pins_for_node = self._worker_engine_package_pins().get(self.node_id)
        if pins_for_node:
            from skulk.engines.on_demand import constrain_resources_to_pins
            from skulk.facts import current_node_facts

            assembled = await to_thread.run_sync(
                lambda snapshot=assembled: constrain_resources_to_pins(
                    snapshot,
                    pins_for_node,
                    root=self._worker_engine_packages_root()
                    or (SKULK_ENGINES_DIR / "packages"),
                    facts=current_node_facts(),
                )
            )
        self._on_demand_backends = assembled.on_demand_backends
        if (view := self._telemetry_view) is not None:
            assembled = view.profile_readers.advertise(self.node_id, assembled)
        return assembled

    @asynccontextmanager
    async def _native_music_preparation_scope(
        self, expires_at: float
    ) -> AsyncIterator[None]:
        """Serialize bounded ACE verification through its final ownership handoff.

        All manager-mutating worker paths use this scope. A later revalidation
        cannot withdraw the library between another owner's successful prepare
        and supervisor registration. Queue time consumes the original deadline;
        cancellation and errors release both the queue slot and the lock.
        """
        remaining = expires_at - time.time()
        if not math.isfinite(remaining) or not 0 < remaining <= 2 * 60 * 60:
            raise TimeoutError(
                "Native music preparation requires a live finite deadline"
            )
        owner = object()
        try:
            self._native_music_preparation_capacity.acquire_on_behalf_of_nowait(owner)
        except WouldBlock as error:
            raise RuntimeError("Native music preparation capacity is full") from error
        try:
            with fail_after(remaining):
                async with self._native_music_preparation_lock:
                    yield
        finally:
            self._native_music_preparation_capacity.release_on_behalf_of(owner)

    async def _restore_cached_native_runtimes(self) -> None:
        """Recheck retained libraries off-loop before restart placement can use them.

        A clean installation remains download-free. Each engine owns one bounded
        cached-only attempt and publishes only its newly verified observations;
        ordinary placement and actual model loading still provide later gates.
        """
        expires_at = time.time() + 120
        try:
            async with self._native_music_preparation_scope(expires_at):
                await self._ace_step_preparation.restore_cached(
                    timeout_seconds=max(0.001, expires_at - time.time())
                )
                await self._publish_fresh_node_resources()
        except Exception as error:  # noqa: BLE001 - cached recovery cannot fail the Worker
            logger.warning("Native music cached recovery could not complete: {}", error)
        await self._demucs_preparation.restore_cached()
        await self._publish_fresh_node_resources()

    async def _prepare_ace_step_engine(
        self, request: AceStepPreparationRequested
    ) -> None:
        """Verify fixed native libraries off-loop and publish their ordered barrier."""
        resources: NodeResources | None = None
        error: str | None = None
        try:
            package = select_ace_step_package(
                self._ace_step_platforms, device=request.device
            )
            if package.sha256 != request.package_sha256:
                raise ValueError(
                    "requested native music package is outside the fixed inventory"
                )
            async with self._native_music_preparation_scope(request.expires_at):
                await self._ace_step_preparation.prepare(
                    request.request_id,
                    package,
                    device=request.device,
                    expires_at=request.expires_at,
                    progress=lambda phase: logger.debug(
                        "native music preparation: {}", phase
                    ),
                )
                resources = await self._gather_node_resources()
                lane = (
                    "ace_step-metal"
                    if request.device == "mps"
                    else f"ace_step-{request.device}"
                )
                observed = resources.native_music_probes.get(lane)
                if (
                    lane not in resources.backends
                    or resources.engine_builds.get(lane) != package.build_identity
                    or observed is None
                    or observed.payload_sha256 != package.payload_sha256
                    or observed.device != request.device
                ):
                    raise RuntimeError(
                        "native music verification returned no matching library observation"
                    )
                if self._telemetry_sender is None:
                    raise RuntimeError("node resource telemetry is unavailable")
                await self._telemetry_sender.send(
                    NodeTelemetry(node_id=self.node_id, info=resources)
                )
        except Exception as failure:  # noqa: BLE001 - settle only this preparation
            resources = None
            # Classify the known storage refusal without publishing exception
            # text, which can contain private cache paths or command details.
            error = (
                "Native music preparation needs more free disk space on the selected worker; free storage and retry."
                if isinstance(failure, DemucsStorageError)
                else "Native music package/device preparation failed; inspect worker diagnostics, verified cache availability and network access."
            )
            logger.opt(exception=failure).warning("native music preparation failed")
            # Failed revalidation withdraws the manager's old receipt. Publish
            # that withdrawal promptly without letting a telemetry problem
            # turn this request failure into a Worker-wide failure.
            try:
                await self._publish_fresh_node_resources()
            except Exception as withdrawal:  # noqa: BLE001 - the request still settles
                logger.opt(exception=withdrawal).warning(
                    "native music resource withdrawal publication failed"
                )
        await self.event_sender.send(
            AceStepPreparationCompleted(
                request_id=request.request_id,
                target_node=self.node_id,
                owner_node=request.owner_node,
                package_sha256=request.package_sha256,
                device=request.device,
                success=resources is not None,
                error=error,
                resources=resources,
            )
        )

    async def _prepare_demucs_engine(self, request: DemucsPreparationRequested) -> None:
        """Verify exact package/device off-loop before publishing an ordered barrier."""
        resources: NodeResources | None = None
        error: str | None = None
        try:
            package = select_demucs_package(
                self._demucs_platforms, device=request.device
            )
            if package.sha256 != request.package_sha256:
                raise ValueError(
                    "requested package differs from this host's fixed inventory"
                )
            await self._demucs_preparation.prepare(
                request.request_id,
                package,
                device=request.device,
                expires_at=request.expires_at,
                progress=lambda phase: logger.debug(
                    "native separation preparation: {}", phase
                ),
            )
            resources = await self._gather_node_resources()
            lane = "demucs-metal" if request.device == "mps" else "demucs-cpu"
            if (
                lane not in resources.backends
                or resources.engine_builds.get(lane) != package.build_identity
            ):
                raise RuntimeError(
                    "native verification returned no exact prepared library observation"
                )
            if self._telemetry_sender is None:
                raise RuntimeError("node resource telemetry is unavailable")
            await self._telemetry_sender.send(
                NodeTelemetry(node_id=self.node_id, info=resources)
            )
        except Exception as failure:  # noqa: BLE001 - settle this explicit preparation
            resources = None
            error = (
                "Native separator preparation needs more free disk space on the selected worker; free storage and retry."
                if isinstance(failure, DemucsStorageError)
                else "Native separator package/device preparation failed; inspect worker diagnostics, cached package availability and network access."
            )
            logger.opt(exception=failure).warning(
                "native separation preparation failed"
            )
        await self.event_sender.send(
            DemucsPreparationCompleted(
                request_id=request.request_id,
                target_node=self.node_id,
                owner_node=request.owner_node,
                success=resources is not None,
                error=error,
                resources=resources,
            )
        )

    async def _prepare_audio_cpp_engine(
        self, request: AudioCppPreparationRequested
    ) -> None:
        """Prepare and verify the chosen node's pinned engine, then publish facts."""

        if request.expires_at <= time.time():
            return
        from skulk.facts import refresh_node_facts
        from skulk.provisioning.audio_cpp import prepare_audio_cpp

        success = False
        error: str | None = None
        resources: NodeResources | None = None
        try:
            await to_thread.run_sync(lambda: prepare_audio_cpp(variant=request.variant))
            await to_thread.run_sync(refresh_node_facts)
            resources = await self._gather_node_resources()
            ready_lanes = {
                backend
                for backend in resources.backends
                if backend.startswith("audio_cpp-")
                and backend in resources.engine_builds
            }
            requested_ready = bool(
                ready_lanes
                & {
                    "cpu": {
                        "audio_cpp-cpu",
                        "audio_cpp-metal",
                        "audio_cpp-cuda",
                        "audio_cpp-rocm",
                    },
                    "vulkan": {"audio_cpp-vulkan"},
                    "cuda": {"audio_cpp-cuda"},
                }[request.variant]
            )
            if not requested_ready:
                details = "; ".join(
                    conflict.message
                    for conflict in resources.capability_conflicts
                    if "audio.cpp" in conflict.message.lower()
                )
                raise RuntimeError(
                    details
                    or f"prepared audio.cpp {request.variant} has no verified ready backend and build"
                )
            if self._telemetry_sender is None:
                raise RuntimeError("node resources telemetry is unavailable")
            await self._telemetry_sender.send(
                NodeTelemetry(node_id=self.node_id, info=resources)
            )
            success = True
        except Exception as failure:  # noqa: BLE001 - report preparation boundary
            error = str(failure)[:1024]
            logger.warning(f"audio.cpp preparation failed: {error}")
        await self.event_sender.send(
            AudioCppPreparationCompleted(
                request_id=request.request_id,
                target_node=self.node_id,
                owner_node=request.owner_node,
                success=success,
                error=error,
                resources=resources if success else None,
            )
        )

    def _engine_commit_guard(
        self, request: EnginePackageChangeRequested | EnginePackageOperationRequested
    ) -> Callable[[InstalledEngine | None], None]:
        """Bind the ordered request to this worker and policy until the lane mutation."""
        from skulk.engines.actions import EngineActionRefusedError
        from skulk.shared.profile_readers import enabled_version

        node = self.node_id
        view = self._telemetry_view
        roster = view.profile_readers if view is not None else None
        session = roster.session if roster else None
        version = enabled_version()
        participants = {node, request.owner_node}
        owners = {n: roster.current.get(n) for n in participants} if roster else {}
        engine, lane = request.engine_id, request.lane

        def current_pin():
            if engine is None or lane is None:
                return None
            return engine_package_pin(
                self._worker_engine_package_pins(), node, engine, lane
            )

        pin = current_pin()
        remaining = request.expires_at - time.time()
        deadline = time.monotonic() + remaining

        def authorize(installed: InstalledEngine | None) -> None:
            from skulk.engines.compatibility_profiles import has_profile_requirement

            profiled = (
                installed is not None
                and installed.descriptor is not None
                and has_profile_requirement(installed.descriptor)
            )
            now = time.time()
            if (
                not math.isfinite(request.expires_at)
                or not now < request.expires_at
                or not time.monotonic() < deadline
                or self.node_id != node
                or request.target_node != node
                or getattr(self, "_shutdown_requested", False)
                or view is not self._telemetry_view
                or (
                    roster
                    and (
                        roster.session != session
                        or any(
                            owners[n] is not None and roster.current.get(n) != owners[n]
                            for n in participants
                        )
                    )
                )
                or version != enabled_version()
            ):
                raise EngineActionRefusedError(
                    "node_unavailable",
                    "Engine operation expired or worker ownership changed.",
                )
            if view is not None and node not in self.state.topology.list_nodes():
                raise EngineActionRefusedError(
                    "node_unavailable", "Target has left the roster."
                )
            if profiled:
                from skulk.engines.profile_authority import readers_ready

                if (
                    not version
                    or not view
                    or not roster
                    or not roster.local_reader(node)
                    or not all(owners.values())
                    or not readers_ready(self.state.topology, view.node_resources)
                    or any(roster.current.get(n) != owners[n] for n in participants)
                ):
                    raise EngineActionRefusedError(
                        "node_unavailable", "Reader registration changed."
                    )
                packages = [
                    pkg
                    for pkg in view.node_resources[node].engine_packages
                    if pkg.engine_id == engine and pkg.lane == lane
                ]
                if (
                    roster.needs_rebind(
                        node, f"{engine}:{lane}", self._worker_engine_package_pins()
                    )
                    or len(packages) != 1
                    or packages[0].pin_revision != (pin.revision if pin else 0)
                    or packages[0].pinned_build != (pin.pinned_build if pin else None)
                ):
                    raise EngineActionRefusedError(
                        "pin_revision_conflict",
                        "Reconcile pin policy on this installation.",
                    )
            if (
                current_pin() != pin
                or request.expected_pin_revision
                not in (None, pin.revision if pin else 0)
                or request.pin_action != "keep"
                and request.expected_pin_revision is None
                or request.effective_pinned_build is not None
                and request.effective_pinned_build
                != (pin.pinned_build if pin else None)
            ):
                raise EngineActionRefusedError(
                    "pin_revision_conflict", "Pin ownership or revision changed."
                )

        if isinstance(request, EnginePackageChangeRequested):
            if request.action != "remove":
                return authorize
            build = request.build
        else:
            if request.kind != "remove":
                return authorize
            build = request.target_build

        def authorize_removal() -> None:
            from skulk.provisioning.engine_packages import EnginePackageRefusedError

            authorize(None)
            if engine is None or lane is None:
                raise EngineActionRefusedError("node_unavailable", "Missing lane.")
            tag = f"{engine.split('.', 1)[1]}-{lane}"
            current = engine_package_builds_in_use(self.runners, tag)
            if current and (build is None or build in current):
                raise EnginePackageRefusedError(
                    "generation_in_use", "a model is running on that engine build"
                )

        def remove_guard(_installed: InstalledEngine | None) -> None:
            # Both worker entry points wait on the disk thread for the lane
            # lock. Only the owning event loop may read the live runner map.
            from_thread.run_sync(authorize_removal)

        return remove_guard

    async def _change_engine_package(
        self, request: EnginePackageChangeRequested
    ) -> None:
        """Make one requested engine package change here and answer it.

        The change, the fresh reading of this node's facts and the answer are
        one unit: a person told the change was made can launch at once and
        get the build that is now active.
        """
        if request.expires_at <= time.time():
            return
        from skulk.engines.actions import (
            EngineActionRefusedError,
            change_engine_package,
        )
        from skulk.facts import current_backend_derivation, refresh_node_facts
        from skulk.provisioning.engine_packages import EnginePackageRefusedError

        code: str | None = None
        committed_active: str | None = None
        resources: NodeResources | None = None
        authorize_commit = self._engine_commit_guard(request)
        tag = f"{request.engine_id.split('.', 1)[1]}-{request.lane}"

        effective_pin = (
            None
            if request.pin_action != "keep"
            else (
                request.effective_pinned_build
                or active_pinned_build(
                    self._worker_engine_package_pins(),
                    self.node_id,
                    request.engine_id,
                    request.lane,
                )
            )
        )
        root_override = self._worker_engine_packages_root()
        try:
            in_use = engine_package_builds_in_use(self.runners, tag)
            if (
                root_override is None
                and not request.require_expected_active_build
                and request.expected_active_build is None
                and effective_pin is None
            ):
                committed_active = await to_thread.run_sync(
                    lambda: change_engine_package(
                        request.engine_id,
                        request.lane,
                        request.action,
                        request.build,
                        authorize_commit=authorize_commit,
                        builds_in_use=in_use,
                    )
                )
            else:
                effective_root = (
                    root_override
                    if root_override is not None
                    else SKULK_ENGINES_DIR / "packages"
                )
                committed_active = await to_thread.run_sync(
                    lambda: change_engine_package(
                        request.engine_id,
                        request.lane,
                        request.action,
                        request.build,
                        authorize_commit=authorize_commit,
                        builds_in_use=in_use,
                        root=effective_root,
                        expected_active_build=request.expected_active_build,
                        require_expected_active_build=request.require_expected_active_build,
                        pinned_build=effective_pin,
                    )
                )
            await to_thread.run_sync(refresh_node_facts)
            derivation = await to_thread.run_sync(current_backend_derivation)
            self._on_demand_backends = derivation.on_demand_backends
            resources = await self._gather_node_resources()
            if self._telemetry_sender is not None:
                await self._telemetry_sender.send(
                    NodeTelemetry(node_id=self.node_id, info=resources)
                )
        except (EnginePackageRefusedError, EngineActionRefusedError) as refused:
            code = refused.code
            logger.warning(
                f"Engine package {request.action} refused for {request.engine_id} "
                f"({request.lane}): {refused.code}: {refused}"
            )
        except Exception as failure:  # noqa: BLE001 - the asker gets one answer
            code = "change_failed"
            logger.opt(exception=failure).error(
                f"Engine package {request.action} failed for {request.engine_id} "
                f"({request.lane})"
            )
        await self.event_sender.send(
            EnginePackageChangeCompleted(
                request_id=request.request_id,
                target_node=self.node_id,
                owner_node=request.owner_node,
                success=code is None,
                code=code,
                resources=resources if code is None else None,
                committed_active_build=committed_active if code is None else None,
                engine_id=request.engine_id,
                lane=request.lane,
                pin_action=request.pin_action,
                expected_pin_revision=request.expected_pin_revision,
            )
        )

    async def _run_engine_package_operation(
        self, request: EnginePackageOperationRequested
    ) -> None:
        """Execute one bounded engine package operation and publish its outcome."""
        if request.expires_at <= time.time():
            return
        from skulk.engines.actions import EngineActionRefusedError
        from skulk.facts import (
            current_backend_derivation,
            current_node_facts,
            refresh_node_facts,
        )

        authorize_commit = self._engine_commit_guard(request)
        effective_pin = (
            None
            if request.pin_action != "keep"
            or request.engine_id is None
            or request.lane is None
            else (
                request.effective_pinned_build
                or active_pinned_build(
                    self._worker_engine_package_pins(),
                    self.node_id,
                    request.engine_id,
                    request.lane,
                )
            )
        )
        in_use: Container[str] = (
            engine_package_builds_in_use(
                self.runners,
                f"{request.engine_id.split('.', 1)[1]}-{request.lane}",
            )
            if request.engine_id is not None and request.lane is not None
            else frozenset()
        )
        bundle = Path(request.bundle_path) if request.bundle_path is not None else None
        progress_dirty = threading.Event()
        operation_done = False

        async def _stream_operation_telemetry() -> None:
            while not operation_done:
                await anyio.sleep(0.25)
                if operation_done or not progress_dirty.is_set():
                    continue
                progress_dirty.clear()
                with suppress(Exception):
                    await self._publish_fresh_node_resources()

        def _notify_progress(_snapshot: EnginePackageOperation) -> None:
            progress_dirty.set()

        now_ms = int(time.time() * 1000)
        operation: EnginePackageOperation | None = None
        try:
            facts = await to_thread.run_sync(current_node_facts)
            async with anyio.create_task_group() as op_tg:
                op_tg.start_soon(_stream_operation_telemetry)
                try:
                    operation = await to_thread.run_sync(
                        lambda: self._engine_updates.run_operation(
                            operation_id=request.operation_id,
                            node_id=self.node_id,
                            kind=request.kind,
                            facts=facts,
                            engine_id=request.engine_id,
                            lane=request.lane,
                            target_build=request.target_build,
                            bundle_path=bundle,
                            offline=request.offline,
                            expected_active_build=request.expected_active_build,
                            require_expected_active_build=request.require_expected_active_build,
                            pinned_build=effective_pin,
                            pin_state=engine_package_pin(
                                self._worker_engine_package_pins(),
                                self.node_id,
                                request.engine_id,
                                request.lane,
                            )
                            if request.engine_id and request.lane
                            else None,
                            pin_action=request.pin_action,
                            expected_pin_revision=request.expected_pin_revision,
                            request_owner=str(request.owner_node),
                            authorize_commit=authorize_commit,
                            builds_in_use=in_use,
                            on_update=_notify_progress,
                            root=(
                                self._worker_engine_packages_root()
                                or (SKULK_ENGINES_DIR / "packages")
                            ),
                        )
                    )
                finally:
                    operation_done = True
                    op_tg.cancel_scope.cancel()
        except EngineActionRefusedError as refused:
            operation = EnginePackageOperation(
                operation_id=request.operation_id,
                node_id=str(self.node_id),
                engine_id=request.engine_id,
                lane=request.lane,
                kind=request.kind,
                target_build=request.target_build,
                expected_active_build=request.expected_active_build,
                require_expected_active_build=request.require_expected_active_build,
                phase="failed",
                error_code=refused.code,
                message=refused.message[:512],
                started_at_unix_ms=now_ms,
                updated_at_unix_ms=now_ms,
            )
        except Exception as failure:  # noqa: BLE001 - report bounded terminal error
            logger.opt(exception=failure).error(
                f"Engine package operation {request.operation_id} ({request.kind}) failed"
            )
            operation = EnginePackageOperation(
                operation_id=request.operation_id,
                node_id=str(self.node_id),
                engine_id=request.engine_id,
                lane=request.lane,
                kind=request.kind,
                target_build=request.target_build,
                expected_active_build=request.expected_active_build,
                require_expected_active_build=request.require_expected_active_build,
                phase="failed",
                error_code="change_failed",
                message="The engine package operation failed unexpectedly; check the node log.",
                started_at_unix_ms=now_ms,
                updated_at_unix_ms=now_ms,
            )
        assert operation is not None
        resources: NodeResources | None = None
        try:
            await to_thread.run_sync(refresh_node_facts)
            derivation = await to_thread.run_sync(current_backend_derivation)
            self._on_demand_backends = derivation.on_demand_backends
            resources = await self._gather_node_resources()
            if self._telemetry_sender is not None:
                await self._telemetry_sender.send(
                    NodeTelemetry(node_id=self.node_id, info=resources)
                )
        except Exception as error:  # noqa: BLE001 - still emit operation completion if refresh fails
            logger.opt(exception=error).warning(
                "Could not gather fresh node resources after engine operation"
            )
        await self.event_sender.send(
            EnginePackageOperationCompleted(
                request_id=request.request_id,
                target_node=self.node_id,
                owner_node=request.owner_node,
                operation=operation,
                resources=resources,
                pin_action=request.pin_action,
                expected_pin_revision=request.expected_pin_revision,
            )
        )

    async def _cancel_engine_package_operation(
        self, request: EnginePackageOperationCancelRequested
    ) -> None:
        """Signal cancellation for a local engine package operation."""
        if request.expires_at <= time.time():
            return
        self._engine_updates.cancel_operation(request.operation_id)
        with suppress(Exception):
            await self._publish_fresh_node_resources()

    def _effective_downloads(self) -> dict[NodeId, list[DownloadProgress]]:
        """Return durable outcomes overlaid with live download telemetry."""

        if self._telemetry_view is None:
            return {
                node_id: list(progresses)
                for node_id, progresses in self.state.downloads.items()
            }
        return self._telemetry_view.effective_downloads(self.state.downloads)

    def _shard_memory_fraction(self, shard: ShardMetadata) -> float:
        """Fraction of a model's memory this node's shard holds.

        Weights and KV both scale by this single fraction (see
        ``estimate_shard_footprint``). Tensor parallelism splits every weight
        matrix and KV head by ``world_size``; pipeline/CFG hold a contiguous
        layer range.
        """
        if isinstance(shard, TensorShardMetadata):
            return 1.0 / shard.world_size if shard.world_size > 0 else 1.0
        if shard.n_layers > 0:
            return (shard.end_layer - shard.start_layer) / shard.n_layers
        return 1.0 / shard.world_size if shard.world_size > 0 else 1.0

    def _local_shard_fit_error(
        self,
        shard: ShardMetadata,
        context_token_limit: int | None = None,
        *,
        engine_need: Memory | None = None,
        engine_estimate: NormalizedEngineEstimate | None = None,
        loading: bool = False,
    ) -> str | None:
        """Reason this node cannot hold ``shard``, or ``None`` if it fits.

        Last-resort guard using *local, current* memory, not the master's
        gossiped view. Availability is the same GPU-wireable figure the master
        admits on (``total − wired − anonymous − compressor`` from a vm_stat
        snapshot, capped at the Metal GPU working-set ceiling) - psutil's
        ``available`` counts reclaimable file cache as used, so right after a
        model download it would veto the very placement the master just
        correctly admitted. Falls back to psutil when vm_stat fails. Refusing
        here fails the placement cleanly instead of letting the runner
        OOM-abort, which on an abnormal Metal termination leaks wired GPU
        memory reclaimable only by reboot (the GLM-4.7-Flash class,
        2026-06-08).

        ``context_token_limit`` is the instance's stamped served window. A served
        engine that commits a fixed window at load (in-process ``llama_cpp`` and
        ``llama_server`` allocate the KV cache up front; ``vllm`` passes it as
        ``--max-model-len``), identified by ``shard_preallocates_kv_upfront``, must
        have the guard size the footprint to that window, not the fixed
        ``KV_CONTEXT_BUDGET_TOKENS``: with the memory-fit lift a stamped 32k window
        would otherwise pass an 8192-sized guard and then OOM / fail to load if live
        VRAM has dropped since placement (stale telemetry, a concurrently loaded
        instance). MLX grows KV lazily (no up-front window), so the budget floor is
        the correct estimate there, capped by a smaller enforced serving window.

        ``engine_need`` (single-pool) and ``engine_estimate`` (normalized
        multi-pool) carry what an engine package's own adapter said this exact
        load takes across physical memory pools (see
        ``_engine_package_stated_need``). The primary admission pool checks the
        larger of the engine's figure and the admitted footprint, any distinct
        secondary physical pool (such as host system RAM alongside discrete GPU
        VRAM) is checked against live local availability as well, and
        unified/shared-memory aliases are counted once rather than twice.
        """
        if shard.model_card.separation is not None:
            from skulk.shared.models.separation_runtime import resolve_demucs_policy

            try:
                policy = resolve_demucs_policy(
                    shard.model_card, shard.resolved_backend or ""
                )
            except ValueError:
                return "Native separation has no implemented explicit engine policy; replan this configuration"
            if shard.separation_policy != policy:
                return "Native separation policy differs from placement; refresh resources and replan this configuration"
        if shard.memory_settings is not None and shard.resolved_backend is not None:
            if package_engine_of(shard.resolved_backend) is not None:
                from skulk.engines.on_demand import (
                    engine_package_overhead_bytes_for_build,
                )
                from skulk.facts import known_node_facts

                # The same figure this node advertised for the stamped build
                # (which can be a pinned side-by-side generation whose overhead
                # differs from the active generation in facts). With no facts
                # gathered yet nothing vouches for the stamped figure, so the
                # comparison below refuses.
                facts = known_node_facts()
                overheads: dict[str, int] = {}
                if facts is not None:
                    resolved_overhead = engine_package_overhead_bytes_for_build(
                        shard.resolved_backend,
                        shard.resolved_engine_build,
                        fallback_overheads=facts.engine_package_overhead_bytes,
                        root=(
                            self._worker_engine_packages_root()
                            or (SKULK_ENGINES_DIR / "packages")
                        ),
                    )
                    if resolved_overhead is not None:
                        overheads = {shard.resolved_backend: resolved_overhead}
                actual = backend_engine_memory_settings(
                    shard.resolved_backend,
                    overheads,
                    os.environ,
                )
            else:
                actual = observe_engine_memory_settings(
                    os.environ,
                    engine=shard.resolved_backend.split("-", 1)[0]
                    if "TextGeneration" in shard.model_card.tasks
                    else "non_text",
                )
            if actual.configuration_error is not None:
                return f"Engine cache configuration is invalid: {actual.configuration_error}"
            if (reservation := shard.memory_settings.file_reservation) is not None:
                if (
                    sys.platform != "darwin"
                    or not shard.resolved_backend.endswith("-metal")
                    or shard.world_size != 1
                    or reservation.backend != shard.resolved_backend
                    or reservation.build != shard.resolved_engine_build
                    or reservation.profile.context != context_token_limit
                    or reservation.profile.options != shard.engine_options_digest
                ):
                    return (
                        "Disk-backed memory reservation changed. Replan this placement."
                    )
                if (loading or engine_estimate is not None) and (
                    engine_estimate is None
                    or not engine_estimate.fits_file_profile(reservation.profile)
                ):
                    return "Disk-backed estimate missing or outside signed bounds. Replan this placement."
                # The runner must independently reproduce the complete reservation
                # from the installed descriptor and verified files before conversion.
                actual = actual.model_copy(update={"file_reservation": reservation})
            if actual != shard.memory_settings:
                return "Engine/cache settings changed since placement; refresh node resources and retry this configuration"
        kv_context = shard_admission_context_tokens(shard, context_token_limit)
        footprint = estimate_shard_footprint(
            shard.model_card,
            self._shard_memory_fraction(shard),
            context_budget=kv_context,
            resolved_backend=shard.resolved_backend,
            llama_server_settings=shard.llama_server_settings,
            memory_settings=shard.memory_settings,
            cache_layer_count=shard.end_layer - shard.start_layer,
        )
        # On a discrete-GPU node the engine allocates from VRAM, not system RAM,
        # so size the guard against local usable VRAM or it would falsely refuse
        # the very placement the (VRAM-aware) master just admitted. None on
        # unified-memory (Apple) nodes, which keep the system-RAM path. A shard
        # the master resolved to a backend that does not offload (``-cpu``, a
        # bare tag) lives in system RAM even beside a discrete GPU, so it is
        # checked against RAM, the pool its stamped window was sized from.
        in_system_ram = (
            shard.resolved_backend is not None
            and not backend_offloads_to_vram(shard.resolved_backend)
        )
        vram = None if in_system_ram else _local_usable_vram()
        unified_gpu = _local_unified_memory_gpu() or (
            engine_estimate is not None and engine_estimate.unified_memory_aliased
        )
        primary_need: Memory | None = engine_need
        primary_was_stated = engine_need is not None
        secondary_host_need: Memory | None = None
        secondary_gpu_need: Memory | None = None
        if engine_estimate is not None:
            if unified_gpu:
                unified_bytes = max(
                    engine_estimate.host_bytes, engine_estimate.gpu_bytes
                )
                if unified_bytes > 0:
                    candidate = Memory.from_bytes(unified_bytes)
                    if primary_need is None or candidate > primary_need:
                        primary_need = candidate
                        primary_was_stated = (
                            primary_was_stated or engine_estimate.any_stated()
                        )
            elif vram is not None:
                if engine_estimate.gpu_bytes > 0:
                    candidate = Memory.from_bytes(engine_estimate.gpu_bytes)
                    if primary_need is None or candidate > primary_need:
                        primary_need = candidate
                        primary_was_stated = primary_was_stated or (
                            engine_estimate.stated_bytes_for_pool("gpu") is not None
                        )
                if engine_estimate.host_bytes > 0:
                    secondary_host_need = Memory.from_bytes(engine_estimate.host_bytes)
            else:
                if engine_estimate.host_bytes > 0:
                    candidate = Memory.from_bytes(engine_estimate.host_bytes)
                    if primary_need is None or candidate > primary_need:
                        primary_need = candidate
                        primary_was_stated = primary_was_stated or (
                            engine_estimate.stated_bytes_for_pool("host") is not None
                        )
                if engine_estimate.gpu_bytes > 0:
                    secondary_gpu_need = Memory.from_bytes(engine_estimate.gpu_bytes)
        if primary_need is not None and primary_need > footprint:
            # The master reserved the admitted figure, so its accounting for
            # this instance is short by the difference until the engine's
            # figure is carried to it. This node's live memory is checked
            # against what the engine says it takes.
            if primary_was_stated:
                logger.warning(
                    f"The engine package serving {shard.model_card.model_id} states "
                    f"~{primary_need.in_gb:.1f}GB for this load, above the "
                    f"~{footprint.in_gb:.1f}GB the launch was admitted on; checking "
                    "the engine's figure against this node's memory"
                )
            footprint = primary_need
        if vram is not None:
            usable = vram
            pool = f"{vram.in_gb:.1f}GB usable GPU VRAM"
            # On a unified-memory APU the combined pool keeps the VRAM carve-out
            # in its figure even as host RAM falls, but a fixed-window engine's
            # KV allocation takes host pages and its window was sized from host
            # RAM; check that window against host RAM as well, or the guard
            # could pass an allocation host memory no longer holds. A Vulkan
            # engine on an AMD APU is the exception: it fills the carve first,
            # which the combined pool already nets out, and a host-only check
            # refused a steward beside a video engine holding host RAM while
            # the carve sat empty.
            carve_resident = (
                vulkan_fills_carve_first(shard.resolved_backend)
                and _local_carve_first_gpu()
            )
            if (
                shard_preallocates_kv_upfront(shard)
                and _local_unified_memory_gpu()
                and not carve_resident
            ):
                local = MemoryUsage.from_local_gpu_wireable()
                # A GB10 has no Metal-style working-set limit; the master
                # admitted this window against total less the OS headroom
                # (``gb10_working_set_ceiling``), so the guard uses it too.
                ceiling = (
                    gb10_working_set_ceiling(local.ram_total)
                    if _local_gb10_shared_pool()
                    else gpu_working_set_ceiling(local.ram_total)
                )
                host = min(local.ram_available, ceiling)
                if footprint_exceeds_usable(footprint, host, _LOAD_FIT_TOLERANCE):
                    return (
                        f"Refusing to load a shard of {shard.model_card.model_id} on "
                        f"{self.node_id}: ~{footprint.in_gb:.1f}GB needed for its "
                        f"fixed context window but only ~{host.in_gb:.1f}GB of host "
                        "RAM is usable on this unified-memory node, beyond the "
                        f"{_LOAD_FIT_TOLERANCE:.0%} fit tolerance. Refusing before "
                        "load to avoid an OOM abort."
                    )
        else:
            local = MemoryUsage.from_local_gpu_wireable()
            native_cpu = (
                shard.model_card.separation is not None
                and shard.resolved_backend == "demucs-cpu"
            )
            usable = (
                local.ram_available
                if native_cpu
                else min(local.ram_available, gpu_working_set_ceiling(local.ram_total))
            )
            pool = (
                f"{local.ram_available.in_gb:.1f}GB available system RAM"
                if native_cpu
                else f"{local.ram_available.in_gb:.1f}GB GPU-wireable, capped at "
                "the GPU working-set ceiling"
            )
        # Refuse only on a shortfall beyond the tolerance (#383): the footprint
        # is already padded (overhead factor + KV reservation + floor), so a
        # marginal miss is within that pad and within live-vs-gossip jitter on a
        # placement the master already admitted. A gross shortfall still trips.
        if (
            shard.memory_settings is not None
            and shard.memory_settings.file_reservation is not None
            and footprint > usable
        ):
            return (
                "Disk-backed load exceeds current usable memory. Replan this placement."
            )
        if footprint_exceeds_usable(footprint, usable, _LOAD_FIT_TOLERANCE):
            return (
                f"Refusing to load a shard of {shard.model_card.model_id} on "
                f"{self.node_id}: ~{footprint.in_gb:.1f}GB needed but only "
                f"~{usable.in_gb:.1f}GB usable locally ({pool}), beyond the "
                f"{_LOAD_FIT_TOLERANCE:.0%} fit tolerance. Refusing before load "
                "to avoid an OOM abort that leaks GPU memory."
            )
        if secondary_host_need is not None:
            local_host = MemoryUsage.from_local_gpu_wireable()
            if footprint_exceeds_usable(
                secondary_host_need, local_host.ram_available, _LOAD_FIT_TOLERANCE
            ):
                return (
                    f"Refusing to load a shard of {shard.model_card.model_id} on "
                    f"{self.node_id}: ~{secondary_host_need.in_gb:.1f}GB of host "
                    "RAM needed alongside GPU VRAM, but only "
                    f"~{local_host.ram_available.in_gb:.1f}GB of system RAM is "
                    f"available locally, beyond the {_LOAD_FIT_TOLERANCE:.0%} fit "
                    "tolerance. Refusing before load to avoid an OOM abort."
                )
        if secondary_gpu_need is not None:
            live_vram = _local_usable_vram()
            if live_vram is None or footprint_exceeds_usable(
                secondary_gpu_need, live_vram, _LOAD_FIT_TOLERANCE
            ):
                available_vram = (
                    f"~{live_vram.in_gb:.1f}GB usable GPU VRAM"
                    if live_vram is not None
                    else "no usable discrete GPU VRAM"
                )
                return (
                    f"Refusing to load a shard of {shard.model_card.model_id} on "
                    f"{self.node_id}: ~{secondary_gpu_need.in_gb:.1f}GB of GPU "
                    f"VRAM needed alongside system RAM, but {available_vram} is "
                    f"available locally, beyond the {_LOAD_FIT_TOLERANCE:.0%} fit "
                    "tolerance. Refusing before load to avoid an OOM abort."
                )
        return None

    async def _engine_package_stated_need(
        self, instance: Instance, shard: ShardMetadata
    ) -> NormalizedEngineEstimate | None:
        """Ask an engine package what this exact load takes across memory pools.

        Called when a load is dispatched: the model's files are on the node
        and the engine is installed, so the adapter can read both. It is asked
        about the same model and settings the runner then states at load. The
        adapter runs off the event loop in a short session of its own that
        loads nothing.

        Returns ``None`` for a built-in engine or when the installed package or
        model directory cannot be resolved yet. Otherwise returns a
        ``NormalizedEngineEstimate`` preserving both host RAM and GPU VRAM pool
        requirements while deduplicating unified/shared-memory aliases so
        unified memory is counted once.
        """
        backend = shard.resolved_backend
        if backend is None or package_engine_of(backend) is None:
            return None
        import skulk.engines.estimate as estimate_module
        from skulk.engines.protocol import EstimateResponse
        from skulk.provisioning.engine_packages import EngineLane
        from skulk.worker.runner.bootstrap import installed_engine_package
        from skulk.worker.runner.engine_package.request import package_load_request

        unified_memory = _local_unified_memory_gpu()
        weight_bytes = max(
            0,
            int(
                shard.model_card.storage_size.in_bytes
                * self._shard_memory_fraction(shard)
            ),
        )

        def _backend_lane(tag: str) -> EngineLane:
            _, _, suffix = tag.rpartition("-")
            if suffix == "metal":
                return "metal"
            if suffix == "cuda":
                return "cuda"
            if suffix == "rocm":
                return "rocm"
            if suffix == "vulkan":
                return "vulkan"
            return "cpu"

        def ask() -> NormalizedEngineEstimate | None:
            try:
                installed = installed_engine_package(
                    backend, shard.resolved_engine_build
                )
                if installed is None:
                    return None
                from skulk.engines.descriptor import EnginePackageDescriptor

                descriptor_obj: object = getattr(installed, "descriptor", None)
                if isinstance(descriptor_obj, EnginePackageDescriptor):
                    model, settings = package_load_request(
                        shard,
                        instance.context_token_limit,
                        installed.claims.drafting,
                        descriptor=descriptor_obj,
                    )
                else:
                    model, settings = package_load_request(
                        shard, instance.context_token_limit, installed.claims.drafting
                    )
            except (RuntimeError, ValueError, OSError) as error:
                # The runner's own load reports a missing package or model.
                logger.warning(
                    f"No engine memory estimate for {shard.model_card.model_id}: "
                    f"{type(error).__name__}: {error}"
                )
                return None
            if (
                estimate_module.ask_engine_need
                is not estimate_module._DEFAULT_ASK_ENGINE_NEED  # pyright: ignore[reportPrivateUsage]
            ):
                legacy = estimate_module.ask_engine_need(
                    installed,
                    instance_id=str(instance.instance_id),
                    model=model,
                    settings=settings,
                )
                claims_lane = getattr(installed.claims, "lane", None)
                lane: EngineLane = (
                    claims_lane
                    if claims_lane in ("metal", "cuda", "rocm", "vulkan", "cpu")
                    else _backend_lane(backend)
                )
                claims_overhead = getattr(
                    installed.claims, "conservative_overhead_bytes", None
                )
                overhead = claims_overhead if isinstance(claims_overhead, int) else 0
                legacy_response = (
                    None
                    if legacy is None
                    else EstimateResponse(
                        sequence=1,
                        build_digest=installed.digest,
                        pool=legacy.pool,
                        load_bytes=legacy.bytes,
                        steady_bytes=legacy.bytes,
                    )
                )
                return estimate_module.normalize_engine_estimate(
                    legacy_response,
                    lane=lane,
                    weight_bytes=weight_bytes,
                    conservative_overhead_bytes=overhead,
                    unified_memory=unified_memory,
                )
            return estimate_module.ask_engine_estimate(
                installed,
                instance_id=str(instance.instance_id),
                model=model,
                settings=settings,
                weight_bytes=weight_bytes,
                unified_memory=unified_memory,
            )

        return await to_thread.run_sync(ask)

    async def _give_up_on_instance(
        self,
        instance_id: InstanceId,
        reason: str,
        *,
        error_code: InstanceFailureCode,
    ) -> None:
        """Tear down a repeatedly-failing instance instead of relaunching it.

        Sends ``FailInstance`` so the master records why the placement vanished
        before deleting it; each relaunch risks another leak-on-abort. The crash
        window is deliberately NOT cleared: the trip is
        edge-triggered, so leaving the failure history in place keeps the latch
        set and suppresses re-tripping (and duplicate ``FailInstance``) while
        the instance lingers in replicated state before the deletion lands.
        ``InstanceId``s are unique, so the stale entry can never collide with a
        future instance.
        """
        message = _instance_failure_message(reason)
        logger.error(f"Worker: giving up on instance {instance_id}: {message}")
        await self.command_sender.send(
            ForwarderCommand(
                origin=self._system_id,
                command=FailInstance(
                    instance_id=instance_id,
                    error_code=error_code,
                    error_message=message,
                ),
            )
        )

    async def _refuse_instance_placement(
        self,
        instance_id: InstanceId,
        reason: str,
        *,
        engine_refusal_code: str | None = None,
    ) -> None:
        """Ask the master to re-place this instance on a wider split (#290).

        With ``engine_refusal_code`` the refusal is an engine package's, not
        the memory guard's: the master then places the model again at the same
        width on another engine.

        Used instead of :meth:`_give_up_on_instance` when the give-up is driven
        by the *memory fit guard* rather than a runner crash or GPU wedge. The
        master admits placements on the gossiped (telemetry-plane) availability,
        which can sit just above the live GPU-wireable figure this node measures
        at load time; on a borderline split that gap makes the master admit a
        cycle this worker then refuses. Rather than letting the instance vanish,
        the master re-places the model one node wider (smaller per-node share),
        and only gives up for good once even a full-width split won't fit. The
        crash window is left set, exactly as in :meth:`_give_up_on_instance`, so
        the edge-triggered breaker does not re-send while the deletion that the
        re-placement performs propagates through replicated state.
        """
        logger.error(
            f"Worker: refusing instance {instance_id} for placement "
            f"(asking master to re-place "
            f"{'wider' if engine_refusal_code is None else 'on another engine'}): "
            f"{reason}"
        )
        await self.command_sender.send(
            ForwarderCommand(
                origin=self._system_id,
                command=RefuseInstancePlacement(
                    instance_id=instance_id,
                    node_id=self.node_id,
                    reason=reason,
                    engine_refusal_code=engine_refusal_code,
                ),
            )
        )

    def _local_capabilities_provider(self) -> frozenset[str]:
        """Snapshot the capabilities extensions have advertised on this node.

        The outbound set lives on the shared :class:`TelemetryView` so the
        API-side extension surface can mutate it (``advertise_capability``) and
        this worker's info gatherer can read it, without threading a new channel
        through :class:`Node` construction. Returns an immutable frozenset so the
        gatherer cannot mutate the live set, and an empty set when no view is
        wired (``--no-worker`` builds have no gatherer; a bare worker with no
        view simply advertises nothing).

        Returns:
            The capability tags currently advertised by this node.
        """
        if self._telemetry_view is None:
            return frozenset()
        return frozenset(self._telemetry_view.local_advertised_capabilities)

    def _local_pairing_gateway_provider(self) -> bool:
        """Return whether this node holds the cluster's phone-pairing relay route.

        The API sets the flag on the shared :class:`TelemetryView`; a worker
        without a view (no API on this node) is never the pairing gateway.
        """
        if self._telemetry_view is None:
            return False
        return self._telemetry_view.local_pairing_gateway_active

    def _local_capability_nodes_provider(self) -> tuple[CapabilityNodeSummary, ...]:
        """Snapshot the capability-node summaries published on this node.

        Same shape as :meth:`_local_capabilities_provider`: the API-side
        extension surface writes summaries onto the shared view, and the
        gatherer gossips this immutable snapshot. Order is publication order,
        which keeps consecutive snapshots comparable for change detection.

        Returns:
            The summaries this node currently publishes, oldest first.
        """
        if self._telemetry_view is None:
            return ()
        return tuple(self._telemetry_view.local_capability_nodes.values())

    async def run(self) -> None:
        """Run startup and worker tasks until cancellation, then join owned cleanup.

        A shutdown requested before this coroutine starts prevents startup work.
        Off-loop startup effects and native owners drain before shutdown returns.
        """
        try:
            with anyio.CancelScope() as run_scope:
                self._run_scope = run_scope
                if self._shutdown_requested:
                    run_scope.cancel()
                await checkpoint()
                await self._run_tasks()
        finally:
            self._run_scope = None
            # Election replacement can cancel startup before the ingress tasks
            # enter their receiver contexts. Retire those subscriptions even in
            # that case: an idle rendezvous receiver otherwise blocks the live
            # API/worker sharing its topic, including original-audio requests.
            for receiver in (
                self.event_receiver,
                self._connection_message_receiver,
                self._realtime_audio_receiver,
                self._realtime_audio_packet_receiver,
                self._speech_media_packet_receiver,
                self._vision_media_packet_receiver,
                self._output_media_packet_receiver,
            ):
                if receiver is not None:
                    receiver.close()
            # Actual shutdown code - waits for all tasks to complete before executing.
            logger.info("Stopping Worker")
            try:
                with anyio.CancelScope(shield=True):
                    # The task group has joined receiver/transfer file effects.
                    # Do not delete originals merely because parent shutdown
                    # finished: a native descendant may still hold its fence.
                    if self._separation_sources is not None:
                        await separation_file_effect(self._separation_sources.detach)
                    await self._native_music_media.detach()
                    try:
                        await self._ace_step_preparation.close()
                    finally:
                        await self._demucs_preparation.close()
            finally:
                self.event_sender.close()
                self.command_sender.close()
                self.download_command_sender.close()
                for runner in self.runners.values():
                    runner.shutdown()
                self._stopped.set()

    async def _run_tasks(self) -> None:
        """Prepare runtime resources and start the worker's supervised task group."""
        logger.info("Starting Worker")
        self._reconcile_staging_on_startup()
        # A vLLM engine core orphaned by an abrupt previous shutdown holds
        # its GPU allocation invisibly and blocks placement admission until
        # someone kills it (#653); reap exactly that shape before this
        # incarnation starts advertising capacity. No-op off Linux.
        sweep_orphaned_vllm_engines()
        # Same shape for the video engine: a ComfyUI server whose runner died
        # keeps the diffusion weights resident on the GPU.
        sweep_orphaned_comfy_servers()
        # Clean leftover partial staging directories and repair any interrupted
        # active/previous generation pointers before advertising node capacity.
        from skulk.facts import (
            current_backend_derivation,
            known_node_facts,
            refresh_node_facts,
        )
        from skulk.provisioning.engine_install import (
            reconcile_engine_installations,
        )

        repaired_engine_lanes = await to_thread.run_sync(reconcile_engine_installations)
        if repaired_engine_lanes > 0 and known_node_facts() is not None:
            await to_thread.run_sync(refresh_node_facts)

        self._on_demand_backends = (
            await to_thread.run_sync(current_backend_derivation)
        ).on_demand_backends
        await checkpoint_if_cancelled()

        info_send, info_recv = channel[GatheredInfo]()
        from skulk.shared.profile_readers import enabled_version

        info_gatherer: InfoGatherer = InfoGatherer(
            info_send,
            node_resources_poll_interval=15 if enabled_version() else 60,
            static_info_poll_interval=30 if enabled_version() else 60,
            api_available=self._api_available,
            data_transport=self._data_transport,
            node_resources_provider=self._gather_node_resources,
            # Fabric-citizenship: the gatherer publishes whatever the API-side
            # extension surface has advertised on the shared TelemetryView. The
            # provider snapshots the outbound set each poll (empty -> nothing
            # published), so a plugin advertising a capability rides the same
            # telemetry emit path as native node readings.
            capabilities_provider=self._local_capabilities_provider,
            capability_nodes_provider=self._local_capability_nodes_provider,
            # The API sets this on the shared view when this node holds the
            # phone-pairing relay route.
            pairing_gateway_provider=self._local_pairing_gateway_provider,
            zenoh_peer_sampler=self._zenoh_peer_sampler,
        )

        # Reference files and unacknowledged containers from a previous
        # process have no tracking record; nothing can ever release them.
        _purge_stale_video_directories()
        await _provision_test_video_engine()
        await checkpoint_if_cancelled()
        async with self._tg as tg:
            tg.start_soon(info_gatherer.run)
            tg.start_soon(self._forward_info, info_recv)
            tg.start_soon(self._restore_cached_native_runtimes)
            tg.start_soon(self._keep_engine_package_list_fresh)
            tg.start_soon(self.plan_step)
            tg.start_soon(self._event_applier)
            tg.start_soon(self._poll_connection_updates)
            if self._connection_message_receiver is not None:
                tg.start_soon(self._session_edge_ingress)
            if self._realtime_audio_receiver is not None:
                tg.start_soon(self._realtime_audio_ingress)
            if self._realtime_audio_packet_receiver is not None:
                tg.start_soon(self._realtime_audio_packet_ingress)
            if self._speech_media_packet_receiver is not None:
                tg.start_soon(self._speech_media_packet_ingress)
                tg.start_soon(self._speech_media_janitor)
            if self._vision_media_packet_receiver is not None:
                tg.start_soon(self._vision_media_packet_ingress)
                tg.start_soon(self._vision_media_janitor)
                tg.start_soon(self._reference_media_janitor)
                tg.start_soon(self._separation_janitor)
                tg.start_soon(self._native_music_janitor)
            if self._output_media_packet_receiver is not None:
                tg.start_soon(self._output_media_packet_ingress)
                tg.start_soon(self._output_media_janitor)
            if (
                self._realtime_audio_receiver is not None
                or self._realtime_audio_packet_receiver is not None
            ):
                tg.start_soon(self._realtime_audio_janitor)

    async def _realtime_audio_ingress(self) -> None:
        """Route bounded non-event PCM frames to the selected local runner."""

        assert self._realtime_audio_receiver is not None
        with self._realtime_audio_receiver as frames:
            async for frame in frames:
                await self._route_realtime_audio_frame(frame)

    async def _realtime_audio_packet_ingress(self) -> None:
        """Consume node-addressed remote PCM packets without event persistence."""

        assert self._realtime_audio_packet_receiver is not None
        with self._realtime_audio_packet_receiver as packets:
            async for packet in packets:
                if (
                    packet.target_node != self.node_id
                    or packet.kind == "transport_failed"
                ):
                    continue
                await self._route_realtime_audio_frame(packet.to_input_frame())

    async def _speech_media_packet_ingress(self) -> None:
        """Collect bounded node-addressed speech input outside State."""

        assert self._speech_media_packet_receiver is not None
        with self._speech_media_packet_receiver as packets:
            async for packet in packets:
                if (
                    packet.target_node != self.node_id
                    or packet.kind == "transport_failed"
                ):
                    continue
                command_id = packet.command_id
                if packet.kind in ("cancelled",):
                    self._clear_speech_media(command_id)
                    continue
                existing = self._speech_media_completed.get(command_id) or next(
                    iter(self._speech_media_chunks.get(command_id, {}).values()),
                    None,
                )
                if existing is not None and existing.purpose != packet.purpose:
                    await self._reject_speech_media(command_id)
                    continue
                if packet.kind == "completed":
                    if (
                        packet.sequence <= 0
                        or packet.sequence > _SPEECH_MEDIA_PENDING_FRAMES
                    ):
                        await self._reject_speech_media(command_id)
                        continue
                    self._speech_media_pending_since.setdefault(
                        command_id, time.monotonic()
                    )
                    self._speech_media_completed[command_id] = packet
                    self._refresh_speech_media_ready(command_id)
                    continue
                chunks = self._speech_media_chunks.setdefault(command_id, {})
                pending_bytes = self._speech_media_pending_bytes.get(command_id, 0)
                if packet.sequence in chunks:
                    continue
                if (
                    packet.sequence >= _SPEECH_MEDIA_PENDING_FRAMES
                    or len(chunks) >= _SPEECH_MEDIA_PENDING_FRAMES
                    or pending_bytes + len(packet.data) > _SPEECH_MEDIA_PENDING_BYTES
                ):
                    await self._reject_speech_media(command_id)
                    continue
                self._speech_media_pending_since.setdefault(
                    command_id, time.monotonic()
                )
                chunks[packet.sequence] = packet
                self._speech_media_pending_bytes[command_id] = pending_bytes + len(
                    packet.data
                )
                self._refresh_speech_media_ready(command_id)

    def _refresh_speech_media_ready(self, command_id: CommandId) -> None:
        """Mark a speech stream ready only after every declared chunk arrives."""

        completed = self._speech_media_completed.get(command_id)
        chunks = self._speech_media_chunks.get(command_id, {})
        if (
            completed is not None
            and len(chunks) == completed.sequence
            and set(chunks) == set(range(completed.sequence))
        ):
            self._speech_media_ready.add(command_id)
            self._speech_media_pending_since.pop(command_id, None)
        else:
            self._speech_media_ready.discard(command_id)

    async def _reject_speech_media(self, command_id: CommandId) -> None:
        """Drop an invalid media stream and cancel its owning command."""

        self._clear_speech_media(command_id)
        await self.command_sender.send(
            ForwarderCommand(
                origin=self._system_id,
                command=TaskCancelled(cancelled_command_id=command_id),
            )
        )

    async def _vision_media_packet_ingress(self) -> None:
        """Collect ordered node-addressed image input outside replicated State."""

        assert self._vision_media_packet_receiver is not None
        with self._vision_media_packet_receiver as packets:
            async for packet in packets:
                # Native originals have their own authoritative task handshake;
                # never reinterpret their raw WAV bytes as image/reference input.
                if packet.payload == "separation_source":
                    receiver: SeparationInputReceiver | None = getattr(
                        self, "_separation_inputs", None
                    )
                    if receiver is not None:
                        await receiver.receive(packet)
                    continue
                if packet.payload == "music_edit_source":
                    await self._native_music_media.receive_input(packet)
                    continue
                if packet.target_node != self.node_id or packet.kind in (
                    "accepted",
                    "transport_failed",
                ):
                    continue
                command_id = packet.command_id
                if packet.kind == "cancelled":
                    source_packet = (
                        self._vision_media_opened.get(command_id)
                        or self._vision_media_verified.get(command_id)
                        or self._vision_media_completed.get(command_id)
                        or next(
                            iter(
                                self._vision_media_chunks.get(command_id, {}).values()
                            ),
                            None,
                        )
                    )
                    task = next(
                        (
                            candidate
                            for candidate in self.state.tasks.values()
                            if isinstance(
                                candidate, (TextGeneration, ImageEdits, VideoGeneration)
                            )
                            and candidate.command_id == command_id
                        ),
                        None,
                    )
                    expected_source = (
                        source_packet.source_node
                        if source_packet is not None
                        else task.owner_node
                        if task is not None
                        else None
                    )
                    if (
                        expected_source is not None
                        and expected_source != packet.source_node
                    ):
                        logger.warning(
                            "Ignoring vision media cancellation from a source that "
                            f"does not own command {command_id}"
                        )
                        continue
                    self._clear_vision_media(command_id)
                    continue
                if (
                    command_id in self._vision_media_verified
                    or command_id in self._vision_media_accepted
                ):
                    # The complete verified payload is immutable; late duplicate
                    # network frames cannot reopen or replace it.
                    continue
                if packet.kind == "opened":
                    existing_open = self._vision_media_opened.get(command_id)
                    if existing_open is not None:
                        if existing_open != packet:
                            await self._reject_vision_media(
                                packet,
                                "Vision media open metadata changed in flight",
                            )
                        continue
                    if (
                        packet.total_chunks is None
                        or packet.total_chunks > _media_frame_limit(packet)
                        or packet.image_count is None
                        or packet.image_count > packet.total_chunks
                    ):
                        await self._reject_vision_media(
                            packet, "Vision media open exceeds declared bounds"
                        )
                        continue
                    buffered_completion = self._vision_media_completed.get(command_id)
                    buffered_chunks = self._vision_media_chunks.get(command_id, {})
                    buffered_packets = [
                        *buffered_chunks.values(),
                        *(
                            [buffered_completion]
                            if buffered_completion is not None
                            else []
                        ),
                    ]
                    if any(
                        buffered.source_node != packet.source_node
                        or buffered.model != packet.model
                        or buffered.total_chunks != packet.total_chunks
                        for buffered in buffered_packets
                    ) or (
                        buffered_completion is not None
                        and buffered_completion.image_count != packet.image_count
                    ):
                        await self._reject_vision_media(
                            packet,
                            "Vision media open does not match buffered stream metadata",
                        )
                        continue
                    if command_id not in self._vision_media_pending_since:
                        if len(self._vision_media_pending_since) >= (
                            _VISION_MEDIA_PENDING_STREAMS
                        ):
                            await self._reject_vision_media(
                                packet,
                                "Vision media ingress rejected the stream because "
                                "worker capacity is exhausted",
                            )
                            continue
                        self._vision_media_pending_since[command_id] = time.monotonic()
                    self._vision_media_opened[command_id] = packet
                    await self._finalize_vision_media(command_id)
                    continue

                opened = self._vision_media_opened.get(command_id)
                if (
                    packet.total_chunks is None
                    or packet.total_chunks > _media_frame_limit(packet)
                    or (
                        packet.kind == "completed"
                        and (
                            packet.image_count is None
                            or packet.image_count > packet.total_chunks
                        )
                    )
                ):
                    await self._reject_vision_media(
                        packet, "Vision media frame exceeds declared bounds"
                    )
                    continue
                if command_id not in self._vision_media_pending_since:
                    if len(self._vision_media_pending_since) >= (
                        _VISION_MEDIA_PENDING_STREAMS
                    ):
                        await self._reject_vision_media(
                            packet,
                            "Vision media ingress rejected the stream because worker "
                            "capacity is exhausted",
                        )
                        continue
                    self._vision_media_pending_since[command_id] = time.monotonic()
                existing_completion = self._vision_media_completed.get(command_id)
                existing_chunks = self._vision_media_chunks.get(command_id, {})
                reference = (
                    opened
                    or existing_completion
                    or next(iter(existing_chunks.values()), None)
                )
                if reference is not None and (
                    packet.source_node != reference.source_node
                    or packet.model != reference.model
                    or packet.total_chunks != reference.total_chunks
                ):
                    await self._reject_vision_media(
                        packet, "Vision media frame metadata changed in flight"
                    )
                    continue
                if packet.kind == "completed":
                    if opened is not None and packet.image_count != opened.image_count:
                        await self._reject_vision_media(
                            packet, "Vision media completion does not match its open"
                        )
                        continue
                    if (
                        existing_completion is not None
                        and existing_completion != packet
                    ):
                        await self._reject_vision_media(
                            packet, "Vision media completion metadata changed in flight"
                        )
                        continue
                    self._vision_media_completed[command_id] = packet
                    await self._finalize_vision_media(command_id)
                    continue

                chunks = self._vision_media_chunks.setdefault(
                    command_id, existing_chunks
                )
                existing = chunks.get(packet.sequence)
                if existing is not None:
                    if existing != packet:
                        await self._reject_vision_media(
                            packet,
                            "Vision media sequence was reused with different data",
                        )
                    continue
                pending_bytes = self._vision_media_pending_bytes.get(command_id, 0)
                packet_bytes = len(packet.data)
                if (
                    len(chunks) >= _media_frame_limit(packet)
                    or pending_bytes + packet_bytes > _media_byte_limit(packet)
                    or self._vision_media_pending_total_bytes + packet_bytes
                    > _VISION_MEDIA_PENDING_TOTAL_BYTES
                ):
                    await self._reject_vision_media(
                        packet, "Vision media ingress exceeded its bounded capacity"
                    )
                    continue
                chunks[packet.sequence] = packet
                self._vision_media_pending_bytes[command_id] = (
                    pending_bytes + packet_bytes
                )
                self._vision_media_pending_total_bytes += packet_bytes
                await self._finalize_vision_media(command_id)

    async def _finalize_vision_media(self, command_id: CommandId) -> None:
        """Expose a stream to planning only after count and hash verification."""

        completed = self._vision_media_completed.get(command_id)
        opened = self._vision_media_opened.get(command_id)
        if completed is None or opened is None or completed.total_chunks is None:
            return
        chunks = self._vision_media_chunks.get(command_id, {})
        if len(chunks) < completed.total_chunks:
            return
        if set(chunks) != set(range(1, completed.total_chunks + 1)):
            await self._reject_vision_media(
                completed, "Vision media stream has missing or out-of-range sequences"
            )
            return
        ordered = [chunks[index] for index in range(1, completed.total_chunks + 1)]
        if any(
            packet.source_node != opened.source_node
            or packet.model != opened.model
            or packet.total_chunks != opened.total_chunks
            for packet in ordered
        ):
            await self._reject_vision_media(
                completed, "Vision media completion does not match its chunks"
            )
            return
        # Hash the frames in place: a joined copy of a 256 MiB reference
        # stream is a second full-size allocation on a worker whose memory
        # belongs to the model it hosts.
        digest = hashlib.sha256()
        for packet in ordered:
            digest.update(packet.data)
        if digest.hexdigest() != completed.sha256:
            await self._reject_vision_media(
                completed, "Vision media failed SHA-256 integrity verification"
            )
            return
        if completed.payload == "reference_media":
            if any(packet.payload != "reference_media" for packet in ordered):
                await self._reject_vision_media(
                    completed, "Reference media stream mixes payload encodings"
                )
                return
            # One join per slot is the only copy made during assembly, so a
            # stream peaks at twice its size (frames plus assembled slots)
            # rather than four times; the frames are released on return.
            slot_frames: dict[int, list[bytes]] = {}
            for packet in ordered:
                slot_frames.setdefault(packet.image_index or 0, []).append(packet.data)
            self._reference_media_verified[command_id] = {
                slot: b"".join(frames) for slot, frames in slot_frames.items()
            }
            self._vision_media_verified[command_id] = completed
            self._vision_media_completed_streams += 1
            self._clear_pending_vision_media(
                command_id,
                release_bytes=False,
                clear_age=False,
            )
            await self._acknowledge_vision_media_if_admitted(command_id)
            return
        try:
            verified_chunks = {
                packet.sequence - 1: InputImageChunk(
                    model=packet.model,
                    command_id=packet.command_id,
                    data=packet.data.decode("ascii"),
                    chunk_index=packet.sequence - 1,
                    total_chunks=completed.total_chunks,
                    image_index=packet.image_index or 0,
                )
                for packet in ordered
            }
        except UnicodeDecodeError:
            await self._reject_vision_media(
                completed, "Vision media input is not ASCII base64 data"
            )
            return
        self._vision_media_verified_chunks[command_id] = verified_chunks
        self._vision_media_verified[command_id] = completed
        self._vision_media_completed_streams += 1
        self._clear_pending_vision_media(
            command_id,
            release_bytes=False,
            clear_age=False,
        )
        await self._acknowledge_vision_media_if_admitted(command_id)

    async def _acknowledge_vision_media_if_admitted(
        self, command_id: CommandId
    ) -> None:
        """Acknowledge verified bytes only after matching authoritative task input."""

        if (
            command_id in self._vision_media_accepted
            or command_id in self._vision_media_ack_inflight
        ):
            return
        completed = self._vision_media_verified.get(command_id)
        if completed is None:
            return
        task = next(
            (
                candidate
                for candidate in self.state.tasks.values()
                if isinstance(candidate, (TextGeneration, ImageEdits, VideoGeneration))
                and candidate.command_id == command_id
            ),
            None,
        )
        if task is None:
            return
        if isinstance(task, VideoGeneration):
            await self._acknowledge_reference_media(command_id, task, completed)
            return
        chunks = self._vision_media_verified_chunks.get(command_id, {})
        image_indexes = {chunk.image_index for chunk in chunks.values()}
        if isinstance(task, ImageEdits):
            matches_task = (
                completed.model == ModelId(task.task_params.model)
                and task.owner_node is not None
                and completed.source_node == task.owner_node
                and completed.total_chunks == task.task_params.total_input_chunks
                and completed.image_count == task.task_params.input_image_count
                and image_indexes == set(range(task.task_params.input_image_count))
            )
        else:
            cached_image_indexes = set(task.task_params.image_hashes)
            all_image_indexes = set(
                range(task.task_params.image_count + len(cached_image_indexes))
            )
            matches_task = (
                completed.model == task.task_params.model
                and task.owner_node is not None
                and completed.source_node == task.owner_node
                and completed.total_chunks == task.task_params.total_input_chunks
                and completed.image_count is not None
                and completed.image_count == task.task_params.image_count
                and len(image_indexes) == completed.image_count
                and image_indexes.isdisjoint(cached_image_indexes)
                and image_indexes | cached_image_indexes == all_image_indexes
            )
        if not matches_task:
            await self._reject_vision_media(
                completed,
                "Verified vision input does not match the authoritative task",
            )
            return
        sender = self._vision_media_packet_sender
        if sender is None:
            await self._reject_vision_media(
                completed, "Vision media acknowledgement transport is unavailable"
            )
            return
        self._vision_media_ack_inflight.add(command_id)
        try:
            try:
                with anyio.move_on_after(
                    _VISION_MEDIA_ACK_SEND_TIMEOUT_SECONDS, shield=True
                ) as acknowledgement_scope:
                    await sender.send(completed.accepted())
            except (BrokenResourceError, ClosedResourceError):
                return
            if (
                not acknowledgement_scope.cancel_called
                and command_id in self._vision_media_verified
            ):
                verified_chunks = self._vision_media_verified_chunks.get(command_id)
                if verified_chunks is None:
                    return
                self.input_chunk_buffer[command_id] = verified_chunks
                self.input_chunk_counts[command_id] = len(verified_chunks)
                self._vision_media_accepted.add(command_id)
                self._vision_media_pending_since.pop(command_id, None)
        finally:
            self._vision_media_ack_inflight.discard(command_id)

    async def _acknowledge_reference_media(
        self,
        command_id: CommandId,
        task: VideoGeneration,
        completed: VisionMediaPacket,
    ) -> None:
        """Verify every attachment slot against the task, then expose files.

        The authoritative task carries each attachment's slot, size, and digest.
        Bytes reach a runner only after all of them match, and only through
        task-local files the worker owns and deletes at task end.
        """

        slots = self._reference_media_verified.get(command_id)
        params = task.task_params
        expected = {spec.slot: spec for spec in params.references}
        matches_task = (
            slots is not None
            and completed.payload == "reference_media"
            and completed.model == ModelId(params.model)
            and task.owner_node is not None
            and completed.source_node == task.owner_node
            and completed.total_chunks == params.total_input_chunks
            and completed.image_count == len(expected)
            and set(slots) == set(expected)
            and all(
                len(slots[slot]) == spec.size_bytes
                and hashlib.sha256(slots[slot]).hexdigest() == spec.sha256
                for slot, spec in expected.items()
            )
        )
        if not matches_task or slots is None:
            await self._reject_vision_media(
                completed,
                "Verified reference media does not match the authoritative task",
            )
            return
        sender = self._vision_media_packet_sender
        if sender is None:
            await self._reject_vision_media(
                completed, "Vision media acknowledgement transport is unavailable"
            )
            return
        self._vision_media_ack_inflight.add(command_id)
        try:
            # Persist first: the acknowledgement releases the API's only staged
            # copy, so the bytes must already be durable on this node.
            directory = SKULK_VIDEO_INPUT_DIR / str(command_id)
            try:
                await to_thread.run_sync(
                    _write_reference_media, directory, expected, slots
                )
            except OSError as error:
                await self._reject_vision_media(
                    completed, f"Reference media could not be written locally: {error}"
                )
                return
            try:
                with anyio.move_on_after(
                    _VISION_MEDIA_ACK_SEND_TIMEOUT_SECONDS, shield=True
                ) as acknowledgement_scope:
                    await sender.send(completed.accepted())
            except (BrokenResourceError, ClosedResourceError):
                shutil.rmtree(directory, ignore_errors=True)
                return
            if (
                acknowledgement_scope.cancel_called
                or command_id not in self._reference_media_verified
            ):
                shutil.rmtree(directory, ignore_errors=True)
                return
            # The bytes now live on disk; drop the in-memory copy and release
            # the ingress accounting the same way image input does.
            self._reference_media_verified.pop(command_id, None)
            released = self._vision_media_pending_bytes.pop(command_id, 0)
            self._vision_media_pending_total_bytes = max(
                0, self._vision_media_pending_total_bytes - released
            )
            self._reference_media_ready.add(command_id)
            self._vision_media_accepted.add(command_id)
            self._vision_media_pending_since.pop(command_id, None)
        finally:
            self._vision_media_ack_inflight.discard(command_id)

    async def _reject_vision_media(
        self, packet: VisionMediaPacket, message: str
    ) -> None:
        """Reject one malformed stream and report a typed source-side failure."""

        command_id = packet.command_id
        self._vision_media_rejected_streams += 1
        self._clear_vision_media(command_id)
        if (
            command_id not in self._vision_media_failures
            and len(self._vision_media_failures) >= _VISION_MEDIA_PENDING_STREAMS
        ):
            oldest_failure = min(
                self._vision_media_failure_since,
                key=self._vision_media_failure_since.__getitem__,
            )
            self._vision_media_failures.pop(oldest_failure, None)
            self._vision_media_failure_since.pop(oldest_failure, None)
        self._vision_media_failures[command_id] = message
        self._vision_media_failure_since[command_id] = time.monotonic()
        sender = self._vision_media_packet_sender
        if sender is not None:
            with suppress(BrokenResourceError, ClosedResourceError):
                with anyio.move_on_after(2, shield=True):
                    await sender.send(packet.transport_failure(message))
        task = next(
            (
                task
                for task in self.state.tasks.values()
                if isinstance(task, (TextGeneration, ImageEdits, VideoGeneration))
                and task.command_id == command_id
            ),
            None,
        )
        if task is not None:
            pending_failure = self._vision_media_failures.pop(command_id, None)
            self._vision_media_failure_since.pop(command_id, None)
            if pending_failure is not None:
                await self.event_sender.send(
                    TaskFailed(
                        task_id=task.task_id,
                        error_type="invalid_vision_media",
                        error_message=pending_failure,
                    )
                )

    def _clear_pending_vision_media(
        self,
        command_id: CommandId,
        *,
        release_bytes: bool = True,
        clear_age: bool = True,
    ) -> None:
        """Delete unverified packet storage while preserving assembled input."""

        self._vision_media_opened.pop(command_id, None)
        self._vision_media_chunks.pop(command_id, None)
        self._vision_media_completed.pop(command_id, None)
        if release_bytes:
            released = self._vision_media_pending_bytes.pop(command_id, 0)
            self._vision_media_pending_total_bytes = max(
                0, self._vision_media_pending_total_bytes - released
            )
        if clear_age:
            self._vision_media_pending_since.pop(command_id, None)

    def _clear_vision_media(self, command_id: CommandId) -> None:
        """Delete all request-scoped vision input retained for one command."""

        self._clear_pending_vision_media(command_id)
        self._vision_media_verified.pop(command_id, None)
        self._vision_media_verified_chunks.pop(command_id, None)
        self._vision_media_accepted.discard(command_id)
        self._vision_media_failures.pop(command_id, None)
        self._vision_media_failure_since.pop(command_id, None)
        self.input_chunk_buffer.pop(command_id, None)
        self.input_chunk_counts.pop(command_id, None)
        self._reference_media_verified.pop(command_id, None)
        if command_id in self._reference_media_ready:
            self._reference_media_ready.discard(command_id)
            shutil.rmtree(SKULK_VIDEO_INPUT_DIR / str(command_id), ignore_errors=True)

    async def _fail_separation(self, task: AudioSeparation, message: str) -> None:
        """Report a path-free task failure without affecting other model instances."""
        await self.event_sender.send(
            TaskFailed(
                task_id=task.task_id,
                error_type="separation_failed",
                error_message=message,
            )
        )

    def _separation_reader_key(self, task: AudioSeparation) -> str:
        """Resolve the captured authoritative reader, never packet-supplied paths."""
        captured = self._separation_readers.get(task.command_id)
        if captured is None:
            raise ValueError("separation source has no admitted reader")
        return captured[1].name

    def _open_separation_sources(self) -> None:
        # Called as an owned joined file effect. Retain the constructed owner on
        # this Worker even if its awaiting coroutine is cancelled immediately.
        if self._separation_sources is None:
            custody = SeparationSourceCustody(
                SKULK_SEPARATION_INPUT_DIR,
                SKULK_SEPARATION_OUTPUT_DIR,
                self._separation_reader_key,
            )
            self._separation_sources = SeparationSourceStore(
                SKULK_SEPARATION_INPUT_DIR, custody=custody
            )

    async def _begin_separation_input(self, command: CommandId) -> None:
        """Attach source custody only after authoritative complete local placement."""
        task = local_separation_input_task(self.state, self.node_id, command)
        if task is None or task.task_status != TaskStatus.Pending:
            return
        if (
            self._vision_media_packet_sender is None
            or self._output_media_packet_sender is None
        ):
            await self._fail_separation(
                task, "Separation requires addressed input and output media transport."
            )
            return
        try:
            async with self._separation_init_lock:
                if self._separation_inputs is None:
                    await separation_file_effect(self._open_separation_sources)
                    assert self._separation_sources is not None
                    self._separation_inputs = SeparationInputReceiver(
                        self.node_id,
                        lambda: self.state,
                        self._separation_sources,
                        self._vision_media_packet_sender.send,
                        self._fail_separation,
                    )
            receiver = self._separation_inputs
            if any(owned.command_id == command for owned in receiver.tracked_tasks()):
                return
            instance = self.state.instances.get(task.instance_id)
            if (
                instance is None
                or local_separation_input_task(self.state, self.node_id, command)
                != task
            ):
                return
            runner_id = instance.shard_assignments.node_to_runner[self.node_id]
            self._separation_readers[command] = (
                runner_id,
                SKULK_SEPARATION_OUTPUT_DIR
                / separation_reader_key(task.instance_id, runner_id),
            )
            try:
                await receiver.begin(command)
            finally:
                if not any(
                    owned.command_id == command for owned in receiver.tracked_tasks()
                ):
                    self._separation_readers.pop(command, None)
        except (OSError, ValueError) as error:
            logger.opt(exception=error).warning("Separation source admission failed")
            await self._fail_separation(
                task,
                "Separation source storage is unavailable or still held by a prior reader; inspect diagnostics and retry.",
            )

    async def _send_separation_output_packet(self, packet: OutputMediaPacket) -> None:
        """Use the existing node-addressed binary output plane."""
        sender = self._output_media_packet_sender
        if sender is None:
            raise ClosedResourceError
        await sender.send(packet)

    def _schedule_separation_output_transfer(
        self,
        command: CommandId,
        owner: NodeId | None,
        chunk: SeparationChunk,
    ) -> None:
        """Bind a native completion to its admitted source and private reader root."""
        receiver = self._separation_inputs
        task = (
            next(
                (
                    task
                    for task in receiver.tracked_tasks()
                    if task.command_id == command
                ),
                None,
            )
            if receiver is not None
            else None
        )
        reader = self._separation_readers.get(command)
        if (
            task is None
            or reader is None
            or chunk.output is None
            or owner != task.owner_node
            or chunk.model != task.task_params.model
        ):
            logger.error("Separation completion has no matching admitted source owner")
            return
        if self._separation_outputs.register(task, reader[1], chunk.output):
            # A verified native completion proves this command finished reading,
            # even if restoring the model for the next request subsequently fails.
            self._separation_rendered.add(command)
            self._tg.start_soon(self._separation_outputs.deliver, command)

    def _separation_reader_drained(self, task: AudioSeparation) -> bool:
        captured = self._separation_readers.get(task.command_id)
        if captured is None:
            return False
        runner_id, root = captured
        supervisor = self.runners.get(runner_id)
        if supervisor is not None:
            if (
                task.task_id in supervisor.in_progress
                or task.task_id in supervisor.pending
            ):
                return False
            if isinstance(supervisor.status, RunnerReady):
                return True
        # A dead parent/PID alone is insufficient. The inherited kernel fence
        # remains busy while any native descendant still owns source reads.
        try:
            owner = RuntimeLock(root, name="attachment.lock")
        except BlockingIOError:
            return False
        owner.close()
        return True

    async def _reconcile_separation_media(self) -> None:
        receiver = self._separation_inputs
        if receiver is None:
            return
        await receiver.tick()
        await self._separation_outputs.tick()
        for task in receiver.tracked_tasks():
            live = self.state.tasks.get(task.task_id)
            terminal = live is None or live.task_status not in (
                TaskStatus.Pending,
                TaskStatus.Running,
            )
            if (
                terminal
                and live is not None
                and live.task_status != TaskStatus.Complete
            ):
                self._separation_outputs.cancel(task.command_id)
            if not terminal or self._separation_outputs.pending(task.command_id):
                continue
            drained = (
                task.command_id in self._separation_rendered
                or await separation_file_effect(
                    lambda task=task: self._separation_reader_drained(task)
                )
            )
            if drained:
                await receiver.release_after_drain(task.command_id)
                self._separation_readers.pop(task.command_id, None)
                self._separation_rendered.discard(task.command_id)
        if self._separation_sources is not None:
            await separation_file_effect(self._separation_sources.recover_stale)

    async def _separation_janitor(self) -> None:
        """Expire source transfers and release only drained, settled native copies."""
        while True:
            await anyio.sleep(0.5)
            try:
                await self._reconcile_separation_media()
            except (OSError, ValueError) as error:
                logger.opt(exception=error).warning(
                    "Separation media cleanup remains reserved for retry"
                )

    async def _fail_native_music(self, task: NativeMusicTask, message: str) -> None:
        """Settle one native operation without changing other engines or models."""
        await self.event_sender.send(
            TaskFailed(
                task_id=task.task_id,
                error_type="native_music_failed",
                error_message=message,
            )
        )

    async def _send_native_music_source_packet(self, packet: VisionMediaPacket) -> None:
        """Use the existing node-addressed original-media plane."""
        sender = self._vision_media_packet_sender
        if sender is None:
            raise ClosedResourceError
        await sender.send(packet)

    async def _begin_native_music_task(self, command: CommandId) -> None:
        """Capture authoritative native custody before allowing the planner to dispatch."""
        task = local_native_music_task(self.state, self.node_id, command)
        if task is None:
            return
        if (
            self._vision_media_packet_sender is None
            or self._output_media_packet_sender is None
        ):
            await self._fail_native_music(
                task,
                "Native music requires addressed source and output media transport.",
            )
            return
        try:
            await self._native_music_media.begin(command)
        except (OSError, ValueError, RuntimeError) as error:
            logger.opt(exception=error).warning("Native music media admission failed")
            await self._fail_native_music(
                task,
                "Native music media storage is unavailable or held by a prior reader; inspect diagnostics and retry.",
            )

    def _native_music_reader_drained(
        self,
        task: NativeMusicTask,
        runner_id: RunnerId,
        root: Path,
    ) -> bool:
        """Prove actual task drain or acquire the inherited reader fence after a crash."""
        supervisor = self.runners.get(runner_id)
        if supervisor is not None:
            if (
                task.task_id in supervisor.in_progress
                or task.task_id in supervisor.pending
            ):
                return False
            if isinstance(supervisor.status, RunnerReady):
                return True
        try:
            owner = RuntimeLock(root, name="attachment.lock")
        except BlockingIOError:
            return False
        owner.close()
        return True

    def _schedule_music_edit_output_transfer(
        self,
        command: CommandId,
        owner: NodeId | None,
        chunk: MusicEditingChunk,
    ) -> None:
        """Bind a complete native edit to its admitted source and addressed result owner."""
        if chunk.output is None:
            return
        result = chunk.output.result
        if result.request_id != str(command):
            self._tg.start_soon(self._native_music_media.reject_output, command)
            return
        output = result.output
        manifest = MusicOutputManifest(
            size_bytes=output.size_bytes,
            sha256=output.sha256,
            duration_seconds=output.frames / output.sample_rate,
            sample_rate=output.sample_rate,
            channels=output.channels,
        )
        native = self._native_music_media
        try:
            if native.register_output(command, owner, str(chunk.model), manifest):
                self._tg.start_soon(native.outputs.deliver, command)
        except ValueError:
            self._tg.start_soon(native.reject_output, command)

    async def _native_music_janitor(self) -> None:
        """Keep originals and results reserved until joined native and media drain."""
        while True:
            await anyio.sleep(0.5)
            try:
                await self._native_music_media.reconcile()
            except (OSError, ValueError) as error:
                logger.opt(exception=error).warning(
                    "Native music media cleanup remains reserved for retry"
                )

    def _schedule_video_output_transfer(
        self, command_id: CommandId, owner_node: NodeId | None, chunk: VideoChunk
    ) -> None:
        """Start streaming a finished container to the owning API node."""

        manifest = chunk.output
        if manifest is None:
            return
        if owner_node is None or self._output_media_packet_sender is None:
            logger.error(
                "Cannot deliver video output: no owner or OUTPUT_MEDIA transport "
                f"(command_id={command_id})"
            )
            shutil.rmtree(SKULK_VIDEO_OUTPUT_DIR / str(command_id), ignore_errors=True)
            return
        expected = {"video"}
        if manifest.thumbnail_sha256 is not None:
            expected.add("thumbnail")
        self._output_media_pending[command_id] = (
            owner_node,
            time.monotonic() + _OUTPUT_MEDIA_ACK_TIMEOUT_SECONDS,
            expected,
        )
        self._tg.start_soon(
            self._send_video_output, command_id, owner_node, chunk.model, manifest
        )

    def _schedule_music_output_transfer(
        self, command_id: CommandId, owner_node: NodeId | None, chunk: MusicChunk
    ) -> None:
        """Send one completed WAV to its owning API over OUTPUT_MEDIA."""

        manifest = chunk.output
        if manifest is None:
            return
        native: NativeMusicMediaOwner | None = getattr(
            self, "_native_music_media", None
        )
        if native is not None and native.owns(command_id):
            try:
                if native.register_output(
                    command_id, owner_node, str(chunk.model), manifest
                ):
                    self._tg.start_soon(native.outputs.deliver, command_id)
            except ValueError:
                self._tg.start_soon(native.reject_output, command_id)
            return
        if owner_node is None or self._output_media_packet_sender is None:
            logger.error(
                f"Cannot deliver music output for {command_id}: no owner or transport"
            )
            shutil.rmtree(SKULK_MUSIC_OUTPUT_DIR / str(command_id), ignore_errors=True)
            return
        self._output_media_pending[command_id] = (
            owner_node,
            time.monotonic() + _OUTPUT_MEDIA_ACK_TIMEOUT_SECONDS,
            {"music"},
        )
        self._tg.start_soon(
            self._send_music_output,
            command_id,
            owner_node,
            chunk.model,
            manifest.size_bytes,
            manifest.sha256,
        )

    async def _send_music_output(
        self,
        command_id: CommandId,
        owner_node: NodeId,
        model: ModelId,
        size_bytes: int,
        sha256: str,
    ) -> None:
        """Verify and stream one WAV as bounded, acknowledged raw frames."""

        sender = self._output_media_packet_sender
        assert sender is not None
        path = SKULK_MUSIC_OUTPUT_DIR / str(command_id) / "output.wav"
        try:
            verified = await to_thread.run_sync(_verify_file_digest, path, sha256)
            if verified != size_bytes or size_bytes > 64 * 1024 * 1024:
                raise ValueError("music WAV does not match its bounded manifest")
            total_chunks = max(1, -(-size_bytes // SKULK_MAX_CHUNK_SIZE))
            await self._send_output_packet(
                sender,
                OutputMediaPacket(
                    source_node=self.node_id,
                    target_node=owner_node,
                    command_id=command_id,
                    model=model,
                    purpose="music",
                    sequence=0,
                    kind="opened",
                    total_chunks=total_chunks,
                    total_bytes=size_bytes,
                    content_type="audio/wav",
                ),
            )
            sequence = 0
            with path.open("rb") as handle:
                while data := await to_thread.run_sync(
                    handle.read, SKULK_MAX_CHUNK_SIZE
                ):
                    if command_id in self._output_media_aborted:
                        return
                    sequence += 1
                    await self._send_output_packet(
                        sender,
                        OutputMediaPacket(
                            source_node=self.node_id,
                            target_node=owner_node,
                            command_id=command_id,
                            model=model,
                            purpose="music",
                            sequence=sequence,
                            kind="chunk",
                            data=data,
                            total_chunks=total_chunks,
                        ),
                    )
            if sequence != total_chunks:
                raise ValueError("music WAV changed while streaming")
            await self._send_output_packet(
                sender,
                OutputMediaPacket(
                    source_node=self.node_id,
                    target_node=owner_node,
                    command_id=command_id,
                    model=model,
                    purpose="music",
                    sequence=total_chunks + 1,
                    kind="completed",
                    total_chunks=total_chunks,
                    total_bytes=size_bytes,
                    sha256=sha256,
                ),
            )
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as error:  # noqa: BLE001 - transport boundary
            logger.opt(exception=error).warning(
                f"Music output delivery failed for {command_id}"
            )
            with suppress(BrokenResourceError, ClosedResourceError, WouldBlock):
                with anyio.move_on_after(2, shield=True):
                    await sender.send(
                        OutputMediaPacket(
                            source_node=self.node_id,
                            target_node=owner_node,
                            command_id=command_id,
                            model=model,
                            purpose="music",
                            sequence=0,
                            kind="transport_failed",
                            error_message=f"music output delivery failed: {error}"[
                                :1024
                            ],
                        )
                    )
            self._finish_video_output(command_id)
        finally:
            self._output_media_aborted.discard(command_id)

    async def _send_video_output(
        self,
        command_id: CommandId,
        owner_node: NodeId,
        model: ModelId,
        manifest: VideoOutputManifest,
    ) -> None:
        """Stream the container and optional thumbnail as ordered raw chunks."""

        directory = SKULK_VIDEO_OUTPUT_DIR / str(command_id)
        sender = self._output_media_packet_sender
        assert sender is not None
        artifacts: list[tuple[str, Path, str, int, str]] = [
            (
                "video",
                directory / VIDEO_OUTPUT_FILENAME,
                manifest.content_type,
                manifest.size_bytes,
                manifest.sha256,
            )
        ]
        if manifest.thumbnail_sha256 is not None and manifest.thumbnail_size_bytes:
            artifacts.append(
                (
                    "thumbnail",
                    directory / VIDEO_THUMBNAIL_FILENAME,
                    "image/jpeg",
                    manifest.thumbnail_size_bytes,
                    manifest.thumbnail_sha256,
                )
            )
        try:
            for purpose, path, content_type, size_bytes, sha256 in artifacts:
                if command_id in self._output_media_aborted:
                    return
                verified = await to_thread.run_sync(_verify_file_digest, path, sha256)
                if verified != size_bytes:
                    raise ValueError(
                        f"{purpose} output does not match its manifest "
                        f"(size {verified} vs {size_bytes} or digest mismatch)"
                    )
                total_chunks = max(1, -(-size_bytes // SKULK_MAX_CHUNK_SIZE))
                await self._send_output_packet(
                    sender,
                    OutputMediaPacket(
                        source_node=self.node_id,
                        target_node=owner_node,
                        command_id=command_id,
                        model=model,
                        purpose=purpose,  # pyright: ignore[reportArgumentType]
                        sequence=0,
                        kind="opened",
                        total_chunks=total_chunks,
                        total_bytes=size_bytes,
                        content_type=content_type,
                    ),
                )
                sequence = 0
                with path.open("rb") as handle:
                    while True:
                        data = await to_thread.run_sync(
                            handle.read, SKULK_MAX_CHUNK_SIZE
                        )
                        if not data:
                            break
                        sequence += 1
                        if command_id in self._output_media_aborted:
                            return
                        await self._send_output_packet(
                            sender,
                            OutputMediaPacket(
                                source_node=self.node_id,
                                target_node=owner_node,
                                command_id=command_id,
                                model=model,
                                purpose=purpose,  # pyright: ignore[reportArgumentType]
                                sequence=sequence,
                                kind="chunk",
                                data=data,
                                total_chunks=total_chunks,
                            ),
                        )
                if sequence != total_chunks:
                    raise ValueError("output file changed size while streaming")
                await self._send_output_packet(
                    sender,
                    OutputMediaPacket(
                        source_node=self.node_id,
                        target_node=owner_node,
                        command_id=command_id,
                        model=model,
                        purpose=purpose,  # pyright: ignore[reportArgumentType]
                        sequence=total_chunks + 1,
                        kind="completed",
                        total_chunks=total_chunks,
                        total_bytes=size_bytes,
                        sha256=sha256,
                    ),
                )
        except anyio.get_cancelled_exc_class():
            self._output_media_aborted.discard(command_id)
            raise
        except Exception as error:  # noqa: BLE001 - transport boundary
            logger.opt(exception=error).warning(
                f"Video output delivery failed for command {command_id}"
            )
            with suppress(BrokenResourceError, ClosedResourceError, WouldBlock):
                with anyio.move_on_after(2, shield=True):
                    await sender.send(
                        OutputMediaPacket(
                            source_node=self.node_id,
                            target_node=owner_node,
                            command_id=command_id,
                            model=model,
                            purpose="video",
                            sequence=0,
                            kind="transport_failed",
                            error_message=f"video output delivery failed: {error}"[
                                :1024
                            ],
                        )
                    )
            self._finish_video_output(command_id)
        finally:
            self._output_media_aborted.discard(command_id)

    async def _send_output_packet(
        self, sender: Sender[OutputMediaPacket], packet: OutputMediaPacket
    ) -> None:
        """Send one frame with a bounded wait so a stuck owner cannot pin the worker."""

        with fail_after(_OUTPUT_MEDIA_SEND_TIMEOUT_SECONDS):
            await sender.send(packet)

    def _finish_video_output(self, command_id: CommandId) -> None:
        """Release the local copy of a delivered, failed, or abandoned output.

        The abort marker is deliberately left in place: the sending coroutine
        checks it between chunks and clears it itself when it exits, so a
        cancelled multi-gigabyte stream actually stops instead of running to
        the end against a receiver that ignores it.
        """

        self._output_media_pending.pop(command_id, None)
        shutil.rmtree(SKULK_VIDEO_OUTPUT_DIR / str(command_id), ignore_errors=True)
        shutil.rmtree(SKULK_MUSIC_OUTPUT_DIR / str(command_id), ignore_errors=True)

    async def _output_media_packet_ingress(self) -> None:
        """Consume the owning API's verification of delivered video output."""

        assert self._output_media_packet_receiver is not None
        with self._output_media_packet_receiver as packets:
            async for packet in packets:
                if packet.target_node != self.node_id:
                    continue
                if packet.purpose.startswith("separation_"):
                    self._separation_outputs.receive(packet)
                    continue
                if self._native_music_media.outputs.receive(packet):
                    continue
                pending = self._output_media_pending.get(packet.command_id)
                if pending is None or pending[0] != packet.source_node:
                    continue
                if packet.kind == "accepted":
                    # Every declared artifact must be acknowledged before the
                    # local directory goes away, or a still-streaming thumbnail
                    # loses its source file mid-transfer.
                    pending[2].discard(packet.purpose)
                    if not pending[2]:
                        self._finish_video_output(packet.command_id)
                elif packet.kind in ("transport_failed", "cancelled"):
                    self._output_media_aborted.add(packet.command_id)
                    self._finish_video_output(packet.command_id)

    async def _output_media_janitor(self) -> None:
        """Drop local output copies the owning API never acknowledged."""

        while True:
            await anyio.sleep(15)
            now = time.monotonic()
            for command_id, (_owner, deadline, _remaining) in list(
                self._output_media_pending.items()
            ):
                if deadline <= now:
                    logger.warning(
                        "Video output for command "
                        f"{command_id} was never acknowledged; releasing local copy"
                    )
                    self._output_media_aborted.add(command_id)
                    self._finish_video_output(command_id)

    async def _reference_media_janitor(self) -> None:
        """Fail video tasks whose attachments never arrive from the owning API.

        The vision janitor only sees streams that opened. A task whose owner
        vanished after placement has no stream at all, so its lease is keyed
        on the replicated task instead.
        """

        while True:
            await anyio.sleep(5)
            now = time.monotonic()
            awaiting: set[CommandId] = set()
            for task in self.state.tasks.values():
                if (
                    isinstance(task, VideoGeneration)
                    and task.task_status == TaskStatus.Pending
                    and task.task_params.total_input_chunks > 0
                    and task.command_id not in self._reference_media_ready
                    and task.instance_id in self.state.instances
                    and self.node_id
                    in self.state.instances[
                        task.instance_id
                    ].shard_assignments.node_to_runner
                ):
                    awaiting.add(task.command_id)
                    self._reference_media_awaited.setdefault(task.command_id, now)
            for command_id in [
                key for key in self._reference_media_awaited if key not in awaiting
            ]:
                self._reference_media_awaited.pop(command_id, None)
            for command_id, since in list(self._reference_media_awaited.items()):
                if now - since < _VISION_MEDIA_PENDING_TTL_SECONDS:
                    continue
                self._reference_media_awaited.pop(command_id, None)
                task = next(
                    (
                        candidate
                        for candidate in self.state.tasks.values()
                        if isinstance(candidate, VideoGeneration)
                        and candidate.command_id == command_id
                    ),
                    None,
                )
                if task is None:
                    continue
                self._clear_vision_media(command_id)
                await self.event_sender.send(
                    TaskFailed(
                        task_id=task.task_id,
                        error_type="reference_media_timeout",
                        error_message=(
                            "Reference media for the video task never arrived from "
                            "the owning API node"
                        ),
                    )
                )

    async def _vision_media_janitor(self) -> None:
        """Reject incomplete image streams after their bounded lifetime."""

        while True:
            await anyio.sleep(5)
            for command_id in tuple(self._vision_media_verified):
                if (
                    command_id not in self._vision_media_accepted
                    and command_id not in self._vision_media_ack_inflight
                ):
                    self._tg.start_soon(
                        self._acknowledge_vision_media_if_admitted,
                        command_id,
                    )
            cutoff = time.monotonic() - _VISION_MEDIA_PENDING_TTL_SECONDS
            expired = [
                command_id
                for command_id, started_at in self._vision_media_pending_since.items()
                if started_at <= cutoff
            ]
            for command_id in expired:
                packet = self._vision_media_completed.get(command_id)
                if packet is None:
                    packet = self._vision_media_verified.get(command_id)
                if packet is None:
                    packet = next(
                        iter(self._vision_media_chunks.get(command_id, {}).values()),
                        None,
                    )
                if packet is None:
                    packet = self._vision_media_opened.get(command_id)
                if packet is not None:
                    self._vision_media_expired_streams += 1
                    await self._reject_vision_media(
                        packet, "Vision media ingress timed out before completion"
                    )
                else:
                    self._clear_vision_media(command_id)
            expired_failures = [
                command_id
                for command_id, failed_at in self._vision_media_failure_since.items()
                if failed_at <= cutoff
            ]
            for command_id in expired_failures:
                self._vision_media_failures.pop(command_id, None)
                self._vision_media_failure_since.pop(command_id, None)

    def collect_vision_media_ingress_diagnostics(
        self,
    ) -> VisionMediaIngressDiagnostics:
        """Return bounded worker-side image upload occupancy and outcomes."""

        return VisionMediaIngressDiagnostics(
            pending_api_commands=0,
            pending_api_bytes=0,
            active_api_commands=0,
            active_api_bytes=0,
            pending_worker_acknowledgements=0,
            active_streams=len(
                self._vision_media_pending_since.keys() | self._vision_media_accepted
            ),
            pending_frames=sum(
                len(chunks) for chunks in self._vision_media_chunks.values()
            ),
            retained_bytes=self._vision_media_pending_total_bytes,
            verified_streams=len(self._vision_media_verified),
            pending_failures=len(self._vision_media_failures),
            completed_streams=self._vision_media_completed_streams,
            rejected_streams=self._vision_media_rejected_streams,
            expired_streams=self._vision_media_expired_streams,
        )

    def _clear_speech_media(self, command_id: CommandId) -> None:
        """Delete all request-scoped media retained for one command."""

        self._speech_media_chunks.pop(command_id, None)
        self._speech_media_completed.pop(command_id, None)
        self._speech_media_ready.discard(command_id)
        self._speech_media_pending_bytes.pop(command_id, None)
        self._speech_media_pending_since.pop(command_id, None)

    def _track_pending_transcription_media(self, task: AudioTranscription) -> None:
        """Start the media deadline for one active local batch STT task."""

        instance = self.state.instances.get(task.instance_id)
        if (
            task.task_status in {TaskStatus.Pending, TaskStatus.Running}
            and task.task_params.total_input_chunks > 0
            and instance is not None
            and self.node_id in instance.shard_assignments.node_to_runner
            and task.command_id not in self._speech_media_ready
        ):
            self._speech_media_pending_since.setdefault(
                task.command_id, time.monotonic()
            )

    async def _fail_speech_media_task(
        self, task: SpeechSynthesis | AudioTranscription, message: str
    ) -> None:
        """Terminate a speech task whose request-scoped media is invalid."""

        self._clear_speech_media(task.command_id)
        await self.event_sender.send(
            TaskFailed(
                task_id=task.task_id,
                error_type=(
                    "invalid_reference_audio"
                    if isinstance(task, SpeechSynthesis)
                    else "invalid_transcription_audio"
                ),
                error_message=message,
            )
        )

    async def _speech_media_janitor(self) -> None:
        """Terminate speech media or tasks that exceed their ingress deadline."""

        while True:
            await anyio.sleep(5)
            cutoff = time.monotonic() - _SPEECH_MEDIA_PENDING_TTL_SECONDS
            expired = [
                command_id
                for command_id, started_at in self._speech_media_pending_since.items()
                if started_at <= cutoff
            ]
            for command_id in expired:
                task = next(
                    (
                        task
                        for task in self.state.tasks.values()
                        if isinstance(task, (SpeechSynthesis, AudioTranscription))
                        and task.command_id == command_id
                    ),
                    None,
                )
                if task is not None and task.task_status in {
                    TaskStatus.Pending,
                    TaskStatus.Running,
                }:
                    await self._fail_speech_media_task(
                        task,
                        "Speech media ingress timed out before completion",
                    )
                    continue
                self._clear_speech_media(command_id)
                if task is None:
                    await self.command_sender.send(
                        ForwarderCommand(
                            origin=self._system_id,
                            command=TaskCancelled(cancelled_command_id=command_id),
                        )
                    )

    async def _route_realtime_audio_frame(self, frame: RealtimeAudioInputFrame) -> None:
        """Route one local or remote frame through shared bounded worker state."""

        if frame.command_id in self._realtime_finished_commands:
            return
        runner = self._realtime_runner_by_command.get(frame.command_id)
        if runner is not None:
            await runner.send_realtime_audio(frame)
            if frame.kind != "chunk":
                self._finish_realtime_command(frame.command_id)
            return
        pending = self._realtime_audio_pending.setdefault(frame.command_id, [])
        self._realtime_audio_pending_since.setdefault(
            frame.command_id, time.monotonic()
        )
        pending_bytes = self._realtime_audio_pending_bytes.get(frame.command_id, 0)
        if (
            len(pending) >= _REALTIME_AUDIO_PENDING_FRAMES
            or pending_bytes + len(frame.data) > _REALTIME_AUDIO_PENDING_BYTES
        ):
            self._realtime_audio_pending.pop(frame.command_id, None)
            self._realtime_audio_pending_bytes.pop(frame.command_id, None)
            self._realtime_audio_pending_since.pop(frame.command_id, None)
            logger.warning(
                "Realtime STT input exceeded the pre-dispatch bound "
                f"for command {frame.command_id}; cancelling"
            )
            await self.command_sender.send(
                ForwarderCommand(
                    origin=self._system_id,
                    command=TaskCancelled(cancelled_command_id=frame.command_id),
                )
            )
            self._mark_realtime_command_finished(frame.command_id)
            return
        pending.append(frame)
        self._realtime_audio_pending_bytes[frame.command_id] = pending_bytes + len(
            frame.data
        )

    async def _realtime_audio_janitor(self) -> None:
        """Cancel and release pre-dispatch audio that never acquires a task."""

        while True:
            await anyio.sleep(5)
            cutoff = time.monotonic() - _REALTIME_AUDIO_PENDING_TTL_SECONDS
            expired = [
                command_id
                for command_id, started_at in self._realtime_audio_pending_since.items()
                if started_at <= cutoff
                and command_id not in self._realtime_runner_by_command
            ]
            for command_id in expired:
                logger.warning(
                    "Realtime STT input expired before task dispatch for "
                    f"command {command_id}; cancelling"
                )
                self._finish_realtime_command(command_id)
                await self.command_sender.send(
                    ForwarderCommand(
                        origin=self._system_id,
                        command=TaskCancelled(cancelled_command_id=command_id),
                    )
                )

    def _mark_realtime_command_finished(self, command_id: CommandId) -> None:
        """Bound the late-frame tombstones retained by the worker."""

        if command_id in self._realtime_finished_commands:
            return
        self._realtime_finished_commands.add(command_id)
        self._realtime_finished_order.append(command_id)
        while len(self._realtime_finished_order) > _REALTIME_FINISHED_COMMANDS:
            expired = self._realtime_finished_order.popleft()
            self._realtime_finished_commands.discard(expired)

    def _finish_realtime_command(self, command_id: CommandId) -> None:
        """Release one realtime input route only after task termination."""

        self._realtime_runner_by_command.pop(command_id, None)
        self._realtime_audio_pending.pop(command_id, None)
        self._realtime_audio_pending_bytes.pop(command_id, None)
        self._realtime_audio_pending_since.pop(command_id, None)
        self._mark_realtime_command_finished(command_id)

    async def _forward_info(self, recv: Receiver[GatheredInfo]) -> None:
        """Route telemetry independently of bounded ordered-control admission.

        The ingress consumer never waits for the reliable outbox. Connectivity
        offers replace an older queued value of the same finite reading kind;
        a separate task owns their potentially blocked event publication.
        """
        finished = anyio.Event()
        async with anyio.create_task_group() as forwarders:
            forwarders.start_soon(
                self._forward_control_info, finished, forwarders.cancel_scope
            )
            try:
                with recv as info_stream:
                    async for info in info_stream:
                        if (
                            isinstance(info, TELEMETRY_PLANE_INFO)
                            and self._telemetry_sender is not None
                        ):
                            await self._telemetry_sender.send(
                                NodeTelemetry(node_id=self.node_id, info=info)
                            )
                            continue
                        kind = type(info)
                        pending = self._pending_forwarded_info.get(kind)
                        if pending == info or (
                            pending is None
                            and self._confirmed_forwarded_info.get(kind) == info
                        ):
                            # If observations return to the in-flight value,
                            # an intermediate queued change is already stale.
                            self._queued_forwarded_info.pop(kind, None)
                            continue
                        self._queued_forwarded_info[kind] = info
                        self._control_info_wakeup.set()
            except (ClosedResourceError, BrokenResourceError):
                logger.debug("Worker info forwarding stopped on a closed stream")
                forwarders.cancel_scope.cancel()
            finally:
                # Normal EOF drains offered control values. Worker shutdown
                # cancellation still interrupts a blocked publisher promptly.
                finished.set()
                self._control_info_wakeup.set()

    async def _forward_control_info(
        self, finished: anyio.Event, cancel_scope: anyio.CancelScope
    ) -> None:
        """Publish coalesced control readings without suppressing live telemetry."""
        try:
            while True:
                await self._control_info_wakeup.wait()
                self._control_info_wakeup = anyio.Event()
                while self._queued_forwarded_info:
                    kind = next(iter(self._queued_forwarded_info))
                    info = self._queued_forwarded_info.pop(kind)
                    pending = self._pending_forwarded_info.get(kind)
                    if pending == info or (
                        pending is None
                        and self._confirmed_forwarded_info.get(kind) == info
                    ):
                        continue
                    # Set before yielding. Snapshot/self-timeout invalidation
                    # during backpressure must not be overwritten on return.
                    self._pending_forwarded_info[kind] = info
                    await self.event_sender.send(
                        NodeGatheredInfo(
                            node_id=self.node_id,
                            when=str(datetime.now(tz=timezone.utc)),
                            info=info,
                        )
                    )
                if finished.is_set():
                    return
        except (ClosedResourceError, BrokenResourceError):
            logger.debug("Worker control info forwarding stopped on a closed stream")
            cancel_scope.cancel()

    async def _event_applier(self):
        with self.event_receiver as events:
            async for event in events:
                # 2. for each event, apply it to the state
                previous_tasks = self.state.tasks
                self.state = apply(self.state, event=event)
                event = event.event
                for instance_id, request in tuple(
                    self._native_music_creation_requests.items()
                ):
                    creation = self._native_music_creations.get(instance_id)
                    if (
                        creation is None
                        or self.state.instances.get(instance_id)
                        != creation.bound_instance.instance
                    ):
                        # Stop an owned download/probe when its authoritative
                        # creation disappears, including snapshot replacement.
                        self._ace_step_preparation.cancel(request)
                        creation_scope = self._native_music_creation_scopes.get(
                            instance_id
                        )
                        if creation_scope is not None:
                            # A queued owner has not entered the controller yet.
                            # Release that owner too; active work still joins its
                            # native drain before the preparation scope exits.
                            creation_scope.cancel()

                if (
                    isinstance(event, AudioCppPreparationRequested)
                    and event.target_node == self.node_id
                    and event.expires_at > time.time()
                ):
                    self._tg.start_soon(self._prepare_audio_cpp_engine, event)

                if (
                    isinstance(event, EnginePackageChangeRequested)
                    and event.target_node == self.node_id
                    and event.expires_at > time.time()
                ):
                    self._tg.start_soon(self._change_engine_package, event)

                if (
                    isinstance(event, EnginePackageOperationRequested)
                    and event.target_node == self.node_id
                    and event.expires_at > time.time()
                ):
                    self._tg.start_soon(self._run_engine_package_operation, event)

                if (
                    isinstance(event, EnginePackageOperationCancelRequested)
                    and event.target_node == self.node_id
                    and event.expires_at > time.time()
                ):
                    self._tg.start_soon(self._cancel_engine_package_operation, event)

                if (
                    isinstance(event, EnginePackagePinSet)
                    and event.pin.node_id == self.node_id
                ):
                    self._tg.start_soon(self._report_engine_package_loads)

                if (
                    isinstance(event, DemucsPreparationRequested)
                    and event.target_node == self.node_id
                    and event.expires_at > time.time()
                ):
                    self._tg.start_soon(self._prepare_demucs_engine, event)

                if (
                    isinstance(event, AceStepPreparationRequested)
                    and event.target_node == self.node_id
                    and event.expires_at > time.time()
                ):
                    self._tg.start_soon(self._prepare_ace_step_engine, event)

                if isinstance(
                    event, (ModelTrustApprovalChanged, StateSnapshotHydrated)
                ):
                    try:
                        persist_model_trust_config(
                            resolve_config_path(),
                            self.state.model_trust_approved_remote_code_identities,
                        )
                    except (OSError, ValueError):
                        logger.exception(
                            "Worker failed to persist master-ordered model trust; "
                            "replicated State still gates runner creation and load"
                        )

                # A confirmation is scoped to the event-log state that echoed
                # it. Election bootstrap can briefly let this worker confirm a
                # connectivity reading against a transient master, then replace
                # that state with the winning master's snapshot. Keeping the
                # old confirmation suppresses every unchanged re-publication,
                # leaving this live node absent from last_seen and topology
                # indefinitely. A self-timeout has the same recovery problem:
                # the live process must be allowed to enroll itself again.
                if isinstance(event, StateSnapshotHydrated) or (
                    isinstance(event, NodeTimedOut) and event.node_id == self.node_id
                ):
                    self._confirmed_forwarded_info.clear()
                    self._pending_forwarded_info.clear()
                    self._queued_forwarded_info.clear()

                # Confirm our own connectivity readings once the master echoes
                # them back indexed. An older acknowledgement must not
                # discard a newer pending value of the same reading type.
                if (
                    isinstance(event, NodeGatheredInfo)
                    and event.node_id == self.node_id
                ):
                    self._confirmed_forwarded_info[type(event.info)] = event.info
                    if self._pending_forwarded_info.get(type(event.info)) == event.info:
                        self._pending_forwarded_info.pop(type(event.info))

                # Prune telemetry for timed-out nodes from the worker applier.
                # The API applier does the same; together they cover --no-api
                # and --no-worker nodes (#279 slice 2).
                if self._telemetry_view is not None:
                    record_membership_from_event(self._telemetry_view, event)

                if isinstance(event, TaskCreated) and isinstance(
                    event.task, (TextGeneration, ImageEdits)
                ):
                    vision_failure = self._vision_media_failures.pop(
                        event.task.command_id, None
                    )
                    self._vision_media_failure_since.pop(event.task.command_id, None)
                    if vision_failure is not None:
                        await self.event_sender.send(
                            TaskFailed(
                                task_id=event.task.task_id,
                                error_type="invalid_vision_media",
                                error_message=vision_failure,
                            )
                        )
                    else:
                        self._tg.start_soon(
                            self._acknowledge_vision_media_if_admitted,
                            event.task.command_id,
                        )
                        # Workers also emit TaskCreated when dispatching. Only the
                        # first admission of local, text-only work should wake us.
                        task = event.task
                        instance = self.state.instances.get(task.instance_id)
                        if (
                            isinstance(task, TextGeneration)
                            and task.task_id not in previous_tasks
                            and task.task_status == TaskStatus.Pending
                            and not task.task_params.total_input_chunks
                            and not task.task_params.image_hashes
                            and instance is not None
                            and self.node_id
                            in instance.shard_assignments.node_to_runner
                        ):
                            self._plan_wakeup.set()

                if (
                    isinstance(event, TaskCreated)
                    and isinstance(event.task, (MusicGeneration, MusicEditing))
                    and local_native_music_task(
                        self.state, self.node_id, event.task.command_id
                    )
                    is not None
                ):
                    self._tg.start_soon(
                        self._begin_native_music_task, event.task.command_id
                    )
                elif isinstance(event, StateSnapshotHydrated) and any(
                    isinstance(task, (MusicGeneration, MusicEditing))
                    and local_native_music_task(
                        self.state, self.node_id, task.command_id
                    )
                    is not None
                    for task in self.state.tasks.values()
                ):
                    self._tg.start_soon(self._native_music_media.fail_recovered)

                if isinstance(event, TaskCreated) and isinstance(
                    event.task, AudioSeparation
                ):
                    self._tg.start_soon(
                        self._begin_separation_input, event.task.command_id
                    )
                elif isinstance(event, StateSnapshotHydrated):
                    known: set[TaskId] = (
                        {
                            task.task_id
                            for task in self._separation_inputs.tracked_tasks()
                        }
                        if self._separation_inputs is not None
                        else set()
                    )
                    # A process restart must never silently replay an uncertain
                    # native edit. Existing live owners survive election replay.
                    for task in self.state.tasks.values():
                        if (
                            isinstance(task, AudioSeparation)
                            and task.task_id not in known
                            # Snapshots are cluster-wide. A new follower owns no
                            # input records for healthy work placed elsewhere.
                            and local_separation_input_task(
                                self.state, self.node_id, task.command_id
                            )
                            == task
                            and task.task_status
                            in (TaskStatus.Pending, TaskStatus.Running)
                        ):
                            self._tg.start_soon(
                                self._fail_separation,
                                task,
                                "Separation was interrupted before this worker recovered; retry the operation.",
                            )

                if isinstance(event, TaskCreated) and isinstance(
                    event.task, AudioTranscription
                ):
                    # Batch STT is deliberately task-first: the API can only
                    # address media after authoritative placement. Start the
                    # deadline from that placement event so an API failure
                    # before packet zero cannot leave a permanent pending task.
                    self._track_pending_transcription_media(event.task)
                elif isinstance(event, StateSnapshotHydrated):
                    # Snapshot bootstrap bypasses the live TaskCreated branch.
                    # Rebuild request-local deadlines so a restarted worker still
                    # terminates an orphaned task when its media never arrives.
                    for task in self.state.tasks.values():
                        if isinstance(task, AudioTranscription):
                            self._track_pending_transcription_media(task)

                if (
                    realtime_cleanup_cmd_id := _realtime_input_cleanup_command_id(
                        event, previous_tasks, self.state.tasks
                    )
                ) is not None:
                    self._finish_realtime_command(realtime_cleanup_cmd_id)

                if (
                    speech_cleanup_cmd_id := _speech_media_cleanup_command_id(
                        event, previous_tasks, self.state.tasks
                    )
                ) is not None:
                    self._clear_speech_media(speech_cleanup_cmd_id)

                if (
                    vision_cleanup_cmd_id := _vision_media_cleanup_command_id(
                        event, previous_tasks, self.state.tasks
                    )
                ) is not None:
                    self._clear_vision_media(vision_cleanup_cmd_id)

                if isinstance(event, CustomModelCardAdded):
                    try:
                        await event.model_card.save_to_custom_dir()
                        add_to_card_cache(event.model_card)
                        if event.mutation_command_id is not None:
                            record_custom_card_mutation_applied(
                                event.mutation_command_id
                            )
                    except Exception:
                        logger.exception(
                            f"Failed to save custom model card (model_id={event.model_card.model_id})"
                        )

                if isinstance(event, CustomModelCardDeleted):
                    try:
                        await delete_custom_card(event.model_id)
                        if event.mutation_command_id is not None:
                            record_custom_card_mutation_applied(
                                event.mutation_command_id
                            )
                    except Exception:
                        logger.exception(
                            f"Failed to delete custom model card (model_id={event.model_id})"
                        )

                if isinstance(event, StagedModelEvicted):
                    # A store-delete removed the canonical copy; drop our local
                    # staged copy too (#427). evict_shard never touches the
                    # store's canonical files and is a no-op when nothing is
                    # staged here, so this is safe to broadcast to every node.
                    await self._evict_staged_model(event.model_id)

    def _download_request_for(self, task: DownloadModel) -> StartDownload:
        """Return the request to send this node's coordinator for ``task``.

        The first request of each placement is a retry, every later one an
        ordinary start; see :func:`download_start_command`. Placements that
        have left both cluster state and this worker's runners are forgotten,
        so the record stays as small as what the node is placing.
        """
        self._download_requested_instances.intersection_update(
            set(self.state.instances)
            | {
                supervisor.bound_instance.instance.instance_id
                for supervisor in self.runners.values()
            }
        )
        first_request = task.instance_id not in self._download_requested_instances
        self._download_requested_instances.add(task.instance_id)
        return download_start_command(
            self.node_id, task.shard_metadata, first_for_instance=first_request
        )

    async def _cancel_single_text(self, task: CancelTask) -> bool:
        """Resolve local cancellation without publishing a second durable task."""
        target = task.cancelled_task_id
        original = self.state.tasks.get(target)
        if (
            not isinstance(original, TextGeneration)
            or original.task_status != TaskStatus.Cancelled
        ):
            return False
        runner = self.runners[task.runner_id]
        instance = runner.bound_instance.instance
        if (
            not isinstance(instance, MlxRingInstance)
            or instance.instance_id != original.instance_id
            or len(instance.shard_assignments.runner_to_shard) != 1
            or task.runner_id not in instance.shard_assignments.runner_to_shard
        ):
            return False
        if target in runner.pending or target in runner.in_progress:
            await runner.cancel_task(target)
        else:
            # This worker serializes plan and dispatch. There is no future
            # runner acknowledgement if the task never crossed the pipe.
            runner.cancelled.add(target)
            await self.event_sender.send(TaskDeleted(task_id=target))
        return True

    async def plan_step(self):
        """Run the same planner on its periodic tick or when a local chat arrives."""
        while True:
            # Coalesce arrivals into one scan. The task table remains the queue,
            # so readiness, cancellation and dispatch still have a single owner.
            with anyio.move_on_after(_PLAN_POLL_SECONDS):
                await self._plan_wakeup.wait()
            if self._plan_wakeup.is_set():
                self._plan_wakeup = anyio.Event()
            # Bound the crash breaker's memory: drop entries for instances that
            # no longer exist. We deliberately don't clear on give-up (that would
            # let a lingering instance re-trip and re-send FailInstance), so
            # this is where dead-instance keys are reclaimed.
            self._crash_breaker.retain(self.state.instances)
            for key, loaded in tuple(self._loaded_profiles.items()):
                if self.state.instances.get(key) is not loaded:
                    del self._loaded_profiles[key]
            self._refresh_in_use_markers()
            self._terminal_load_failures_handled.intersection_update(
                self.state.instances
            )
            if self._note_engine_package_loads():
                # A load just ended on an engine package. Say so now: the
                # routine resource reading may be a minute away, and a person
                # who just launched a model looks at the engines report next.
                self._tg.start_soon(self._report_engine_package_loads)
            for finished_instance in [
                instance_id
                for instance_id in self._engine_install_tasks
                if instance_id not in self.state.instances
            ]:
                del self._engine_install_tasks[finished_instance]

            for (
                unavailable_instance_id,
                unavailable_model_id,
                unavailable_error,
            ) in engine_unavailable_live_instances(self.runners, self.state.instances):
                if unavailable_instance_id not in self._terminal_load_failures_handled:
                    self._terminal_load_failures_handled.add(unavailable_instance_id)
                    logger.error(
                        f"Worker: engine not installed for instance "
                        f"{unavailable_instance_id}: {unavailable_error}"
                    )
                    await self._give_up_on_instance(
                        unavailable_instance_id,
                        _engine_unavailable_instance_failure_message(
                            unavailable_model_id
                        ),
                        error_code="engine_install_failed",
                    )

            for (
                unknown_instance_id,
                unknown_model_id,
                unknown_error,
            ) in engine_unknown_live_instances(self.runners, self.state.instances):
                if unknown_instance_id not in self._terminal_load_failures_handled:
                    self._terminal_load_failures_handled.add(unknown_instance_id)
                    logger.error(
                        f"Worker: unknown engine for instance "
                        f"{unknown_instance_id}: {unknown_error}"
                    )
                    await self._give_up_on_instance(
                        unknown_instance_id,
                        _engine_unknown_instance_failure_message(unknown_model_id),
                        error_code="placement_failed",
                    )

            for (
                refused_instance_id,
                refused_model_id,
                refusal_code,
                refusal_error,
            ) in engine_load_refused_live_instances(self.runners, self.state.instances):
                if refused_instance_id not in self._terminal_load_failures_handled:
                    self._terminal_load_failures_handled.add(refused_instance_id)
                    logger.error(
                        f"Worker: engine package refused the load for instance "
                        f"{refused_instance_id}: {refusal_error}"
                    )
                    # Loading again on this build repeats the answer, so the
                    # master places the model on the next engine instead.
                    await self._refuse_instance_placement(
                        refused_instance_id,
                        _engine_load_refused_reason(refused_model_id, refusal_code),
                        engine_refusal_code=refusal_code,
                    )

            for (
                trust_instance_id,
                trust_model_id,
                trust_error,
            ) in model_trust_failed_live_instances(self.runners, self.state.instances):
                if trust_instance_id not in self._terminal_load_failures_handled:
                    self._terminal_load_failures_handled.add(trust_instance_id)
                    logger.error(
                        f"Worker: model trust rejection for instance "
                        f"{trust_instance_id}: {trust_error}"
                    )
                    await self._give_up_on_instance(
                        trust_instance_id,
                        _model_trust_instance_failure_message(trust_model_id),
                        error_code="model_trust_rejected",
                    )

            for (
                incomplete_instance_id,
                incomplete_model_id,
                incomplete_error,
            ) in model_files_incomplete_live_instances(
                self.runners, self.state.instances
            ):
                if incomplete_instance_id not in self._terminal_load_failures_handled:
                    self._terminal_load_failures_handled.add(incomplete_instance_id)
                    logger.error(
                        f"Worker: incomplete model files for instance "
                        f"{incomplete_instance_id}: {incomplete_error}"
                    )
                    await self._give_up_on_instance(
                        incomplete_instance_id,
                        _model_files_incomplete_instance_failure_message(
                            incomplete_model_id
                        ),
                        error_code="download_failed",
                    )

            # Wedge-marked LOCAL runner deaths give their instance up here, on
            # observation (see _wedged_live_instances). The breaker's
            # edge-latch makes each fire exactly once per instance per loop.
            for _wedge_iid, _wedge_model in _wedged_live_instances(
                self.runners, self.state.instances
            ):
                if self._crash_breaker.record(_wedge_iid):
                    await self._give_up_on_instance(
                        _wedge_iid,
                        f"runner for {_wedge_model} died with a suspected GPU "
                        f"wedge ({WEDGE_FAILURE_MARKER}); not retrying - each "
                        "wedge attempt leaks wired GPU memory. If this node's "
                        "available memory dropped, a reboot is the only way "
                        "to reclaim it.",
                        error_code="runner_wedged",
                    )

            # First-report deadline (#272): a runner frozen between spawn and its
            # first status report stalls pre-init coordination forever (the
            # group-init gate waits for every rank, and the breaker never trips
            # because the process is alive). Give the instance up via the same
            # edge-latched breaker so it fires once and the master can recover or
            # surface the failure instead of the instance "loading" forever.
            for _stall_iid, _stall_model in runners_never_reported(
                self.runners,
                self.state.instances,
                time.monotonic(),
                _RUNNER_FIRST_REPORT_DEADLINE_SECONDS,
            ):
                if self._crash_breaker.record(_stall_iid):
                    await self._give_up_on_instance(
                        _stall_iid,
                        f"runner for {_stall_model} did not report any status "
                        f"within {_RUNNER_FIRST_REPORT_DEADLINE_SECONDS:.0f}s of "
                        "spawn (suspected frozen process); giving up so it does "
                        "not stall pre-init coordination forever.",
                        error_code="runner_unresponsive",
                    )

            task = await self._plan_next_task_with_staging_guard()
            if task is None:
                continue

            # Gate DownloadModel on backoff BEFORE emitting TaskCreated
            # to prevent flooding the event log with useless events
            if isinstance(task, DownloadModel):
                model_id = task.shard_metadata.model_card.model_id
                if not self._download_backoff.should_proceed(model_id):
                    continue

            logger.info(f"Worker plan: {_summarize_worker_task(task)}")
            if isinstance(task, CancelTask) and await self._cancel_single_text(task):
                continue
            assert task.task_status
            await self.event_sender.send(TaskCreated(task_id=task.task_id, task=task))

            # lets not kill the worker if a runner is unresponsive
            match task:
                case DownloadModel(shard_metadata=shard):
                    model_id = shard.model_card.model_id
                    self._download_backoff.record_attempt(model_id)

                    # Only a base whose declared companions are on disk too
                    # is already installed; otherwise the coordinator's
                    # download path fetches what is missing.
                    found_path = installed_artifact_in_path(
                        shard.model_card,
                        include_store_index=(
                            shard.model_card.separation is not None
                            and self._staging_config is not None
                            and not self._staging_config.enabled
                        ),
                    )
                    if found_path is not None:
                        logger.info(
                            f"Model {model_id} found in SKULK_MODELS_PATH at {found_path}"
                        )
                        # Attempt-identity stamping matters here; see
                        # already_present_download_events.
                        for event in already_present_download_events(
                            node_id=self.node_id,
                            shard=shard,
                            model_directory=str(found_path),
                        ):
                            await self.event_sender.send(event)
                        await self.event_sender.send(
                            TaskStatusUpdated(
                                task_id=task.task_id,
                                task_status=TaskStatus.Complete,
                            )
                        )
                    else:
                        await self.download_command_sender.send(
                            ForwarderDownloadCommand(
                                origin=self._system_id,
                                command=self._download_request_for(task),
                            )
                        )
                        await self.event_sender.send(
                            TaskStatusUpdated(
                                task_id=task.task_id,
                                task_status=TaskStatus.Running,
                            )
                        )
                case InstallEngine():
                    await self._start_engine_install(task)
                case Shutdown(runner_id=runner_id):
                    # A runner that failed its load is removed here, possibly
                    # before the next reading would have seen it.
                    removed_load_ended = self._note_engine_package_loads()
                    runner = self.runners.pop(runner_id)
                    if removed_load_ended:
                        self._tg.start_soon(self._report_engine_package_loads)
                    shard_for_eviction = runner.shard_metadata
                    # Only evict staged files if the instance has been deleted.
                    # If the instance still exists (e.g., runner crashed but will
                    # be retried), keep the files so the next runner can find them.
                    instance_deleted = task.instance_id not in self.state.instances
                    try:
                        if not runner.process_alive():
                            # A runner that already died cannot acknowledge its
                            # shutdown; record the task done rather than waiting
                            # out the deadline, and go straight to the retry or
                            # give-up decision below. Supervisor teardown may
                            # already have closed the process object, which
                            # process_alive() reads as dead rather than raising.
                            await self.event_sender.send(
                                TaskStatusUpdated(
                                    task_id=task.task_id,
                                    task_status=TaskStatus.Complete,
                                )
                            )
                        else:
                            # Acknowledgement only means the subprocess received
                            # the shutdown task. Wait for its terminal status
                            # before cancelling the supervisor; otherwise
                            # cancellation can close the event pipe between ACK
                            # and Complete, leaving a permanently running
                            # lifecycle task in cluster state.
                            with fail_after(15):
                                await runner.start_task(task, wait_for_terminal=True)
                    except TimeoutError:
                        await self.event_sender.send(
                            TaskStatusUpdated(
                                task_id=task.task_id, task_status=TaskStatus.TimedOut
                            )
                        )
                    finally:
                        runner.shutdown()
                        if instance_deleted:
                            await self._maybe_evict_shard(shard_for_eviction)
                        elif _runner_failed_wedged(self.state.runners.get(runner_id)):
                            # GPU-wedge deaths are never retried: the wedge is
                            # deterministic for the model that triggered it, and
                            # each wedge-exit leaks ~a shard of wired GPU memory
                            # that only a reboot reclaims (measured 2026-06-09:
                            # two retries cost a 24GB node ~10GB). Latch the
                            # breaker too so a lingering instance can't re-trip.
                            self._crash_breaker.record(task.instance_id)
                            await self._give_up_on_instance(
                                task.instance_id,
                                f"runner for "
                                f"{shard_for_eviction.model_card.model_id} died "
                                "with a suspected GPU wedge "
                                f"({WEDGE_FAILURE_MARKER}); not retrying - each "
                                "wedge attempt leaks wired GPU memory. If this "
                                "node's available memory dropped, a reboot is "
                                "the only way to reclaim it.",
                                error_code="runner_wedged",
                            )
                        elif self._crash_breaker.record(task.instance_id):
                            # Runner keeps crashing (e.g. OOM on load). Give up
                            # rather than relaunching into another leak-on-abort.
                            await self._give_up_on_instance(
                                task.instance_id,
                                f"runner for "
                                f"{shard_for_eviction.model_card.model_id} crashed "
                                f"{_RUNNER_CRASH_THRESHOLD}x within "
                                f"{_RUNNER_CRASH_WINDOW_SECONDS:.0f}s "
                                "(likely insufficient memory)",
                                error_code="runner_crashed",
                            )
                        else:
                            # Runner crashed but instance still exists and the
                            # breaker has not tripped - reset download status so
                            # the planner re-stages the model instead of assuming
                            # it's still on disk, and retry.
                            logger.info(
                                f"Worker: resetting download status for "
                                f"{shard_for_eviction.model_card.model_id} after runner crash"
                            )
                            await self.event_sender.send(
                                NodeDownloadProgress(
                                    download_progress=DownloadPending(
                                        node_id=self.node_id,
                                        shard_metadata=shard_for_eviction,
                                        model_directory="",
                                        attempt_id=DownloadAttemptId(),
                                    )
                                )
                            )
                case CancelTask(
                    cancelled_task_id=cancelled_task_id, runner_id=runner_id
                ):
                    await self.runners[runner_id].cancel_task(cancelled_task_id)
                    await self.event_sender.send(
                        TaskStatusUpdated(
                            task_id=task.task_id, task_status=TaskStatus.Complete
                        )
                    )
                case ImageEdits() if task.task_params.total_input_chunks > 0:
                    # Assemble image from chunks and inject into task
                    cmd_id = task.command_id
                    chunks = self.input_chunk_buffer.get(cmd_id, {})
                    completed = self._vision_media_verified.get(cmd_id)
                    if (
                        completed is None
                        or completed.model != ModelId(task.task_params.model)
                        or task.owner_node is None
                        or completed.source_node != task.owner_node
                        or completed.total_chunks != task.task_params.total_input_chunks
                        or completed.image_count != task.task_params.input_image_count
                        or {chunk.image_index for chunk in chunks.values()}
                        != set(range(task.task_params.input_image_count))
                    ):
                        self._clear_vision_media(cmd_id)
                        await self.event_sender.send(
                            TaskFailed(
                                task_id=task.task_id,
                                error_type="invalid_vision_media",
                                error_message=(
                                    "Verified image-edit input does not match the "
                                    "admitted task"
                                ),
                            )
                        )
                        continue
                    references = tuple(
                        "".join(
                            chunk.data
                            for _, chunk in sorted(chunks.items())
                            if chunk.image_index == slot
                        )
                        for slot in range(task.task_params.input_image_count)
                    )
                    assembled = references[0]
                    logger.info(
                        f"Assembled input image from {len(chunks)} chunks, "
                        f"total size: {len(assembled)} bytes"
                    )
                    _log_image_payload_debug(
                        "Worker assembled image edit", 0, assembled
                    )
                    # Inject the assembled image while preserving every other
                    # field (notably owner_node for Zenoh routing - #279 Phase 2 /
                    # #310 review).
                    modified_task = _inject_assembled_image_edit(task, assembled)
                    if len(references) > 1:
                        modified_task = modified_task.model_copy(
                            update={
                                "task_params": modified_task.task_params.model_copy(
                                    update={"reference_image_data": references}
                                )
                            }
                        )
                    # Cleanup buffers
                    if cmd_id in self.input_chunk_buffer:
                        del self.input_chunk_buffer[cmd_id]
                    if cmd_id in self.input_chunk_counts:
                        del self.input_chunk_counts[cmd_id]
                    self._vision_media_verified.pop(cmd_id, None)
                    self._vision_media_verified_chunks.pop(cmd_id, None)
                    self._clear_pending_vision_media(cmd_id)
                    await self._start_runner_task(modified_task)

                case VideoGeneration() if task.task_params.total_input_chunks > 0:
                    cmd_id = task.command_id
                    directory = SKULK_VIDEO_INPUT_DIR / str(cmd_id)
                    paths = {
                        spec.slot: directory
                        / f"{spec.slot}{_reference_media_extension(spec)}"
                        for spec in task.task_params.references
                    }
                    if cmd_id not in self._reference_media_ready or not all(
                        path.is_file() for path in paths.values()
                    ):
                        self._clear_vision_media(cmd_id)
                        await self.event_sender.send(
                            TaskFailed(
                                task_id=task.task_id,
                                error_type="invalid_reference_media",
                                error_message=(
                                    "Verified reference media is missing for the "
                                    "admitted video task"
                                ),
                            )
                        )
                        continue
                    await self._start_runner_task(_inject_reference_paths(task, paths))

                case TextGeneration() if (
                    task.task_params.image_hashes
                    or task.task_params.total_input_chunks > 0
                ):
                    cmd_id = task.command_id
                    by_index, missing_cached_images = resolve_cached_vlm_images(
                        self.image_cache,
                        task.task_params.image_hashes,
                    )
                    if missing_cached_images:
                        missing = ", ".join(
                            f"{idx}:{image_hash[:12]}"
                            for idx, image_hash in missing_cached_images
                        )
                        logger.error(
                            "TextGeneration VLM task references missing cached "
                            f"image(s); failing task instead of crashing worker "
                            f"(task_id={task.task_id}, command_id={cmd_id}, "
                            f"model={task.task_params.model}, missing={missing})"
                        )
                        self._clear_vision_media(cmd_id)
                        await self.event_sender.send(
                            TaskStatusUpdated(
                                task_id=task.task_id,
                                task_status=TaskStatus.Failed,
                            )
                        )
                        continue

                    if task.task_params.total_input_chunks > 0:
                        chunk_buffer = self.input_chunk_buffer.get(cmd_id, {})
                        completed = self._vision_media_verified.get(cmd_id)
                        received_image_indexes = {
                            chunk.image_index for chunk in chunk_buffer.values()
                        }
                        cached_image_indexes = set(task.task_params.image_hashes)
                        all_image_indexes = set(
                            range(
                                task.task_params.image_count + len(cached_image_indexes)
                            )
                        )
                        if (
                            completed is None
                            or completed.model != task.task_params.model
                            or task.owner_node is None
                            or completed.source_node != task.owner_node
                            or completed.total_chunks
                            != task.task_params.total_input_chunks
                            or completed.image_count != task.task_params.image_count
                            or len(received_image_indexes) != completed.image_count
                            or not received_image_indexes.isdisjoint(
                                cached_image_indexes
                            )
                            or received_image_indexes | cached_image_indexes
                            != all_image_indexes
                        ):
                            self._clear_vision_media(cmd_id)
                            await self.event_sender.send(
                                TaskFailed(
                                    task_id=task.task_id,
                                    error_type="invalid_vision_media",
                                    error_message=(
                                        "Verified VLM image input does not match "
                                        "the admitted task"
                                    ),
                                )
                            )
                            continue
                        per_image: defaultdict[int, list[InputImageChunk]] = (
                            defaultdict(list)
                        )
                        for chunk in chunk_buffer.values():
                            per_image[chunk.image_index].append(chunk)
                        for img_idx in sorted(per_image):
                            sorted_chunks = sorted(
                                per_image[img_idx], key=lambda c: c.chunk_index
                            )
                            img = "".join(c.data for c in sorted_chunks)
                            b64_sha256 = hashlib.sha256(img.encode("ascii")).hexdigest()
                            self.image_cache[b64_sha256] = img
                            by_index[img_idx] = img
                            _log_image_payload_debug(
                                "Worker assembled VLM",
                                img_idx,
                                img,
                                expected_b64_sha256=b64_sha256,
                            )
                        logger.info(
                            f"Assembled {len(per_image)} VLM image(s) "
                            f"from {len(chunk_buffer)} chunks"
                        )

                    resolved_images = [by_index[i] for i in sorted(by_index)]
                    modified_task = task.model_copy(
                        update={
                            "task_params": task.task_params.model_copy(
                                update={"images": resolved_images}
                            )
                        }
                    )
                    if cmd_id in self.input_chunk_buffer:
                        del self.input_chunk_buffer[cmd_id]
                    if cmd_id in self.input_chunk_counts:
                        del self.input_chunk_counts[cmd_id]
                    self._vision_media_verified.pop(cmd_id, None)
                    self._vision_media_verified_chunks.pop(cmd_id, None)
                    self._clear_pending_vision_media(cmd_id)
                    await self._start_runner_task(modified_task)
                case SpeechSynthesis() if task.task_params.reference_audio_present:
                    command_id = task.command_id
                    chunks = self._speech_media_chunks.get(command_id, {})
                    completed = self._speech_media_completed.get(command_id)
                    if (
                        completed is None
                        or completed.purpose != "reference_audio"
                        or task.owner_node is None
                        or completed.source_node != task.owner_node
                    ):
                        await self._fail_speech_media_task(
                            task,
                            "Reference audio does not match the admitted task",
                        )
                        continue
                    try:
                        reference_audio = b"".join(
                            chunks[index].data for index in range(completed.sequence)
                        )
                    except KeyError as exc:
                        logger.error(
                            "Reference audio reached dispatch with missing chunk "
                            f"{exc.args[0]} for command {command_id}"
                        )
                        await self._fail_speech_media_task(
                            task,
                            f"Reference audio is missing chunk {exc.args[0]}",
                        )
                        continue
                    if hashlib.sha256(reference_audio).hexdigest() != completed.sha256:
                        logger.error(
                            f"Reference audio checksum mismatch for command {command_id}"
                        )
                        await self._fail_speech_media_task(
                            task,
                            "Reference audio checksum mismatch",
                        )
                        continue
                    modified_task = task.model_copy(
                        update={
                            "task_params": task.task_params.model_copy(
                                update={"reference_audio_data": reference_audio}
                            )
                        }
                    )
                    self._clear_speech_media(command_id)
                    await self._start_runner_task(modified_task)
                case AudioTranscription() if task.task_params.total_input_chunks > 0:
                    cmd_id = task.command_id
                    chunks = self._speech_media_chunks.get(cmd_id, {})
                    completed = self._speech_media_completed.get(cmd_id)
                    if (
                        completed is None
                        or completed.purpose != "transcription_audio"
                        or task.owner_node is None
                        or completed.source_node != task.owner_node
                        or completed.sequence != task.task_params.total_input_chunks
                        or completed.sha256 != task.task_params.audio_sha256
                    ):
                        await self._fail_speech_media_task(
                            task,
                            "Transcription audio does not match the admitted task",
                        )
                        continue
                    try:
                        audio_bytes = b"".join(
                            chunks[i].data
                            for i in range(task.task_params.total_input_chunks)
                        )
                    except KeyError as exc:
                        logger.error(
                            "AudioTranscription task reached dispatch with missing "
                            f"audio chunk {exc.args[0]} "
                            f"(task_id={task.task_id}, command_id={cmd_id})"
                        )
                        await self._fail_speech_media_task(
                            task,
                            f"Transcription audio is missing chunk {exc.args[0]}",
                        )
                        continue
                    if hashlib.sha256(audio_bytes).hexdigest() != completed.sha256:
                        await self._fail_speech_media_task(
                            task,
                            "Transcription audio checksum mismatch",
                        )
                        continue
                    assembled = base64.b64encode(audio_bytes).decode("ascii")
                    logger.info(
                        f"Assembled speech input from {len(chunks)} chunks, "
                        f"base64 size: {len(assembled)} bytes"
                    )
                    modified_task = task.model_copy(
                        update={
                            "task_params": task.task_params.model_copy(
                                update={"audio_data": assembled}
                            )
                        }
                    )
                    self._clear_speech_media(cmd_id)
                    await self._start_runner_task(modified_task)
                case task:
                    await self._start_runner_task(task)

    async def _start_engine_install(self, task: InstallEngine) -> None:
        """Join or start the on-demand engine install an instance's runner needs.

        One job per engine serves every waiting instance; a finished,
        successful job releases a late waiter at once, and a failed one is
        replaced so a new placement gets a fresh attempt.
        """
        self._engine_install_tasks[task.instance_id] = task.task_id
        await self.event_sender.send(
            TaskStatusUpdated(task_id=task.task_id, task_status=TaskStatus.Running)
        )
        key = (
            (task.engine, task.resolved_backend, task.expected_build)
            if task.engine
            in {"stable_diffusion_cpp", "mlx_video", "vllm", "audio_cpp_speech"}
            or (task.engine == "comfy" and task.expected_build is not None)
            or package_engine_of(task.engine) == task.engine
            else task.engine
        )
        job = self._engine_install_jobs.get(key)
        if job is not None and job.finished and job.succeeded:
            await self.event_sender.send(
                TaskStatusUpdated(task_id=task.task_id, task_status=TaskStatus.Complete)
            )
            return
        if job is None or job.finished:
            job = _EngineInstallJob(
                engine=task.engine,
                resolved_backend=task.resolved_backend,
                expected_build=task.expected_build,
            )
            self._engine_install_jobs[key] = job
            self._tg.start_soon(self._run_engine_install, job)
        job.waiters[task.instance_id] = task.task_id

    async def _run_engine_install(self, job: _EngineInstallJob) -> None:
        """Install one on-demand engine, then release or fail every waiter.

        Side effects: downloads and installs the engine, refreshes the facts
        snapshot and the cached on-demand backends, publishes fresh node
        resources, and marks each waiting instance's install task complete or
        gives the instance up with an explained ``engine_install_failed``.
        """
        from skulk.facts import (
            current_backend_derivation,
            current_node_facts,
            hardware_class_inventory,
            refresh_node_facts,
        )
        from skulk.facts.inventory import engine_build_inventory
        from skulk.provisioning.audio_cpp_speech import (
            AudioCppSpeechInstallError,
            install_audio_cpp_speech_on_demand,
        )
        from skulk.provisioning.comfy import (
            ComfyInstallError,
            install_comfy_on_demand,
            stoppable_runner,
        )
        from skulk.provisioning.comfy_extension import (
            extension_payload,
            prepare_comfy_extension,
        )
        from skulk.provisioning.mlx_video import MlxVideoInstallError, install_mlx_video
        from skulk.provisioning.stable_diffusion_cpp import (
            ImageEngineInstallError,
            install_native_image,
        )
        from skulk.provisioning.vllm_runtime import (
            VllmInstallError,
            install_vllm_on_demand,
        )

        if package_engine_of(job.engine) == job.engine:
            await self._run_engine_package_install(job)
            return
        failure_step: str | None = None
        stop = threading.Event()
        try:
            if job.engine not in {
                "comfy",
                "stable_diffusion_cpp",
                "mlx_video",
                "vllm",
                "audio_cpp_speech",
            }:
                raise ComfyInstallError(
                    "the engine check", f"no on-demand installer for {job.engine}"
                )
            facts = await to_thread.run_sync(current_node_facts)
            try:
                # A worker shutting down (a node stop, or a master change that
                # replaces this worker) must not wait out a download measured
                # in minutes: the thread is abandoned on cancellation and told
                # to end its commands, and the next worker plans the install
                # again for any instance still waiting.
                if job.engine == "vllm":
                    await to_thread.run_sync(
                        lambda: install_vllm_on_demand(
                            facts,
                            stop=stop,
                            run=stoppable_runner(stop),
                            expected_build=job.expected_build,
                        ),
                        abandon_on_cancel=True,
                    )
                elif job.engine == "audio_cpp_speech":
                    await to_thread.run_sync(
                        lambda: install_audio_cpp_speech_on_demand(
                            job.resolved_backend, job.expected_build
                        ),
                        abandon_on_cancel=True,
                    )
                elif job.engine == "mlx_video":
                    backend, build = job.resolved_backend, job.expected_build
                    if backend is None or build is None:
                        raise MlxVideoInstallError(
                            "the placement check",
                            "native video placement lacks backend/build identity",
                        )
                    await to_thread.run_sync(
                        lambda: install_mlx_video(backend, build, stop=stop),
                        abandon_on_cancel=True,
                    )
                elif job.engine == "stable_diffusion_cpp":
                    backend, build = job.resolved_backend, job.expected_build
                    if backend is None or build is None:
                        raise ImageEngineInstallError(
                            "the placement check",
                            "native image placement lacks backend/build identity",
                        )
                    await to_thread.run_sync(
                        lambda: install_native_image(
                            backend, build, hardware_class_inventory(facts), stop=stop
                        ),
                        abandon_on_cancel=True,
                    )
                elif (
                    job.engine == "comfy"
                    and extension_payload(job.expected_build) is not None
                ):
                    backend, build = job.resolved_backend, job.expected_build
                    if backend is None or build is None:
                        raise ComfyInstallError(
                            "the placement check",
                            "Comfy overlay placement lacks backend/build identity",
                        )
                    await to_thread.run_sync(
                        lambda: prepare_comfy_extension(
                            facts, build, backend, stop=stop, run=stoppable_runner(stop)
                        ),
                        abandon_on_cancel=True,
                    )
                else:
                    await to_thread.run_sync(
                        lambda: install_comfy_on_demand(
                            facts, run=stoppable_runner(stop)
                        ),
                        abandon_on_cancel=True,
                    )
            except anyio.get_cancelled_exc_class():
                stop.set()
                raise
            refreshed_facts = await to_thread.run_sync(refresh_node_facts)
            derivation = await to_thread.run_sync(current_backend_derivation)
            still_on_demand = any(
                engine_of(tag) == job.engine for tag in derivation.on_demand_backends
            )
            installed = any(
                engine_of(tag) == job.engine for tag in derivation.installed_backends
            )
            # Native preparation has already verified this instance's exact
            # build and GPU. A retained build can be ready while the newer
            # process-wide default remains on demand.
            if job.engine == "audio_cpp_speech":
                # Lanes install one at a time, so another lane of this engine
                # may still be on offer. What must hold is that the placed
                # lane now runs the placed build.
                if (
                    job.resolved_backend not in derivation.installed_backends
                    or engine_build_inventory(
                        derivation.installed_backends, refreshed_facts
                    ).get(job.resolved_backend or "")
                    != job.expected_build
                ):
                    raise AudioCppSpeechInstallError(
                        "the engine check",
                        "the installed speech engine does not report the placed "
                        "lane and build on this node",
                    )
            elif job.engine != "stable_diffusion_cpp" and (
                still_on_demand or not installed
            ):
                raise ComfyInstallError(
                    "the engine check",
                    "the installed engine does not report as usable on this node",
                )
            if (
                job.engine == "mlx_video"
                and refreshed_facts.mlx_video_build_identity != job.expected_build
            ):
                raise MlxVideoInstallError(
                    "the engine check",
                    "installed video build differs from the exact placement identity",
                )
            self._on_demand_backends = derivation.on_demand_backends
            await self._publish_fresh_node_resources()
            job.succeeded = True
        except (
            AudioCppSpeechInstallError,
            ComfyInstallError,
            ImageEngineInstallError,
            MlxVideoInstallError,
            VllmInstallError,
        ) as error:
            failure_step = error.step
            logger.error(
                f"Engine {job.engine} install failed at {error.step}: {error.detail}"
            )
        except Exception as error:  # noqa: BLE001 - each waiter gets one explained failure
            failure_step = "the engine install"
            logger.opt(exception=error).error("Engine install failed")
        await self._release_engine_install_waiters(job, failure_step)

    async def _run_engine_package_install(self, job: _EngineInstallJob) -> None:
        """Install one engine package a placement named, then release its waiters.

        The package build is the one the placement was stamped with. After
        the install the node's facts are read again, and the job succeeds
        only when the node now holds exactly that build as the active one.

        Side effects: downloads, installs and activates the package,
        refreshes the facts snapshot and the cached on-demand backends, and
        publishes fresh node resources.
        """
        from skulk.engines.on_demand import (
            EnginePackageInstallError,
            install_engine_package_on_demand,
        )
        from skulk.facts import (
            current_backend_derivation,
            current_node_facts,
            refresh_node_facts,
        )

        failure_step: str | None = None
        stop = threading.Event()
        try:
            backend, build = job.resolved_backend, job.expected_build
            if backend is None or build is None:
                raise EnginePackageInstallError(
                    "the placement check",
                    "engine package placement lacks backend/build identity",
                )
            from skulk.engines.profile_authority import check_worker_profile

            facts = await to_thread.run_sync(current_node_facts)
            previous = facts.engine_package_builds.get(backend)
            initial_pins = self._worker_engine_package_pins().get(self.node_id, {})

            def before_activation(
                installed: InstalledEngine, active: str | None
            ) -> None:
                slot = f"{installed.claims.engine_id}:{installed.claims.lane}"
                waiters = tuple(job.waiters)
                if not waiters or active not in (previous, build):
                    raise EnginePackageInstallError(
                        "activation", "active build or placement changed"
                    )
                for instance_id in waiters:
                    instance = self.state.instances.get(instance_id)
                    if instance is None:
                        raise EnginePackageInstallError(
                            "activation", "placement withdrawn"
                        )
                    check_worker_profile(
                        instance,
                        self.node_id,
                        installed,
                        active=active,
                        state=self.state,
                        telemetry=self._telemetry_view,
                        activating=True,
                    )
                    if self.state.instances.get(instance_id) != instance:
                        raise EnginePackageInstallError(
                            "activation", "placement changed"
                        )
                if (
                    stop.is_set()
                    or getattr(self, "_shutdown_requested", False)
                    or tuple(job.waiters) != waiters
                    or self._worker_engine_package_pins()
                    .get(self.node_id, {})
                    .get(slot)
                    != initial_pins.get(slot)
                ):
                    raise EnginePackageInstallError(
                        "activation", "pin or placement changed"
                    )

            try:
                await to_thread.run_sync(
                    lambda: install_engine_package_on_demand(
                        backend,
                        build,
                        facts,
                        stop=stop,
                        before_activation=before_activation,
                    ),
                    abandon_on_cancel=True,
                )
            except anyio.get_cancelled_exc_class():
                stop.set()
                raise
            refreshed_facts = await to_thread.run_sync(refresh_node_facts)
            derivation = await to_thread.run_sync(current_backend_derivation)
            if (
                refreshed_facts.engine_package_builds.get(backend) != build
                or backend not in derivation.installed_backends
            ):
                raise EnginePackageInstallError(
                    "the engine check",
                    "the installed package does not report as usable on this node",
                )
            self._on_demand_backends = derivation.on_demand_backends
            await self._publish_fresh_node_resources()
            job.succeeded = True
        except EnginePackageInstallError as error:
            failure_step = error.step
            logger.error(
                f"Engine package {job.engine} install failed at {error.step}: {error.detail}"
            )
        except Exception as error:  # noqa: BLE001 - each waiter gets one explained failure
            failure_step = "the engine install"
            logger.opt(exception=error).error("Engine package install failed")
        await self._release_engine_install_waiters(job, failure_step)

    async def _release_engine_install_waiters(
        self, job: _EngineInstallJob, failure_step: str | None
    ) -> None:
        """Mark a finished install job and answer every instance waiting on it."""
        job.finished = True
        waiters = dict(job.waiters)
        job.waiters.clear()
        for instance_id, task_id in waiters.items():
            if job.succeeded:
                await self.event_sender.send(
                    TaskStatusUpdated(task_id=task_id, task_status=TaskStatus.Complete)
                )
                continue
            await self.event_sender.send(
                TaskStatusUpdated(task_id=task_id, task_status=TaskStatus.Failed)
            )
            if instance_id in self.state.instances:
                await self._give_up_on_instance(
                    instance_id,
                    _engine_install_failure_message(failure_step, job.engine),
                    error_code="engine_install_failed",
                )

    async def _keep_engine_package_list_fresh(self) -> None:
        """Keep what this node says about engine packages true for its life.

        Two things can change it while the node runs. The store may publish a
        newer package list: the node asks a minute after start and hourly
        after that, unless it may not install packages (installs or packages
        turned off). And Settings may change which builds the
        cluster follows or turn packages off or on: that is read from the
        node's saved settings every minute, with no network access, so a
        change made in Settings takes effect without a restart.

        The node's facts are read again only when the packages it holds or
        would offer changed. Every failure is quiet: the node keeps reporting
        what it reported before.
        """
        from skulk.engines.offer_store import package_facts
        from skulk.engines.on_demand import (
            on_demand_gates_pass,
            refresh_engine_package_list,
        )
        from skulk.facts import (
            current_backend_derivation,
            current_node_facts,
            refresh_node_facts,
        )
        from skulk.shared.backends import engine_packages_disabled

        packages_off = await to_thread.run_sync(engine_packages_disabled)
        next_list_refresh = (
            anyio.current_time() + _ENGINE_PACKAGE_LIST_FIRST_REFRESH_SECONDS
        )
        while True:
            await anyio.sleep(_ENGINE_PACKAGE_SETTINGS_CHECK_SECONDS)
            try:
                if (
                    anyio.current_time() >= next_list_refresh
                    and await to_thread.run_sync(on_demand_gates_pass)
                ):
                    next_list_refresh = (
                        anyio.current_time() + _ENGINE_PACKAGE_LIST_REFRESH_SECONDS
                    )
                    await to_thread.run_sync(
                        refresh_engine_package_list,
                        abandon_on_cancel=True,
                    )
                off_now = await to_thread.run_sync(engine_packages_disabled)
                switched = off_now != packages_off
                packages_off = off_now
                facts = await to_thread.run_sync(current_node_facts)
                refreshed = await to_thread.run_sync(package_facts, facts)
                if switched or refreshed != facts:
                    await to_thread.run_sync(refresh_node_facts)
                    derivation = await to_thread.run_sync(current_backend_derivation)
                    self._on_demand_backends = derivation.on_demand_backends
                    await self._publish_fresh_node_resources()
            except Exception as error:  # noqa: BLE001 - optional engine packages must never stop a worker
                logger.opt(exception=error).debug(
                    "Engine package check failed; keeping the current report"
                )

    async def _publish_fresh_node_resources(self) -> None:
        """Advertise this node's resources now rather than at the next poll."""
        if self._telemetry_sender is None:
            return
        resources = await self._gather_node_resources()
        await self._telemetry_sender.send(
            NodeTelemetry(node_id=self.node_id, info=resources)
        )

    async def _plan_next_task_with_staging_guard(self) -> Task | None:
        """Plan one task while excluding runtime staging eviction.

        Most task kinds can safely leave the guard after planning because an
        existing runner already protects every lazily loaded model directory.
        ``CreateRunner`` is different: its model is not represented in
        ``self.runners`` until registration. Handle that task completely under
        the guard so an eviction snapshot occurs either before planning (where
        the stale-download gate suppresses it) or after registration (where
        ``_models_in_use`` protects it).
        """

        async with self._staging_runner_transition_lock:
            if self._stale_downloads_pending_reset:
                await self._reset_stale_downloads_from_state()
                if self._state_still_advertises_evicted_downloads():
                    # The DownloadPending resets round-trip through the
                    # master before our replicated state drops the stale
                    # DownloadCompleted entries; planning against the stale
                    # state could dispatch a load straight at deleted files.
                    self._stale_reset_wait_ticks += 1
                    if self._stale_reset_wait_ticks <= _STALE_RESET_MAX_WAIT_TICKS:
                        return None
                    logger.warning(
                        "Worker: stale download resets have not applied "
                        f"after {_STALE_RESET_MAX_WAIT_TICKS} planning "
                        "ticks; resuming planning anyway (the coordinator "
                        "self-heals missing files at download time)"
                    )
                    self._stale_downloads_pending_reset.clear()
                    self._stale_resets_sent.clear()
                    self._stale_downloads_awaiting_completion.clear()
                    self._stale_reset_wait_ticks = 0

            task: Task | None = plan(
                self.node_id,
                self.runners,
                self._effective_downloads(),
                self.state.instances,
                self.state.runners,
                self.state.tasks,
                self.input_chunk_buffer,
                self._speech_media_ready,
                self._reference_media_ready,
                on_demand_backends=self._on_demand_backends,
                runner_creation_pending=frozenset(self._demucs_creations)
                | frozenset(self._native_music_creations),
                separation_media_ready=self._separation_inputs.ready_commands()
                if self._separation_inputs is not None
                else frozenset(),
                native_music_media_ready=self._native_music_media.ready_commands(),
                engine_install_requested=frozenset(self._engine_install_tasks),
                engine_install_ready=frozenset(
                    instance_id
                    for instance_id, task_id in self._engine_install_tasks.items()
                    if (install_task := self.state.tasks.get(task_id)) is not None
                    and install_task.task_status == TaskStatus.Complete
                ),
            )
            if not isinstance(task, CreateRunner):
                return task

            logger.info(f"Worker plan: {_summarize_worker_task(task)}")
            assert task.task_status
            await self.event_sender.send(TaskCreated(task_id=task.task_id, task=task))
            await self._execute_create_runner(task)
            return None

    async def _execute_create_runner(self, task: CreateRunner) -> None:
        """Validate and register one planned runner under the staging guard."""

        try:
            _require_worker_model_execution_identity(
                task.bound_instance.bound_shard.model_card,
                self.state,
            )
        except PermissionError as error:
            message = _model_load_trust_failure_message(error)
            logger.error(message)
            await self.event_sender.send(
                TaskStatusUpdated(
                    task_id=task.task_id,
                    task_status=TaskStatus.Failed,
                )
            )
            await self._give_up_on_instance(
                task.instance_id,
                _model_trust_instance_failure_message(
                    task.bound_instance.bound_shard.model_card.model_id
                ),
                error_code="model_trust_rejected",
            )
            return

        card = task.bound_instance.bound_shard.model_card
        if card.music is not None and card.music.native is not None:
            # Native admission needs its actual library/device observation and
            # complete three-pool policy, not the generic text-shard fit guard.
            if task.instance_id not in self._native_music_creations:
                self._native_music_creations[task.instance_id] = task
                self._tg.start_soon(self._complete_native_music_runner_creation, task)
            return

        # The local fit guard sizes a shard's footprint against this node's
        # memory, but an RPC placement's shares are decided by llama.cpp at
        # load (the driver's shard nominally spans ALL layers and a donor holds
        # none), so per-shard sizing is meaningless here. Pooled admission
        # already used the strict per-node VRAM figure; a genuine misfit fails
        # at llama-server load and the crash cascade recovers (#328).
        fit_error = (
            None
            if isinstance(task.bound_instance.instance, LlamaRpcInstance)
            else self._local_shard_fit_error(
                task.bound_instance.bound_shard,
                task.bound_instance.instance.context_token_limit,
            )
        )
        if fit_error is not None:
            logger.error(fit_error)
            await self.event_sender.send(
                TaskStatusUpdated(task_id=task.task_id, task_status=TaskStatus.Failed)
            )
            # Memory refusal (not a crash/wedge): ask the master to re-place
            # wider instead of silently deleting (#290).
            if self._crash_breaker.record(task.instance_id):
                await self._refuse_instance_placement(task.instance_id, fit_error)
            return

        if task.bound_instance.is_separation_model:
            self._demucs_creations[task.instance_id] = task
            self._tg.start_soon(self._complete_demucs_runner_creation, task)
            return
        self._create_supervisor(task)
        await self.event_sender.send(
            TaskStatusUpdated(task_id=task.task_id, task_status=TaskStatus.Complete)
        )

    async def _complete_native_music_runner_creation(self, task: CreateRunner) -> None:
        """Prepare current native resources and transfer exact reader/guard ownership.

        Every creation, including restored placements, refreshes the actual
        library math/memory probe through the persistent verified cache. Model
        sources remain lazy until normal DownloadModel and LoadModel. Staging
        serializes the final placement/trust/commitment check with ownership
        transfer; cancellation or failure before that transfer releases custody.
        """
        with anyio.CancelScope() as creation_scope:
            self._native_music_creation_scopes[task.instance_id] = creation_scope
            fence: SourceReadFence | None = None
            preparation_request = CommandId()
            expires_at = time.time() + 30 * 60
            self._native_music_creation_requests[task.instance_id] = preparation_request
            try:
                if (
                    self.state.instances.get(task.instance_id)
                    != task.bound_instance.instance
                ):
                    await self.event_sender.send(
                        TaskStatusUpdated(
                            task_id=task.task_id,
                            task_status=TaskStatus.Cancelled,
                        )
                    )
                    return
                bound = task.bound_instance
                shard = bound.bound_shard
                backend, build, policy = (
                    shard.resolved_backend,
                    shard.resolved_engine_build,
                    shard.native_music_policy,
                )
                if (
                    policy is None
                    or backend is None
                    or build is None
                    or backend != policy.backend
                    or build != "ace_step@sha256:" + policy.payload_sha256
                    or bound.bound_node_id != self.node_id
                ):
                    raise ValueError(
                        "Native music placement lacks its exact local execution policy"
                    )
                package = select_ace_step_package(
                    self._ace_step_platforms, device=policy.execution.device
                )
                if package.build_identity != build:
                    raise ValueError(
                        "Native music placement differs from this host's fixed inventory"
                    )
                async with self._native_music_preparation_scope(expires_at):
                    runtime = await self._ace_step_preparation.prepare(
                        preparation_request,
                        package,
                        device=policy.execution.device,
                        expires_at=expires_at,
                        progress=lambda phase: logger.debug(
                            "Native music creation preparation: {}", phase
                        ),
                    )
                    await self._publish_fresh_node_resources()
                    root = (
                        self._native_music_media.readers_root
                        / separation_reader_key(task.instance_id, bound.bound_runner_id)
                    )
                    fence = await self._native_music_media.prepare_reader(root)
                    async with self._staging_runner_transition_lock:
                        observed = await self._gather_node_resources()
                        if self.state.instances.get(task.instance_id) != bound.instance:
                            await self.event_sender.send(
                                TaskStatusUpdated(
                                    task_id=task.task_id,
                                    task_status=TaskStatus.Cancelled,
                                )
                            )
                            return
                        _require_worker_model_execution_identity(
                            shard.model_card, self.state
                        )
                        # Worker prepares are serialized through this handoff,
                        # but shutdown can still withdraw the manager. Retain the
                        # final exact-identity fence before transferring its path.
                        if (
                            self._ace_step_manager.prepared_runtime(backend, build)
                            != runtime
                        ):
                            raise ValueError(
                                "Native music library ownership changed during creation"
                            )
                        assessment = assess_native_music_placement(
                            shard.model_card,
                            backend,
                            self.node_id,
                            observed,
                            self.state.instances,
                            now_unix_ms=int(time.time() * 1000),
                            excluded_instance=bound.instance,
                            package_needs=self.state.engine_package_needs,
                        )
                        if assessment.policy != policy:
                            raise ValueError(
                                "Native music placement policy differs from current card/library math"
                            )
                        if assessment.refusal is not None:
                            raise ValueError(assessment.refusal)
                        context = NativeMusicRunnerContext(
                            runtime,
                            root,
                            self._native_music_media.source_root,
                            fence,
                            resource_guard=NativeMusicHostGuard(
                                budget=assessment.estimate.process_budget(),
                                host_total_bytes=assessment.capacity.host_total_bytes,
                                unified=assessment.capacity.device_memory_kind
                                == "unified",
                            ),
                        )
                        self._create_supervisor(task, native_music_context=context)
                        fence = None  # The supervisor owns the parent descriptor now.
                await self.event_sender.send(
                    TaskStatusUpdated(
                        task_id=task.task_id,
                        task_status=TaskStatus.Complete,
                    )
                )
            except anyio.get_cancelled_exc_class():
                raise
            except Exception as error:  # noqa: BLE001 - settle one instance without failing the Worker
                if (
                    self.state.instances.get(task.instance_id)
                    != task.bound_instance.instance
                ):
                    await self.event_sender.send(
                        TaskStatusUpdated(
                            task_id=task.task_id,
                            task_status=TaskStatus.Cancelled,
                        )
                    )
                    return
                logger.opt(exception=error).warning(
                    "Native music runner preparation failed"
                )
                # Failed revalidation must not leave old readiness advertised.
                try:
                    await self._publish_fresh_node_resources()
                except Exception:
                    logger.exception(
                        "Could not publish native music resource withdrawal"
                    )
                await self.event_sender.send(
                    TaskFailed(
                        task_id=task.task_id,
                        error_type="native_music_unavailable",
                        error_message="Native music package/device, memory policy or reader ownership failed; inspect worker diagnostics and retry this configuration.",
                    )
                )
                if task.instance_id in self.state.instances:
                    await self._give_up_on_instance(
                        task.instance_id,
                        "Native music preparation or admission failed; inspect worker diagnostics and retry this configuration.",
                        error_code="engine_install_failed",
                    )
            finally:
                if fence is not None:
                    fence.close()
                self._native_music_creations.pop(task.instance_id, None)
                self._native_music_creation_requests.pop(task.instance_id, None)
                self._native_music_creation_scopes.pop(task.instance_id, None)
        if creation_scope.cancelled_caught and task.task_id in self.state.tasks:
            await self.event_sender.send(
                TaskStatusUpdated(
                    task_id=task.task_id,
                    task_status=TaskStatus.Cancelled,
                )
            )

    async def _prepare_separation_reader(self, root: Path) -> SourceReadFence:
        """Reconcile old sources/results before the new model holds its reader fence.

        Keep the exclusive source-service owner across both acquisitions. It
        prevents another Worker from activating source readers in the gap, while
        stale cleanup independently takes each kernel reader fence. The new
        model must not hold that fence yet or it would block its own recovery.
        """
        deadline = time.monotonic() + 30
        async with self._separation_init_lock:
            await separation_file_effect(self._open_separation_sources)
        observed = await acquire_source_read_fence(root)
        observed.close()
        assert self._separation_sources is not None
        await separation_file_effect(self._separation_sources.recover_stale)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                "native source reconciliation exceeded its complete budget"
            )
        return await acquire_source_read_fence(root, timeout_seconds=remaining)

    async def _complete_demucs_runner_creation(self, task: CreateRunner) -> None:
        """Prepare a restored placement off-loop without blocking other planning.

        A restarted worker has no trusted in-memory library observation. Verify
        its cached exact runtime before spawn, then recheck current placement,
        trust and memory. First mounts still download weights through the normal
        idle-runner lifecycle; the child resolves them only at LoadModel.
        """
        context: SeparationRunnerContext | None = None
        try:
            bound = task.bound_instance
            shard = bound.bound_shard
            backend, build = shard.resolved_backend, shard.resolved_engine_build
            if backend not in {"demucs-cpu", "demucs-metal"} or build is None:
                raise ValueError(
                    "native placement has no implemented explicit package/device"
                )
            device = "mps" if backend == "demucs-metal" else "cpu"
            package = select_demucs_package(self._demucs_platforms, device=device)
            if package.build_identity != build:
                raise ValueError(
                    "native placement build differs from this host's fixed inventory"
                )
            try:
                runtime = self._demucs_manager.prepared_runtime(backend, build)
            except DemucsBuildMismatchError:
                runtime = await self._demucs_preparation.prepare(
                    CommandId(),
                    package,
                    device=device,
                    expires_at=time.time() + 30 * 60,
                    progress=lambda phase: logger.debug(
                        "restored native separation preparation: {}", phase
                    ),
                )
                await self._publish_fresh_node_resources()
            root = SKULK_SEPARATION_OUTPUT_DIR / separation_reader_key(
                task.instance_id, bound.bound_runner_id
            )
            fence = await self._prepare_separation_reader(root)
            context = SeparationRunnerContext(
                runtime, root, SKULK_SEPARATION_INPUT_DIR, fence
            )
            async with self._staging_runner_transition_lock:
                if self.state.instances.get(task.instance_id) != bound.instance:
                    await self.event_sender.send(
                        TaskStatusUpdated(
                            task_id=task.task_id, task_status=TaskStatus.Cancelled
                        )
                    )
                    return
                _require_worker_model_execution_identity(shard.model_card, self.state)
                fit = self._local_shard_fit_error(
                    shard, bound.instance.context_token_limit
                )
                if fit is not None:
                    raise ValueError(
                        "native placement no longer fits current available memory"
                    )
                self._create_supervisor(task, separation_context=context)
                context = None  # The supervisor owns the parent descriptor now.
            await self.event_sender.send(
                TaskStatusUpdated(task_id=task.task_id, task_status=TaskStatus.Complete)
            )
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as error:  # noqa: BLE001 - settle this instance without failing the worker
            logger.opt(exception=error).warning(
                "Native separation runner preparation failed"
            )
            await self.event_sender.send(
                TaskFailed(
                    task_id=task.task_id,
                    error_type="native_separation_unavailable",
                    error_message="Native separator package/device verification or reader ownership failed; inspect worker diagnostics and retry.",
                )
            )
            if task.instance_id in self.state.instances:
                await self._give_up_on_instance(
                    task.instance_id,
                    "Native separator preparation failed; inspect worker diagnostics and retry this configuration.",
                    error_code="engine_install_failed",
                )
        finally:
            if context is not None:
                context.source_fence.close()
            self._demucs_creations.pop(task.instance_id, None)

    async def shutdown(self) -> None:
        """Request retirement and wait for startup, tasks and owned cleanup to drain.

        Safe before a scheduled run starts, during off-loop initialization and
        after an earlier shutdown. No replacement may outlive this join boundary.
        """
        self._shutdown_requested = True
        if self._run_scope is not None:
            self._run_scope.cancel()
        await self._stopped.wait()

    async def _start_runner_task(self, task: Task):
        if (instance := self.state.instances.get(task.instance_id)) is not None:
            runner_id = instance.shard_assignments.node_to_runner[self.node_id]
            shard = instance.shard(runner_id)
            runner = self.runners[runner_id]
            if isinstance(task, LoadModel) and shard is not None:
                try:
                    _require_worker_model_execution_identity(
                        shard.model_card,
                        self.state,
                    )
                    if (
                        shard.model_card.music is not None
                        and shard.model_card.music.native is not None
                    ):
                        # Native data can live in a recorded installed generation
                        # with no generic normalized-name alias. Preflight must
                        # use the same exact primary selection as deferred load;
                        # otherwise a complete cold cache fails before binding.
                        native_card = shard.model_card
                        revision = native_card.source_revision
                        if revision is None:
                            raise FileNotFoundError(
                                "native music primary source has no pinned revision"
                            )
                        model_directory = await to_thread.run_sync(
                            lambda: resolve_native_music_source_directory(
                                native_card,
                                str(native_card.artifact_repository),
                                revision,
                                require_card_identity=True,
                            )
                        )
                        if model_directory is None:
                            raise FileNotFoundError(
                                "native music primary source is not installed"
                            )
                    elif (
                        shard.model_card.separation is not None
                        and self._staging_config is not None
                        and not self._staging_config.enabled
                    ):
                        # The separator can load directly from a canonical
                        # bundle generation; preflight must resolve the same
                        # exact card as its deferred runner loader. Staged
                        # copies retain the current-catalog adoption below.
                        model_directory = build_model_path(
                            shard.model_card.model_id,
                            shard.model_card.source_revision,
                            expected_card=shard.model_card,
                        )
                    else:
                        model_directory = build_model_path(
                            shard.model_card.model_id,
                            shard.model_card.source_revision,
                        )
                    await _require_installed_artifact_for_load(
                        model_directory,
                        shard.model_card,
                    )
                    if shard.engine_profile is not None:
                        from skulk.engines.inventory import installed_engine_for_backend
                        from skulk.engines.profile_authority import check_worker_profile
                        from skulk.provisioning.engine_install import (
                            active_engine_generation,
                        )

                        previous_load = self._loaded_profiles.get(task.instance_id)

                        def check_profile() -> None:
                            root = (
                                self._worker_engine_packages_root()
                                or SKULK_ENGINES_DIR / "packages"
                            )
                            try:
                                installed = installed_engine_for_backend(
                                    shard.resolved_backend or "",
                                    shard.resolved_engine_build,
                                    root=root,
                                )
                                if not installed:
                                    raise ValueError("worker_build_unavailable")
                                active = active_engine_generation(
                                    installed.claims.engine_id,
                                    installed.claims.lane,
                                    root=root,
                                )
                                check_worker_profile(
                                    instance,
                                    self.node_id,
                                    installed,
                                    active=active,
                                    state=self.state,
                                    telemetry=self._telemetry_view,
                                    activating=False,
                                    previous_load=previous_load,
                                )
                            except Exception as error:
                                raise PermissionError(
                                    "Engine profile changed. Replan this placement."
                                ) from error

                        await to_thread.run_sync(check_profile)
                except (FileNotFoundError, PermissionError) as error:
                    message = (
                        _model_files_incomplete_message(error)
                        if isinstance(error, FileNotFoundError)
                        else _model_load_trust_failure_message(error)
                    )
                    logger.error(message)
                    failed = RunnerFailed(error_message=message)
                    runner.status = failed
                    await self.event_sender.send(
                        RunnerStatusUpdated(
                            runner_id=runner_id,
                            runner_status=failed,
                        )
                    )
                    await self.event_sender.send(
                        TaskStatusUpdated(
                            task_id=task.task_id,
                            task_status=TaskStatus.Failed,
                        )
                    )
                    return
            if (
                isinstance(task, LoadModel)
                and shard is not None
                # Same bypass as the CreateRunner guard: an RPC driver's
                # bookkeeping shard nominally spans ALL layers, but llama.cpp
                # splits the actual allocation across the donors at load, so
                # sizing the whole model against this node refuses exactly the
                # pooled-only placements the feature exists for. Pooled
                # admission already checked the strict per-node VRAM figures;
                # a genuine misfit fails at llama-server load and the crash
                # cascade recovers (#328).
                and not isinstance(instance, LlamaRpcInstance)
            ):
                # Re-check fit at load dispatch. The CreateRunner guard runs
                # before download and before any concurrently-placed instance
                # has loaded, so this is the last accurate point - current free
                # memory now reflects those other loads - to refuse before the
                # runner allocates and risks an OOM-abort that leaks GPU memory.
                engine_estimate: NormalizedEngineEstimate | None = None
                stated_primary_need: Memory | None = None
                if package_engine_of(shard.resolved_backend or "") is not None:
                    engine_estimate = await self._engine_package_stated_need(
                        instance, shard
                    )
                    current = self.state.instances.get(task.instance_id)
                    if (
                        current != instance
                        or (
                            shard.engine_profile is not None
                            and (
                                current is not instance
                                or runner.bound_instance.instance is not instance
                            )
                        )
                        or self.runners.get(runner_id) is not runner
                    ):
                        # The placement changed while the engine was being
                        # asked. The created task is closed, and planning
                        # runs again on current state.
                        await self.event_sender.send(
                            TaskStatusUpdated(
                                task_id=task.task_id,
                                task_status=TaskStatus.Cancelled,
                            )
                        )
                        return
                    if engine_estimate is not None:
                        admitted_pool: Literal["gpu", "host"] = (
                            "gpu"
                            if backend_offloads_to_vram(shard.resolved_backend or "")
                            else "host"
                        )
                        stated_bytes = engine_estimate.stated_bytes_for_pool(
                            admitted_pool
                        )
                        if stated_bytes is not None:
                            stated_primary_need = Memory.from_bytes(stated_bytes)
                fit_error = self._local_shard_fit_error(
                    shard,
                    instance.context_token_limit,
                    engine_estimate=engine_estimate,
                    loading=True,
                )
                if fit_error is not None:
                    logger.error(fit_error)
                    await self.event_sender.send(
                        TaskStatusUpdated(
                            task_id=task.task_id, task_status=TaskStatus.Failed
                        )
                    )
                    # Memory refusal (not a crash/wedge): ask the master to
                    # re-place wider instead of silently deleting (#290).
                    if self._crash_breaker.record(task.instance_id):
                        await self._refuse_instance_placement(
                            task.instance_id, fit_error
                        )
                    return
                if (
                    stated_primary_need is not None
                    and self.state.engine_package_needs.get(runner_id)
                    != stated_primary_need.in_bytes
                ):
                    # The load is going ahead. The master reserved this
                    # placement on its own estimate; tell it what the engine
                    # said, so a later placement on this node is not admitted
                    # against memory this load is about to take. Sent once
                    # per figure, so a reload does not grow the event log.
                    await self.event_sender.send(
                        EnginePackageNeedStated(
                            runner_id=runner_id,
                            need_bytes=stated_primary_need.in_bytes,
                        )
                    )
            logger.info(
                "Dispatching worker task "
                f"({_summarize_worker_task(task)}, "
                f"target_runner_id={runner_id}, "
                f"device_rank={shard.device_rank if shard is not None else 'unknown'}, "
                f"world_size={shard.world_size if shard is not None else 'unknown'})"
            )
            if isinstance(task, RealtimeAudioTranscription):
                command_id = task.command_id
                try:
                    await runner.start_task(task)
                    # The runner acknowledges before entering its receive loop.
                    # Flush while ingress still buffers, then publish the direct
                    # route only once no older frame remains. This preserves
                    # order and prevents a full IPC queue from blocking task
                    # dispatch before the runner can drain it.
                    while command_id not in self._realtime_finished_commands:
                        pending = self._realtime_audio_pending.pop(command_id, [])
                        self._realtime_audio_pending_bytes.pop(command_id, None)
                        self._realtime_audio_pending_since.pop(command_id, None)
                        if not pending:
                            self._realtime_runner_by_command[command_id] = runner
                            break
                        terminal_forwarded = False
                        for frame in pending:
                            await runner.send_realtime_audio(frame)
                            if frame.kind != "chunk":
                                terminal_forwarded = True
                                break
                        if terminal_forwarded:
                            self._finish_realtime_command(command_id)
                            break
                except BaseException:
                    self._finish_realtime_command(command_id)
                    raise
                if task.task_id not in runner.in_progress:
                    self._finish_realtime_command(command_id)
                return
            await runner.start_task(task)

    def _create_supervisor(
        self,
        task: CreateRunner,
        *,
        separation_context: SeparationRunnerContext | None = None,
        native_music_context: NativeMusicRunnerContext | None = None,
    ) -> RunnerSupervisor:
        """Creates and stores a new AssignedRunner with initial downloading status."""
        shard = task.bound_instance.bound_shard
        logger.info(
            "Creating runner supervisor "
            f"(instance_id={task.instance_id}, "
            f"runner_id={task.bound_instance.bound_runner_id}, "
            f"node_id={task.bound_instance.bound_node_id}, "
            f"device_rank={shard.device_rank}, "
            f"world_size={shard.world_size}, "
            f"layers={shard.start_layer}:{shard.end_layer})"
        )
        # Context-admission ceiling (#145/#279 slice 2): the master computed
        # this once at placement time and stamped it into the event-sourced
        # placement decision, so every rank reads the identical value here.
        # Recomputing from node memory would now be non-deterministic - memory
        # moved to the last-write-wins telemetry plane and is no longer in the
        # ordered, replicated event log.
        context_token_limit = task.bound_instance.instance.context_token_limit
        logger.info(
            "Context admission limit for instance "
            f"{task.instance_id}: {context_token_limit} tokens"
        )
        runner = RunnerSupervisor.create(
            bound_instance=task.bound_instance,
            event_sender=self.event_sender.clone(),
            separation_context=separation_context,
            native_music_context=native_music_context,
            context_token_limit=context_token_limit,
            engine_package_awaited=awaited_engine_package(
                shard, self._on_demand_backends
            )
            is not None,
            data_sender=self._data_sender.clone()
            if self._data_sender is not None
            else None,
            trace_sender=self._trace_data_sender.clone()
            if self._trace_data_sender is not None
            else None,
            on_video_output=self._schedule_video_output_transfer,
            on_music_output=self._schedule_music_output_transfer,
            on_music_edit_output=self._schedule_music_edit_output_transfer,
            on_separation_output=self._schedule_separation_output_transfer,
        )
        self.runners[task.bound_instance.bound_runner_id] = runner
        self._tg.start_soon(runner.run)
        return runner

    def collect_runner_diagnostics(self) -> list[RunnerSupervisorDiagnostics]:
        """Return live read-only diagnostics for local runner supervisors."""

        return [runner.diagnostics() for runner in self.runners.values()]

    async def cancel_runner_task(
        self,
        runner_id: RunnerId,
        task_id: TaskId,
    ) -> RunnerTaskCancelResponse:
        """Request cooperative cancellation for one live task on one runner."""

        runner = self.runners.get(runner_id)
        if runner is None:
            raise KeyError(f"Runner not found on this node: {runner_id}")

        if task_id in runner.completed:
            return RunnerTaskCancelResponse(
                node_id=self.node_id,
                runner_id=runner_id,
                task_id=task_id,
                status="already_completed",
                message="Task already completed; no cancellation was sent.",
            )
        if task_id in runner.cancelled:
            return RunnerTaskCancelResponse(
                node_id=self.node_id,
                runner_id=runner_id,
                task_id=task_id,
                status="already_cancelled",
                message="Task was already marked cancelled on this runner.",
            )
        if task_id not in runner.in_progress and task_id not in runner.pending:
            raise KeyError(
                f"Task {task_id} is not pending or in progress on runner {runner_id}"
            )

        await runner.cancel_task(task_id)
        return RunnerTaskCancelResponse(
            node_id=self.node_id,
            runner_id=runner_id,
            task_id=task_id,
            status="cancel_requested",
            message=(
                "Cooperative cancellation requested on the live runner. "
                "Native or wedged work may continue until the runner observes it."
            ),
        )

    def _models_in_use(self) -> frozenset[str]:
        """Repo-form IDs of every model this node must keep staged.

        A live runner's model, including companion repos (MTP sidecar,
        assistant, split vision weights) of active models: no instance
        names them directly, but evicting one corrupts a live runner just
        the same - MLX loads weights lazily. Also every model, with its
        companions, that an instance placed on this node will load, whether
        or not its runner exists yet: a runner being retried comes back for
        exactly these files. An RPC donor never reads the model, so its
        shard protects nothing.
        """

        in_use: set[str] = set()
        for runner in self.runners.values():
            in_use.update(_staged_model_ids_for(runner.shard_metadata))
        for instance in self.state.instances.values():
            placed_runner_id = instance.shard_assignments.node_to_runner.get(
                self.node_id
            )
            placed_shard = (
                instance.shard(placed_runner_id)
                if placed_runner_id is not None
                else None
            )
            if placed_shard is not None:
                in_use.update(_staged_model_ids_for(placed_shard))
        # A store-backed download in progress has already created its
        # staging directory but no runner exists yet - a concurrent
        # teardown's budget pass must not delete a directory that is
        # actively being written.
        for progress in self._effective_downloads().get(self.node_id, []):
            if isinstance(progress, DownloadOngoing):
                in_use.update(_staging_model_ids(progress.shard_metadata.model_card))
        return frozenset(in_use)

    async def prepare_staging_transfer(
        self,
        shard: ShardMetadata,
        active_staging_model_ids: frozenset[str],
        additional_bytes: int,
    ) -> None:
        """Reclaim safe capacity immediately before one serialized transfer.

        ``ModelStoreClient`` computes the exact additional allocation from the
        registered artifact set after resolving the base or companion repo and
        calls this method while holding its per-node staging-transfer lock.
        Idle staged models are evicted least-recently-used until those bytes
        plus the operating-system reserve fit. Live runners, active downloads,
        the current base model, and every declared companion remain protected.

        Args:
            shard: Base or companion shard about to be staged.
            active_staging_model_ids: Repositories required by every download
                currently inside the store downloader. These remain protected
                until their complete base-plus-companion transaction exits.
            additional_bytes: Physical bytes this transfer is expected to add
                after resumable data and same-filesystem hardlinks are counted.

        Raises:
            StagingCapacityError: If capacity cannot be verified or reclaiming
                every idle staged model cannot preserve the safety reserve.
        """
        if (
            self._store_client is None
            or self._staging_config is None
            or not self._staging_config.enabled
        ):
            return
        if additional_bytes < 0:
            raise ValueError("additional_bytes must be non-negative")
        if additional_bytes == 0:
            # Same-filesystem staging uses hardlinks, and exact reuse writes no
            # file data. The reserve protects transfers that allocate model
            # bytes; it must not evict warm models or reject a zero-allocation
            # launch merely because the filesystem is already below the floor.
            return

        required_free_bytes = additional_bytes + MINIMUM_STAGING_FREE_DISK_BYTES
        try:
            async with self._staging_runner_transition_lock:
                protected_model_ids = (
                    self._models_in_use()
                    | active_staging_model_ids
                    | _staging_model_ids(shard.model_card)
                )
                report = await to_thread.run_sync(
                    self._enforce_staging_budget,
                    protected_model_ids,
                    required_free_bytes,
                    False,
                    True,
                )
                if report is not None:
                    await self._reset_download_state_for_evicted(report, shard)
        except Exception as error:
            logger.exception(
                "Worker: staging capacity preflight failed for "
                f"{shard.model_card.model_id}"
            )
            message = (
                f"Could not verify staging disk capacity for "
                f"{shard.model_card.model_id} ({type(error).__name__}). "
                "The download was not started to avoid filling the filesystem."
            )
            raise StagingCapacityError(message) from error
        if report is None:
            return
        if report.capacity_satisfied:
            if report.evicted_model_ids:
                logger.info(
                    "Worker: staging preflight evicted "
                    f"{len(report.evicted_model_ids)} idle model(s) and reclaimed "
                    f"{report.evicted_bytes / 2**30:.1f} GiB before downloading "
                    f"{shard.model_card.model_id}"
                )
            return

        available = report.free_bytes_after or 0
        message = (
            f"Insufficient staging disk capacity for {shard.model_card.model_id}: "
            f"need {required_free_bytes / 2**30:.1f} GiB free for the remaining "
            "model transfer and operating-system reserve, but only "
            f"{available / 2**30:.1f} GiB is available after evicting every idle "
            "staged model. Free disk space or choose another node."
        )
        logger.error(message)
        raise StagingCapacityError(message)

    async def _evict_staged_model(self, model_id: ModelId) -> None:
        """Remove this node's staged copy of a store-deleted model (#427).

        Unlike ``_maybe_evict_shard`` (LRU budget pass on teardown), this is a
        direct, unconditional eviction triggered by a ``StagedModelEvicted``
        broadcast. ``evict_shard`` is a no-op when nothing is staged here and
        never touches the store's canonical files; the apply() side already drops
        the model's download entries from State, so this only frees disk.
        """
        if self._store_client is None or self._staging_config is None:
            return
        cache_path = Path(self._staging_config.node_cache_path).expanduser()
        try:
            await self._store_client.evict_shard(model_id, cache_path)
        except Exception:
            logger.exception(
                f"Failed to evict staged model on store-delete (model_id={model_id})"
            )

    async def _maybe_evict_shard(self, shard: ShardMetadata | None) -> None:
        """Hold the staging cache to its recent-use budget after teardown.

        The torn-down model becomes an eviction candidate like any other
        not-in-use staged copy; the grace budget decides what actually goes
        (so repeated place/delete cycles of the same model do not re-pay
        the staging copy every time).
        """
        if (
            shard is None
            or self._store_client is None
            or self._staging_config is None
            or not self._staging_config.cleanup_on_deactivate
        ):
            return
        # The just-deactivated model was in use until this very moment -
        # refresh its last-use marker (and its companions') BEFORE the
        # budget pass, or a long-staged but heavily-used model sorts as
        # old and gets evicted despite being the most recently used thing
        # on the node (the downloader only touches markers when it runs,
        # and reuse from an existing DownloadCompleted skips it).
        self._touch_staged_model_and_companions(shard.model_card)
        # The walk + rmtree are synchronous filesystem work on potentially
        # tens of GB - run off the event loop so teardown doesn't stall
        # other worker tasks. The in-use snapshot is taken HERE, on the
        # loop thread: the threaded pass must not iterate self.runners /
        # self.state while the loop mutates them.
        async with self._staging_runner_transition_lock:
            models_in_use = self._models_in_use()
            report = await to_thread.run_sync(
                self._enforce_staging_budget, models_in_use
            )
            if report is None:
                return
            await self._reset_download_state_for_evicted(report, shard)

    async def _reset_download_state_for_evicted(
        self, report: StagingEvictionReport, deactivated_shard: ShardMetadata
    ) -> None:
        """Reset download status for EVERY evicted model on this node.

        The budget pass can evict models other than the one just torn down;
        leaving them DownloadCompleted in master state would make the
        planner skip re-staging and fail later loads. Shard metadata for
        the other models comes from this node's own download-status state.
        """
        if self._staging_config is None:
            return
        cache_path = Path(self._staging_config.node_cache_path).expanduser()
        # Keyed by forward-sanitized directory name: the report's model ids
        # are best-effort inverses of directory names and can be ambiguous
        # for ids containing "--" - sanitizing both sides forward makes the
        # match exact.
        own_downloads = {
            staging_directory_name(
                str(progress.shard_metadata.model_card.model_id)
            ): progress.shard_metadata
            for progress in self._effective_downloads().get(self.node_id, [])
        }
        deactivated_directory = staging_directory_name(
            str(deactivated_shard.model_card.model_id)
        )
        for evicted_model_id in report.evicted_model_ids:
            evicted_directory = staging_directory_name(evicted_model_id)
            shard_metadata = (
                deactivated_shard
                if evicted_directory == deactivated_directory
                else own_downloads.get(evicted_directory)
            )
            self._stale_downloads_pending_reset.add(evicted_directory)
            if shard_metadata is None:
                # This can be either a companion repo, which is never
                # advertised independently, or a just-completed transfer
                # whose event has not reached our local state yet. Retain the
                # marker for one stale-reset window so a delayed completion
                # cannot make the planner load files this pass deleted.
                self._stale_downloads_awaiting_completion.setdefault(
                    evicted_directory, 0
                )
                continue
            self._stale_downloads_awaiting_completion.pop(evicted_directory, None)
            pending = DownloadPending(
                shard_metadata=shard_metadata,
                node_id=self.node_id,
                model_directory=str(cache_path / evicted_model_id.replace("/", "--")),
                attempt_id=DownloadAttemptId(),
            )
            await self.event_sender.send(
                NodeDownloadProgress(download_progress=pending)
            )
            self._stale_resets_sent.add(evicted_directory)

    def _touch_staged_model_and_companions(self, card: ModelCard) -> None:
        """Refresh .last_used for a model (and companions) just taken out of use."""
        if self._staging_config is None:
            return
        cache_path = Path(self._staging_config.node_cache_path).expanduser()
        for model_id in _staging_model_ids(card):
            staged_dir = cache_path / model_id.replace("/", "--")
            if staged_dir.is_dir():
                touch_last_used(staged_dir)

    def _enforce_staging_budget(
        self,
        models_in_use: frozenset[str],
        required_free_bytes: int = 0,
        enforce_recent_budget: bool = True,
        fail_on_error: bool = False,
        protect_used_since: float | None = None,
    ) -> StagingEvictionReport | None:
        """Run one staging-budget or capacity enforcement pass.

        ``models_in_use`` is snapshotted by the caller on the event-loop
        thread - this method may run in a worker thread and must not touch
        the loop's mutable structures. Lifecycle callers keep the historical
        best-effort behavior; capacity callers set ``fail_on_error`` because
        starting a download after an unverifiable safety check risks ENOSPC.
        """
        if self._staging_config is None or not self._staging_config.enabled:
            return None
        staging_root = Path(self._staging_config.node_cache_path).expanduser()
        # A store host configured for direct loading points node_cache_path
        # at the CANONICAL store directory (a common override that was safe
        # under the old no-cleanup default). Eviction there would delete the
        # cluster's only copy of every model beyond the budget - refuse,
        # whatever the config says (codex review on #215).
        if self._store_client is not None:
            local_store_path = self._store_client.local_store_path
            if (
                local_store_path is not None
                and local_store_path.expanduser().resolve() == staging_root.resolve()
            ):
                logger.warning(
                    "Worker: staging eviction skipped - node_cache_path is "
                    f"the canonical store directory ({staging_root}); the "
                    "store is never evicted. Set a separate staging path if "
                    "this node should have a managed staging cache."
                )
                return None
        keep_recent_bytes = int(self._staging_config.staging_keep_recent_gb * 1024**3)
        try:
            return enforce_staging_budget(
                staging_root,
                keep_recent_bytes,
                models_in_use,
                required_free_bytes=required_free_bytes,
                enforce_recent_budget=enforce_recent_budget,
                protect_used_since=protect_used_since,
            )
        except Exception as exc:
            logger.warning(f"Worker: staging budget enforcement failed: {exc}")
            if fail_on_error:
                raise
            return None

    def _state_still_advertises_evicted_downloads(self) -> bool:
        """True while replicated state shows DownloadCompleted for a model
        whose staged files the startup pass deleted."""
        for progress in self.state.downloads.get(self.node_id, []):
            if (
                isinstance(progress, DownloadCompleted)
                and staging_directory_name(
                    str(progress.shard_metadata.model_card.model_id)
                )
                in self._stale_downloads_pending_reset
            ):
                return True
        return False

    async def _reset_stale_downloads_from_state(self) -> None:
        """Counter stale DownloadCompleted entries for startup-evicted models.

        Runs from plan_step while any evicted ID lacks its reset: once the
        replicated state shows a DownloadCompleted for this node naming an
        evicted model, emit DownloadPending with that entry's own shard
        metadata so the planner re-stages instead of dispatching a load
        against deleted files.
        """
        if self._staging_config is None:
            self._stale_downloads_pending_reset.clear()
            self._stale_resets_sent.clear()
            self._stale_downloads_awaiting_completion.clear()
            return
        cache_path = Path(self._staging_config.node_cache_path).expanduser()
        still_completed: set[str] = set()
        for progress in self.state.downloads.get(self.node_id, []):
            if not isinstance(progress, DownloadCompleted):
                continue
            model_id = str(progress.shard_metadata.model_card.model_id)
            directory_name = staging_directory_name(model_id)
            if directory_name not in self._stale_downloads_pending_reset:
                continue
            staged_dir = cache_path / directory_name
            if staged_dir.exists():
                # Re-staged since eviction - state is truthful again.
                self._stale_downloads_pending_reset.discard(directory_name)
                self._stale_resets_sent.discard(directory_name)
                self._stale_downloads_awaiting_completion.pop(directory_name, None)
                continue
            still_completed.add(directory_name)
            self._stale_downloads_awaiting_completion.pop(directory_name, None)
            if directory_name in self._stale_resets_sent:
                continue  # reset in flight; keep gating until it applies
            pending = DownloadPending(
                shard_metadata=progress.shard_metadata,
                node_id=self.node_id,
                model_directory=str(staged_dir),
                attempt_id=DownloadAttemptId(),
            )
            await self.event_sender.send(
                NodeDownloadProgress(download_progress=pending)
            )
            self._stale_resets_sent.add(directory_name)
            logger.info(
                f"Worker: reset stale DownloadCompleted for {model_id} "
                "(staged files were evicted at startup)"
            )
        # Anything we sent a reset for that state no longer advertises has
        # APPLIED - only then does it stop gating the planner.
        for directory_name in list(self._stale_resets_sent):
            if directory_name not in still_completed:
                self._stale_downloads_pending_reset.discard(directory_name)
                self._stale_resets_sent.discard(directory_name)
                self._stale_downloads_awaiting_completion.pop(directory_name, None)
        for directory_name, wait_ticks in list(
            self._stale_downloads_awaiting_completion.items()
        ):
            next_wait_ticks = wait_ticks + 1
            if next_wait_ticks <= _STALE_RESET_MAX_WAIT_TICKS:
                self._stale_downloads_awaiting_completion[directory_name] = (
                    next_wait_ticks
                )
                continue
            self._stale_downloads_awaiting_completion.pop(directory_name, None)
            self._stale_downloads_pending_reset.discard(directory_name)
            logger.debug(
                "Worker: evicted staging directory was not advertised as "
                "complete within the stale-reset window; treating it as an "
                "unadvertised companion"
            )
        if not self._stale_downloads_pending_reset:
            self._stale_reset_wait_ticks = 0

    def _refresh_in_use_markers(self) -> None:
        """Keep the recency marker of every in-use staged model current.

        A runner that stops without a planned shutdown (a process restart, a
        crash, or the election winner recreating its worker) never refreshes
        its model's marker, which otherwise records only when it was loaded.
        Refreshing while in use lets the next startup pass tell the models
        that were serving from the idle tail
        (``STARTUP_RECENT_USE_GRACE_SECONDS``).
        """
        if self._staging_config is None or not self._staging_config.enabled:
            return
        now = time.monotonic()
        last_refresh = self._in_use_markers_refreshed_at
        if (
            last_refresh is not None
            and now - last_refresh < _IN_USE_MARKER_REFRESH_SECONDS
        ):
            return
        self._in_use_markers_refreshed_at = now
        cache_path = Path(self._staging_config.node_cache_path).expanduser()
        for model_id in self._models_in_use():
            staged_dir = cache_path / staging_directory_name(model_id)
            if staged_dir.is_dir():
                touch_last_used(staged_dir)

    def _reconcile_staging_on_startup(self) -> None:
        """Reconcile staging orphans left by a crashed or replaced session.

        A node that dies never runs the deactivate-time eviction, so its
        staged copies survive forever without this. At startup no runner
        exists, and after a process restart the node id is new, so neither
        live runners nor the placements in state can say what was serving.
        The recency markers can: in-use models refresh theirs every minute,
        so a model used within ``STARTUP_RECENT_USE_GRACE_SECONDS`` is kept
        whatever its size, for the re-placement a restart or a master change
        brings straight back. Every older staged model competes for the
        grace budget, newest first, and the old tail goes.
        """
        if (
            self._staging_config is None
            or not self._staging_config.cleanup_on_deactivate
        ):
            return
        report = self._enforce_staging_budget(
            self._models_in_use(),
            protect_used_since=time.time() - STARTUP_RECENT_USE_GRACE_SECONDS,
        )
        if report is not None and report.evicted_model_ids:
            logger.info(
                "Worker: startup staging reconciliation evicted "
                f"{len(report.evicted_model_ids)} orphaned model(s) "
                f"({report.evicted_bytes / 2**30:.1f} GiB)"
            )
            # The master may still hold DownloadCompleted entries for the
            # files we just deleted, but this runs BEFORE state replay -
            # there is no shard metadata to build the reset events from
            # yet. Remember the DIRECTORY names (forward-sanitized; the
            # report's repo-form ids are best-effort inverses and would be
            # ambiguous for ids containing "--"); plan_step counters the
            # stale entries as soon as they appear in replicated state
            # (the plan layer consults state.downloads, so leaving them
            # would skip re-staging and fail a later load).
            self._stale_downloads_pending_reset.update(
                staging_directory_name(model_id)
                for model_id in report.evicted_model_ids
            )

    @staticmethod
    def _session_edge_multiaddr(ip: str, port: int) -> Multiaddr:
        """Build the multiaddr for a session edge's observed remote endpoint.

        Dual-stack listeners can report IPv4 peers as IPv4-mapped IPv6
        literals (``::ffff:203.0.113.7``); normalize those to plain IPv4 so
        the same host never appears under two address families and the
        ``/ip6/`` form never carries a dotted literal. Falls back to the
        codebase-wide ":"-means-v6 heuristic when the string does not parse
        as an IP at all (defensive; the transport hands us real addresses).
        """
        try:
            parsed = ipaddress.ip_address(ip)
        except ValueError:
            parsed = None
        if isinstance(parsed, ipaddress.IPv6Address):
            mapped = parsed.ipv4_mapped
            if mapped is not None:
                return Multiaddr(address=f"/ip4/{mapped}/tcp/{port}")
            return Multiaddr(address=f"/ip6/{ip}/tcp/{port}")
        if isinstance(parsed, ipaddress.IPv4Address):
            return Multiaddr(address=f"/ip4/{ip}/tcp/{port}")
        return Multiaddr(
            address=(f"/ip6/{ip}/tcp/{port}" if ":" in ip else f"/ip4/{ip}/tcp/{port}")
        )

    def _session_edge_may_emit(self, peer: NodeId) -> bool:
        """Whether a session edge to *peer* may be published right now.

        Membership on BOTH endpoints is the emission gate: a timed-out peer
        must not be re-minted by our edges, and a timed-out SELF (a
        wedged-but-alive node applying its own NodeTimedOut while its
        sockets live on) must not re-mint itself as the edge's source. Held
        endpoint memory is emitted by the self-heal sweep once membership
        (re)appears on both ends (PR #674 review).
        """
        return self.node_id in self.state.last_seen and peer in self.state.last_seen

    def _session_edges_missing_from_state(self) -> list[Connection]:
        """Live session edges this worker emitted that replicated state lost.

        State-side cleanup (the never-member reap, #671) judges liveness
        from a snapshot, which cannot always distinguish a dead phantom
        from a live pre-membership peer; a wrong judgment deletes an edge
        this worker still tracks as live and would never re-emit. The probe
        sweep re-emits whatever this reports, making any wrong reap heal
        within one sweep instead of persisting until reconnect.
        """
        missing: list[Connection] = []
        # Snapshot: the ingress task mutates this map; there is no await in
        # this loop today, but the copy keeps that invariant out of the
        # correctness argument.
        for peer, edge in list(self._session_emitted_edges.items()):
            if self._session_edge_counts.get(peer, 0) <= 0:
                continue
            # MEMBERSHIP on both endpoints is the emission gate (here and
            # at connect time; see _session_edge_may_emit). A timed-out
            # peer, or a timed-out self, is not re-minted; a pre-membership
            # peer gets its edge within one sweep of its first
            # NodeGatheredInfo; a recovering same-process peer heals from
            # this preserved endpoint memory once membership returns
            # (PR #674 review).
            if not self._session_edge_may_emit(peer):
                continue
            if edge in self.state.topology.get_all_connections_between(
                self.node_id, peer
            ):
                continue
            missing.append(Connection(source=self.node_id, sink=peer, edge=edge))
        return missing

    def _session_edges_stale_in_state(self) -> list[Connection]:
        """Session edges in replicated state that this worker no longer backs.

        The mirror of :meth:`_session_edges_missing_from_state`: the sweep
        reconciles state toward the socket-truth bookkeeping in BOTH
        directions, so a create that raced a disconnect (the sweep detected
        the edge missing, suspended at the send, and the ingress enqueued
        the delete first) is cleaned up one sweep later instead of claiming
        a fabric path that no longer exists.
        """
        stale: list[Connection] = []
        for conn in self.state.topology.out_edges(self.node_id):
            if not isinstance(conn.edge, SocketConnection) or not conn.edge.session:
                continue
            if (
                self._session_edge_counts.get(conn.sink, 0) > 0
                and self._session_emitted_edges.get(conn.sink) == conn.edge
            ):
                continue
            stale.append(conn)
        return stale

    async def _session_edge_ingress(self) -> None:
        """Record libp2p sessions as topology paths until the event channel closes.

        See ``_session_edge_ingress_loop``. On a master change the node shuts
        this worker's event router down before replacing the worker, and a
        peer restart is exactly when connection updates arrive; a send in
        that window finds the channel closed. That ends this task quietly
        instead of failing the worker's task group and, with it, the node.
        """
        try:
            await self._session_edge_ingress_loop()
        except (BrokenResourceError, ClosedResourceError):
            logger.debug("session-edge ingress stopped: worker event channel closed")

    async def _session_edge_ingress_loop(self) -> None:
        """Record authenticated libp2p sessions as topology paths (#662).

        The connectivity graph was built exclusively from HTTP probes of
        peers' ADVERTISED addresses, so a member whose advertised addresses
        are all unreachable from here (a NAT'd or proxied remote node whose
        real path is the session itself) contributed no edges: it rendered
        as a floating node in the dashboard and could never form a placement
        cycle, while events, election, and serving all flowed fine over the
        very connection this loop now records. The libp2p session is
        noise-authenticated (peer id == node id), which is STRONGER identity
        verification than the probe's /node_id readback, so it qualifies as
        a first-class path, annotated with the connection's observed remote
        endpoint. Sessions are refcounted per peer (a multi-homed peer holds
        several connections); the edge exists while any connection does.
        The probe loop's delete pass only manages port-52415 edges, so probe
        sweeps never tear these down.
        """
        assert self._connection_message_receiver is not None
        session_counts = self._session_edge_counts
        emitted_edges = self._session_emitted_edges
        if self._session_connection_snapshot is not None:
            # Seed from connections established before this worker existed
            # (a mid-session worker recreation after master election): those
            # never re-emit ConnectionMessage, so without the seed the new
            # session's topology would miss their edges (PR #668 review).
            # An event for a seeded connection may still sit buffered in the
            # receiver (created before this loop started), which can
            # overcount its refs; the cost is a session edge lingering until
            # node removal, never a missing edge. The snapshot's live count
            # seeds the refs directly: a multi-homed peer seeded at one ref
            # would lose its edge on the first later disconnect while other
            # connections remain (PR #668 review).
            for peer_str, (
                ip,
                port,
                live_count,
            ) in self._session_connection_snapshot().items():
                peer = NodeId(peer_str)
                session_counts[peer] = session_counts.get(peer, 0) + live_count
                if peer in emitted_edges:
                    continue
                edge = SocketConnection(
                    sink_multiaddr=self._session_edge_multiaddr(ip, port),
                    session=True,
                )
                emitted_edges[peer] = edge
                # Membership emission gate on both endpoints (see
                # _session_edge_may_emit); held endpoint memory is emitted
                # by the self-heal sweep once membership appears.
                if not self._session_edge_may_emit(peer):
                    continue
                await self.event_sender.send(
                    TopologyEdgeCreated(
                        conn=Connection(source=self.node_id, sink=peer, edge=edge)
                    )
                )
        with self._connection_message_receiver as messages:
            async for message in messages:
                peer = message.node_id
                if message.connected:
                    session_counts[peer] = session_counts.get(peer, 0) + 1
                    if (
                        peer in emitted_edges
                        or message.remote_ip is None
                        or message.remote_tcp_port is None
                    ):
                        # A connect event always carries its endpoint; a
                        # missing one (defensive) must not mint a /tcp/0
                        # multiaddr.
                        continue
                    edge = SocketConnection(
                        sink_multiaddr=self._session_edge_multiaddr(
                            message.remote_ip, message.remote_tcp_port
                        ),
                        session=True,
                    )
                    emitted_edges[peer] = edge
                    # Membership emission gate on both endpoints (see
                    # _session_edge_may_emit); the self-heal sweep emits
                    # once membership appears.
                    if not self._session_edge_may_emit(peer):
                        continue
                    await self.event_sender.send(
                        TopologyEdgeCreated(
                            conn=Connection(source=self.node_id, sink=peer, edge=edge)
                        )
                    )
                else:
                    remaining = session_counts.get(peer, 1) - 1
                    if remaining > 0:
                        session_counts[peer] = remaining
                        continue
                    session_counts.pop(peer, None)
                    edge = emitted_edges.pop(peer, None)
                    if edge is not None:
                        await self.event_sender.send(
                            TopologyEdgeDeleted(
                                conn=Connection(
                                    source=self.node_id, sink=peer, edge=edge
                                )
                            )
                        )

    # An advertised address that keeps failing its reachability probe is
    # probed at a slower cadence instead of every 10-second sweep: a WAN or
    # NAT'd member advertises addresses its peers can never reach (and its
    # peers' LAN/link-local addresses are equally unreachable from it), and
    # the full-rate probing of permanently dead addresses produced a
    # sustained warning flood plus wasted sockets on both sides of every
    # remote membership (#662). Mirrors the discovery layer's link-local
    # slow-retry precedent. An address enters backoff after
    # _PROBE_BACKOFF_AFTER_FAILURES consecutive failed sweeps and is then
    # probed every _PROBE_BACKOFF_RETRY_ROUNDS'th sweep, so a path that
    # comes back is still discovered within about a minute.
    _PROBE_BACKOFF_AFTER_FAILURES = 3
    _PROBE_BACKOFF_RETRY_ROUNDS = 6

    async def _poll_connection_updates(self) -> None:
        """Probe and heal topology edges until the worker's event channel closes.

        See ``_poll_connection_updates_loop``. The node closes this worker's
        event router before replacing the worker on a master change; a sweep
        that sends in that window ends here quietly rather than failing the
        worker's task group, which took the whole node down on a peer
        restart and dropped every instance it hosted.
        """
        try:
            await self._poll_connection_updates_loop()
        except (BrokenResourceError, ClosedResourceError):
            logger.debug("topology probing stopped: worker event channel closed")

    async def _poll_connection_updates_loop(self) -> None:
        """Probe advertised peer addresses and reconcile this node's topology edges."""
        probe_failures: defaultdict[str, int] = defaultdict(int)
        sweep_index = 0
        while True:
            sweep_index += 1
            edges = set(
                conn.edge for conn in self.state.topology.out_edges(self.node_id)
            )

            def _due_this_sweep(ip: str, *, sweep: int = sweep_index) -> bool:
                if probe_failures[ip] < self._PROBE_BACKOFF_AFTER_FAILURES:
                    return True
                return sweep % self._PROBE_BACKOFF_RETRY_ROUNDS == 0

            probed: set[str] = set()
            considered: set[str] = set()

            def _should_probe(
                ip: str,
                *,
                sweep_probed: set[str] = probed,
                sweep_considered: set[str] = considered,
            ) -> bool:
                sweep_considered.add(ip)
                due = _due_this_sweep(ip)
                if due:
                    sweep_probed.add(ip)
                return due

            conns: defaultdict[NodeId, set[str]] = defaultdict(set)
            async for ip, nid in check_reachable(
                self.state.topology,
                self.node_id,
                self.state.node_network,
                should_probe=_should_probe,
            ):
                if ip in conns[nid]:
                    continue
                conns[nid].add(ip)
                probe_failures.pop(ip, None)
                edge = SocketConnection(
                    # nonsense multiaddr
                    sink_multiaddr=Multiaddr(address=f"/ip4/{ip}/tcp/52415")
                    if "." in ip
                    # nonsense multiaddr
                    else Multiaddr(address=f"/ip6/{ip}/tcp/52415"),
                )
                if edge not in edges:
                    logger.debug(f"ping discovered {edge=}")
                    await self.event_sender.send(
                        TopologyEdgeCreated(
                            conn=Connection(source=self.node_id, sink=nid, edge=edge)
                        )
                    )

            verified = {ip for ips in conns.values() for ip in ips}
            for ip in probed - verified:
                probe_failures[ip] += 1
            # Addresses that stopped being advertised entirely would
            # otherwise accumulate failure counters forever.
            for ip in [k for k in probe_failures if k not in considered]:
                probe_failures.pop(ip, None)

            for conn in self.state.topology.out_edges(self.node_id):
                if not isinstance(conn.edge, SocketConnection):
                    continue
                # Session edges are owned by _session_edge_ingress, which
                # deletes them when the last libp2p connection closes. Skip
                # them EXPLICITLY rather than relying on the port check: a
                # session's observed remote port can coincidentally be 52415,
                # and probe-deleting a live session edge would leave the peer
                # floating until a reconnect (PR #668 review).
                if conn.edge.session:
                    continue
                # ignore mDNS discovered connections
                if conn.edge.sink_multiaddr.port != 52415:
                    continue
                # An edge whose address sat out this sweep due to BACKOFF was
                # not disproven; deleting it on a skipped probe would flap
                # the topology at the backoff cadence. An address the sweep
                # never even CONSIDERED is different: the peer no longer
                # advertises it (interface down, DHCP/VPN change), so the
                # edge must fall through to deletion exactly as it did
                # before backoff existed (PR #668 review).
                edge_ip = conn.edge.sink_multiaddr.ip_address
                if edge_ip in considered and edge_ip not in probed:
                    continue
                if (
                    conn.sink not in conns
                    or conn.edge.sink_multiaddr.ip_address not in conns[conn.sink]
                ):
                    logger.debug(f"ping failed to discover {conn=}")
                    await self.event_sender.send(TopologyEdgeDeleted(conn=conn))

            # Session-edge self-heal, both directions (#671): re-emit any
            # live edge state lost, and delete any state edge the bookkeeping
            # no longer backs (a create that raced a disconnect). Eligibility
            # is rechecked immediately before each send because the awaits
            # are checkpoints where the ingress can change the bookkeeping.
            for healed in self._session_edges_missing_from_state():
                if (
                    self._session_edge_counts.get(healed.sink, 0) <= 0
                    or self._session_emitted_edges.get(healed.sink) != healed.edge
                    # Membership can change between sends: an earlier send's
                    # await can let the event applier apply NodeTimedOut for
                    # this peer or for self (PR #674 review).
                    or not self._session_edge_may_emit(healed.sink)
                ):
                    continue
                logger.debug(f"re-emitting live session edge lost from state: {healed}")
                await self.event_sender.send(TopologyEdgeCreated(conn=healed))
            for stale in self._session_edges_stale_in_state():
                logger.debug(f"deleting session edge no longer backed: {stale}")
                await self.event_sender.send(TopologyEdgeDeleted(conn=stale))

            await anyio.sleep(10)
