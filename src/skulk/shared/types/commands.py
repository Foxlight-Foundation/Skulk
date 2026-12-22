from operator import not_
from typing import Annotated, Literal, Self, final
from uuid import UUID

from pydantic import ConfigDict, Field, JsonValue, field_validator, model_validator

from skulk.api.types import (
    ImageEditsTaskParams,
    ImageGenerationTaskParams,
)
from skulk.shared.models.memory_estimate import (
    MAX_REQUESTED_CONTEXT_TOKENS,
    MIN_REQUESTED_CONTEXT_TOKENS,
)
from skulk.shared.models.model_cards import ModelCard, ModelId
from skulk.shared.types.audio import (
    AudioTranscriptionTaskParams,
    RealtimeAudioTranscriptionTaskParams,
    SpeechSynthesisTaskParams,
)
from skulk.shared.types.audio_separation import AudioSeparationTaskParams
from skulk.shared.types.chunks import InputChunk
from skulk.shared.types.common import CommandId, NodeId, SystemId
from skulk.shared.types.embedding import TextEmbeddingTaskParams
from skulk.shared.types.engine_options import (
    backend_key_problem,
    engine_options_value_problem,
)
from skulk.shared.types.engine_orders import engine_order_problem
from skulk.shared.types.engine_packages import (
    ENGINE_BUILD_PATTERN,
    ENGINE_ID_PATTERN,
    ENGINE_OPERATION_ID_PATTERN,
    EnginePackageAction,
    EnginePackageLane,
    EnginePackageOperationKind,
    EnginePinAction,
)
from skulk.shared.types.music import MusicGenerationTaskParams
from skulk.shared.types.music_edits import MusicEditingTaskParams
from skulk.shared.types.native_music import NativeMusicDevice
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.steward_actions import (
    StewardActionProposal,
    StewardActionProposalId,
)
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.video import VideoGenerationTaskParams
from skulk.shared.types.worker.downloads import DownloadAttemptId
from skulk.shared.types.worker.instances import (
    Instance,
    InstanceFailureCode,
    InstanceId,
    InstanceMeta,
)
from skulk.shared.types.worker.shards import Sharding, ShardMetadata
from skulk.utils.pydantic_ext import (
    CamelCaseModel,
    TaggedModel,
    tagged_union_dispatch,
)


class BaseCommand(TaggedModel):
    command_id: CommandId = Field(default_factory=CommandId)


class TestCommand(BaseCommand):
    __test__ = False


# The API node that submits a serving command owns the resulting output stream.
# It stamps its own node id here so the master can carry it onto the worker task,
# letting the rank-0 supervisor address output chunks to this node over the Zenoh
# data plane (data/<owner_node>) instead of fanning out (#279 Phase 2). Optional
# so the gossipsub data path (no per-owner key) is unaffected.
class TextGeneration(BaseCommand):
    task_params: TextGenerationTaskParams
    owner_node: NodeId | None = None
    # Pin this generation to one specific instance instead of least-loaded
    # selection across all instances serving the model (mirrors
    # SpeechSynthesis.target_instance_id). Used by the steward chat surface
    # and the steward canary so their requests always land on the hidden
    # system placement; None preserves normal selection.
    target_instance_id: InstanceId | None = None


class ImageGeneration(BaseCommand):
    task_params: ImageGenerationTaskParams
    owner_node: NodeId | None = None
    target_instance_id: InstanceId | None = Field(
        default=None,
        description="Exact image instance to execute, with no replica fallback.",
    )


class ImageEdits(BaseCommand):
    task_params: ImageEditsTaskParams
    owner_node: NodeId | None = None


class VideoGeneration(BaseCommand):
    """Command to render one audio-video clip on a mounted video model."""

    task_params: VideoGenerationTaskParams
    owner_node: NodeId | None = None
    """API node that owns the job, receives progress on DATA, and receives the
    finished container on OUTPUT_MEDIA."""


class MusicGeneration(BaseCommand):
    """Command to generate one WAV on a mounted music model."""

    task_params: MusicGenerationTaskParams
    owner_node: NodeId


@final
class MusicEditing(BaseCommand):
    """Edit one verified original with adapter-owned native music controls.

    Only immutable input facts enter replicated commands. Original and result
    WAV bytes use acknowledged node-addressed media owned by the accepting API.
    """

    model_config = ConfigDict(frozen=True)

    task_params: MusicEditingTaskParams = Field(
        description="Frozen source, caption, lyrics, seed and edit extent."
    )
    owner_node: NodeId = Field(
        description="API retaining the context and completed result."
    )


@final
class AudioSeparation(BaseCommand):
    """Separate one verified original on a mounted single-host separator.

    The original is addressed media; only its bounded identity/geometry and
    declared chunk count enter replicated commands or the event log.
    """

    model_config = ConfigDict(frozen=True)

    task_params: AudioSeparationTaskParams = Field(
        description="Admitted original/model facts."
    )
    owner_node: NodeId = Field(
        description="API node owning source and complete results."
    )


class PrepareAudioCpp(BaseCommand):
    """Ask one chosen worker to prepare its pinned music engine package."""

    target_node: NodeId
    owner_node: NodeId
    variant: Literal["cpu", "vulkan", "cuda"] = Field(
        default="cpu",
        description="Pinned engine package variant to prepare before placement.",
    )


@final
class PrepareDemucs(BaseCommand):
    """Prepare one exact reviewed native package before ordinary placement."""

    model_config = ConfigDict(frozen=True, strict=True)

    target_node: NodeId = Field(description="Chosen hardware-eligible worker.")
    owner_node: NodeId = Field(description="API node waiting for verified resources.")
    package_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
        description="Whole-package SHA-256 from the fixed engine inventory.",
    )
    device: Literal["cpu", "mps"] = Field(
        description="Explicit compute lane implemented by this package profile.",
    )


@final
class PrepareAceStep(BaseCommand):
    """Verify one fixed native ACE library/device before ordinary placement."""

    model_config = ConfigDict(frozen=True, strict=True)

    target_node: NodeId = Field(description="Chosen hardware-eligible worker.")
    owner_node: NodeId = Field(description="Accepting API awaiting verified resources.")
    package_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$", description="Exact built-in complete package digest."
    )
    device: NativeMusicDevice = Field(
        description="Explicit requested native math lane."
    )
    expires_at: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Original absolute Unix mount deadline, including all candidate attempts and queue time; the master additionally caps work at thirty minutes.",
    )


class TextEmbedding(BaseCommand):
    task_params: TextEmbeddingTaskParams
    owner_node: NodeId | None = None


class SpeechSynthesis(BaseCommand):
    """Command to synthesize speech from text on a mounted TTS model."""

    task_params: SpeechSynthesisTaskParams
    owner_node: NodeId | None = None
    target_instance_id: InstanceId | None = None


class AudioTranscription(BaseCommand):
    """Command to transcribe uploaded audio on a mounted STT model."""

    task_params: AudioTranscriptionTaskParams
    owner_node: NodeId | None = None


class RealtimeAudioTranscription(BaseCommand):
    """Open a true incremental STT session on one mounted instance."""

    task_params: RealtimeAudioTranscriptionTaskParams
    target_instance_id: InstanceId
    owner_node: NodeId


class SetTracingEnabled(BaseCommand):
    """Command to toggle runtime tracing for new requests cluster-wide."""

    enabled: bool


class SetModelTrustApproval(BaseCommand):
    """Ask the elected master to serialize one exact model trust decision."""

    trust_identity: str = Field(
        pattern=r"^(?:card|local)_[a-z2-7]{52}$",
        description="Immutable signed-card or content-derived model trust identity.",
    )
    approved: bool = Field(
        description="Whether repository code for the exact identity is authorized."
    )


class ChangeEnginePackage(BaseCommand):
    """Ask one node to activate, roll back or remove an engine package build.

    The packages are on that node's disk, so only its worker can make the
    change. The master orders the request and the worker answers it.
    """

    model_config = ConfigDict(frozen=True)

    target_node: NodeId = Field(description="The node whose package is changed.")
    owner_node: NodeId = Field(description="The API node waiting for the answer.")
    engine_id: str = Field(
        max_length=64,
        pattern=ENGINE_ID_PATTERN,
        description="The publisher.engine identity of the package.",
    )
    lane: EnginePackageLane = Field(description="The accelerator class of the package.")
    action: EnginePackageAction = Field(description="What the node is asked to do.")
    build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description=(
            "The build to activate or remove; remove without one removes "
            "the whole package. For a roll back, the build expected to "
            "become active, so the request is safe to read twice."
        ),
    )
    expected_active_build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description="Optional active-build precondition checked before pointer flip.",
    )
    require_expected_active_build: bool = Field(
        default=False,
        description="Whether expected_active_build (including null) is strictly enforced.",
    )
    pin_action: EnginePinAction = Field(
        default="keep",
        description="Whether to keep, update to the activated build, or clear the lane pin.",
    )
    expected_pin_revision: int | None = Field(
        default=None,
        ge=0,
        description="Optimistic concurrency revision required when pin_action != 'keep'.",
    )


class SetEnginePackagePin(BaseCommand):
    """Ask the master to set or clear a revisioned pin for one node, engine and lane."""

    model_config = ConfigDict(frozen=True)

    node_id: NodeId = Field(
        description="The node whose package lane is pinned or unpinned."
    )
    engine_id: str = Field(
        max_length=64,
        pattern=ENGINE_ID_PATTERN,
        description="The publisher.engine identity.",
    )
    lane: EnginePackageLane = Field(description="The accelerator class of the package.")
    pinned_build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description="Manifest digest to pin, or null to write an explicit unpin tombstone.",
    )
    expected_revision: int = Field(
        ge=0,
        description=(
            "Expected current pin revision (0 when never pinned). Stale "
            "revisions are refused unless repeating the exact current state."
        ),
    )


class StartEnginePackageOperation(BaseCommand):
    """Order one bounded engine package operation on one target worker node."""

    model_config = ConfigDict(frozen=True)

    operation_id: str = Field(
        pattern=ENGINE_OPERATION_ID_PATTERN,
        description="Idempotent caller-supplied or generated operation identifier.",
    )
    target_node: NodeId = Field(description="The node that runs the operation.")
    owner_node: NodeId = Field(description="The API node initiating the operation.")
    kind: EnginePackageOperationKind = Field(
        description="Operation kind: stage, update, activate, rollback, remove or refresh."
    )
    engine_id: str | None = Field(
        default=None,
        max_length=64,
        pattern=ENGINE_ID_PATTERN,
        description="Target publisher.engine identity (required unless kind is refresh).",
    )
    lane: EnginePackageLane | None = Field(
        default=None,
        description="Target accelerator class (required unless kind is refresh).",
    )
    target_build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description=(
            "Exact manifest digest to stage, update, activate, roll back to or "
            "remove. Omitting on stage/update resolves the followed channel's "
            "current recommendation to one exact digest before starting."
        ),
    )
    bundle_path: str | None = Field(
        default=None,
        min_length=1,
        max_length=1024,
        description="Optional local directory on target_node holding a signed bundle.",
    )
    offline: bool = Field(
        default=False,
        description="When true, forbid all network I/O and read only retained caches/local bundle.",
    )
    expected_active_build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description="Active build asserted by the caller before activation or rollback.",
    )
    require_expected_active_build: bool = Field(
        default=False,
        description="Whether expected_active_build (including null) is strictly enforced.",
    )
    pin_action: EnginePinAction = Field(
        default="keep",
        description="Whether to keep, update to the activated build, or clear the lane pin.",
    )
    expected_pin_revision: int | None = Field(
        default=None,
        ge=0,
        description="Optimistic concurrency revision required when pin_action != 'keep'.",
    )

    @model_validator(mode="after")
    def _validate_target_fields(self) -> Self:
        if self.kind != "refresh" and (self.engine_id is None or self.lane is None):
            raise ValueError(f"{self.kind} requires both engine_id and lane")
        if self.kind == "activate" and self.target_build is None:
            raise ValueError("activate requires an exact target_build")
        if self.pin_action != "keep" and self.kind not in (
            "activate",
            "rollback",
            "update",
        ):
            raise ValueError("pin_action only applies to activate, rollback or update")
        return self


class CancelEnginePackageOperation(BaseCommand):
    """Request cancellation of an engine package operation on one target node."""

    model_config = ConfigDict(frozen=True)

    operation_id: str = Field(
        pattern=ENGINE_OPERATION_ID_PATTERN,
        description="Identifier of the operation to cancel.",
    )
    target_node: NodeId = Field(description="The node running the operation.")
    owner_node: NodeId = Field(description="The API node requesting cancellation.")


class SetModelEngineOrder(BaseCommand):
    """Ask the master to set or clear a person's engine order for one model.

    The order is the person's own ranking of the engines that can run the
    model. It is explicit: launching a model on an engine never sets it. The
    master orders the change, every node saves it, and placement consults it
    ahead of the model card's default order.
    """

    model_id: ModelId = Field(description="Name of the model the order is for.")
    engine_order: list[str] | None = Field(
        default=None,
        description=(
            "Backend tags, most preferred first, such as "
            "``llama_server-vulkan``. ``None`` clears the model's order."
        ),
    )

    @field_validator("engine_order")
    @classmethod
    def _require_well_formed_order(cls, value: list[str] | None) -> list[str] | None:
        """Refuse a malformed order where the command is built."""
        if value is not None and (problem := engine_order_problem(value)) is not None:
            raise ValueError(problem)
        return value


class SetModelEngineOptions(BaseCommand):
    """Ask the master to set or clear per-model engine package options (OP2).

    Stored independently of signed model cards and keyed by
    ``(model_id, backend_key)``. ``engine_options=None`` (or ``{}``) clears the
    stored entry so placement falls back to the package descriptor's defaults.
    """

    model_id: ModelId = Field(description="Name of the model these options apply to.")
    backend_key: str = Field(
        description=(
            "Engine name or lane tag these options apply to, such as "
            "``strata`` or ``strata-rocm``."
        )
    )
    engine_options: dict[str, JsonValue] | None = Field(
        default=None,
        description=(
            "Bounded JSON object (<= 16 KiB canonical JSON, max depth 4) of "
            "package options. ``None`` or empty clears the stored options."
        ),
    )

    @field_validator("backend_key")
    @classmethod
    def _require_well_formed_backend_key(cls, value: str) -> str:
        if (problem := backend_key_problem(value)) is not None:
            raise ValueError(problem)
        return value

    @field_validator("engine_options")
    @classmethod
    def _require_well_formed_options(
        cls, value: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        if (
            value is not None
            and (problem := engine_options_value_problem(value)) is not None
        ):
            raise ValueError(problem)
        return value


class PlaceInstance(BaseCommand):
    model_card: ModelCard
    # This belongs to the placement, never to the shared model card.
    require_sovereign_copy: bool = Field(default=False, exclude_if=not_)
    sharding: Sharding
    instance_meta: InstanceMeta
    min_nodes: int
    prepared_node_resources: dict[NodeId, NodeResources] = Field(
        default_factory=dict,
        description="Worker-verified engine resources from this single-host music or separation preparation, scoped to this placement command.",
    )
    # Per-placement node exclusions — the planner treats these nodes as if
    # they were absent from the topology when scoring this placement only.
    # Empty list (default) preserves the unfiltered behavior. Already-running
    # instances on these nodes are not affected — exclusion is purely a hint
    # to the candidate-cycle search for *this* placement.
    excluded_nodes: list[NodeId] = Field(default_factory=list)
    # Exclusions of machines that are not running, by stable install ID: a
    # node ID cannot name them. The planner also excludes any connected node
    # with one of these install IDs, and the minted instance carries them so
    # repairs keep honoring them. Only restart recovery and repair builders
    # set this; the operator placement API never does.
    excluded_install_ids: list[UUID] = Field(default_factory=list)
    # System-placement marker stamped onto the minted instance (the
    # intelligent-fabric steward). Only the master's invariant pass and
    # repair builders set this; the operator placement API never does.
    system_role: Literal["steward"] | None = None
    requested_context_tokens: int | None = Field(
        default=None,
        ge=MIN_REQUESTED_CONTEXT_TOKENS,
        le=MAX_REQUESTED_CONTEXT_TOKENS,
        description=(
            "Caller-chosen context window. The placer honors it up to the "
            "largest window the chosen placement can hold and refuses a larger "
            "request; when omitted, engines that reserve their window at load "
            "take the fleet's served context default."
        ),
    )
    engine_order: list[str] | None = Field(
        default=None,
        description=(
            "An engine order for this launch only: backend tags, most "
            "preferred first. It is consulted ahead of the person's order for "
            "the model and the card's default, is stamped on the instance so "
            "repairs keep it, and sets no standing order."
        ),
    )

    @field_validator("engine_order")
    @classmethod
    def _require_well_formed_launch_order(
        cls, value: list[str] | None
    ) -> list[str] | None:
        """Refuse a malformed order where the command is built."""
        if value is not None and (problem := engine_order_problem(value)) is not None:
            raise ValueError(problem)
        return value

    engine_options: dict[str, JsonValue] | None = Field(
        default=None,
        description=(
            "Optional per-launch engine package option overrides merged over "
            "package defaults and stored per-model engine options."
        ),
    )

    @field_validator("engine_options")
    @classmethod
    def _require_well_formed_launch_options(
        cls, value: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        if (
            value is not None
            and (problem := engine_options_value_problem(value)) is not None
        ):
            raise ValueError(problem)
        return value


class CreateInstance(BaseCommand):
    instance: Instance
    prepared_node_resources: dict[NodeId, NodeResources] = Field(
        default_factory=dict,
        description="Worker-verified engine resources for the exact music or separation node, scoped to this placement command.",
    )


class DeleteInstance(BaseCommand):
    instance_id: InstanceId


class ProposeStewardAction(BaseCommand):
    """Ask the master to order one inert, approval-gated steward proposal."""

    proposal: StewardActionProposal


class DecideStewardAction(BaseCommand):
    """Atomically approve or reject one pending steward action proposal."""

    proposal_id: StewardActionProposalId
    approved: bool
    decided_by: str = Field(min_length=1, max_length=128)


class FailInstance(BaseCommand):
    """Report a terminal runtime failure to the authoritative master.

    The master records bounded operator failure truth before applying the
    ordinary instance teardown path. The command therefore carries only a
    stable category and payload-safe explanation; prompts, responses,
    credentials, and raw diagnostic output must never be included.
    """

    model_config = ConfigDict(frozen=True)

    instance_id: InstanceId = Field(
        description="Exact placement identity that must be retained and torn down."
    )
    error_code: InstanceFailureCode = Field(
        description="Stable operator-facing category for the terminal failure."
    )
    error_message: str = Field(
        min_length=1,
        max_length=2048,
        description=(
            "Bounded payload-safe operator explanation retained after teardown; "
            "never contains prompts, responses, credentials, or raw diagnostics."
        ),
    )


class RefuseInstancePlacement(BaseCommand):
    """Worker → master: a node cannot fit its shard for this instance at load
    time, so the master should re-place the model on a *wider* split rather
    than silently tearing it down (#290).

    The master's placement admission reads the gossiped (telemetry-plane,
    last-write-wins) ``ramAvailable``, while the worker's pre-spawn guard reads
    a fresh live ``vm_stat`` GPU-wireable figure at load time. On a borderline
    multi-node split the live reading can sit just under the admitted estimate,
    so the master admits a cycle the worker then refuses. Treating that refusal
    as a re-placement signal (one node wider, which shrinks every node's share)
    lets the cluster self-correct to a split that fits instead of leaving the
    operator with a placement that vanished without explanation.

    The same command reports a second kind of refusal: an engine package that
    refused to load the model. ``engine_refusal_code`` is set for it, and the
    master then places the model again at the same width without the build
    that refused, so the next engine in the model's order serves it.
    """

    instance_id: InstanceId
    # The node whose worker guard refused its shard, for diagnostics/logging.
    node_id: NodeId
    # The worker's refusal message (footprint vs. usable memory).
    reason: str
    engine_refusal_code: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-z_]+$",
        description=(
            "Set when an engine package refused to load the model: the "
            "engine's typed refusal code. Absent for a memory refusal."
        ),
    )


class TaskCancelled(BaseCommand):
    cancelled_command_id: CommandId


class TaskFinished(BaseCommand):
    finished_command_id: CommandId


class SendInputChunk(BaseCommand):
    """Command to send input media chunks converted to events by the master."""

    chunk: InputChunk


class RequestEventLog(BaseCommand):
    since_idx: int


class StartDownload(BaseCommand):
    target_node_id: NodeId
    shard_metadata: ShardMetadata


@final
class RetryDownload(StartDownload):
    """A start that may consume a terminal same-artifact failure.

    Sent for an operator's explicit download and for the first download
    request of each new placement, so a launch tries again after an earlier
    failure. Active and completed downloads remain idempotent. Keeping retry
    as a distinct command preserves the planner's repeated ordinary starts,
    which replay a remembered failure, and their wire shape.
    """


class DeleteDownload(BaseCommand):
    target_node_id: NodeId
    model_id: ModelId


class CancelDownload(BaseCommand):
    """Cancel a model download, optionally only for one observed attempt."""

    target_node_id: NodeId
    model_id: ModelId
    attempt_id: DownloadAttemptId | None = Field(
        default=None,
        description=(
            "Exact active attempt to cancel, or null for an ordinary operator "
            "cancellation of the current model download."
        ),
    )


class EvictStagedModel(BaseCommand):
    """Tell every node to drop its locally-staged copy of a model (#427).

    Sent by the API after a store-delete removes the canonical copy from the
    store host: workers cache their own staged shards independently of the store,
    so without this a deleted model lingers on worker disk until LRU pressure.
    The model is identified, not node-targeted: every node evicts its own copy.
    """

    model_id: ModelId


class SyncConfig(BaseCommand):
    """Broadcast updated exo.yaml content to all nodes in the cluster."""

    config_yaml: str


class PurgeStagingCache(BaseCommand):
    """Broadcast command to purge staged model caches on all nodes."""

    model_id: ModelId | None = None


class RestartNode(BaseCommand):
    """Command to restart a specific node in the cluster."""

    target_node_id: NodeId


class AddCustomModelCard(BaseCommand):
    """Order one custom model-card addition across the cluster."""

    model_card: ModelCard
    require_absent_or_identical: bool = False
    """An exact-copy review must never replace a different card at ordering."""
    requires_qualification_ownership: bool = False
    """Require the existing alias to be absent or service-owned at ordering time."""


class DeleteCustomModelCard(BaseCommand):
    """Order one custom model-card deletion across the cluster."""

    model_id: ModelId
    requires_qualification_ownership: bool = False
    """Require the existing alias to be service-owned at ordering time."""
    expected_qualification_card: ModelCard | None = None
    """Exact temporary card the service is authorized to remove."""
    expected_card: ModelCard | None = None
    """Exact card an operator retirement removes; a changed card refuses it."""


DownloadCommand = (
    StartDownload
    | RetryDownload
    | DeleteDownload
    | CancelDownload
    | SyncConfig
    | PurgeStagingCache
    | RestartNode
)

CustomModelCardCommand = AddCustomModelCard | DeleteCustomModelCard


Command = (
    TestCommand
    | RequestEventLog
    | TextGeneration
    | ImageGeneration
    | ImageEdits
    | VideoGeneration
    | MusicGeneration
    | MusicEditing
    | AudioSeparation
    | PrepareAudioCpp
    | PrepareDemucs
    | PrepareAceStep
    | ChangeEnginePackage
    | SetEnginePackagePin
    | StartEnginePackageOperation
    | CancelEnginePackageOperation
    | TextEmbedding
    | SpeechSynthesis
    | AudioTranscription
    | RealtimeAudioTranscription
    | SetTracingEnabled
    | SetModelTrustApproval
    | SetModelEngineOrder
    | SetModelEngineOptions
    | PlaceInstance
    | CreateInstance
    | DeleteInstance
    | ProposeStewardAction
    | DecideStewardAction
    | FailInstance
    | RefuseInstancePlacement
    | TaskCancelled
    | TaskFinished
    | SendInputChunk
    | AddCustomModelCard
    | DeleteCustomModelCard
    | EvictStagedModel
)


WireCommand = Annotated[Command, tagged_union_dispatch(Command)]


class ForwarderCommand(CamelCaseModel):
    origin: SystemId
    command: WireCommand


class ForwarderDownloadCommand(CamelCaseModel):
    origin: SystemId
    command: DownloadCommand
