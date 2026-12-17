from datetime import datetime
from enum import Enum
from hashlib import sha256
from typing import Annotated, Final, Literal, cast
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from skulk.shared.models.memory_estimate import (
    KV_CONTEXT_BUDGET_TOKENS,
    MAX_REQUESTED_CONTEXT_TOKENS,
    MIN_REQUESTED_CONTEXT_TOKENS,
    shard_preallocates_kv_upfront,
)
from skulk.shared.models.model_cards import ModelTask
from skulk.shared.types.common import Host, Id, ModelId, NodeId
from skulk.shared.types.engine_orders import (
    RequiredEngine,
    engine_order_problem,
    omit_unconstrained_engine,
)
from skulk.shared.types.worker.runners import RunnerId, ShardAssignments, ShardMetadata
from skulk.utils.pydantic_ext import CamelCaseModel, FrozenModel, TaggedModel

INSTANCE_FAILURE_HISTORY_LIMIT = 64
"""Maximum recent instance failures retained in replicated cluster state."""

INSTANCE_FAILURE_ID_MAX_BYTES: Final = 256
"""Maximum raw identifier size retained in terminal failure history."""

InstanceFailureCode = Literal[
    "model_trust_rejected",
    "runner_crashed",
    "runner_unresponsive",
    "runner_wedged",
    "node_unavailable",
    "placement_failed",
    "download_failed",
    "engine_install_failed",
]
"""Stable operator-facing categories for terminal instance failures."""


def _bounded_failure_reference(identifier: str) -> str:
    """Retain an identifier or replace oversized input with a stable reference."""
    encoded = identifier.encode("utf-8")
    if len(encoded) <= INSTANCE_FAILURE_ID_MAX_BYTES:
        return identifier
    return f"sha256:{sha256(encoded).hexdigest()}"


class InstanceId(Id):
    pass


class InstanceFailure(FrozenModel):
    """Bounded operator truth retained after a failed instance is torn down."""

    instance_id: InstanceId = Field(
        description=(
            "The failed placement identity, unique for its lifetime. An identity "
            "over 256 UTF-8 bytes is retained as a stable sha256 reference."
        )
    )
    model_id: ModelId = Field(
        description=(
            "Model served by the failed placement. An identifier over 256 UTF-8 "
            "bytes is retained as a stable sha256 reference."
        )
    )
    system_role: Literal["steward"] | None = Field(
        default=None,
        description="Fabric-maintained role when the failed placement was systemic.",
    )
    error_code: InstanceFailureCode = Field(
        description="Stable machine-readable terminal failure category."
    )
    error_message: str = Field(
        min_length=1,
        max_length=2048,
        description=(
            "Bounded operator-safe explanation captured before teardown; never "
            "contains prompts or generated content."
        ),
    )
    affected_node_ids: tuple[NodeId, ...] = Field(
        default_factory=tuple,
        max_length=64,
        description=(
            "Up to 64 canonically ordered nodes assigned to the placement when "
            "failure was recorded. Larger placements are truncated; individual "
            "identifiers over 256 UTF-8 bytes are represented by a sha256 digest "
            "so failure retention can never prevent teardown or state sync."
        ),
    )
    recorded_at: datetime = Field(
        description="UTC time at which the master accepted the terminal failure."
    )

    @field_validator("recorded_at", mode="before")
    @classmethod
    def _coerce_recorded_at(cls, value: object) -> object:
        """Restore ISO timestamps when a strict state snapshot is replayed."""
        if isinstance(value, str):
            return datetime.fromisoformat(value)
        return value

    @field_validator("instance_id", mode="before")
    @classmethod
    def _bound_instance_id(cls, value: object) -> object:
        """Bound a valid string identity before it enters replicated history."""
        if isinstance(value, str):
            return InstanceId(_bounded_failure_reference(value))
        return value

    @field_validator("model_id", mode="before")
    @classmethod
    def _bound_model_id(cls, value: object) -> object:
        """Bound a valid string model identity before it enters replicated history."""
        if isinstance(value, str):
            return ModelId(_bounded_failure_reference(value))
        return value

    @field_validator("affected_node_ids", mode="before")
    @classmethod
    def _sort_affected_nodes(cls, value: object) -> object:
        """Canonicalize and bound nodes so failure capture cannot block teardown."""
        if isinstance(value, (list, tuple, set, frozenset)):
            raw_nodes = cast(
                "list[object] | tuple[object, ...] | set[object] | frozenset[object]",
                value,
            )
            if not all(isinstance(node_id, str) for node_id in raw_nodes):
                raise ValueError("affected_node_ids entries must be strings")
            node_identifiers = cast(
                "list[str] | tuple[str, ...] | set[str] | frozenset[str]",
                raw_nodes,
            )
            nodes = {
                NodeId(_bounded_failure_reference(node_id))
                for node_id in node_identifiers
            }
            return tuple(sorted(nodes)[:64])
        return value


class InstanceMeta(str, Enum):
    MlxRing = "MlxRing"
    MlxJaccl = "MlxJaccl"
    # Multi-node llama.cpp via the served engine's RPC backend (#328): one
    # driver runs llama-server --rpc, donors run ggml-rpc-server. Requesting it
    # explicitly is optional -- placement resolves a multi-node GGUF cycle to
    # this shape automatically when llama_server is the cycle's only common
    # multi-node engine.
    LlamaRpc = "LlamaRpc"


class BaseInstance(TaggedModel):
    instance_id: InstanceId
    shard_assignments: ShardAssignments
    # Context-admission ceiling (#145/#279 slice 2): the master computes this
    # ONCE at placement time and stamps it here, in the event-sourced placement
    # decision. Every rank then reads the identical value off replicated state
    # instead of recomputing from per-node memory — required now that node
    # memory lives in the (last-write-wins, unordered) telemetry plane rather
    # than the ordered event log, where divergent per-rank ceilings would
    # deadlock the collectives. ``None`` means no enforceable ceiling.
    context_token_limit: int | None = None
    excluded_nodes: list[NodeId] = Field(
        default_factory=list,
        description=(
            "The caller's per-placement node exclusions, stamped at "
            "placement time: repair re-placements (memory refusal, download "
            "failure) reconstruct their intent from the instance and keep "
            "honoring these instead of widening eligibility back to the "
            "full topology. Sorted for deterministic replicated events; "
            "empty for instances replayed from older event logs."
        ),
    )
    # FastAPI validates decoded JSON as Python data, where strict UUID fields
    # otherwise reject their own serialized string representation. Only UUID
    # members accept this representation; the enclosing model stays strict.
    excluded_install_ids: list[Annotated[UUID, Field(strict=False)]] = Field(
        default_factory=list,
        description=(
            "Caller-supplied stable machine exclusions, retained even while "
            "those machines are connected. Placement resolves them to current "
            "node IDs; repairs and restart recovery carry them so a new "
            "session or a fresh recorder cannot lose an exclusion. Sorted; "
            "empty when none were supplied and for legacy instances."
        ),
    )
    host_install_ids: dict[NodeId, Annotated[UUID, Field(strict=False)]] = Field(
        default_factory=dict,
        description=(
            "The stable install ID of each machine the placement runs on, "
            "stamped by the master when it places the instance. A node ID "
            "lasts one process, so this is how a later master, which may "
            "never have seen that node's identity, recognizes the same "
            "machine when it returns under a new node ID. Machines whose "
            "install ID was not known at placement are left out; empty for "
            "legacy instances."
        ),
    )
    system_role: Literal["steward"] | None = Field(
        default=None,
        description=(
            "Marks a fabric-maintained system placement. ``\"steward\"`` is "
            "the intelligent-fabric resident: the master re-establishes "
            "exactly one such placement while intelligent-fabric mode is "
            "enabled, the dashboard hides it from ordinary instance "
            "surfaces, and the API refuses ordinary deletion while the mode "
            "is on. ``None`` (the default, and the value on every instance "
            "replayed from older event logs) means a normal user placement. "
            "Repair re-placements re-stamp the role so it survives node "
            "loss."
        ),
    )
    requested_context_tokens: int | None = Field(
        default=None,
        ge=MIN_REQUESTED_CONTEXT_TOKENS,
        le=MAX_REQUESTED_CONTEXT_TOKENS,
        description=(
            "The caller's requested context window at placement, if any. Repair "
            "re-placements carry it forward so a replacement keeps the window "
            "the operator chose rather than falling back to the fleet default."
        ),
    )

    required_engine: RequiredEngine | None = Field(
        default=None,
        exclude_if=omit_unconstrained_engine,
        description="Only place on this engine or backend tag, including on repair.",
    )
    engine_order: list[str] = Field(
        default_factory=list,
        description=(
            "An engine order given for this launch only: backend tags, most "
            "preferred first. Placement consulted it ahead of the person's "
            "order for the model and the card's default. Repair re-placements "
            "carry it so a repair ranks engines the way the launch did. "
            "Empty for an ordinary launch and for instances from older logs."
        ),
    )

    @field_validator("engine_order")
    @classmethod
    def _require_well_formed_engine_order(cls, value: list[str]) -> list[str]:
        """Refuse a malformed order on an instance a caller supplies whole."""
        if value and (problem := engine_order_problem(value)) is not None:
            raise ValueError(problem)
        return value

    def shard(self, runner_id: RunnerId) -> ShardMetadata | None:
        return self.shard_assignments.runner_to_shard.get(runner_id, None)

    @model_validator(mode="after")
    def _backfill_context_token_limit(self) -> "BaseInstance":
        """Give legacy/hydrated instances a context-admission ceiling.

        Instances created before #279 slice 2 (replayed from an old event log
        or snapshot, or accepted via an older ``CreateInstance`` payload) carry
        ``context_token_limit=None``, which both the API pre-flight and the
        runner treat as "no ceiling" — so an upgraded cluster would serve those
        existing placements without the #145 admission guard, letting oversized
        requests reach MLX and OOM instead of getting a clean
        ``context_length_exceeded``. Fall back to the card's advertised
        ``context_length`` (static, deterministic across ranks). Freshly placed
        instances are already stamped by the master (placement's
        ``instance_context_token_limit`` itself returns the card limit when no
        memory-derived ceiling applies), so this only fills the legacy gap.

        For a window-committing served engine (llama.cpp / llama-server / vLLM, per
        ``shard_preallocates_kv_upfront``) the fallback is bounded to
        ``KV_CONTEXT_BUDGET_TOKENS``: the engine commits its load-time context
        window from this value (``serving_n_ctx``), so backfilling a large
        advertised context (e.g. 128k) would commit a fictitious window and OOM /
        fail to load. The budget floor is the safe legacy default; a freshly placed
        instance gets the real memory-fit ceiling instead. MLX (lazy KV) keeps the
        full advertised context.
        """
        if self.context_token_limit is None:
            # All shards of an instance share one model card, so any shard's
            # context_length is authoritative; take the first.
            shard = next(iter(self.shard_assignments.runner_to_shard.values()), None)
            if shard is not None:
                card = shard.model_card
                if shard_preallocates_kv_upfront(shard):
                    # A legacy served-engine instance ALWAYS needs a ceiling, even
                    # when the card's context_length is unknown (0): the engine still
                    # commits a window at KV_CONTEXT_BUDGET_TOKENS (serving_n_ctx
                    # falls back to the floor for a None ceiling), so leaving
                    # context_token_limit=None would let the API admit requests
                    # larger than the runner serves. Fall back to the floor (a known
                    # context_length is additionally bounded by it).
                    self.context_token_limit = (
                        min(card.context_length, KV_CONTEXT_BUDGET_TOKENS)
                        if card.context_length > 0
                        else KV_CONTEXT_BUDGET_TOKENS
                    )
                elif card.context_length > 0:
                    self.context_token_limit = card.context_length
        return self


class MlxRingInstance(BaseInstance):
    hosts_by_node: dict[NodeId, list[Host]]
    ephemeral_port: int


class MlxJacclInstance(BaseInstance):
    jaccl_devices: list[list[str | None]]
    jaccl_coordinators: dict[NodeId, str]


class LlamaRpcInstance(BaseInstance):
    """Multi-node llama.cpp placement: one driver plus RPC memory donors (#328).

    The driver node runs the served engine (``llama-server``) with
    ``--rpc <endpoints>`` and holds the model file; each donor node runs
    ``ggml-rpc-server`` bound to its stamped endpoint and lends GPU memory.
    llama.cpp splits weights/KV across the pooled devices proportional to
    their free memory, so the shard assignments carry no meaningful layer
    ranges (the driver's shard nominally spans all layers; donors carry the
    degenerate ``RpcDonorShardMetadata``). Endpoints are chosen at placement
    time from the observed connectivity between the pair, preferring the
    fastest interconnect (Thunderbolt first, #265), and must be static
    routable addresses (never link-local; see the multi-node GGUF design
    record's asymmetric-routing trap).
    """

    driver_node: NodeId
    """The node that runs llama-server and reads the model file."""

    donor_endpoints: dict[NodeId, str]
    """Per-donor ``ip:port`` the donor's ggml-rpc-server binds and the driver
    dials, keyed by donor node id."""


# TODO: Single node instance
Instance = MlxRingInstance | MlxJacclInstance | LlamaRpcInstance


def instance_meta_of(instance: Instance) -> InstanceMeta:
    """The ``InstanceMeta`` a concrete instance actually embodies.

    Placement normalizes and resolves shapes (a single-node cycle becomes a
    ring regardless of the requested meta; an RPC-capable cycle mints a
    ``LlamaRpcInstance`` even from a ring request), so consumers reporting or
    recovering intent must derive the meta from the instance TYPE, never echo
    the requested value. Single source of truth for that derivation.
    """
    if isinstance(instance, MlxJacclInstance):
        return InstanceMeta.MlxJaccl
    if isinstance(instance, LlamaRpcInstance):
        return InstanceMeta.LlamaRpc
    return InstanceMeta.MlxRing


class BoundInstance(CamelCaseModel):
    instance: Instance
    bound_runner_id: RunnerId
    bound_node_id: NodeId

    @property
    def bound_shard(self) -> ShardMetadata:
        shard = self.instance.shard(self.bound_runner_id)
        assert shard is not None
        return shard

    @property
    def is_image_model(self) -> bool:
        return (
            ModelTask.TextToImage in self.bound_shard.model_card.tasks
            or ModelTask.ImageToImage in self.bound_shard.model_card.tasks
        )

    @property
    def is_video_model(self) -> bool:
        return (
            ModelTask.TextToVideo in self.bound_shard.model_card.tasks
            or ModelTask.ImageToVideo in self.bound_shard.model_card.tasks
            or ModelTask.ReferenceToVideo in self.bound_shard.model_card.tasks
        )

    @property
    def is_music_model(self) -> bool:
        """Whether this instance runs a separate text-to-music engine."""
        return ModelTask.TextToMusic in self.bound_shard.model_card.tasks

    @property
    def is_separation_model(self) -> bool:
        """Whether this single-host instance loads a native source separator."""
        return ModelTask.AudioSeparation in self.bound_shard.model_card.tasks

    @property
    def is_embedding_model(self) -> bool:
        return ModelTask.TextEmbedding in self.bound_shard.model_card.tasks

    @property
    def is_speech_model(self) -> bool:
        return (
            ModelTask.TextToSpeech in self.bound_shard.model_card.tasks
            or ModelTask.SpeechToText in self.bound_shard.model_card.tasks
            or ModelTask.SpeechTranslation in self.bound_shard.model_card.tasks
        )

    @model_validator(mode="after")
    def validate_shard_exists(self) -> "BoundInstance":
        assert (
            self.bound_runner_id in self.instance.shard_assignments.runner_to_shard
        ), (
            "Bound Instance must be constructed with a runner_id that is in the instances assigned shards"
        )
        return self
