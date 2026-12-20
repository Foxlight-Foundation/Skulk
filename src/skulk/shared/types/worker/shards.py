from collections.abc import Iterable
from enum import Enum
from typing import TypeAlias, cast, final

from pydantic import ConfigDict, Field, JsonValue, field_validator

from skulk.shared.models.engine_memory_settings import EngineMemorySettings
from skulk.shared.models.llama_server_settings import LlamaServerSettings
from skulk.shared.models.model_cards import ModelCard
from skulk.shared.models.native_music_runtime import NativeMusicModelPolicy
from skulk.shared.models.separation_runtime import DemucsModelPolicy
from skulk.utils.pydantic_ext import CamelCaseModel, TaggedModel


def _is_none(value: object) -> bool:
    return value is None


@final
class EngineProfileStamp(CamelCaseModel):
    """Dispatch guard for profiled builds. Absent on all legacy placements."""

    model_config = ConfigDict(frozen=True, strict=True)

    digest: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 binding the exact selection, facts, descriptor and admission inputs.",
    )
    conditions: str = Field(
        pattern=r"^[0-9a-f]{32}$",
        description="Fingerprint of the selected node registration and execution conditions.",
    )
    pin_revision: int = Field(
        ge=0,
        description="Worker-acknowledged pin revision, including the latest clear.",
    )
    pinned_build: str | None = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Manifest digest required by the pin or null when unpinned.",
    )
    overhead_bytes: int = Field(
        ge=0, description="Verified package overhead used by memory admission."
    )
    node_id: str = Field(
        min_length=1,
        max_length=128,
        description="Runtime node authorized to serve this placement.",
    )


class Sharding(str, Enum):
    Tensor = "Tensor"
    Pipeline = "Pipeline"


class BaseShardMetadata(TaggedModel):
    """
    Defines a specific shard of the model that is ready to be run on a device.
    Replaces previous `Shard` object.
    """

    model_card: ModelCard
    device_rank: int
    world_size: int

    # The backend tag (e.g. "llama_cpp-vulkan") the master resolved for THIS
    # node at placement time, intersecting the card's compatible_backends with
    # the node's advertised backends. Persisting it makes worker engine dispatch
    # deterministic from replicated state instead of a node-local re-probe, and
    # lets a card legitimately resolve to different engines per node on a
    # heterogeneous cycle. ``None`` means the master did not record one (e.g. it
    # lacked the node's resources at placement); the worker then falls back to
    # its local backend probe. See #330.
    resolved_backend: str | None = None
    resolved_engine_build: str | None = Field(
        default=None,
        description="Exact native engine build selected by placement and required at sidecar launch.",
    )
    engine_options: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Resolved engine package options stamped by placement for both memory estimation and load.",
    )
    engine_options_digest: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of canonical resolved engine_options JSON, verified against drift before estimate and load.",
    )
    engine_profile: EngineProfileStamp | None = Field(
        default=None,
        exclude_if=_is_none,
        description="Host authorization for a profiled operation. Omitted for legacy shards.",
    )
    engine_chat_features: tuple[str, ...] | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "Negotiated chat dialect features stamped by placement for the "
            "selected Schema 2 engine package build so running instances retain "
            "their exact feature contract across later lane activations or rollbacks."
        ),
    )

    @field_validator("engine_chat_features", mode="before")
    @classmethod
    def _coerce_engine_chat_features(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(cast("Iterable[object]", value))
        return value
    memory_settings: EngineMemorySettings | None = Field(
        default=None,
        description="Effective engine/cache settings captured for shared memory admission and verified before allocation.",
    )
    llama_server_settings: LlamaServerSettings | None = Field(
        default=None,
        description="Node serving settings captured by placement for memory admission.",
    )
    separation_policy: DemucsModelPolicy | None = Field(
        default=None,
        description="Exact native separator device, artifact, FP32, thread and forward-window policy assessed at placement and rechecked before load.",
    )
    native_music_policy: NativeMusicModelPolicy | None = Field(
        default=None,
        description="Exact native music data, runtime payload, component precision and target-workload ceiling assessed at placement and reverified against observed selected files before load.",
    )

    # Error handling; equivalent to monkey-patch, but we can't monkey-patch runner.py
    # This is kinda annoying because it allocates memory in the ShardMetadata object. Can be rethought after Shanghai.
    immediate_exception: bool = False
    should_timeout: float | None = None

    start_layer: int = Field(ge=0)
    end_layer: int = Field(ge=0)
    n_layers: int = Field(ge=0)

    @property
    def is_first_layer(self) -> bool:
        return self.start_layer == 0

    @property
    def is_last_layer(self) -> bool:
        return self.end_layer == self.n_layers

    def __hash__(self) -> int:
        return hash(
            (
                self.model_card.model_id,
                self.start_layer,
                self.end_layer,
                self.n_layers,
                self.device_rank,
                self.world_size,
            )
        )


@final
class PipelineShardMetadata(BaseShardMetadata):
    """
    Pipeline parallelism shard meta.

    Layers are represented as a half-open interval [start_layer, end_layer),
    where start_layer is inclusive and end_layer is exclusive.
    """


@final
class CfgShardMetadata(BaseShardMetadata):
    """Shard metadata for CFG-parallel image generation models."""

    cfg_rank: int  # 0 = positive branch, 1 = negative branch
    cfg_world_size: int = 2

    # Pipeline-relative coordinates (computed at placement time)
    pipeline_rank: int  # rank within the pipeline group (0, 1, 2, ...)
    pipeline_world_size: int  # number of nodes per pipeline group


@final
class TensorShardMetadata(BaseShardMetadata):
    pass


@final
class RpcDonorShardMetadata(BaseShardMetadata):
    """Memory-donor shard of a multi-node llama.cpp RPC placement (#328).

    A donor node runs ``ggml-rpc-server`` and lends its GPU memory to the
    driver's ``llama-server --rpc``; llama.cpp distributes weights/KV across
    the pooled devices itself, so a donor holds NO Skulk-assigned layer range
    (``start_layer == end_layer == 0``) and never downloads or reads the model
    file. The degenerate layer range keeps the one-runner-per-node
    ``ShardAssignments`` invariant and ``BoundInstance.bound_shard`` working
    unchanged, while the distinct type is what the worker dispatches on: a
    donor runner's whole job is to serve ``ggml-rpc-server`` on the endpoint
    the placement stamped for it and report ready.
    """


ShardMetadata: TypeAlias = (
    PipelineShardMetadata
    | CfgShardMetadata
    | TensorShardMetadata
    | RpcDonorShardMetadata
)
