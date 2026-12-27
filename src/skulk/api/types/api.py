import re
import time
from collections.abc import Generator
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast, final
from uuid import uuid4

from pydantic import UUID4, BaseModel, ConfigDict, Field, JsonValue, field_validator

from skulk.shared.backends import engine_of

if TYPE_CHECKING:
    from skulk.provisioning.mlx_video import NativeVideoFeature
from skulk.shared.models.capabilities import ResolvedCapabilityProfile
from skulk.shared.models.image import ImageCardConfig
from skulk.shared.models.memory_estimate import (
    MAX_REQUESTED_CONTEXT_TOKENS,
    MIN_REQUESTED_CONTEXT_TOKENS,
)
from skulk.shared.models.model_cards import (
    AudioResponseFormat,
    ModelCard,
    ModelId,
    MusicEditMode,
    MusicPartClass,
    VideoCardConfig,
    VideoCompanionKind,
    VideoMode,
    native_music_is_absent,
)
from skulk.shared.models.registry import (
    RegistryAdvisory,
    RegistryCapabilityClaim,
    RegistryEngineSupportClaim,
)
from skulk.shared.models.separation import separation_is_absent
from skulk.shared.models.video_support import video_engine_feature_builds
from skulk.shared.types.audio_separation import SeparationStemName
from skulk.shared.types.common import CommandId, NodeId
from skulk.shared.types.engine_orders import engine_order_problem
from skulk.shared.types.memory import Memory
from skulk.shared.types.music import MusicJobStatus, MusicOutputManifest
from skulk.shared.types.text_generation import ReasoningEffort
from skulk.shared.types.video import (
    MAX_VIDEO_PROMPT_CHARS,
    MAX_VIDEO_STYLES,
    VIDEO_CODECS,
    VIDEO_CONTROL_STRENGTH_MAX,
    VIDEO_DEFAULT_CODEC,
    VIDEO_DEFAULT_GUIDE,
    VIDEO_DEFAULT_REFERENCE_FIDELITY,
    VIDEO_DEFAULT_SAMPLER,
    VIDEO_DEFAULT_SCHEDULER,
    VIDEO_GUIDE_KINDS,
    VIDEO_GUIDE_PREPROCESSORS,
    VIDEO_REFERENCE_FIDELITIES,
    VIDEO_SAMPLERS,
    VIDEO_SCHEDULERS,
    VIDEO_SHIFT_BOUNDS,
    VideoAudioConditioning,
    VideoCodecName,
    VideoDecoder,
    VideoEditing,
    VideoExecutionFeature,
    VideoGuidance,
    VideoGuideKind,
    VideoInpainting,
    VideoJobStatus,
    VideoPipeline,
    VideoPromptRelay,
    VideoReferenceFidelity,
    VideoSchedulerName,
    VideoUnionControl,
    derivable_guides,
    derivable_union_guides,
)
from skulk.shared.types.video_motion import VideoMotionTracks
from skulk.shared.types.worker.instances import Instance, InstanceId, InstanceMeta
from skulk.shared.types.worker.shards import Sharding, ShardMetadata
from skulk.store.installed_cards import InstalledArtifactRole, InstalledCardRecord
from skulk.store.library_source import LibraryArtifactOffer
from skulk.store.staging_eviction import StagedModelInfo
from skulk.utils.pydantic_ext import CamelCaseModel

FinishReason = Literal[
    "stop", "length", "tool_calls", "content_filter", "function_call", "error"
]
AudioTranscriptionResponseFormat = Literal[
    "json", "text", "verbose_json", "srt", "vtt", "ndjson"
]


class AudioTranscriptionDeltaEvent(BaseModel):
    """One progressive text delta from streaming speech transcription."""

    model_config = ConfigDict(frozen=True, strict=True)

    type: Literal["transcription.delta"] = "transcription.delta"
    model: str = Field(description="Mounted STT model serving the request.")
    sequence: int = Field(ge=0, description="Zero-based stream event sequence.")
    delta: str = Field(description="New transcript text not emitted previously.")
    language: str | None = Field(
        default=None, description="Detected or requested language when available."
    )
    segment_index: int | None = Field(
        default=None, description="Model-provided segment index when available."
    )


class AudioTranscriptionCompletedEvent(BaseModel):
    """Terminal successful transcript event for streaming STT."""

    model_config = ConfigDict(frozen=True, strict=True)

    type: Literal["transcription.completed"] = "transcription.completed"
    model: str = Field(description="Mounted STT model serving the request.")
    sequence: int = Field(ge=0, description="Zero-based stream event sequence.")
    text: str = Field(description="Complete transcript assembled from emitted deltas.")
    language: str | None = Field(
        default=None, description="Detected or requested language when available."
    )
    segments: tuple[dict[str, str | int | float | bool | None], ...] = Field(
        default=(), description="Normalized model-provided segment metadata."
    )


class AudioTranscriptionUsageEvent(BaseModel):
    """Terminal request-size usage event for streaming STT."""

    model_config = ConfigDict(frozen=True, strict=True)

    type: Literal["transcription.usage"] = "transcription.usage"
    model: str = Field(description="Mounted STT model serving the request.")
    sequence: int = Field(ge=0, description="Zero-based stream event sequence.")
    input_bytes: int = Field(ge=0, description="Accepted encoded upload byte count.")
    output_characters: int = Field(
        ge=0, description="Number of transcript characters emitted."
    )


class AudioTranscriptionErrorEvent(BaseModel):
    """Terminal typed failure event after streaming response admission."""

    model_config = ConfigDict(frozen=True, strict=True)

    type: Literal["transcription.error"] = "transcription.error"
    model: str = Field(description="Mounted STT model serving the request.")
    sequence: int = Field(ge=0, description="Zero-based stream event sequence.")
    code: str = Field(description="Stable machine-readable stream failure code.")
    message: str = Field(description="Human-readable failure detail.")


AudioTranscriptionStreamEvent = (
    AudioTranscriptionDeltaEvent
    | AudioTranscriptionCompletedEvent
    | AudioTranscriptionUsageEvent
    | AudioTranscriptionErrorEvent
)


class ErrorInfo(BaseModel):
    message: str
    type: str
    param: str | None = None
    code: int


class ErrorResponse(BaseModel):
    error: ErrorInfo


@final
class ModelRequirements(BaseModel):
    """Advisory whole-model requirements from effective catalog metadata.

    A result reserves no resources and grants no execution authority. Joined
    node compatibility, current artifact identity and placement admission must
    still be checked before loading a runner.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    model_id: str = Field(description="Exact selectable model alias.")
    card_digest: str = Field(
        pattern=r"^[a-f0-9]{64}$",
        description="SHA-256 of canonical card JSON excluding registry_snapshot_id.",
    )
    registry_card_id: str | None = Field(
        description="Signed card identity, when present."
    )
    context_tokens: int = Field(
        ge=1, description="Requested per-sequence context budget."
    )
    context_limit: int | None = Field(
        description="Advertised card context limit; null when unknown."
    )
    storage_bytes: int = Field(
        ge=0,
        description="Card weight bytes plus a declared GGUF vision projector; excludes runtime image, staging and caches.",
    )
    estimated_memory_bytes: int | None = Field(
        ge=0,
        description="Whole-model core footprint at the requested context; null when text KV geometry is unavailable or the task is not text generation.",
    )
    discrete_gpu_memory_fraction: float = Field(
        gt=0,
        le=1,
        description="Core fraction of discrete VRAM usable for the estimated footprint; do not sum GPU memory without supported sharding.",
    )
    unified_memory_fraction: float = Field(
        gt=0,
        le=1,
        description="Core Apple unified-memory working-set fraction of total RAM.",
    )
    compatible_backends: tuple[str, ...] = Field(
        description="Declared backend tags; live platform and runner constraints still apply."
    )
    required_capabilities: tuple[str, ...] = Field(
        description="Positively evidenced intrinsic capability identifiers for reporting; missing qualification does not revoke declared engine compatibility."
    )
    engine_support: tuple[RegistryEngineSupportClaim, ...] = Field(
        description="Matching upstream compatibility mappings and scoped qualification evidence; observed build/hardware provenance is not an eligibility list."
    )
    incomplete_capabilities: tuple[str, ...] = Field(
        description="Artifact capabilities with missing components; a missing dependency applies to the affected operation."
    )
    estimate_only: Literal[True] = Field(
        default=True,
        description="Estimates are neither measured fit nor a placement or spending authorization.",
    )


class ModelListModel(BaseModel):
    """Public model-catalog entry returned by the models endpoints."""

    id: str
    inference_capability: dict[str, JsonValue] | None = Field(
        default=None,
        description="Experimental delegated capability routing and usage facts; null for mounted model cards.",
    )
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "skulk"
    # openwebui fields
    hugging_face_id: str = Field(default="")
    name: str = Field(default="")
    description: str = Field(default="")
    context_length: int = Field(default=0)
    tags: list[str] = Field(default=[])
    storage_size_megabytes: int = Field(default=0)
    supports_tensor: bool = Field(default=False)
    tasks: list[str] = Field(default=[])
    is_custom: bool = Field(default=False)
    system_role: Literal["steward"] | None = Field(
        default=None,
        description=(
            'Set for fabric-managed system entries ("steward" = the '
            "intelligent-fabric resident, addressable as a chat model but "
            "not user-placeable). Model pickers should badge or separate "
            "these rather than listing them as ordinary models."
        ),
    )
    family: str = Field(default="")
    quantization: str = Field(default="")
    base_model: str = Field(default="")
    artifact_repository: str = Field(
        default="",
        description=(
            "Upstream repository containing the active installed artifact when one "
            "exists, otherwise the effective catalog artifact; distinct from id when "
            "multiple registry cards select files from one repository."
        ),
    )
    artifact_file: str | None = Field(
        default=None,
        description="Exact selected repository file for file-addressed artifacts.",
    )
    registry_card_id: str | None = Field(
        default=None,
        pattern=r"^card_[a-z2-7]{52}$",
        description=(
            "Immutable signed identity of the active installed card when one exists, "
            "otherwise the effective catalog card; null for local cards."
        ),
    )
    registry_snapshot_id: str | None = Field(
        default=None,
        description="Signed snapshot that supplied this card, or null for local cards.",
    )
    registry_provenance: Literal["foxlight", "agent", "community"] | None = Field(
        default=None,
        description=(
            "Audited signed-registry origin, or null for custom cards and installed cards without a registry identity."
        ),
    )
    registry_architecture: str | None = Field(
        default=None,
        description="Trusted open architecture identity from signed metadata.",
    )
    capability_claims: list[RegistryCapabilityClaim] = Field(
        default_factory=list,
        description="Open signed model/artifact capabilities independent of engines.",
    )
    engine_support: list[RegistryEngineSupportClaim] = Field(
        default_factory=list,
        description="Active signed engine/build claims matching this exact artifact.",
    )
    installed: bool = Field(
        default=False,
        description=(
            "Whether the authoritative cluster store, or the local node when the "
            "store has no record, has an active complete installed generation."
        ),
    )
    active_installed_identity: str | None = Field(
        default=None,
        description=(
            "Durable identity of the active cluster-store generation, falling back "
            "to the node-local generation when necessary."
        ),
    )
    installed_verification: (
        Literal["registry_verified", "local_legacy", "custom", "unresolved"] | None
    ) = Field(
        default=None,
        description="Evidence level binding the active card to local artifact bytes.",
    )
    current_registry_identity: str | None = Field(
        default=None,
        description="Current signed card identity for this alias, when available.",
    )
    update_available: bool = Field(
        default=False,
        description="Whether registry truth names a newer generation than the active installation.",
    )
    advisories: list[RegistryAdvisory] = Field(
        default_factory=list,
        description="Active signed warnings affecting this installed or current card.",
    )
    catalog_source: Literal["registry", "installed", "bundled", "custom"] = Field(
        default="installed",
        description=(
            "Trust and precedence source for this catalog entry: the signed "
            "registry, a card recorded with an installed model that carries "
            "no registry identity, a bundled built-in service or delegated "
            "capability descriptor, or an operator's custom card."
        ),
    )
    remote_code_approval_required: bool = Field(
        default=False,
        deprecated=True,
        description=(
            "Deprecated compatibility field. Current cards are authorized by "
            "signed publication or explicit addition and return false."
        ),
    )
    remote_code_trust_identity: str | None = Field(
        default=None,
        pattern=r"^(?:card|local)_[a-z2-7]{52}$",
        deprecated=True,
        description=(
            "Deprecated compatibility identity for the retired secondary "
            "repository-code approval ceremony."
        ),
    )
    remote_code_approved_for_cluster: bool = Field(
        default=False,
        deprecated=True,
        description=("Deprecated compatibility state for a legacy cluster approval."),
    )
    remote_code_approved_on_this_node: bool = Field(
        default=False,
        deprecated=True,
        description=(
            "Deprecated compatibility alias for remote_code_approved_for_cluster; "
            "model trust is no longer node-local."
        ),
    )
    remote_code_automatically_trusted: bool = Field(
        default=False,
        description=(
            "Whether repository code is authorized by the card's signed "
            "publication, its explicit addition, or an installed card recorded "
            "from an earlier release."
        ),
    )
    source_revision: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{40}$",
        description=(
            "Immutable Hugging Face source commit used for this model's "
            "qualified artifacts, or null when the card follows mutable main."
        ),
    )
    capabilities: list[str] = Field(
        default_factory=list,
        description="Coarse catalog capability labels such as text, vision, thinking, or embedding.",
    )
    reasoning: "ReasoningCapabilitySection | None" = Field(
        default=None,
        description="Optional declarative reasoning controls from the model card.",
    )
    modalities: "ModalitiesCapabilitySection | None" = Field(
        default=None,
        description="Optional declarative modality support details from the model card.",
    )
    audio: "AudioCapabilitySection | None" = Field(
        default=None,
        description="Optional declarative speech-serving metadata from the model card.",
    )
    music: "MusicCapabilitySection | None" = Field(
        default=None,
        description="Text-to-music family, lyric rule, and generation-target bounds.",
    )
    separation: "SeparationCapabilitySection | None" = Field(
        default=None,
        exclude_if=separation_is_absent,
        description="Native separator stem roles and sampling geometry; not loaded readiness.",
    )
    tooling: "ToolingCapabilitySection | None" = Field(
        default=None,
        description="Optional declarative tool-calling metadata from the model card.",
    )
    runtime: "RuntimeCapabilitySection | None" = Field(
        default=None,
        description="Optional declarative runtime integration hints from the model card.",
    )
    video: "VideoCapabilitySection | None" = Field(
        default=None,
        description=(
            "Declared video generation contract from the model card: modes, "
            "clip length range, canvas rules, audio output, and named adapters. "
            "Present only on video model cards."
        ),
    )
    image: ImageCardConfig | None = Field(
        default=None,
        description="Declared image geometry, references, RGBA and sampling contract.",
    )
    license: "LicenseSection | None" = Field(
        default=None,
        description=(
            "Operator-facing license facts from the model card, including the "
            "product display name the license may require. Informational only."
        ),
    )
    resolved_capabilities: "ResolvedModelCapabilities | None" = Field(
        default=None,
        description=(
            "Normalized runtime capabilities resolved from the model card and "
            "model-family defaults for the default tool-free request path. "
            "Request-specific options such as tools may change some resolved values."
        ),
    )


class RemoteCodeApprovalView(BaseModel):
    """Cluster approval state for one immutable model-card identity."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    card_id: str = Field(
        pattern=r"^(?:card|local)_[a-z2-7]{52}$",
        description=(
            "Signed registry card ID or content-derived local identity for an "
            "unsigned/custom card."
        ),
    )
    approved_for_cluster: bool = Field(
        description=(
            "Whether cluster Settings permit the card to download or execute "
            "repository code on every node."
        )
    )
    approved_on_this_node: bool = Field(
        deprecated=True,
        description=(
            "Deprecated compatibility alias for approved_for_cluster; trust "
            "decisions are synchronized across the cluster."
        ),
    )


class ResolvedModelCapabilities(BaseModel):
    """Normalized runtime behavior that UI and API consumers can safely inspect."""

    family: str = Field(
        default="",
        description="Resolved model family used for runtime behavior decisions.",
    )
    supports_thinking: bool = Field(
        default=False,
        description="Whether the runtime expects the model to expose a reasoning or thinking mode.",
    )
    supports_thinking_toggle: bool = Field(
        default=False,
        description="Whether thinking can be explicitly enabled or disabled for requests.",
    )
    supports_thinking_budget: bool = Field(
        default=False,
        description="Whether the runtime expects the model to accept a thinking or reasoning budget control.",
    )
    default_reasoning_effort: ReasoningEffort = Field(
        default="medium",
        description="Reasoning effort used when thinking is enabled without an explicit effort override.",
    )
    disabled_reasoning_effort: ReasoningEffort = Field(
        default="none",
        description="Reasoning effort used when thinking is explicitly disabled.",
    )
    reasoning_effort_levels: list[ReasoningEffort] = Field(
        default_factory=list,
        description=(
            "Reasoning efforts the model accepts while thinking, lowest first. A "
            "request for any other effort is served at the lowest accepted level "
            "at or above it. Empty means every effort is passed through unchanged."
        ),
    )
    preserve_reasoning_history: bool = Field(
        default=False,
        description=(
            "Whether earlier assistant turns keep their reasoning in the prompt "
            "the model sees."
        ),
    )
    thinking_format: str = Field(
        default="none",
        description="Resolved reasoning marker format expected from this model family.",
    )
    supports_image_input: bool = Field(
        default=False,
        description="Whether the runtime should treat the model as accepting image inputs.",
    )
    supports_audio_input: bool = Field(
        default=False,
        description="Whether the runtime should treat the model as accepting audio inputs.",
    )
    supports_speech_synthesis: bool = Field(
        default=False,
        description="Whether the runtime should treat the model as a text-to-speech model.",
    )
    supports_transcription: bool = Field(
        default=False,
        description="Whether the runtime should treat the model as a speech-to-text model.",
    )
    supports_speech_translation: bool = Field(
        default=False,
        description="Whether the runtime should treat the model as supporting speech translation.",
    )
    supports_audio_output: bool = Field(
        default=False,
        description="Whether the runtime should expect this model to produce audio output.",
    )
    supports_realtime_audio: bool = Field(
        default=False,
        description="Whether the runtime should expect this model to expose realtime audio sessions.",
    )
    default_audio_response_format: str | None = Field(
        default=None,
        description="Default encoded audio response format for speech synthesis, when declared.",
    )
    audio_response_formats: list[str] = Field(
        default_factory=list,
        description="Encoded audio response formats the model can produce.",
    )
    supports_tool_calling: bool = Field(
        default=False,
        description="Whether the runtime expects the model to support structured tool calling.",
    )
    builtin_tools: list[str] = Field(
        default_factory=list,
        description="Builtin platform tool contracts that Skulk may expose to this model family.",
    )
    tool_call_format: str = Field(
        default="generic",
        description="Resolved tool-call output format family used for parsing.",
    )
    prompt_renderer: str = Field(
        default="tokenizer",
        description="Resolved prompt renderer strategy used to prepare requests for this model.",
    )
    output_parser: str = Field(
        default="generic",
        description="Resolved output parser strategy used to interpret model responses.",
    )
    supports_native_multimodal: bool = Field(
        default=False,
        description="Whether the runtime can use a native multimodal execution path for the model.",
    )

    @classmethod
    def from_profile(
        cls, profile: ResolvedCapabilityProfile
    ) -> "ResolvedModelCapabilities":
        return cls(
            family=profile.family,
            supports_thinking=profile.supports_thinking,
            supports_thinking_toggle=profile.supports_thinking_toggle,
            supports_thinking_budget=profile.supports_thinking_budget,
            default_reasoning_effort=profile.default_reasoning_effort,
            disabled_reasoning_effort=profile.disabled_reasoning_effort,
            reasoning_effort_levels=list(profile.reasoning_effort_levels),
            preserve_reasoning_history=profile.preserve_reasoning_history,
            thinking_format=profile.thinking_format.value,
            supports_image_input=profile.supports_image_input,
            supports_audio_input=profile.supports_audio_input,
            supports_speech_synthesis=profile.supports_speech_synthesis,
            supports_transcription=profile.supports_transcription,
            supports_speech_translation=profile.supports_speech_translation,
            supports_audio_output=profile.supports_audio_output,
            supports_realtime_audio=profile.supports_realtime_audio,
            default_audio_response_format=(
                profile.default_audio_response_format.value
                if profile.default_audio_response_format is not None
                else None
            ),
            audio_response_formats=[
                response_format.value
                for response_format in profile.audio_response_formats
            ],
            supports_tool_calling=profile.supports_tool_calling,
            builtin_tools=[tool.value for tool in profile.builtin_tools],
            tool_call_format=profile.tool_call_format.value,
            prompt_renderer=profile.prompt_renderer.value,
            output_parser=profile.output_parser.value,
            supports_native_multimodal=profile.supports_native_multimodal,
        )


class ReasoningCapabilitySection(BaseModel):
    """Snake-case reasoning metadata exposed by the models API."""

    supports_toggle: bool | None = None
    supports_budget: bool | None = None
    format: str | None = None
    default_effort: ReasoningEffort | None = None
    disabled_effort: ReasoningEffort | None = None
    effort_levels: list[ReasoningEffort] | None = None
    preserve_in_history: bool | None = None

    @classmethod
    def from_model_card(
        cls, model_card: ModelCard
    ) -> "ReasoningCapabilitySection | None":
        config = model_card.reasoning
        if config is None:
            return None
        return cls(
            supports_toggle=config.supports_toggle,
            supports_budget=config.supports_budget,
            format=config.format.value if config.format is not None else None,
            default_effort=config.default_effort,
            disabled_effort=config.disabled_effort,
            effort_levels=config.effort_levels,
            preserve_in_history=config.preserve_in_history,
        )


class ModalitiesCapabilitySection(BaseModel):
    """Snake-case modality metadata exposed by the models API."""

    supports_audio_input: bool | None = None
    supports_native_multimodal: bool | None = None

    @classmethod
    def from_model_card(
        cls, model_card: ModelCard
    ) -> "ModalitiesCapabilitySection | None":
        config = model_card.modalities
        if config is None:
            return None
        return cls(
            supports_audio_input=config.supports_audio_input,
            supports_native_multimodal=config.supports_native_multimodal,
        )


class AudioCapabilitySection(BaseModel):
    """Snake-case speech metadata exposed by the models API."""

    kind: str | None = Field(
        default=None,
        description="Speech serving kind declared by the card: tts or stt.",
    )
    default_response_format: str | None = Field(
        default=None,
        description="Default encoded audio response format for TTS requests.",
    )
    response_formats: list[str] = Field(
        default_factory=list,
        description="Encoded audio response formats declared for TTS requests.",
    )
    supports_streaming: bool | None = Field(
        default=None,
        description=(
            "Whether the card declares streaming speech support after "
            "runtime validation."
        ),
    )
    supports_realtime: bool | None = Field(
        default=None,
        description="Whether the model declares realtime audio session support.",
    )
    supports_voice_listing: bool | None = Field(
        default=None,
        description="Whether the model declares voice-listing support.",
    )
    default_voice: str | None = Field(
        default=None,
        description="Stable voice used when a request omits an explicit voice.",
    )
    voices: list[str] = Field(
        default_factory=list,
        description="Stable built-in or bundled-reference voice identifiers.",
    )
    supports_reference_audio: bool | None = Field(
        default=None,
        description="Whether the model accepts managed reference audio.",
    )
    supports_translation: bool | None = Field(
        default=None,
        description="Whether the model declares speech translation support.",
    )
    sample_rates: list[int] = Field(
        default_factory=list,
        description="Declared input or output sample rates in hertz.",
    )

    @classmethod
    def from_model_card(cls, model_card: ModelCard) -> "AudioCapabilitySection | None":
        config = model_card.audio
        if config is None:
            return None
        return cls(
            kind=config.kind.value if config.kind is not None else None,
            default_response_format=(
                config.default_response_format.value
                if config.default_response_format is not None
                else None
            ),
            response_formats=[item.value for item in config.response_formats],
            supports_streaming=config.supports_streaming,
            supports_realtime=config.supports_realtime,
            supports_voice_listing=config.supports_voice_listing,
            default_voice=config.default_voice,
            voices=list(config.voices),
            supports_reference_audio=config.supports_reference_audio,
            supports_translation=config.supports_translation,
            sample_rates=list(config.sample_rates),
        )


class NativeMusicCapabilitySection(BaseModel):
    """Intrinsic native ACE editing support, independent of live runner readiness."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    variant: Literal["base"] = Field(description="Native ACE checkpoint variant.")
    editing_modes: tuple[MusicEditMode, ...] = Field(description="Model editing operations; not an assertion of current endpoint or runner availability.")
    part_classes: tuple[MusicPartClass, ...] = Field(description="Native Add a part classes; finer instrumentation uses the prompt.")
    sample_rate: Literal[48000] = Field(description="Native output sample rate in Hz.")
    audio_channels: Literal[2] = Field(description="Native output channel count.")


class MusicCapabilitySection(BaseModel):
    """Intrinsic music model contract; live mounted capacity remains separate."""

    model_config = ConfigDict(frozen=True, strict=True)

    native: NativeMusicCapabilitySection | None = Field(
        default=None, exclude_if=native_music_is_absent,
        description="Intrinsic native editing metadata; absent for existing GGUF generators.",
    )
    family: Literal["minimax_music3", "ace_step_1_5"] = Field(
        description="Music model family."
    )
    lyrics: Literal["required", "optional", "unsupported"] = Field(
        description="Whether lyrics are required or permitted."
    )
    min_seconds: int = Field(description="Shortest generation target accepted.")
    max_seconds: int = Field(description="Longest generation target accepted.")
    output_format: Literal["wav"] = Field(
        default="wav", description="Only result format in the first music release."
    )

    @classmethod
    def from_model_card(cls, model_card: ModelCard) -> "MusicCapabilitySection | None":
        """Project typed music truth, or None for a non-music model."""
        config = model_card.music
        if config is None:
            return None
        native = config.native
        return cls(
            native=NativeMusicCapabilitySection(
                variant=native.variant, editing_modes=native.editing_modes,
                part_classes=native.part_classes, sample_rate=native.sample_rate,
                audio_channels=native.audio_channels,
            ) if native is not None else None,
            family=config.family.value,
            lyrics=config.lyrics.value,
            min_seconds=config.min_seconds,
            max_seconds=config.max_seconds,
        )


class SeparationCapabilitySection(BaseModel):
    """Public native stem geometry, independent of a mounted runner's readiness."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    family: Literal["htdemucs"] = Field(description="Explicit native separator family.")
    stems: tuple[SeparationStemName, ...] = Field(
        min_length=4, max_length=4, description="Ordered native output stem roles."
    )
    sample_rate: Literal[44100] = Field(description="Native samples per second.")
    audio_channels: Literal[2] = Field(description="Native channels per stem.")
    trained_segment_seconds: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Training window, independent of API source or split limits.",
    )

    @classmethod
    def from_model_card(cls, model_card: ModelCard) -> "SeparationCapabilitySection | None":
        """Project explicit separator truth; return None for other model kinds."""
        config = model_card.separation
        if config is None:
            return None
        return cls(
            family=config.family,
            stems=config.stems,
            sample_rate=config.sample_rate,
            audio_channels=config.audio_channels,
            trained_segment_seconds=config.trained_segment_seconds,
        )


VideoModeName = Literal["t2va", "fl2va", "ref2va"]
"""Wire spelling of a video generation mode, shared by the models-route
projection and the video job request so generated clients see one enum."""


class VideoAdapterSection(BaseModel):
    """One named adapter (LoRA) a video card ships, selectable per request."""

    model_config = ConfigDict(frozen=True, strict=True)

    name: str = Field(
        description="Adapter name accepted by the video job `lora` field."
    )
    modes: list[VideoModeName] = Field(
        default_factory=list,
        description="Generation modes the adapter is trained for; empty means every mode.",
    )
    steps: int | None = Field(
        default=None, description="Sampling steps the adapter was trained for."
    )
    strength: float | None = Field(
        default=None, description="Default adapter strength."
    )
    video_shift: float | None = Field(
        default=None,
        description="Video sigma shift a render with this adapter uses when the request sets none; null keeps the card's.",
    )
    audio_shift: float | None = Field(
        default=None,
        description="Audio sigma shift a render with this adapter uses when the request sets none; null keeps the card's.",
    )


class VideoStyleSection(BaseModel):
    """One style embedding a video card ships, selectable per request."""

    model_config = ConfigDict(frozen=True, strict=True)

    name: str = Field(
        description="Style name accepted by the video job `styles` field."
    )
    modes: list[VideoModeName] = Field(
        default_factory=list,
        description="Generation modes the style is declared for; empty means every mode.",
    )


class VideoGuideWeightsSection(BaseModel):
    """Preprocessor weights a guide loads, with the license their repository declares."""

    model_config = ConfigDict(frozen=True, strict=True)

    name: str = Field(description="The card companion's name.")
    repository: str | None = Field(
        default=None, description="Hosting repository when it is not the card's own."
    )
    license: str | None = Field(
        default=None, description="License identifier the hosting repository declares."
    )


class VideoGuideSection(BaseModel):
    """One guide a video card derives from an ordinary control clip."""

    model_config = ConfigDict(frozen=True, strict=True)

    kind: VideoGuideKind = Field(
        description="Signal kind: `control_kind` for ControlNet requests or `union_control.guide` for explicit Union requests."
    )
    modes: list[VideoModeName] = Field(
        description="Generation modes the card derives this guide for."
    )
    weights: list[VideoGuideWeightsSection] = Field(
        default_factory=list,
        description="Preprocessor weights the guide loads; empty when it needs none.",
    )


class VideoReferenceLimitsSection(BaseModel):
    """Per-kind reference attachment limits for reference-to-video cards."""

    model_config = ConfigDict(frozen=True, strict=True)

    max_images: int = Field(
        default=0, description="Reference images accepted per request."
    )
    max_videos: int = Field(
        default=0, description="Reference clips accepted per request."
    )
    max_audio_clips: int = Field(
        default=0, description="Reference audio clips accepted per request."
    )
    max_files: int | None = Field(
        default=None, description="Total attachments accepted, when bounded."
    )
    clip_min_seconds: int | None = Field(
        default=None, description="Shortest reference clip accepted."
    )
    clip_max_seconds: int | None = Field(
        default=None, description="Longest reference clip accepted."
    )
    total_clip_seconds: int | None = Field(
        default=None, description="Combined reference clip length accepted."
    )


@final
class VideoPipelineDefaults(BaseModel):
    """Sampling defaults for one family workflow, independent of another workflow."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    base_steps: int = Field(ge=1, le=1000, description="Base-stage integration intervals when the caller omits steps.")
    sampler: str = Field(description="Fixed workflow sampler recorded for execution; callers omit overrides.")
    sampling_stage_steps: list[int] = Field(description="Default integration intervals for every stage.")
    guidance: VideoGuidance | None = Field(default=None, description="Base-stage guidance defaults for this workflow.")


class VideoCapabilitySection(BaseModel):
    """Declared video generation contract from the model card.

    Mirrors the card's ``video`` section so a client can build a valid
    ``POST /v1/videos`` request without a copy of the card: which modes it
    serves, the clip length range, the canvas rules, whether it renders a
    synchronized audio track, and the named adapters with their trained
    step counts.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    modes: list[VideoModeName] = Field(description="Generation modes the card serves.")
    transformer_variant: Literal["distilled", "dev"] | None = Field(
        default=None,
        description="Selected transformer's training variant when declared.",
    )
    pipelines: list[VideoPipeline] = Field(default_factory=list, description="Implemented baseline family pipelines available with this selected artifact.")
    pipeline_modes: dict[VideoPipeline, list[VideoModeName]] = Field(default_factory=dict, description="Modes permitted by every required asset of each implemented pipeline.")
    pipeline_defaults: dict[VideoPipeline, VideoPipelineDefaults] = Field(default_factory=dict, description="Workflow-specific defaults; a workflow does not inherit another workflow's steps or guidance.")
    engine_feature_builds: dict[str, list[VideoExecutionFeature]] = Field(default_factory=dict, description="Issued advanced feature sets keyed by native build or Comfy source/payload identity. Match the placed instance's resolved build, not current node inventory; Comfy selectors omit only the /torch@version segment.")
    decoders: list[VideoDecoder] = Field(default_factory=list, description="Selectable decoders whose exact components are present.")
    decoder_modes: dict[VideoDecoder, list[VideoModeName]] = Field(default_factory=dict, description="Modes permitted by each selected decoder and its pipeline assets.")
    temporal_upscaling: bool = Field(default=False, description="DFR temporal x2 is available with selected temporal and spatial refinement assets.")
    temporal_upscaling_modes: list[VideoModeName] = Field(default_factory=list, description="DFR modes permitted by the selected temporal upscaler and spatial refinement assets.")
    generated_keyframes: bool = Field(default=False, description="Whether internal detailing keyframe tokens are supported by this artifact.")
    automatic_duration: bool = Field(default=False, description="Whether an exact duration head is selected.")
    automatic_duration_modes: list[VideoModeName] = Field(default_factory=list, description="Implemented modes permitted by the selected duration head.")
    audio_conditioning: bool = Field(default=False, description="A selected artifact and available engine can freeze prepared source audio in both sampling stages.")
    editing: list[Literal["retake", "extend"]] = Field(default_factory=list, description="Source-video operations implemented by an issued owned engine build.")
    motion_tracks: bool = Field(default=False, description="The selected pack and an issued engine implement Motion Track conditioning.")
    inpainting: bool = Field(default=False, description="The selected pack and an issued engine implement masked inpainting and larger-canvas source placement.")
    union_control: bool = Field(default=False, description="Union IC-LoRA execution is available in an issued owned engine build.")
    union_guides: list[VideoGuideSection] = Field(default_factory=list, description="Native preprocessing choices for explicit union_control requests; these do not authorize ordinary control_kind requests.")
    prompt_relay: bool = Field(default=False, description="Timed local prompts are implemented by an issued owned engine build.")
    guidance: VideoGuidance | None = Field(default=None, description="Default guided LTX base-stage scales; null for distilled or other families.")
    min_seconds: int = Field(description="Shortest clip length accepted.")
    max_seconds: int = Field(description="Longest clip length accepted.")
    fps: int = Field(description="Output frame rate.")
    frame_grid_multiple: int = Field(
        description="Frame counts snap to this multiple plus the offset."
    )
    frame_grid_offset: int = Field(description="Frame grid offset.")
    canvas_multiple: int = Field(
        description="Canvas dimensions must be multiples of this."
    )
    min_short_edge: int | None = Field(
        default=None,
        description="Minimum canvas edge imposed by the implemented pipeline.",
    )
    default_short_edge: int | None = Field(
        default=None, description="Trained short edge when `size` is omitted."
    )
    max_pixels: int | None = Field(default=None, description="Pixel budget per frame.")
    aspect_ratios: list[str] = Field(
        default_factory=list, description="Advisory aspect ratios the card lists."
    )
    audio_output: bool = Field(
        description="Whether renders carry a synchronized audio track."
    )
    audio_sample_rate: int | None = Field(
        default=None, description="Audio sample rate of rendered clips."
    )
    audio_channels: int | None = Field(
        default=None, description="Audio channels of rendered clips."
    )
    default_steps: int = Field(
        description="Sampling steps when no adapter is selected."
    )
    sampling_stage_steps: list[int] = Field(
        default_factory=list,
        description="Fixed interval counts for successive sampling stages; empty for a variable schedule.",
    )
    reference_limits: VideoReferenceLimitsSection | None = Field(
        default=None,
        description="Reference attachment limits for reference-to-video cards.",
    )
    adapters: list[VideoAdapterSection] = Field(
        default_factory=list,
        description="Named adapters (LoRAs) selectable through the job `lora` field.",
    )
    styles: list[VideoStyleSection] = Field(
        default_factory=list,
        description="Style embeddings selectable through the job `styles` field.",
    )
    samplers: list[str] = Field(
        default_factory=lambda: list(VIDEO_SAMPLERS),
        description="Every sampler the job `sampler` field accepts: the engine's list, not a recommendation.",
    )
    default_sampler: str = Field(
        default=VIDEO_DEFAULT_SAMPLER,
        description="Sampler a render uses when the request names none.",
    )
    schedulers: list[str] = Field(
        default_factory=lambda: list(VIDEO_SCHEDULERS),
        description="Every sigma schedule the job `scheduler` field accepts.",
    )
    default_scheduler: str = Field(
        default=VIDEO_DEFAULT_SCHEDULER,
        description="Sigma schedule a render uses when the request names none.",
    )
    video_shift: float | None = Field(
        default=None,
        description="The card's trained video sigma shift, used when neither the request nor its adapter sets one; null keeps the model's built-in value.",
    )
    audio_shift: float | None = Field(
        default=None,
        description="The card's trained audio sigma shift, used when neither the request nor its adapter sets one; null keeps the model's built-in value.",
    )
    shift_bounds: list[float] = Field(
        default_factory=lambda: list(VIDEO_SHIFT_BOUNDS),
        description="Inclusive range the job `video_shift` and `audio_shift` fields accept.",
    )
    reference_fidelities: list[str] = Field(
        default_factory=list,
        description="Reference sizings the job `reference_fidelity` field accepts; empty when the card serves no `ref2va`.",
    )
    default_reference_fidelity: str | None = Field(
        default=None,
        description="Reference sizing a `ref2va` render uses when the request names none.",
    )
    codecs: list[str] = Field(
        default_factory=lambda: list(VIDEO_CODECS),
        description="Every codec the job `codec` field accepts.",
    )
    default_codec: str = Field(
        default=VIDEO_DEFAULT_CODEC,
        description="Codec a render is written with by default.",
    )
    guides: list[VideoGuideSection] = Field(
        default_factory=list,
        description=(
            "Guides the card derives from a `control` clip, selectable through the "
            "job `control_kind` field; empty when it has no ControlNet."
        ),
    )
    default_guide: VideoGuideKind | None = Field(
        default=None,
        description="The guide a `control` clip gives when `control_kind` is omitted.",
    )
    control_strength_bounds: list[float] = Field(
        default_factory=lambda: [0.0, VIDEO_CONTROL_STRENGTH_MAX],
        description="Inclusive range the job `control_strength` field accepts.",
    )
    default_control_strength: float | None = Field(
        default=None,
        description=(
            "ControlNet strength a render uses when `control_strength` is omitted: "
            "the card's ControlNet's own, else 1; null when the card has no ControlNet."
        ),
    )
    default_control_window: list[float] = Field(
        default_factory=lambda: [0.0, 1.0],
        description=(
            "Schedule fractions `control_start` and `control_end` take when omitted: "
            "the ControlNet steers across the whole schedule."
        ),
    )

    @classmethod
    def from_model_card(cls, model_card: ModelCard) -> "VideoCapabilitySection | None":
        """Project the card's declared video contract, or ``None`` for non-video cards."""
        config = model_card.video
        if config is None:
            return None
        limits = config.reference_limits
        guides = _guide_sections(config)
        ltx = model_card.family == "ltx-2.5"
        engines = {engine_of(backend) for backend in model_card.placement.compatible_backends}
        native_only = ltx and engines == {"mlx_video"}
        if "mlx_video" in engines:
            from skulk.provisioning.mlx_video import published_video_features

            native_features: frozenset[NativeVideoFeature] = published_video_features()
        else:
            native_features = frozenset()
        def companion_modes(kind: VideoCompanionKind, name: str) -> list[VideoModeName]:
            return cast("list[VideoModeName]", [mode.value for mode in config.modes if mode in (VideoMode.TextToAudioVideo, VideoMode.FramesToAudioVideo) and any(item.kind is kind and item.name == name and item.supports_mode(mode) for item in config.companions)])

        prerequisites = ltx and config.audio_output and config.frame_grid_multiple == 8 and config.frame_grid_offset == 1
        spatial_modes: list[VideoModeName] = companion_modes(VideoCompanionKind.LatentUpscaler, "spatial_x2") if prerequisites else []
        distilled_modes: list[VideoModeName] = spatial_modes if config.transformer_variant == "distilled" else []
        dev_modes: list[VideoModeName] = [mode for mode in spatial_modes if mode in companion_modes(VideoCompanionKind.Lora, "distilled_refinement")] if config.transformer_variant == "dev" else []
        ltx_distilled, ltx_dev = bool(distilled_modes), bool(dev_modes)
        ltx_available = ltx_distilled or ltx_dev
        feature_builds = video_engine_feature_builds(engines) if ltx else {}
        available_features = {feature for features in feature_builds.values() for feature in features}
        pipeline_modes: dict[VideoPipeline, list[VideoModeName]] = {}
        if distilled_modes:
            pipeline_modes["distilled_two_stage"] = distilled_modes
            dfr_modes: list[VideoModeName] = [mode for mode in distilled_modes if mode in companion_modes(VideoCompanionKind.Lora, "dfr_spatial")]
            if "comfy" in engines and config.generated_keyframes and dfr_modes:
                pipeline_modes["dfr"] = dfr_modes
        if dev_modes:
            pipeline_modes["dev_two_stage"] = dev_modes
            if any("hq_two_stage" in features for features in feature_builds.values()):
                pipeline_modes["hq_two_stage"] = dev_modes
        motion_modes: list[VideoModeName] = ["fl2va"] if prerequisites and config.transformer_variant == "distilled" and "comfy" in engines and "motion_tracks" in available_features and "fl2va" in companion_modes(VideoCompanionKind.Lora, "motion_tracks") else []
        if motion_modes:
            # Motion Track samples once at the final canvas; an unrelated
            # spatial-upscaler dependency must not hide this executable path.
            pipeline_modes["motion_tracks"] = motion_modes
        served_modes: list[VideoModeName] = distilled_modes or dev_modes
        served_modes = list(dict.fromkeys([*served_modes, *motion_modes]))
        reference_mode: list[VideoModeName] = ["ref2va"] if prerequisites and VideoMode.ReferenceToAudioVideo in config.modes else []
        spatial_reference = any(item.kind is VideoCompanionKind.LatentUpscaler and item.name == "spatial_x2" and item.supports_mode(VideoMode.ReferenceToAudioVideo) for item in config.companions)
        audio_conditioning = bool(reference_mode) and spatial_reference and config.transformer_variant == "distilled" and config.audio_conditioning and ("comfy" in engines or "audio_conditioning" in native_features)
        editing: list[Literal["retake", "extend"]] = [operation for operation in config.editing if reference_mode and operation in available_features and (operation == "retake" or config.transformer_variant == "dev" or spatial_reference)]
        inpaint_modes: list[VideoModeName] = reference_mode if prerequisites and config.transformer_variant == "distilled" and "comfy" in engines and "inpaint" in available_features and any(item.kind is VideoCompanionKind.Lora and item.name == "inpaint" and item.supports_mode(VideoMode.ReferenceToAudioVideo) for item in config.companions) else []
        if audio_conditioning:
            pipeline_modes["distilled_two_stage"] = [*distilled_modes, *reference_mode]
        if inpaint_modes:
            # This workflow upsamples decoded pixels between stages. It does
            # not depend on the ordinary spatial_x2 latent-upscaler companion.
            pipeline_modes["inpaint"] = inpaint_modes
        for operation in editing:
            pipeline_modes[operation] = reference_mode
        pipeline_defaults: dict[VideoPipeline, VideoPipelineDefaults] = {"hq_two_stage": VideoPipelineDefaults(base_steps=15, sampler="res2s", sampling_stage_steps=[15, 3], guidance=VideoGuidance(modality_scale=3.0))} if "hq_two_stage" in pipeline_modes else {}
        if motion_modes:
            pipeline_defaults["motion_tracks"] = VideoPipelineDefaults(base_steps=8, sampler="euler_ancestral", sampling_stage_steps=[8])
        if inpaint_modes:
            pipeline_defaults["inpaint"] = VideoPipelineDefaults(base_steps=8, sampler="euler_ancestral", sampling_stage_steps=[8, 2])
        for operation in editing:
            base_steps = 8 if config.transformer_variant == "distilled" else 30
            single_stage = operation == "retake" or config.transformer_variant == "dev"
            pipeline_defaults[operation] = VideoPipelineDefaults(base_steps=base_steps, sampler="euler" if single_stage else "euler_ancestral", sampling_stage_steps=[base_steps] if single_stage else [base_steps, 3])
        if audio_conditioning or editing or inpaint_modes:
            served_modes = [*served_modes, *reference_mode]
        decoder_modes: dict[VideoDecoder, list[VideoModeName]] = {}
        if served_modes:
            decoder_modes["convolutional"] = served_modes
        diffusion_modes: list[VideoModeName] = [mode for mode in served_modes if any(item.kind is VideoCompanionKind.VideoDecoder and item.name == "diffusion_decoder" and item.supports_mode(VideoMode(mode)) for item in config.companions)]
        if diffusion_modes:
            decoder_modes["diffusion"] = diffusion_modes
        duration_modes: list[VideoModeName] = [mode for mode in served_modes if mode in companion_modes(VideoCompanionKind.DurationHead, "duration_head")]
        temporal_modes: list[VideoModeName] = [mode for mode in pipeline_modes.get("dfr", []) if mode in companion_modes(VideoCompanionKind.LatentUpscaler, "temporal_x2")]
        return cls(
            modes=cast("list[VideoModeName]", [mode.value for mode in config.modes]),
            transformer_variant=config.transformer_variant,
            pipelines=list(pipeline_modes),
            pipeline_modes=pipeline_modes,
            pipeline_defaults=pipeline_defaults,
            engine_feature_builds=feature_builds,
            codecs=["h264"] if native_only else list(VIDEO_CODECS),
            decoders=list(decoder_modes),
            decoder_modes=decoder_modes,
            temporal_upscaling=bool(temporal_modes),
            temporal_upscaling_modes=temporal_modes,
            generated_keyframes=ltx_available and config.generated_keyframes,
            automatic_duration=bool(duration_modes),
            automatic_duration_modes=duration_modes,
            audio_conditioning=audio_conditioning,
            editing=editing,
            motion_tracks=bool(motion_modes),
            inpainting=bool(inpaint_modes),
            union_control=ltx_available and config.union_control and "union_control" in available_features,
            union_guides=_guide_sections(config, guide_contract="union") if ltx_available and config.union_control and "union_control" in available_features else [],
            prompt_relay=ltx_available and config.prompt_relay and "prompt_relay" in available_features,
            guidance=VideoGuidance() if ltx_dev else None,
            min_seconds=config.min_seconds,
            max_seconds=config.max_seconds,
            fps=config.fps,
            frame_grid_multiple=config.frame_grid_multiple,
            frame_grid_offset=config.frame_grid_offset,
            canvas_multiple=64 if ltx else config.canvas_multiple,
            min_short_edge=128 if ltx else None,
            default_short_edge=config.default_short_edge,
            max_pixels=config.max_pixels,
            aspect_ratios=list(config.aspect_ratios),
            audio_output=config.audio_output,
            audio_sample_rate=config.audio_sample_rate,
            audio_channels=config.audio_channels,
            default_steps=config.default_steps,
            sampling_stage_steps=[8, 3] if ltx_distilled else [],
            samplers=[] if native_only else (["euler_ancestral", *(["euler"] if "dfr" in pipeline_modes or "retake" in editing else [])] if ltx_distilled else ["euler"] if ltx_dev else [])
            if ltx
            else list(VIDEO_SAMPLERS),
            default_sampler="euler_ancestral"
            if ltx_distilled
            else ("euler" if ltx_dev else "unsupported" if ltx else VIDEO_DEFAULT_SAMPLER),
            schedulers=[] if ltx else list(VIDEO_SCHEDULERS),
            default_scheduler=("ltx" if native_only else "manual" if ltx_distilled else "ltx" if ltx_dev else "unsupported")
            if ltx
            else VIDEO_DEFAULT_SCHEDULER,
            shift_bounds=[] if ltx else list(VIDEO_SHIFT_BOUNDS),
            video_shift=config.video_shift,
            audio_shift=config.audio_shift,
            reference_fidelities=(
                list(VIDEO_REFERENCE_FIDELITIES)
                if not ltx and VideoMode.ReferenceToAudioVideo in config.modes
                else []
            ),
            default_reference_fidelity=(
                VIDEO_DEFAULT_REFERENCE_FIDELITY
                if not ltx and VideoMode.ReferenceToAudioVideo in config.modes
                else None
            ),
            reference_limits=(
                VideoReferenceLimitsSection(
                    max_images=limits.max_images,
                    max_videos=limits.max_videos,
                    max_audio_clips=limits.max_audio_clips,
                    max_files=limits.max_files,
                    clip_min_seconds=limits.clip_min_seconds,
                    clip_max_seconds=limits.clip_max_seconds,
                    total_clip_seconds=limits.total_clip_seconds,
                )
                if limits is not None
                else None
            ),
            adapters=[
                VideoAdapterSection(
                    name=companion.name,
                    modes=cast(
                        "list[VideoModeName]", [mode.value for mode in companion.modes]
                    ),
                    steps=companion.steps,
                    strength=companion.strength,
                    video_shift=companion.video_shift,
                    audio_shift=companion.audio_shift,
                )
                for companion in config.companions
                if companion.kind == VideoCompanionKind.Lora and not ltx
            ],
            styles=[
                VideoStyleSection(
                    name=companion.name,
                    modes=cast(
                        "list[VideoModeName]", [mode.value for mode in companion.modes]
                    ),
                )
                for companion in config.companions
                if companion.kind == VideoCompanionKind.Embedding
            ],
            guides=guides,
            default_guide=(
                VIDEO_DEFAULT_GUIDE
                if any(guide.kind == VIDEO_DEFAULT_GUIDE for guide in guides)
                else None
            ),
            default_control_strength=next(
                (
                    companion.strength if companion.strength is not None else 1.0
                    for companion in config.companions
                    if companion.kind == VideoCompanionKind.ModelPatch
                ),
                None,
            ),
        )


def _guide_sections(config: VideoCardConfig, *, guide_contract: Literal["controlnet", "union"] = "controlnet") -> list[VideoGuideSection]:
    """Project preprocessing choices for one explicit control request contract."""
    sections: list[VideoGuideSection] = []
    derive = derivable_union_guides if guide_contract == "union" else derivable_guides
    for kind in VIDEO_GUIDE_KINDS:
        modes = [
            mode for mode in config.modes if kind in derive(config, mode)
        ]
        if not modes:
            continue
        roles = VIDEO_GUIDE_PREPROCESSORS[kind]
        sections.append(
            VideoGuideSection(
                kind=cast("VideoGuideKind", kind),
                modes=cast("list[VideoModeName]", [mode.value for mode in modes]),
                weights=[
                    VideoGuideWeightsSection(
                        name=companion.name,
                        repository=None
                        if companion.repo is None
                        else str(companion.repo),
                        license=companion.license,
                    )
                    for companion in config.companions
                    if companion.role is not None and companion.role in roles
                ],
            )
        )
    return sections


class LicenseSection(BaseModel):
    """Operator-facing license facts from the model card; nothing is enforced."""

    model_config = ConfigDict(frozen=True, strict=True)

    name: str = Field(description="Human-readable license name.")
    url: str | None = Field(default=None, description="Where the license text lives.")
    spdx_id: str | None = Field(
        default=None, description="SPDX identifier when one exists."
    )
    notice: str | None = Field(
        default=None, description="Terms the operator should see before fetching."
    )
    display_name: str | None = Field(
        default=None,
        description="Product display name the license requires, for example a model brand.",
    )

    @classmethod
    def from_model_card(cls, model_card: ModelCard) -> "LicenseSection | None":
        """Project the card's license section, or ``None`` when the card declares none."""
        config = model_card.license
        if config is None:
            return None
        return cls(
            name=config.name,
            url=config.url,
            spdx_id=config.spdx_id,
            notice=config.notice,
            display_name=config.display_name,
        )


class ToolingCapabilitySection(BaseModel):
    """Snake-case tool-calling metadata exposed by the models API."""

    supports_tool_calling: bool | None = None
    builtin_tools: list[str] | None = None
    tool_call_format: str | None = None

    @classmethod
    def from_model_card(
        cls, model_card: ModelCard
    ) -> "ToolingCapabilitySection | None":
        config = model_card.tooling
        if config is None:
            return None
        return cls(
            supports_tool_calling=config.supports_tool_calling,
            builtin_tools=(
                [tool.value for tool in config.builtin_tools]
                if config.builtin_tools is not None
                else None
            ),
            tool_call_format=(
                config.tool_call_format.value
                if config.tool_call_format is not None
                else None
            ),
        )


class RuntimeCapabilitySection(BaseModel):
    """Snake-case runtime metadata exposed by the models API."""

    prompt_renderer: str | None = None
    output_parser: str | None = None
    mtp_sidecar_repo: str | None = Field(
        default=None,
        description=(
            "Repo of this model's MTP sidecar (prediction heads), when it "
            "declares one. The sidecar is a companion loaded alongside the base "
            "model, not an independently placeable model. Lets clients mark the "
            "sidecar repo as a companion rather than a launchable entry."
        ),
    )
    mtp_sidecar_revision: str | None = Field(
        default=None,
        description="Immutable commit of the MTP sidecar repository.",
    )
    assistant_model_repo: str | None = Field(
        default=None,
        description=(
            "Repo of this model's speculative-decoding assistant (drafter), when "
            "it declares one. A companion loaded with the base model, not "
            "independently placeable."
        ),
    )
    assistant_model_revision: str | None = Field(
        default=None,
        description="Immutable commit of the assistant-model repository.",
    )
    served_spec_draft_repo: str | None = Field(
        default=None,
        description=(
            "Repo of this model's served-engine draft GGUF, when it declares a "
            "separate one. A companion loaded with the base model, not "
            "independently placeable."
        ),
    )
    served_spec_draft_revision: str | None = Field(
        default=None,
        description="Immutable commit of the served-engine draft repository.",
    )
    vllm_spec_draft_repo: str | None = Field(
        default=None,
        description=(
            "Repo of this model's vLLM speculative-decoding drafter, when it "
            "declares one. A companion loaded with the base model, not "
            "independently placeable."
        ),
    )
    vllm_spec_draft_revision: str | None = Field(
        default=None,
        description="Immutable commit of the vLLM drafter repository.",
    )

    @classmethod
    def from_model_card(
        cls, model_card: ModelCard
    ) -> "RuntimeCapabilitySection | None":
        config = model_card.runtime
        if config is None:
            return None
        return cls(
            prompt_renderer=(
                config.prompt_renderer.value
                if config.prompt_renderer is not None
                else None
            ),
            output_parser=(
                config.output_parser.value if config.output_parser is not None else None
            ),
            mtp_sidecar_repo=config.mtp_sidecar_repo,
            mtp_sidecar_revision=config.mtp_sidecar_revision,
            assistant_model_repo=config.assistant_model_repo,
            assistant_model_revision=config.assistant_model_revision,
            served_spec_draft_repo=config.served_spec_draft_repo,
            served_spec_draft_revision=config.served_spec_draft_revision,
            vllm_spec_draft_repo=config.vllm_spec_draft_repo,
            vllm_spec_draft_revision=config.vllm_spec_draft_revision,
        )


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelListModel]


class ChatCompletionMessageText(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ChatCompletionMessageImageUrl(BaseModel):
    type: Literal["image_url"] = "image_url"
    image_url: dict[str, str]  # {"url": "data:image/png;base64,..."}


class ChatCompletionFile(BaseModel):
    """Inline document bytes; interpretation and permission remain provider-owned."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    filename: str = Field(
        min_length=1, max_length=128, description="Display filename, not a local path."
    )
    file_data: str = Field(
        min_length=1,
        max_length=16777216,
        description="Inline base64 data URL accepted by the selected capability.",
    )


class ChatCompletionMessageFile(BaseModel):
    """A capability document attachment; native text/vision adapters refuse it."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    type: Literal["file"] = Field(
        default="file", description="Document content discriminator."
    )
    file: ChatCompletionFile = Field(
        description="Inline file metadata and encoded bytes."
    )


ChatCompletionContentPart = (
    ChatCompletionMessageText
    | ChatCompletionMessageImageUrl
    | ChatCompletionMessageFile
)



class ToolCallItem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    index: int | None = None
    type: Literal["function"] = "function"
    function: ToolCallItem


class WebSearchToolRequest(BaseModel):
    """Request body for the generic web-search tool endpoint."""

    query: str = Field(
        min_length=1,
        description="Natural-language search query to execute.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of search results to return.",
    )


class WebSearchResult(BaseModel):
    """One structured result returned by the web-search tool."""

    title: str = Field(description="Human-readable page title.")
    url: str = Field(description="Canonical result URL.")
    snippet: str = Field(description="Short result snippet suitable for tool context.")


class WebSearchToolResponse(BaseModel):
    """Structured response returned by the web-search tool endpoint."""

    query: str = Field(description="Original search query.")
    results: list[WebSearchResult] = Field(
        default_factory=list,
        description="Structured search results ordered by provider relevance.",
    )
    provider: str = Field(
        description="Backend provider implementation that produced the results."
    )


class OpenUrlToolRequest(BaseModel):
    """Request body for the generic URL-open tool endpoint."""

    url: str = Field(
        min_length=1,
        description="HTTP or HTTPS URL to inspect.",
    )


class OpenUrlToolResponse(BaseModel):
    """Structured response returned by the generic URL-open tool endpoint."""

    url: str = Field(description="Original URL requested by the caller.")
    final_url: str = Field(description="Final URL after redirects were followed.")
    title: str | None = Field(
        default=None,
        description="Best-effort page title when one could be determined.",
    )
    status_code: int = Field(
        description="HTTP response status code observed for the final response."
    )
    content_type: str | None = Field(
        default=None,
        description="Normalized response Content-Type when the server provided one.",
    )
    provider: str = Field(
        description="Backend provider implementation that produced the result."
    )


class ExtractPageToolRequest(BaseModel):
    """Request body for the generic page-extraction tool endpoint."""

    url: str = Field(
        min_length=1,
        description="HTTP or HTTPS URL to fetch and extract readable text from.",
    )
    max_chars: int = Field(
        default=12000,
        ge=500,
        le=50000,
        description="Maximum number of characters of extracted text to return.",
    )


class ExtractPageToolResponse(BaseModel):
    """Structured response returned by the generic page-extraction tool endpoint."""

    url: str = Field(description="Original URL requested by the caller.")
    final_url: str = Field(description="Final URL after redirects were followed.")
    title: str | None = Field(
        default=None,
        description="Best-effort page title when one could be determined.",
    )
    text: str = Field(
        description="Readable extracted text content from the fetched page."
    )
    truncated: bool = Field(
        description="Whether the extracted text was truncated to satisfy the max_chars limit."
    )
    provider: str = Field(
        description="Backend provider implementation that produced the result."
    )


class ChatCompletionMessage(BaseModel):
    role: Literal["system", "user", "assistant", "developer", "tool", "function"]
    content: (
        str | ChatCompletionContentPart | list[ChatCompletionContentPart] | None
    ) = None
    reasoning_content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    function_call: dict[str, Any] | None = None


class BenchChatCompletionMessage(ChatCompletionMessage):
    pass


class TopLogprobItem(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None


class LogprobsContentItem(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None
    top_logprobs: list[TopLogprobItem]


class Logprobs(BaseModel):
    content: list[LogprobsContentItem] | None = None


class PromptTokensDetails(BaseModel):
    cached_tokens: int = 0
    audio_tokens: int = 0


class CompletionTokensDetails(BaseModel):
    reasoning_tokens: int = 0
    audio_tokens: int = 0
    accepted_prediction_tokens: int = 0
    rejected_prediction_tokens: int = 0


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: PromptTokensDetails
    completion_tokens_details: CompletionTokensDetails


class StreamingChoiceResponse(BaseModel):
    index: int
    delta: ChatCompletionMessage
    logprobs: Logprobs | None = None
    finish_reason: FinishReason | None = None
    usage: Usage | None = None


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatCompletionMessage
    logprobs: Logprobs | None = None
    finish_reason: FinishReason | None = None


class ChatCompletionResponse(BaseModel):
    """One complete, non-streaming chat completion.

    The `object` discriminator is the first field strict OpenAI clients check,
    so streaming must not reuse this model: see `ChatCompletionChunkResponse`.
    """

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage | None = None
    service_tier: str | None = None


class ChatCompletionChunkResponse(BaseModel):
    """One frame of a streaming chat completion.

    Identical to `ChatCompletionResponse` except for the two things the OpenAI
    streaming format requires to differ: the `object` discriminator is
    `chat.completion.chunk`, and every choice carries a `delta` rather than a
    complete `message`.

    These were one model until the external-API compatibility suite caught the
    streaming path emitting the non-streaming discriminator. Lenient clients
    read `choices[0].delta` and never noticed; strict ones, including the
    Vercel AI SDK's openai-compatible provider, reject the stream outright.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamingChoiceResponse]
    usage: Usage | None = None
    service_tier: str | None = None


class GenerationStats(BaseModel):
    prompt_tps: float
    generation_tps: float
    prompt_tokens: int
    generation_tokens: int
    peak_memory_usage: Memory
    # Runner-reported ground truth for the performance-envelope tap (#596). A
    # served runner stamps these from its own state so the envelope is attributed
    # to the serving instance with the true in-flight concurrency, immune to which
    # API node dispatched the request. None for engines that do not report them
    # (in-process MLX / llama.cpp), where the API falls back to its own
    # outstanding-request count.
    serving_node: str | None = None
    """Node id of the node whose runner produced this generation (for the API to
    resolve the hardware class from telemetry)."""
    serving_backend: str | None = None
    """The resolved engine+backend tag the runner actually ran (e.g. vllm-cuda);
    can differ per node on a heterogeneous cluster, so it must come from the
    serving instance, not the model."""
    in_flight_at_admission: int | None = None
    """Requests this instance's runner was serving when this one started (>= 1)."""
    serving_batches: bool | None = None
    """Whether the serving engine decodes concurrent requests together (its
    configured max concurrency > 1), so aggregate throughput scales with
    concurrency. Distinguishes a parallel llama-server from a serial one."""

    def redacted_for_client(self) -> "GenerationStats":
        """Return a copy with all internal runner-attribution fields cleared.

        Ordinary generation APIs must not expose live runner topology or
        admission state. Client-facing serializers call this method after the
        API's internal performance-envelope tap has consumed the full runner
        attribution.
        """
        return self.model_copy(
            update={
                "serving_node": None,
                "serving_backend": None,
                "in_flight_at_admission": None,
                "serving_batches": None,
            }
        )

    def redacted_for_benchmark_client(self) -> "GenerationStats":
        """Return qualification statistics without identifying attribution.

        The explicit benchmark API retains task-local batching mode and
        admission width so a black-box qualification client can prove that
        configured concurrency was exercised. Node identity and backend
        selection remain private cluster topology.
        """
        return self.model_copy(
            update={
                "serving_node": None,
                "serving_backend": None,
            }
        )


class ImageGenerationStats(BaseModel):
    """Observed render timing and memory, with an explicit measurement scope."""

    memory_scope: Literal["engine", "native_process_rss"] = Field(
        default="engine",
        description="Native RSS is sampled resident host memory; it does not claim GPU allocation measurements.",
    )
    seconds_per_step: float
    total_generation_time: float

    num_inference_steps: int
    num_images: int

    image_width: int
    image_height: int

    peak_memory_usage: Memory


class NodePowerStats(BaseModel, frozen=True):
    node_id: NodeId
    samples: int
    avg_sys_power: float


class PowerUsage(BaseModel, frozen=True):
    elapsed_seconds: float
    nodes: list[NodePowerStats]
    total_avg_sys_power_watts: float
    total_energy_joules: float


class BenchChatCompletionResponse(ChatCompletionResponse):
    generation_stats: GenerationStats | None = None
    power_usage: PowerUsage | None = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model": "mlx-community/Llama-3.2-1B-Instruct-4bit",
                "messages": [{"role": "user", "content": "Hello from Skulk"}],
                "stream": False,
                "temperature": 0.7,
            }
        }
    )

    model: ModelId
    inference_policy: (
        Literal["allow_external", "local_only", "included_only"] | None
    ) = Field(
        default=None,
        description="Optional hard policy for capability inference; local-only and included-only currently refuse external or unknown-usage capability routing.",
    )
    frequency_penalty: float | None = None
    messages: list[ChatCompletionMessage]
    logit_bias: dict[str, int] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    max_tokens: int | None = None
    n: int | None = None
    presence_penalty: float | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    tools: list[dict[str, Any]] | None = None
    reasoning_effort: ReasoningEffort | None = None
    enable_thinking: bool | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    repetition_context_size: int | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    user: str | None = None


class BenchChatCompletionRequest(ChatCompletionRequest):
    pass


class InstanceChatCompletionRequest(ChatCompletionRequest):
    """Chat constrained to one instance and an explicit installation allowlist."""

    model_config = ConfigDict(frozen=True, strict=True)

    # HTTP JSON carries UUIDs as strings; only that wire representation needs
    # parsing while the surrounding request retains strict field validation.
    allowed_node_install_ids: list[Annotated[UUID4, Field(strict=False)]] = Field(
        min_length=1,
        max_length=1000,
        description=(
            "Persistent installation identities allowed to serve this request. "
            "Every node assigned to the selected instance must match. This "
            "narrows inference routing and grants no placement authority."
        ),
    )


class AddCustomModelParams(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_id": "bartowski/my-custom-model-GGUF",
                "gguf_file": "my-custom-model-Q4_K_M.gguf",
                "source_revision": "0123456789abcdef0123456789abcdef01234567",
            }
        }
    )

    model_id: ModelId
    gguf_file: str | None = Field(
        default=None,
        description=(
            "Exact repo-relative GGUF file identifying the quant to select when "
            "adding a multi-quant repository. Split weights are normalized to "
            "their first shard for backend loading. Omit for non-GGUF "
            "repositories or default selection."
        ),
    )
    source_revision: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{40}$",
        description=(
            "Immutable Hugging Face commit to inspect and persist on the custom "
            "card. When omitted, Skulk resolves main once and persists the "
            "returned immutable commit."
        ),
    )


class AddExactCustomModelCardParams(BaseModel):
    """Operator-supplied exact card retained as unsigned local model truth."""

    model_config = ConfigDict(frozen=True, strict=True)

    model_card: ModelCard = Field(
        description=(
            "Complete exact model card to install temporarily or permanently as "
            "an unsigned custom card. Skulk removes any claimed registry trust "
            "metadata before persisting it."
        )
    )


class DeleteExactCustomModelCardParams(BaseModel):
    """Exact temporary card a qualification service intends to remove."""

    model_config = ConfigDict(frozen=True, strict=True)

    model_card: ModelCard = Field(
        description=(
            "Complete candidate card originally supplied to /models/add-card. "
            "Skulk applies the same unsigned-card normalization and deletes only "
            "when that exact temporary card still owns the alias."
        )
    )


class HuggingFaceSearchResult(BaseModel):
    id: str
    author: str = ""
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    tags: list[str] = Field(default_factory=list)
    matched_file: str | None = Field(
        default=None,
        description=(
            "Exact repo-relative GGUF path matched by a filename search, or null "
            "for ordinary repository search results."
        ),
    )
    pipeline_tag: str | None = Field(
        default=None,
        description="Hugging Face task tag (for example text-generation), when declared.",
    )
    library_name: str | None = Field(
        default=None,
        description="Framework the repository targets (transformers, diffusers, mlx, gguf).",
    )
    gated: bool = Field(
        default=False,
        description=(
            "True when downloading requires accepting the repository's license "
            "on Hugging Face and presenting an access token."
        ),
    )
    license: str | None = Field(
        default=None,
        description="License identifier from the model card, when declared.",
    )
    param_count: int | None = Field(
        default=None,
        description=(
            "Total parameter count reported by the repository's safetensors or "
            "GGUF metadata, when available."
        ),
    )
    total_file_size: int | None = Field(
        default=None,
        description="Exact total artifact bytes reported by GGUF metadata, when available.",
    )
    context_length: int | None = Field(
        default=None,
        description="Model context window reported by GGUF metadata, when available.",
    )
    base_model_repo: str | None = Field(
        default=None,
        description="Parent repository this model derives from, when tagged.",
    )
    base_model_relation: str | None = Field(
        default=None,
        description="How this model derives from its parent: finetune, quantized, merge, or adapter.",
    )
    arxiv_ids: list[str] = Field(
        default_factory=list,
        description="arXiv paper identifiers tagged on the repository.",
    )
    languages: list[str] = Field(
        default_factory=list,
        description="ISO 639-1 language tags declared on the repository.",
    )
    architecture: str | None = Field(
        default=None,
        description="Model architecture from repository config or GGUF metadata.",
    )


class GgufQuantOption(BaseModel):
    """One downloadable quantization of a GGUF repository."""

    model_config = ConfigDict(frozen=True, strict=True)

    gguf_file: str = Field(
        description="Repo-relative first shard of the quant's group; pin this to download it."
    )
    label: str = Field(description="Human quant label, e.g. Q4_K_M or UD-Q2_K_XL.")
    total_bytes: int = Field(
        description="Exact total bytes of the quant's shard group."
    )
    shard_count: int = Field(description="Number of GGUF shards in the group.")


class GgufQuantOptions(BaseModel):
    """Quantization inventory for one GGUF repository."""

    model_config = ConfigDict(frozen=True, strict=True)

    model_id: str
    options: list[GgufQuantOption] = Field(default_factory=list)


class HuggingFaceCardSummary(BaseModel):
    """Prose summary extracted from a Hugging Face model card README."""

    model_config = ConfigDict(frozen=True, strict=True)

    model_id: str
    summary: str = Field(
        description="First prose paragraphs of the model card, markup stripped; empty when the card has no usable prose.",
    )


class StoreDownloadRequest(BaseModel):
    """Optional artifact selection for a shared-store model download."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    gguf_file: str | None = Field(
        default=None,
        min_length=1,
        max_length=2048,
        description=(
            "Exact repo-relative GGUF file whose shard group the store should "
            "download. Omit to use the repository's default quant selection."
        ),
    )
    extra_gguf_files: list[Annotated[str, Field(min_length=1, max_length=2048)]] = (
        Field(
            default_factory=list,
            description=(
                "Same-repository companion GGUF paths to fetch with the selected "
                "base quant."
            ),
        )
    )
    source_revision: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{40}$",
        description=(
            "Immutable Hugging Face commit to download. Omit to resolve the "
            "repository's mutable main branch."
        ),
    )
    registry_card_id: str | None = Field(
        default=None,
        pattern=r"^card_[a-z2-7]{52}$",
        description=(
            "Optional immutable signed card identity. Omit to select the current "
            "card for the model alias."
        ),
    )
    artifact_bundle_id: str | None = Field(
        default=None,
        pattern=r"^bundle_[a-z2-7]{52}$",
        description=(
            "Optional immutable v2 artifact-bundle identity. When supplied, "
            "the selected local card and canonical store must both match it."
        ),
    )
    source_repository: str | None = Field(
        default=None,
        min_length=3,
        max_length=512,
        pattern=r"^[^/]+/.+$",
        description=(
            "Upstream owner/repository containing the bytes when model_id is "
            "a distinct store alias."
        ),
    )
    owner_model_id: str | None = Field(
        default=None,
        min_length=3,
        max_length=512,
        pattern=r"^[^/]+/.+$",
        description="Owning base-model alias for a companion artifact.",
    )
    owner_registry_card_id: str | None = Field(
        default=None,
        pattern=r"^card_[a-z2-7]{52}$",
        description="Immutable signed identity of the owning base card.",
    )
    artifact_role: InstalledArtifactRole = Field(
        default="base",
        description="Base or declared companion role retained in installed truth; music_component selects one native encoder/autoencoder repository group.",
    )


class StoreDownloadResponse(CamelCaseModel):
    """Current state returned after requesting a canonical-store download."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    model_id: str | None = Field(
        default=None,
        description="Store artifact alias accepted for download, when available.",
    )
    source_revision: str | None = Field(
        default=None,
        description="Immutable source commit selected for this transfer, or null for mutable main.",
    )
    status: str = Field(
        description="Current store transfer state, or error when the store rejected the request."
    )
    progress: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Completed transfer fraction when the store supplied one.",
    )
    error: str | None = Field(
        default=None,
        description="Operator-readable store error when status is error.",
    )
    destination: Literal["store", "node"] = Field(
        default="store",
        description=(
            "Where the model downloads: `store` for the shared model store, or "
            "`node` when no store is configured and the model downloads onto "
            "the node that answered, as a launch would."
        ),
    )


class CachedArtifactLocation(BaseModel):
    """One node where an exact store artifact generation is available."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    node_id: str = Field(description="Fabric node retaining this exact generation.")
    complete: bool = Field(description="Whether the node reported a complete manifest.")
    installed_identity: str = Field(
        description="Durable installed generation identity."
    )
    bytes: int = Field(ge=0, description="Artifact bytes retained on the node.")
    last_use_epoch_seconds: float = Field(
        ge=0,
        description="Unix time of the node's most recent artifact use.",
    )
    in_use: bool = Field(
        description="Whether a live runner currently depends on the replica."
    )
    location_kind: Literal["store_local", "node_cache"] = Field(
        default="node_cache",
        description="Whether the bytes are canonical-store-local or a node cache.",
    )


class CacheInventoryStatus(BaseModel):
    """Freshness and coverage of telemetry-derived fleet artifact availability."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    state: Literal["syncing", "current", "degraded", "unavailable"] = Field(
        description="Whether current node availability is complete enough to rely on."
    )
    observed_nodes: int = Field(
        ge=0,
        description=(
            "Live nodes with a usable artifact-inventory reading, including stale "
            "readings retained as partial truth."
        ),
    )
    expected_nodes: int = Field(
        ge=0,
        description="Nodes currently expected from live cluster topology.",
    )
    store_nodes: list[str] = Field(
        default_factory=list,
        description=(
            "Live nodes currently advertising the authoritative canonical-store role."
        ),
    )


class StoreRegistryEntry(BaseModel):
    """Canonical store entry enriched with fleet cache and registry status."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    model_id: str = Field(description="Canonical store artifact alias.")
    store_path: str = Field(
        description="Artifact directory relative to the store root."
    )
    files: list[str] = Field(
        description="Registered files relative to the artifact directory."
    )
    downloaded_at: str = Field(description="ISO 8601 UTC registration time.")
    total_bytes: int = Field(ge=0, description="Registered artifact byte total.")
    source_revision: str | None = Field(
        default=None,
        description="Immutable Hugging Face source commit, or null for mutable main.",
    )
    source_repository: str | None = Field(
        default=None,
        description="Upstream byte repository when different from the store alias.",
    )
    repo_has_projector: bool | None = Field(
        default=None,
        description="Whether the registered repository contains a multimodal projector.",
    )
    installed_card: InstalledCardRecord | None = Field(
        default=None,
        description="Complete durable card, artifact identity, ownership, and manifest.",
    )

    cached_on_nodes: list[CachedArtifactLocation] = Field(
        default_factory=list,
        description="Complete replicas of this installed identity reported across the fleet.",
    )
    current_registry_identity: str | None = Field(
        default=None,
        description="Current signed card identity for the owning model alias.",
    )
    installed_not_current: bool = Field(
        description="Whether the installed generation is absent from or superseded by the current registry."
    )
    update_available: bool = Field(
        description="Whether a different signed generation is available for installation."
    )
    advisories: list[RegistryAdvisory] = Field(
        default_factory=list,
        description="Active signed warn-only advisories affecting the installed or current card.",
    )
    reconciliation_state: Literal[
        "idle", "scanning", "importing", "complete", "failed"
    ] = Field(description="Current fleet reconciliation state.")
    last_verified_at: str | None = Field(
        default=None,
        description="ISO 8601 UTC completion time of the latest reconciliation pass.",
    )


class StoreRegistryResponse(BaseModel):
    """Public model-store registry and fleet cache-placement view."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    entries: list[StoreRegistryEntry] = Field(
        default_factory=list,
        description="Canonical artifacts known to the authoritative model store.",
    )
    cache_inventory: CacheInventoryStatus = Field(
        description="Telemetry freshness and coverage for cached_on_nodes projections."
    )


class ArtifactExportRequest(BaseModel):
    """Request a short-lived capability for one exact staged artifact."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    installed_identity: str = Field(description="Installed generation to export.")
    manifest_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Exact manifest digest the store intends to import.",
    )
    target_node_id: str = Field(description="Store node allowed to redeem the token.")


class LibraryExportRequest(BaseModel):
    """Ask a node for one artifact of an approved Sovereign Library copy."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    artifact_model_id: str = Field(
        min_length=1,
        max_length=512,
        description="Alias of the model, or of one of its companions.",
    )
    placement_id: str = Field(
        min_length=1,
        max_length=128,
        description="Identity of the approved card that owns the artifact.",
    )
    target_node_id: str = Field(description="Node allowed to redeem the token.")


class LibraryExportResponse(BaseModel):
    """Short-lived access to one approved Library artifact."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    capability_token: str = Field(
        description="Opaque bearer capability for this artifact and target node."
    )
    offer: LibraryArtifactOffer = Field(
        description="The exact files, sizes and digests the capability covers."
    )


class ArtifactExportResponse(BaseModel):
    """Issued artifact export capability and immutable manifest."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    capability_token: str = Field(
        description=(
            "Opaque, single-purpose bearer capability used to redeem files from "
            "this exact artifact export before expiry."
        )
    )
    expires_at_epoch_seconds: float = Field(
        description="Unix epoch time after which the capability cannot be redeemed."
    )
    byte_ceiling: int = Field(
        ge=0,
        description=(
            "Maximum cumulative artifact bytes the capability permits the target "
            "node to read."
        ),
    )
    record: InstalledCardRecord = Field(
        description=(
            "Immutable installed-card record whose manifest and generation the "
            "capability exports."
        )
    )


class ReconciliationStatus(BaseModel):
    """Fleet cache-to-store reconciliation progress."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    state: Literal["idle", "scanning", "importing", "complete", "failed"] = Field(
        default="idle",
        description=(
            "Current pass state: idle before scheduling, scanning inventories, "
            "importing selected artifacts, complete after convergence, or failed "
            "when one or more required operations did not converge."
        ),
    )
    inventory_only: bool = Field(
        default=True,
        description=(
            "Whether the pass reports eligible artifacts without importing them."
        ),
    )
    scanned_nodes: int = Field(
        default=0,
        ge=0,
        description="Number of reachable node inventories included in the pass.",
    )
    discovered_artifacts: int = Field(
        default=0,
        ge=0,
        description=(
            "Distinct complete installed generations selected after replica "
            "deduplication."
        ),
    )
    imported_artifacts: int = Field(
        default=0,
        ge=0,
        description=(
            "Selected generations newly committed to the canonical store by this pass."
        ),
    )
    pending_imports: tuple[str, ...] = Field(
        default=(),
        description=(
            "Installed identities still absent from the canonical store, or all "
            "eligible identities during an inventory-only pass."
        ),
    )
    failures: tuple[str, ...] = Field(
        default=(),
        description="Operator-readable inventory or import failures from this pass.",
    )
    last_verified_at: str | None = Field(
        default=None,
        description=(
            "ISO 8601 UTC completion time of the latest finished reconciliation pass."
        ),
    )


class PlaceInstanceParams(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_id": "mlx-community/Llama-3.2-1B-Instruct-4bit",
                "sharding": "Pipeline",
                "instance_meta": "MlxRing",
                "min_nodes": 1,
                "excluded_nodes": [],
            }
        }
    )

    model_id: ModelId
    sharding: Sharding = Sharding.Pipeline
    instance_meta: InstanceMeta = InstanceMeta.MlxRing
    min_nodes: int = 1
    excluded_nodes: list[NodeId] = Field(
        default_factory=list,
        description=(
            "Optional. Node IDs the master should treat as if absent when "
            "scoring candidate cycles for this placement. Empty list = "
            "consider all nodes. Already-running instances on the listed "
            "nodes are not affected — exclusion is per-placement, not "
            "cluster-wide."
        ),
    )
    context_tokens: int | None = Field(
        default=None,
        ge=MIN_REQUESTED_CONTEXT_TOKENS,
        le=MAX_REQUESTED_CONTEXT_TOKENS,
        description=(
            "Optional context window for this placement, in tokens. The placer "
            "honors it up to the largest window the chosen nodes hold "
            "(`max_context_tokens` in the placement preview) and refuses a "
            "larger request with 400. When omitted, llama-server, in-process "
            "llama.cpp and vLLM placements take the fleet default "
            "(`inference.served_context_tokens`, 32768 unless changed) because "
            "they reserve the whole window's memory at load; MLX keeps the "
            "full memory fit."
        ),
    )


    engine_order: list[str] | None = Field(
        default=None,
        description=(
            "Optional. Engines to try for this launch only: backend tags, most "
            "preferred first, such as `llama_server-vulkan`. They are consulted "
            "ahead of the model's person-set engine order and the card's "
            "default, and set no standing order. A launch that cannot run on "
            "any listed engine starts on the next engine in line, and the "
            "response's `engine_pick` says so."
        ),
    )

    @field_validator("engine_order")
    @classmethod
    def _require_well_formed_engine_order(
        cls, value: list[str] | None
    ) -> list[str] | None:
        """Answer 422 for a malformed order instead of failing later."""
        if value is not None and (problem := engine_order_problem(value)) is not None:
            raise ValueError(problem)
        return value


class CreateInstanceParams(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "instance": {
                    "MlxRingInstance": {
                        "instanceId": "00000000-0000-0000-0000-000000000000",
                        "shardAssignments": {
                            "modelId": "mlx-community/Llama-3.2-1B-Instruct-4bit",
                            "runnerToShard": {
                                "runner-1": {
                                    "PipelineShardMetadata": {
                                        "modelCard": {
                                            "modelId": "mlx-community/Llama-3.2-1B-Instruct-4bit",
                                            "storageSize": {"inBytes": 2147483648},
                                            "nLayers": 32,
                                            "hiddenSize": 2048,
                                            "supportsTensor": False,
                                            "tasks": ["TextGeneration"],
                                        },
                                        "deviceRank": 0,
                                        "worldSize": 1,
                                        "startLayer": 0,
                                        "endLayer": 32,
                                        "nLayers": 32,
                                    }
                                }
                            },
                            "nodeToRunner": {"node-1": "runner-1"},
                        },
                        "hostsByNode": {"node-1": []},
                        "ephemeralPort": 52416,
                    }
                }
            }
        }
    )

    instance: Instance


class PlacementEngineInstall(BaseModel):
    """An engine a placement installs on its node before the model can load."""

    engine: str = Field(description="Engine that installs on demand, such as comfy or stable_diffusion_cpp.")
    node_ids: list[str] = Field(
        description="Nodes in this placement that install the engine first."
    )
    approximate_download_bytes: int = Field(
        ge=0, description="Approximate download the install adds on each node."
    )
    detail: str = Field(description="Operator-readable notice about the install.")


class PlacementEnginePick(BaseModel):
    """Where a launch that named its engines was put."""

    asked: list[str] = Field(
        description="The engines the launch asked for, most preferred first."
    )
    engines: list[str] = Field(
        description=(
            "Backend tags the launch starts on. Read `basis` for where they "
            "come from. Empty when no engine is named yet or the launch was "
            "refused."
        )
    )
    used: bool | None = Field(
        description=(
            "True when every part of the launch is on an engine that was asked "
            "for. False when none of those engines can run the model here right "
            "now and the launch starts on the next engine in line instead. Null "
            "when `engines` is empty."
        )
    )
    basis: Literal["placement", "plan", "refused"] = Field(
        default="plan",
        description=(
            "`placement`: `engines` is what the master placed. `plan`: the "
            "master's placement had not reached this node after a few seconds, "
            "so `engines` is this node's own plan and the master may still "
            "decide otherwise. `refused`: the master refused the launch; the "
            "reason is in `/state` under `instanceFailures`."
        ),
    )


class PlacementPreview(BaseModel):
    card_digest: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
        description="Canonical authorized-card content digest used to construct a launchable preview; compare with approved model requirements before submitting the exact instance. Null when no instance is present.",
    )
    memory_estimate_notes: list[str] = Field(
        default_factory=list,
        description="Effective cache accounting, allocation assumptions and conservative unknown-layout fallback; scoped to this serving configuration.",
    )
    model_id: ModelId
    sharding: Sharding
    instance_meta: InstanceMeta
    instance: Instance | None = None
    # Keys are NodeId strings, values are additional bytes that would be used on that node
    memory_delta_by_node: dict[str, int] | None = None
    max_context_tokens: int | None = Field(
        default=None,
        description=(
            "Largest context window this placement can hold (memory fit, card "
            "maximum, engine caps); a `context_tokens` request above it is "
            "refused. Null when no instance is present or no ceiling applies."
        ),
    )
    default_context_tokens: int | None = Field(
        default=None,
        description=(
            "Window this placement gets when `context_tokens` is omitted: the "
            "fleet default for engines that reserve at load, otherwise the "
            "maximum."
        ),
    )
    reserves_context_at_load: bool = Field(
        default=False,
        description=(
            "Whether the engine reserves the whole window's KV memory when the "
            "model loads (llama-server, in-process llama.cpp, vLLM), so the "
            "chosen window costs memory whether or not requests use it."
        ),
    )
    kv_bytes_per_token: int | None = Field(
        default=None,
        description=(
            "Estimated KV-cache bytes one token of window costs across the "
            "placement, for showing what a window reserves. Null when the "
            "card's attention geometry is unknown."
        ),
    )
    error: str | None = None
    error_code: (
        Literal[
            "no_valid_placement",
            "placement_info_pending",
            "model_code_approval_required",
            "model_card_identity_mismatch",
            "settings_invalid",
        ]
        | None
    ) = Field(
        default=None,
        description=(
            "Stable placement failure category, or null for a launchable preview. "
            "model_code_approval_required is retained only for older nodes; "
            "current authorization policy does not emit it. Backend and "
            "hardware identifiers remain open strings elsewhere."
        ),
    )
    trust_requirement: str | None = Field(
        default=None,
        deprecated=True,
        description=(
            "Deprecated compatibility detail from the retired secondary "
            "model-approval ceremony; current previews return null."
        ),
    )
    compatibility_source: Literal["card", "signed_engine_support"] | None = Field(
        default=None,
        description="Declared card or upstream architecture/engine compatibility source, or null on error; qualification is separate evidence.",
    )
    support_claim_ids: list[str] = Field(
        default_factory=list,
        description="Upstream architecture/engine mapping identifiers used by this placement; empirical qualification does not grant permission.",
    )
    compatibility_detail: str | None = Field(
        default=None,
        description="Operator-readable model, artifact, engine/build, or platform gap.",
    )
    engine_install: PlacementEngineInstall | None = Field(
        default=None,
        description=(
            "Set when a node in this placement has not installed the model's "
            "engine yet (the video engine installs on demand); the placement "
            "installs it beside the model download and takes longer."
        ),
    )
    alternative: bool = Field(
        default=False,
        description=(
            "True for a per-host alternative to the planner's ranked pick: a "
            "single-node placement on a host that passes admission but lost "
            "the ranking. On heterogeneous fleets the ranked winner (often "
            "the largest GPU) would otherwise hide every other valid host."
        ),
    )


class PlacementPreviewResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "previews": [
                    {
                        "model_id": "mlx-community/Llama-3.2-1B-Instruct-4bit",
                        "sharding": "Pipeline",
                        "instance_meta": "MlxRing",
                        "instance": None,
                        "memory_delta_by_node": None,
                        "error": None,
                    }
                ]
            }
        }
    )

    previews: list[PlacementPreview]


class DeleteInstanceTaskParams(BaseModel):
    instance_id: str


class CreateInstanceResponse(BaseModel):
    message: str
    command_id: CommandId
    instance_id: InstanceId = Field(
        description="Exact placement identity created by the accepted command."
    )
    model_card: ModelCard
    engine_install: PlacementEngineInstall | None = Field(
        default=None,
        description=(
            "Set when the accepted placement first installs an on-demand engine "
            "(the video engine) on a node, so loading takes longer than usual. "
            "The same notice a placement preview carries; computed from this "
            "node's dry run of the placement, or from the master's placement "
            "when the launch named its engines and the placement came back "
            "before the answer."
        ),
    )
    engine_pick: PlacementEnginePick | None = Field(
        default=None,
        description=(
            "Set when the launch named its engines (`engine_order`): the "
            "engines the master placed it on and whether one of those asked "
            "for is used. A launch with an order waits up to five seconds for "
            "the master's placement before it answers. An engine that later "
            "refuses to load the model is replaced by the next one, so the "
            "instance's shards in `/state` carry the engine it is running on."
        ),
    )


class DeleteInstanceResponse(BaseModel):
    message: str
    command_id: CommandId
    instance_id: InstanceId


class CancelCommandResponse(BaseModel):
    message: str
    command_id: CommandId


class AudioSpeechRequest(BaseModel):
    """OpenAI-compatible text-to-speech request payload."""

    model_config = ConfigDict(extra="forbid", strict=True)

    model: str = Field(description="Mounted text-to-speech model id to serve.")
    input: str = Field(
        min_length=1,
        description="Text to synthesize into speech.",
    )
    voice: str | None = Field(
        default=None,
        description=(
            "Model-specific native voice or bundled-reference profile when "
            "declared by the mounted card."
        ),
    )
    speed: float | None = Field(
        default=None,
        gt=0,
        description="Optional model-specific speaking speed multiplier.",
    )
    response_format: AudioResponseFormat | None = Field(
        default=None,
        description=(
            "Audio format to return, including raw PCM when supported. When "
            "omitted, Skulk uses the mounted model card default when declared "
            "and otherwise falls back to mp3."
        ),
    )
    stream: bool = Field(
        default=False,
        description=(
            "Whether to stream MP3 or raw PCM bytes as they are produced by the "
            "mounted text-to-speech model. The selected response_format must be "
            "declared by the model card, and the card must declare "
            "audio.supports_streaming=true."
        ),
    )
    streaming_interval: float | None = Field(
        default=None,
        gt=0,
        description="Requested streaming chunk interval in seconds for stream=true requests.",
    )
    instruct: str | None = Field(
        default=None,
        description="Optional model-specific style or instruction text.",
    )
    lang_code: str | None = Field(
        default=None,
        description="Optional language code passed to models that accept it.",
    )
    temperature: float | None = Field(
        default=None,
        description="Optional model-specific sampling temperature.",
    )
    top_p: float | None = Field(
        default=None,
        description="Optional nucleus sampling parameter.",
    )
    top_k: int | None = Field(
        default=None,
        ge=0,
        description="Optional top-k sampling parameter.",
    )
    repetition_penalty: float | None = Field(
        default=None,
        gt=0,
        description="Optional model-specific repetition penalty.",
    )
    max_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional model-specific maximum generation token budget. When omitted, "
            "the speech runner supplies 4096 only to generators that explicitly "
            "declare this control."
        ),
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description=(
            "Optional deterministic sampling seed applied immediately before "
            "this speech generation."
        ),
    )
    reference_audio: str | None = Field(
        default=None,
        description=(
            "Managed reference-audio id for voice conditioning. Arbitrary server "
            "filesystem paths are not accepted."
        ),
    )
    reference_text: str | None = Field(
        default=None,
        description="Transcript for the managed reference audio when supported.",
    )

    @field_validator("response_format", mode="before")
    @classmethod
    def _validate_response_format(
        cls, value: str | AudioResponseFormat | None
    ) -> AudioResponseFormat | None:
        if value is None:
            return None
        if isinstance(value, AudioResponseFormat):
            return value
        return AudioResponseFormat(value)


class AudioVoice(BaseModel, frozen=True):
    """One stable voice identifier exposed by a mounted TTS model."""

    id: str = Field(description="Model-specific voice identifier.")
    name: str = Field(description="Human-readable voice name.")
    model: str = Field(description="Mounted text-to-speech model id.")
    preferred_languages: tuple[str, ...] = Field(
        default=(),
        description=(
            "Ordered BCP 47 language tags for which the model card recommends "
            "this voice."
        ),
    )
    kind: Literal["builtin", "reference"] = Field(
        default="builtin",
        description=(
            "Voice source: a model-native preset or a bundled reference profile."
        ),
    )


class AudioVoiceList(BaseModel, frozen=True):
    """Voice catalog for one mounted text-to-speech model."""

    object: Literal["list"] = "list"
    data: tuple[AudioVoice, ...] = ()


LEGACY_IMAGE_SIZES = frozenset(
    [
        "auto",
        "512x512",
        "768x768",
        "1024x768",
        "768x1024",
        "1024x1024",
        "1024x1536",
        "1536x1024",
    ]
)
ImageSize = Annotated[
    str,
    Field(
        pattern=r"^(auto|[1-9][0-9]{1,3}x[1-9][0-9]{1,3})$",
        description="auto or an explicit WIDTHxHEIGHT canvas; the selected model validates area and alignment.",
    ),
]


def normalize_image_size(v: object) -> ImageSize:
    """Shared validator for ImageSize fields: maps None → "auto" and rejects invalid values."""
    if v is None:
        return "auto"
    if (
        not isinstance(v, str)
        or re.fullmatch(r"auto|[1-9][0-9]{1,3}x[1-9][0-9]{1,3}", v) is None
    ):
        raise ValueError("Image size must be auto or WIDTHxHEIGHT")
    if v != "auto":
        width, height = (int(part) for part in v.split("x", 1))
        if not (64 <= width <= 4096 and 64 <= height <= 4096):
            raise ValueError("Image canvas dimensions must be between 64 and 4096")
    return v


class AdvancedImageParams(BaseModel):
    seed: Annotated[int, Field(ge=0)] | None = None
    num_inference_steps: Annotated[int, Field(ge=1, le=100)] | None = None
    guidance: Annotated[float, Field(ge=1.0, le=20.0)] | None = None
    negative_prompt: str | None = None
    num_sync_steps: Annotated[int, Field(ge=1, le=100)] | None = None


class ImageGenerationTaskParams(BaseModel):
    prompt: str
    background: str | None = None
    model: str
    moderation: str | None = None
    n: int | None = 1
    output_compression: int | None = None
    output_format: Literal["png", "jpeg", "webp"] = "png"
    partial_images: int | None = 0
    quality: Literal["high", "medium", "low"] | None = "medium"
    response_format: Literal["url", "b64_json"] | None = "b64_json"
    size: ImageSize = "auto"
    stream: bool | None = False
    style: str | None = "vivid"
    user: str | None = None
    advanced_params: AdvancedImageParams | None = None
    # Internal flag for benchmark mode - set by API, preserved through serialization
    bench: bool = False

    @field_validator("size", mode="before")
    @classmethod
    def normalize_size(cls, v: object) -> ImageSize:
        return normalize_image_size(v)


class InstanceImageGenerationRequest(ImageGenerationTaskParams):
    """Image generation bound to one instance and persistent installation scope."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    allowed_node_install_ids: list[Annotated[UUID4, Field(strict=False)]] = Field(
        min_length=1,
        max_length=1000,
        description=(
            "Persistent installation identities allowed to execute this request. "
            "Every selected instance rank must match; this grants no placement authority."
        ),
    )


class BenchImageGenerationTaskParams(ImageGenerationTaskParams):
    bench: bool = True


class ImageEditsTaskParams(BaseModel):
    """Internal task params for image-editing requests."""

    image_data: str = ""  # Base64-encoded image (empty when using chunked transfer)
    total_input_chunks: int = 0
    input_image_count: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Ordered reference slots admitted by the API.",
    )
    reference_image_data: tuple[str, ...] = Field(
        default=(),
        exclude=True,
        description="Worker-local verified media; never serialized into cluster state.",
    )
    prompt: str
    model: str
    n: int | None = 1
    quality: Literal["high", "medium", "low"] | None = "medium"
    output_format: Literal["png", "jpeg", "webp"] = "png"
    response_format: Literal["url", "b64_json"] | None = "b64_json"
    size: ImageSize = "auto"
    image_strength: float | None = 0.7
    stream: bool = False
    partial_images: int | None = 0
    advanced_params: AdvancedImageParams | None = None
    bench: bool = False

    @field_validator("size", mode="before")
    @classmethod
    def normalize_size(cls, v: object) -> ImageSize:
        return normalize_image_size(v)

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name in {"image_data", "reference_image_data"}:
                yield name, f"<{len(self.image_data)} chars>"
            elif name is not None:
                yield name, value


class ImageData(BaseModel):
    b64_json: str | None = None
    url: str | None = None
    revised_prompt: str | None = None

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "b64_json" and self.b64_json is not None:
                yield name, f"<{len(self.b64_json)} chars>"
            elif name is not None:
                yield name, value


class ImageGenerationResponse(BaseModel):
    created: int = Field(default_factory=lambda: int(time.time()))
    data: list[ImageData]


# ── Embeddings ──────────────────────────────────────────


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: int | None = None
    user: str | None = None


class EmbeddingObject(BaseModel):
    object: str = "embedding"
    index: int
    embedding: list[float] | str


class EmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingObject]
    model: str
    usage: EmbeddingUsage


class BenchImageGenerationResponse(ImageGenerationResponse):
    generation_stats: ImageGenerationStats | None = None
    power_usage: PowerUsage | None = None


class ImageListItem(BaseModel, frozen=True):
    image_id: str
    url: str
    content_type: str
    expires_at: float


class ImageListResponse(BaseModel, frozen=True):
    data: list[ImageListItem]


class VideoCreateRequest(BaseModel):
    """Body of ``POST /v1/videos``.

    Sent as JSON for text-to-video, or as the string fields of a multipart
    form whose file parts are the conditioning attachments. Types are
    coerced leniently because form values arrive as strings.
    """

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=MAX_VIDEO_PROMPT_CHARS)
    """Generation prompt; structured prompts pass through verbatim."""
    model: str
    """Card identifier of the placed video model."""
    seconds: int | None = Field(default=None, ge=1, le=120)
    """Requested duration; omitted means the card's shortest supported clip."""
    size: str | None = None
    """Output canvas as ``WIDTHxHEIGHT``; omitted lets the engine pick the
    card's trained canvas."""
    aspect_ratio: str | None = None
    """Advisory ``W:H`` ratio used when ``size`` is omitted."""
    mode: VideoModeName | None = None
    """Generation mode; omitted derives it from the attachments."""
    steps: int | None = Field(default=None, ge=1, le=200)
    """Sampling steps; omitted defers to the adapter or the card."""
    seed: int | None = Field(default=None, ge=0)
    """Deterministic seed."""
    lora: str | None = None
    """Name of a card companion adapter to apply."""
    lora_strength: float | None = Field(default=None, ge=0.0, le=2.0)
    """Adapter strength override."""
    audio: bool = True
    """Whether the output must carry the model's synchronized audio track."""
    audio_conditioning: VideoAudioConditioning | None = None
    """Freeze one uploaded audio segment; multipart forms supply a JSON object."""
    editing: VideoEditing | None = None
    """Retake or extend source_video; seconds always describes total output length."""
    inpainting: VideoInpainting | None = Field(default=None, description="Masked source-video placement; upload source_video and mask with an explicit size. Multipart forms supply a JSON object.")
    motion_tracks: VideoMotionTracks | None = Field(default=None, description="Motion Track settings; path coordinates arrive in the application/json motion_track_data attachment.")
    union_control: VideoUnionControl | None = Field(default=None, description="LTX Union guide and adapter settings; forms supply a JSON object.")
    prompt_relay: VideoPromptRelay | None = None
    """Ordered local scene prompts; multipart forms supply a JSON object."""
    pipeline: VideoPipeline | None = None
    """Family execution workflow; omitted selects the declared transformer variant."""
    decoder: VideoDecoder | None = None
    """LTX decoder choice; omitted selects convolutional decoding."""
    negative_prompt: str | None = Field(default=None, max_length=MAX_VIDEO_PROMPT_CHARS)
    """Guided LTX negative conditioning, encoded verbatim."""
    guidance: VideoGuidance | None = None
    """LTX base-stage guidance; a multipart form supplies a JSON object."""
    temporal_upscalings: Literal[0, 1] = 0
    """DFR temporal x2 passes; one doubles FPS and frame density on the same timeline."""
    generated_keyframe_interval: int | None = Field(default=None, ge=1, le=1024)
    """Internal detailing keyframe spacing in pixel frames."""
    duration: Literal["fixed", "auto"] = "fixed"
    """Automatic duration uses ``seconds`` as its upper bound, or the card maximum."""
    duration_min_seconds: int | None = Field(default=None, ge=1, le=120)
    """Automatic duration lower bound; omitted uses the card minimum."""

    @field_validator("temporal_upscalings", mode="before")
    @classmethod
    def _parse_temporal_upscalings(cls, value: object) -> object:
        if isinstance(value, str) and value in ("0", "1"):
            return int(value)
        if type(value) is not int:
            raise ValueError("temporal_upscalings must be integer 0 or 1")
        return value

    @field_validator("guidance", mode="before")
    @classmethod
    def _parse_guidance(cls, value: object) -> object:
        if isinstance(value, str):
            return VideoGuidance.model_validate_json(value)
        return value

    @field_validator("audio_conditioning", mode="before")
    @classmethod
    def _parse_audio_conditioning(cls, value: object) -> object:
        return VideoAudioConditioning.model_validate_json(value) if isinstance(value, str) else value

    @field_validator("editing", mode="before")
    @classmethod
    def _parse_editing(cls, value: object) -> object:
        return VideoEditing.model_validate_json(value) if isinstance(value, str) else value

    @field_validator("inpainting", mode="before")
    @classmethod
    def _parse_inpainting(cls, value: object) -> object:
        return VideoInpainting.model_validate_json(value) if isinstance(value, str) else value

    @field_validator("motion_tracks", mode="before")
    @classmethod
    def _parse_motion_tracks(cls, value: object) -> object:
        return VideoMotionTracks.model_validate_json(value) if isinstance(value, str) else value

    @field_validator("union_control", mode="before")
    @classmethod
    def _parse_union_control(cls, value: object) -> object:
        return VideoUnionControl.model_validate_json(value) if isinstance(value, str) else value

    @field_validator("prompt_relay", mode="before")
    @classmethod
    def _parse_prompt_relay(cls, value: object) -> object:
        return VideoPromptRelay.model_validate_json(value) if isinstance(value, str) else value
    sampler: str | None = None
    """Sampler name from the engine's list; omitted keeps ``res_multistep``.
    Samplers that cannot serve distilled H3 are refused by name."""
    scheduler: VideoSchedulerName | None = None
    """Sigma schedule; omitted keeps ``simple``."""
    video_shift: float | None = Field(
        default=None, ge=VIDEO_SHIFT_BOUNDS[0], le=VIDEO_SHIFT_BOUNDS[1]
    )
    """Video sigma shift; omitted takes the adapter's, else the card's."""
    audio_shift: float | None = Field(
        default=None, ge=VIDEO_SHIFT_BOUNDS[0], le=VIDEO_SHIFT_BOUNDS[1]
    )
    """Audio sigma shift; omitted takes the adapter's, else the card's."""
    reference_fidelity: VideoReferenceFidelity | None = None
    """``ref2va`` only: ``match`` (default) or ``max`` reference image sizing."""
    styles: list[str] = Field(default_factory=list, max_length=MAX_VIDEO_STYLES)
    """Card style embeddings to apply by name. A multipart form sends them
    comma-separated in one field."""
    codec: VideoCodecName | None = None
    """Output video codec in MP4; omitted keeps ``h264``."""
    control_strength: float | None = Field(
        default=None, ge=0.0, le=VIDEO_CONTROL_STRENGTH_MAX
    )
    """ControlNet strength, with a ``control`` or ``mask`` part; omitted takes the card's."""
    control_start: float | None = Field(default=None, ge=0.0, le=1.0)
    """Fraction of the schedule at which the ControlNet starts; omitted is 0."""
    control_end: float | None = Field(default=None, ge=0.0, le=1.0)
    """Fraction of the schedule at which it stops; omitted is 1."""
    control_kind: VideoGuideKind | None = None
    """What to derive from the ``control`` clip, which is ordinary footage:
    ``pose``, ``depth`` or ``edges``; omitted derives the card's default guide."""

    @field_validator("styles", mode="before")
    @classmethod
    def _split_styles(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value


class VideoError(BaseModel, frozen=True):
    """Why a video job ended without a result."""

    code: str
    """Stable code: ``job_failed`` or ``job_cancelled``."""
    message: str
    """Human-readable detail."""


class VideoOutputInfo(BaseModel, frozen=True):
    """Facts about the finished container as the producer described it."""

    sha256: str
    """Digest of the container bytes."""
    size_bytes: int
    """Container size in bytes."""
    content_type: str
    """Container MIME type."""
    width: int
    """Frame width in pixels."""
    height: int
    """Frame height in pixels."""
    frame_count: int
    """Number of video frames."""
    fps: int
    """Frames per second."""
    seconds: float
    """Duration as muxed."""
    audio_sample_rate: int | None
    """Audio sample rate when a track is present."""
    audio_channels: int | None
    """Audio channel count when a track is present."""
    has_thumbnail: bool
    """Whether ``variant=thumbnail`` content is available."""
    thumbnail_sha256: str | None = None
    """Digest of the JPEG thumbnail, so a client can verify what it fetches."""
    thumbnail_size_bytes: int | None = None
    """Size of the thumbnail in bytes when one is available."""


class VideoEngineInfo(BaseModel, frozen=True):
    """The engine settings a render resolved and ran with."""

    sampler: str
    """Sampler that integrated the render, including fixed family samplers."""
    scheduler: str
    """Schedule that placed its noise levels, including fixed family schedules."""
    steps: int
    """Sampling steps the schedule ran."""
    seed: int | None = None
    """The noise seed the render drew from, resolved when the request gave none."""
    pipeline: VideoPipeline | None = None
    """Executed family workflow, when applicable."""
    decoder: VideoDecoder | None = None
    """Selected decoder, when applicable."""
    guidance: VideoGuidance | None = None
    """Guidance applied to the base stage."""
    stage_lora_strengths: dict[Literal["base", "refine"], float] = Field(
        default_factory=dict,
        description="Exact fixed adapter strengths applied by each family workflow stage.",
    )
    stage_samplers: dict[Literal["base", "refine"], str] = Field(default_factory=dict, description="Actual stage-specific integrators; sampler remains the base-stage name.")
    guidance_video_rescale: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Video guidance rescaling applied after the base-stage guidance branches.",
    )
    guidance_audio_rescale: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Audio guidance rescaling applied after the base-stage guidance branches.",
    )
    temporal_upscalings: Literal[0, 1] = 0
    """Executed DFR temporal x2 passes."""
    generated_keyframe_interval: int | None = None
    """Internal generated keyframe spacing, when used."""
    duration: Literal["fixed", "auto"] = "fixed"
    """How the actual frame count was determined."""
    audio_conditioning: VideoAudioConditioning | None = None
    """Source waveform offset used as frozen context."""
    editing: VideoEditing | None = None
    """Executed source operation and requested retake interval."""
    inpainting: VideoInpainting | None = Field(default=None, description="Source position used by masked inpainting on the recorded output canvas.")
    motion_tracks: VideoMotionTracks | None = Field(default=None, description="Motion Track settings; path coordinates arrive in the application/json motion_track_data attachment.")
    union_control: VideoUnionControl | None = Field(default=None, description="LTX Union guide and adapter settings; forms supply a JSON object.")
    prompt_relay: VideoPromptRelay | None = None
    """Executed local prompts and relative timeline lengths."""
    video_shift: float | None
    """Video sigma shift applied; null leaves the loader default."""
    audio_shift: float | None
    """Audio sigma shift applied; null leaves the loader default."""
    adapter: str | None
    """Adapter companion name, when one was applied."""
    adapter_strength: float | None
    """Strength the adapter was applied at; null without an adapter."""
    width: int
    """Output canvas width in pixels."""
    height: int
    """Output canvas height in pixels."""
    frame_count: int
    """Frames rendered, on the card's frame grid."""
    reference_fidelity: str | None
    """``match`` or ``max`` for ``ref2va``; null for other modes."""
    styles: list[str]
    """Style embeddings bound into the prompt, in request order."""
    codec: str
    """Video codec of the saved container (`h264` or `av1`)."""
    control_inputs: list[str] = Field(default_factory=list)
    """ControlNet inputs the render used: ``control``, ``mask``, ``source``."""
    control_strength: float | None = None
    """ControlNet strength applied; null when no ControlNet ran."""
    control_start: float | None = None
    """Fraction of the schedule the ControlNet started at, when it ran."""
    control_end: float | None = None
    """Fraction of the schedule the ControlNet stopped at, when it ran."""
    control_kind: str | None = None
    """The guide derived from the control clip; null without one."""


class VideoStatsInfo(BaseModel, frozen=True):
    """Runner-reported timing for one render."""

    steps: int
    """Sampling steps executed."""
    seconds_per_step: float
    """Mean wall time per step."""
    total_generation_time: float
    """Wall time from dispatch to a finished container."""
    peak_memory_bytes: int | None
    """Peak accelerator memory when the engine reports one."""
    engine: VideoEngineInfo | None = None
    """What the render ran with; null for renders from an older engine."""


class VideoResource(BaseModel, frozen=True):
    """One video generation job in the OpenAI ``video`` object shape.

    The first block mirrors OpenAI's fields; the fields after ``error`` are
    Skulk extensions.
    """

    id: str
    """Job identifier."""
    object: Literal["video"] = "video"
    """Object type discriminator."""
    model: str
    """Card the job was placed on."""
    status: VideoJobStatus
    """``queued``, ``in_progress``, ``completed``, ``failed``, or ``cancelled``."""
    progress: int
    """Approximate completion percentage."""
    created_at: int
    """Creation time, unix seconds."""
    completed_at: int | None
    """Terminal time, unix seconds."""
    expires_at: int | None
    """When downloadable content expires, unix seconds."""
    seconds: str
    """Requested duration as a string, matching OpenAI's schema."""
    size: str | None
    """Requested canvas, if any."""
    error: VideoError | None
    """Failure detail for failed and cancelled jobs."""
    prompt: str
    """Prompt as submitted."""
    mode: str
    """Resolved generation mode."""
    audio: bool
    """Whether an audio track was required."""
    stage: str | None
    """Latest reported render phase."""
    output: VideoOutputInfo | None
    """Container facts once the render finished."""
    stats: VideoStatsInfo | None
    """Runner timing once the render finished."""


class VideoListResponse(BaseModel, frozen=True):
    """One page of video jobs, newest first by default."""

    object: Literal["list"] = "list"
    """Object type discriminator."""
    data: list[VideoResource]
    """Jobs on this page."""
    first_id: str | None
    """Id of the first job on the page."""
    last_id: str | None
    """Id of the last job on the page; pass it as ``after`` for the next page."""
    has_more: bool
    """Whether another page follows."""


class VideoDeletedResponse(BaseModel, frozen=True):
    """Acknowledgement of ``DELETE /v1/videos/{video_id}``."""

    id: str
    """Deleted job identifier."""
    object: Literal["video.deleted"] = "video.deleted"
    """Object type discriminator."""
    deleted: bool = True
    """Always true."""


class MusicCreateRequest(BaseModel):
    """Create one asynchronous text-to-music job."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    model: str = Field(min_length=1, description="Mounted text-to-music model.")
    prompt: str = Field(
        min_length=1, max_length=8000, description="Nonblank musical description."
    )
    lyrics: str | None = Field(
        default=None,
        min_length=1,
        max_length=20_000,
        description="Nonblank lyrics, required by MiniMax Music 3.",
    )
    seconds: int = Field(
        ge=1,
        le=120,
        description="Generation target or budget; MiniMax may yield a different duration.",
    )
    seed: int | None = Field(
        default=None, ge=0, le=2**32 - 1, description="Optional deterministic seed."
    )

    @field_validator("prompt", "lyrics")
    @classmethod
    def _require_nonblank_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Music text must contain a non-whitespace character")
        return value


class MusicResource(BaseModel):
    """Status and measured output facts for a music generation job."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    id: str = Field(description="Music job identifier.")
    object: Literal["music"] = "music"
    model: str = Field(description="Selected model card.")
    prompt: str = Field(description="Submitted musical description.")
    seconds: int = Field(description="Requested target or budget in seconds.")
    status: MusicJobStatus = Field(description="Current job state.")
    created_at: int = Field(description="Creation time in Unix seconds.")
    completed_at: int | None = Field(description="Terminal time in Unix seconds.")
    expires_at: int | None = Field(description="WAV expiry time in Unix seconds.")
    error: str | None = Field(description="Failure detail, if any.")
    output: MusicOutputManifest | None = Field(
        description="Actual WAV duration, sample rate, channels, size, and digest."
    )


class MusicListResponse(BaseModel):
    """One page of this API node's music jobs."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    object: Literal["list"] = "list"
    data: list[MusicResource] = Field(description="Music jobs in newest-first order.")
    first_id: str | None = Field(description="First job id on this page.")
    last_id: str | None = Field(description="Last job id on this page.")
    has_more: bool = Field(description="Whether another page is available.")


class MusicDeletedResponse(BaseModel):
    """Confirmation that a music job was deleted."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    id: str = Field(description="Deleted job identifier.")
    object: Literal["music.deleted"] = "music.deleted"
    deleted: bool = True


class StartDownloadParams(CamelCaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "targetNodeId": "12D3KooWExampleNodeId",
                "shardMetadata": {
                    "TensorShardMetadata": {
                        "modelCard": {
                            "modelId": "mlx-community/Llama-3.2-1B-Instruct-4bit",
                            "storageSize": {"inBytes": 2147483648},
                            "nLayers": 32,
                            "hiddenSize": 2048,
                            "supportsTensor": True,
                            "tasks": ["TextGeneration"],
                        },
                        "deviceRank": 0,
                        "worldSize": 1,
                        "startLayer": 0,
                        "endLayer": 32,
                        "nLayers": 32,
                    }
                },
            }
        }
    )

    target_node_id: NodeId
    shard_metadata: ShardMetadata


class StartDownloadResponse(CamelCaseModel):
    command_id: CommandId


class DeleteDownloadResponse(CamelCaseModel):
    command_id: CommandId


class PurgeStagingRequest(CamelCaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {"modelId": "mlx-community/Llama-3.2-1B-Instruct-4bit"}
        }
    )

    model_id: str | None = None


class PurgeStagingResponse(CamelCaseModel):
    command_id: CommandId
    message: str


class NodeStorageSummary(CamelCaseModel):
    """Per-node storage breakdown for the local node.

    Sizes are computed on demand by walking the relevant directories;
    staged models include last-use times and whether a live instance
    (or its companion repos) currently depends on them.
    """

    node_id: NodeId
    staging_root: str | None
    """Resolved staging directory for this node, or None when the model
    store / staging is not configured."""

    staged_models: list[StagedModelInfo]
    staged_total_bytes: int
    event_log_bytes: int
    """Total size of this node's event-log directory (active + archives)."""

    disk_total_bytes: int
    disk_free_bytes: int
    """Capacity and free space of the volume holding the staging directory
    (falls back to the models directory when staging is not configured)."""


TraceTaskKind = Literal["image", "text", "embedding", "speech"]


class TraceSourceNode(CamelCaseModel):
    node_id: str
    friendly_name: str | None = None


class TraceEventResponse(CamelCaseModel):
    name: str
    start_us: int
    duration_us: int
    rank: int
    category: str
    node_id: str | None = None
    model_id: str | None = None
    task_kind: TraceTaskKind | None = None
    tags: list[str] = Field(default_factory=list)
    attrs: dict[str, str | int | float | bool | list[str]] = Field(default_factory=dict)


class TraceResponse(CamelCaseModel):
    task_id: str
    traces: list[TraceEventResponse]
    source_nodes: list[TraceSourceNode] = Field(default_factory=list)


class TraceCategoryStats(CamelCaseModel):
    total_us: int
    count: int
    min_us: int
    max_us: int
    avg_us: float


class TraceRankStats(CamelCaseModel):
    by_category: dict[str, TraceCategoryStats]


class TraceStatsResponse(CamelCaseModel):
    task_id: str
    total_wall_time_us: int
    by_category: dict[str, TraceCategoryStats]
    by_rank: dict[int, TraceRankStats]
    source_nodes: list[TraceSourceNode] = Field(default_factory=list)


class TraceListItem(CamelCaseModel):
    task_id: str
    created_at: str
    file_size: int
    model_id: str | None = None
    task_kind: TraceTaskKind | None = None
    categories: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    has_tool_activity: bool = False
    source_nodes: list[TraceSourceNode] = Field(default_factory=list)


class TraceListResponse(CamelCaseModel):
    traces: list[TraceListItem]


class ModelEngineOrder(CamelCaseModel):
    """One model's engine order, as placement reads it."""

    model_id: str = Field(description="Name of the model.")
    engine_order: list[str] | None = Field(
        default=None,
        description=(
            "The person-set order for this model: backend tags, most preferred "
            "first. ``null`` when none is set, in which case the card's default "
            "order decides."
        ),
    )
    card_engine_order: list[str] = Field(
        default_factory=list,
        description=(
            "The model card's default order, used when no person-set order "
            "exists. Empty when the card has none or is not in the catalog."
        ),
    )


class ModelEngineOrdersResponse(CamelCaseModel):
    """Every person-set engine order the cluster holds."""

    orders: list[ModelEngineOrder] = Field(
        description="One entry per model that has an order of its own."
    )


class SetModelEngineOrderRequest(CamelCaseModel):
    """Set a person's engine order for one model."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "modelId": "unsloth/Qwen3.6-35B-A3B-GGUF",
                "engineOrder": ["llama_server-vulkan", "llama_cpp-vulkan"],
            }
        }
    )

    model_id: str = Field(min_length=1, max_length=512, description="Name of the model.")
    engine_order: list[str] = Field(
        description=(
            "Backend tags, most preferred first. Each is an engine name, "
            "optionally followed by its hardware, such as ``llama_server-vulkan``."
        ),
    )


class TracingStateResponse(CamelCaseModel):
    enabled: bool


class UpdateTracingStateRequest(CamelCaseModel):
    enabled: bool


class DeleteTracesRequest(CamelCaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"taskIds": ["chatcmpl-123", "chatcmpl-456"]}}
    )

    task_ids: list[str]


class DeleteTracesResponse(CamelCaseModel):
    deleted: list[str]
    not_found: list[str]
