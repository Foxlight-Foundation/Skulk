from collections.abc import Generator
from typing import Annotated, Any, Literal, final

from pydantic import ConfigDict, Field, model_validator

from skulk.api.types import (
    FinishReason,
    GenerationStats,
    ImageGenerationStats,
    LogprobsContentItem,
    ToolCallItem,
    TopLogprobItem,
    Usage,
)
from skulk.shared.models.model_cards import AudioResponseFormat, ModelId
from skulk.shared.types.audio_separation import AudioSeparationOutput
from skulk.shared.types.music import MusicOutputManifest
from skulk.shared.types.music_edits import MusicEditingOutput
from skulk.shared.types.video import (
    VideoGenerationStats,
    VideoOutputManifest,
    VideoStage,
)
from skulk.utils.pydantic_ext import (
    CamelCaseModel,
    TaggedModel,
    tagged_union_dispatch,
)

from .common import CommandId, NodeId
from .streaming import StreamFrameKind, is_terminal_stream_frame_kind


class BaseChunk(TaggedModel):
    model: ModelId


class TokenChunk(BaseChunk):
    text: str
    token_id: int
    usage: Usage | None
    finish_reason: Literal["stop", "length", "content_filter"] | None = None
    stats: GenerationStats | None = None
    logprob: float | None = None
    top_logprobs: list[TopLogprobItem] | None = None
    logprobs_content: list[LogprobsContentItem] | None = None
    is_thinking: bool = False


class ErrorChunk(BaseChunk):
    error_message: str
    finish_reason: Literal["error"] = "error"


class ToolCallChunk(BaseChunk):
    tool_calls: list[ToolCallItem]
    usage: Usage | None
    finish_reason: Literal["tool_calls"] = "tool_calls"
    stats: GenerationStats | None = None


class ImageChunk(BaseChunk):
    data: str
    chunk_index: int
    total_chunks: int
    image_index: int
    is_partial: bool = False
    partial_index: int | None = None
    total_partials: int | None = None
    stats: ImageGenerationStats | None = None
    format: Literal["png", "jpeg", "webp"] | None = None
    finish_reason: FinishReason | None = None
    error_message: str | None = None

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "data" and hasattr(value, "__len__"):  # pyright: ignore[reportAny]
                yield name, f"<{len(self.data)} chars>"
            elif name is not None:
                yield name, value


class InputImageChunk(BaseChunk):
    command_id: CommandId
    data: str
    chunk_index: int
    total_chunks: int
    image_index: int = 0

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "data" and hasattr(value, "__len__"):  # pyright: ignore[reportAny]
                yield name, f"<{len(self.data)} chars>"
            elif name is not None:
                yield name, value


class AudioInputChunk(BaseChunk):
    """Base64-encoded input audio chunk for speech-to-text requests."""

    command_id: CommandId
    data: str
    chunk_index: int
    total_chunks: int
    filename: str | None = None
    content_type: str | None = None
    audio_sha256: str

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "data" and hasattr(value, "__len__"):  # pyright: ignore[reportAny]
                yield name, f"<{len(self.data)} chars>"
            elif name is not None:
                yield name, value


InputChunk = InputImageChunk | AudioInputChunk


class EmbeddingChunk(BaseChunk):
    """Response chunk for embedding inference — single batch response, no streaming."""

    embeddings: list[list[float]]
    token_count: int


class AudioChunk(BaseChunk):
    """Encoded audio output chunk for speech-synthesis responses."""

    data: str
    """Base64-encoded audio bytes for this chunk."""
    chunk_index: int
    """Zero-based chunk index within the response."""
    total_chunks: int | None = None
    """Total number of chunks when known for non-streaming responses."""
    format: AudioResponseFormat
    """Encoded audio format for ``data``."""
    sample_rate: int | None = None
    """Audio sample rate in hertz when the runner reports it."""
    is_partial: bool = False
    """Whether this chunk is a partial streaming result."""
    finish_reason: FinishReason | None = None
    """Terminal reason when this is the last output chunk."""
    error_message: str | None = None
    """Error text when a speech runner fails after beginning output."""

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "data" and hasattr(value, "__len__"):  # pyright: ignore[reportAny]
                yield name, f"<{len(self.data)} chars>"
            elif name is not None:
                yield name, value


class TranscriptionChunk(BaseChunk):
    """Text output chunk for speech-to-text and speech-translation responses."""

    text: str
    """Transcript or translated text carried by this chunk."""
    segment_index: int | None = None
    """Model-provided segment index when the runner reports segmented output."""
    is_partial: bool = False
    """Whether this chunk is an interim streaming transcript."""
    language: str | None = None
    """Detected or requested language code when available."""
    segments: list[dict[str, str | int | float | bool | None]] = Field(
        default_factory=list
    )
    """Model-provided segment metadata normalized for verbose transcript formats."""
    finish_reason: FinishReason | None = None
    """Terminal reason when this is the last output chunk."""
    error_message: str | None = None
    """Error text when a speech runner fails after beginning output."""


class VideoChunk(BaseChunk):
    """Progress or terminal frame for one audio-video generation.

    Progress frames carry the stage, step counters, and an optional bounded
    JPEG preview. The terminal frame carries the output manifest; the bytes it
    describes travel separately on the ``OUTPUT_MEDIA`` plane.
    """

    stage: VideoStage
    """Coarse render phase."""
    step: int | None = None
    """Completed sampling steps so far."""
    total_steps: int | None = None
    """Planned sampling steps."""
    progress: float | None = Field(default=None, ge=0.0, le=1.0)
    """Overall completion estimate."""
    preview: str | None = Field(default=None, max_length=262_144)
    """Optional base64 JPEG preview of the latest decoded frame."""
    output: VideoOutputManifest | None = None
    """Finished container description; present only on the terminal frame."""
    stats: VideoGenerationStats | None = None
    """Runner timing, on the terminal frame."""
    finish_reason: FinishReason | None = None
    """Terminal reason when this is the last frame."""
    error_message: str | None = None
    """Error text when the render fails after progress began."""

    @model_validator(mode="after")
    def _validate_terminal(self) -> "VideoChunk":
        if self.output is not None and self.finish_reason is None:
            raise ValueError("a video output manifest requires a finish_reason")
        return self

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "preview" and hasattr(value, "__len__"):  # pyright: ignore[reportAny]
                yield name, f"<{len(self.preview or '')} chars>"
            elif name is not None:
                yield name, value


class MusicChunk(BaseChunk):
    """Terminal music frame; WAV bytes travel only on OUTPUT_MEDIA."""

    output: MusicOutputManifest | None = None
    finish_reason: Literal["stop", "error"]
    error_message: str | None = None

    @model_validator(mode="after")
    def _validate_result(self) -> "MusicChunk":
        if self.finish_reason == "stop" and self.output is None:
            raise ValueError("completed music generation requires a WAV manifest")
        if self.finish_reason == "error" and self.output is not None:
            raise ValueError("failed music generation cannot carry a WAV manifest")
        return self


class PrefillProgressChunk(BaseChunk):
    """Data class for prefill progress events during streaming."""

    processed_tokens: int
    total_tokens: int


@final
class SeparationChunk(BaseChunk):
    """One complete native stem manifest, never raw audio or a partial stem set."""

    model_config = ConfigDict(frozen=True)

    output: AudioSeparationOutput | None = Field(
        default=None, description="Complete source-aligned output facts."
    )
    finish_reason: Literal["stop", "error"] = Field(
        description="Native render terminal."
    )
    error_message: str | None = Field(
        default=None, max_length=1024, description="Bounded failure detail."
    )

    @model_validator(mode="after")
    def validate_complete_set(self) -> "SeparationChunk":
        """A successful terminal requires all four facts; failure exposes no output."""
        if (self.finish_reason == "stop") != (self.output is not None):
            raise ValueError(
                "successful native separation requires one complete manifest"
            )
        if self.finish_reason == "stop" and self.error_message is not None:
            raise ValueError("successful native separation cannot contain a failure")
        return self


@final
class MusicEditingChunk(BaseChunk):
    """Correlated native edit completion; raw WAV bytes use addressed media."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    output: MusicEditingOutput | None = Field(
        default=None, description="Complete native edit/source provenance."
    )
    finish_reason: Literal["stop", "error"] = Field(
        description="Successful native completion or terminal failure."
    )
    error_message: str | None = Field(
        default=None, max_length=1024, description="Bounded failure detail."
    )

    @model_validator(mode="after")
    def validate_result(self) -> "MusicEditingChunk":
        """Require exactly one complete success manifest; failed edits expose none."""
        if (self.finish_reason == "stop") != (self.output is not None):
            raise ValueError("Native music edit success requires a complete manifest")
        if self.finish_reason == "stop" and self.error_message is not None:
            raise ValueError("Successful native music edit cannot contain a failure")
        return self


GenerationChunk = (
    TokenChunk
    | ImageChunk
    | ToolCallChunk
    | ErrorChunk
    | EmbeddingChunk
    | AudioChunk
    | TranscriptionChunk
    | PrefillProgressChunk
    | VideoChunk
    | MusicChunk
    | SeparationChunk
    | MusicEditingChunk
)

WireGenerationChunk = Annotated[
    GenerationChunk, tagged_union_dispatch(GenerationChunk, lazy=False)
]


class DataChunk(CamelCaseModel):
    """One ordered lifecycle frame on the serving data plane.

    Frames travel directly from the serving rank-0 worker to the owning API
    node: they are never indexed by the master, written to the event log, or
    rebroadcast cluster-wide. ``kind`` makes stream start and termination
    explicit while payload-bearing frames retain the existing
    ``GenerationChunk`` contract used by endpoint queues.

    ``sequence`` is monotonic across every lifecycle and payload frame for one
    command. The API reorders whole frames before observing or dispatching them,
    so lifecycle state and output remain coherent on transports that can reorder.
    """

    command_id: CommandId
    kind: StreamFrameKind = Field(
        default="chunk",
        description=(
            "Explicit stream lifecycle kind. Producers emit started first, then "
            "zero or more chunk frames, and exactly one completed, failed, or "
            "cancelled terminal frame."
        ),
    )
    chunk: WireGenerationChunk | None = Field(
        default=None,
        description=(
            "Endpoint payload for chunk frames and terminal frames that carry a "
            "final result or ErrorChunk. Lifecycle-only frames omit it."
        ),
    )
    sequence: int
    owner_node: NodeId | None = Field(
        default=None,
        description=(
            "The API node that owns this command (#279 Phase 2). The API stamps "
            "it on the serving command, the master carries it onto the task, and "
            "the producing rank-0 supervisor stamps it here. On the Zenoh data "
            "plane the Router publishes to the key data/<owner_node> so only the "
            "owning API node receives the chunk (killing the cluster-wide "
            "fan-out). On gossipsub it is ignored (the bare topic broadcasts), "
            "and it is None only for output with no recorded owner."
        ),
    )

    @model_validator(mode="after")
    def _validate_lifecycle_payload(self) -> "DataChunk":
        """Reject lifecycle frames that cannot be interpreted consistently."""

        if self.kind == "started" and self.chunk is not None:
            raise ValueError("started data-plane frames must not carry a chunk")
        if self.kind == "chunk" and self.chunk is None:
            raise ValueError("chunk data-plane frames must carry a chunk")
        if self.kind in ("failed", "cancelled") and not isinstance(
            self.chunk, ErrorChunk
        ):
            raise ValueError(f"{self.kind} data-plane frames must carry an ErrorChunk")
        return self

    @property
    def is_terminal(self) -> bool:
        """Whether this frame closes its command stream."""

        return is_terminal_stream_frame_kind(self.kind)
