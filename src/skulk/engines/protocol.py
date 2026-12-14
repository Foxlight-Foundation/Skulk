"""Control protocol between Skulk's host and an engine package's adapter.

Every control message is one frame: a four-byte big-endian length followed by
a UTF-8 JSON object of at most ``MAX_CONTROL_FRAME_BYTES``. Each message names
its ``type``, carries the request's ``sequence`` (echoed by the response) and
the package ``build_digest``. Model-bearing messages also carry the instance and
the exact model identity. Bulk data never travels here: a successful load
returns a loopback port that serves the chat dialect directly.

The contract is strict. Unknown fields and unknown types are refused, so a
package built against a newer protocol fails loudly instead of being guessed at.
Version negotiation picks the highest version both sides support.

Protocol 1 is frozen for v1 packages. Protocol 2 adds resolved package options
and ``options_digest`` on ``LoadSettings``, metadata-only ``inspect``, bounded
load-time ``prepare``, multi-pool ``estimate`` responses with shared-memory
aliasing flags, and additional typed refusal codes. When a session negotiates
version 1, ``encode_frame(..., protocol_version=1)`` and
``decode_* (..., protocol_version=1)`` enforce the exact v1 wire shape.

This module is dependency-light and performs no I/O beyond the frame helpers,
so an adapter can carry an equivalent copy of the framing without importing
Skulk.
"""

import json
import struct
from typing import Annotated, BinaryIO, Final, Literal, Self, cast, final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)

PROTOCOL_VERSIONS_SUPPORTED: Final[tuple[int, ...]] = (1, 2)
"""Control protocol versions this Skulk build speaks."""

MAX_CONTROL_FRAME_BYTES: Final = 64 * 1024
"""Upper bound on one frame's JSON body, enforced on read and write."""

MAX_CONTROL_OPTIONS_BYTES: Final = 16 * 1024
"""Upper bound on canonical JSON size of ``options`` carried in control frames."""

_LENGTH_PREFIX: Final = struct.Struct(">I")
_MAX_TEXT_CHARS: Final = 1024
_SHA256_HEX: Final = r"^[0-9a-f]{64}$"
_ABSOLUTE_PATH: Final = r"^(?:/|[A-Za-z]:[/\\])"

ControlErrorCode = Literal[
    "frame_too_large",
    "truncated",
    "invalid_frame",
    "version_unsupported",
]


def _canonical_options_bytes(options: dict[str, JsonValue]) -> bytes:
    try:
        return json.dumps(
            options, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError(f"options are not valid canonical JSON: {error}") from None


@final
class ControlProtocolError(Exception):
    """A control frame could not be read, written or validated.

    ``code`` names the failure in a stable vocabulary. Messages never carry
    engine output or file contents, only the reason.
    """

    def __init__(self, code: ControlErrorCode, message: str) -> None:
        """Record the stable failure code and a short human-readable reason."""
        super().__init__(message)
        self.code: ControlErrorCode = code


class _Strict(BaseModel):
    """Base for every control message: strict types, no unknown fields."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class ModelIdentity(_Strict):
    """The exact model a message refers to, and where its files are on this node.

    The directory is the installed model as Skulk verified it. An adapter
    reads it and never writes to it.
    """

    model_id: str = Field(
        min_length=1,
        max_length=_MAX_TEXT_CHARS,
        description="Catalog model identifier.",
    )
    source_revision: str | None = Field(
        pattern=r"^[0-9a-f]{40}$",
        description=(
            "Full immutable source revision the weights were taken from, or "
            "null for a card that pins none."
        ),
    )
    directory: str = Field(
        min_length=1,
        max_length=4096,
        pattern=_ABSOLUTE_PATH,
        description="Absolute path of the model's files on this node.",
    )


class LoadSettings(_Strict):
    """Admitted settings the adapter must launch the engine with, stated outright.

    The engine must not size itself from free memory. A load that reports
    different applied settings fails.
    """

    context_tokens: int = Field(
        ge=1, le=1 << 22, description="Context window in tokens."
    )
    parallel_streams: int = Field(
        ge=1, le=256, description="Concurrent streams the engine may serve."
    )
    cache_precision: str = Field(
        min_length=1,
        max_length=32,
        description="Prompt-cache precision label, engine-specific.",
    )
    drafting: bool = Field(description="Whether speculative drafting is enabled.")
    options: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "Resolved package options under control protocol 2. Omitted on "
            "protocol 1 wire frames."
        ),
    )
    options_digest: str | None = Field(
        default=None,
        pattern=_SHA256_HEX,
        description=(
            "SHA-256 of canonical resolved options JSON under control protocol 2. "
            "Omitted on protocol 1 wire frames."
        ),
    )

    @model_validator(mode="after")
    def _bounded_options(self) -> Self:
        if len(_canonical_options_bytes(self.options)) > MAX_CONTROL_OPTIONS_BYTES:
            raise ValueError(
                f"options exceed {MAX_CONTROL_OPTIONS_BYTES} canonical bytes"
            )
        return self

    @model_serializer(mode="wrap")
    def _serialize(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, JsonValue]:
        data = cast("dict[str, JsonValue]", handler(self))
        if not self.options and self.options_digest is None:
            data.pop("options", None)
            data.pop("options_digest", None)
        return data


class _Frame(_Strict):
    """Fields every control message carries."""

    sequence: int = Field(
        ge=1, le=(1 << 53) - 1, description="Request sequence; responses echo it."
    )
    build_digest: str = Field(
        pattern=_SHA256_HEX,
        description="Digest of the installed package manifest this message belongs to.",
    )


class HelloRequest(_Frame):
    """Open the session and offer the protocol versions the host speaks."""

    type: Literal["hello"] = "hello"
    versions: tuple[int, ...] = Field(
        min_length=1, max_length=16, description="Versions the host supports."
    )


class DescribeRequest(_Frame):
    """Ask what the package is and which model families it claims."""

    type: Literal["describe"] = "describe"


class ProbeRequest(_Frame):
    """Check that the package can run on this node. A probe is never readiness."""

    type: Literal["probe"] = "probe"


class InspectRequest(_Frame):
    """Ask whether a local checkpoint's metadata is compatible (protocol 2)."""

    type: Literal["inspect"] = "inspect"
    model: ModelIdentity
    options: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Resolved package options to consider during metadata inspection.",
    )

    @model_validator(mode="after")
    def _bounded_options(self) -> Self:
        if len(_canonical_options_bytes(self.options)) > MAX_CONTROL_OPTIONS_BYTES:
            raise ValueError(
                f"options exceed {MAX_CONTROL_OPTIONS_BYTES} canonical bytes"
            )
        return self


class PrepareRequest(_Frame):
    """Prepare bounded derived cache artifacts outside the immutable model directory (protocol 2)."""

    type: Literal["prepare"] = "prepare"
    model: ModelIdentity
    prepare_key: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]+$",
        description="Deterministic cache key covering build, model revision and options.",
    )
    cache_directory: str = Field(
        min_length=1,
        max_length=4096,
        pattern=_ABSOLUTE_PATH,
        description="Host-owned writable cache directory for prepared artifacts.",
    )
    max_bytes: int = Field(
        ge=1,
        le=64 * 1024**3,
        description="Maximum total bytes the prepared directory may occupy.",
    )
    options: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Resolved package options governing preparation.",
    )
    options_digest: str | None = Field(
        default=None,
        pattern=_SHA256_HEX,
        description="SHA-256 of canonical resolved options JSON.",
    )

    @model_validator(mode="after")
    def _bounded_options(self) -> Self:
        if len(_canonical_options_bytes(self.options)) > MAX_CONTROL_OPTIONS_BYTES:
            raise ValueError(
                f"options exceed {MAX_CONTROL_OPTIONS_BYTES} canonical bytes"
            )
        return self


class EstimateRequest(_Frame):
    """Ask how many bytes one model needs at these exact settings."""

    type: Literal["estimate"] = "estimate"
    instance_id: str = Field(min_length=1, max_length=128)
    model: ModelIdentity
    settings: LoadSettings


class LoadRequest(_Frame):
    """Load a model and report the loopback endpoint that serves it."""

    type: Literal["load"] = "load"
    instance_id: str = Field(min_length=1, max_length=128)
    model: ModelIdentity
    settings: LoadSettings


class HealthRequest(_Frame):
    """Ask whether a loaded instance is still serving."""

    type: Literal["health"] = "health"
    instance_id: str = Field(min_length=1, max_length=128)


class CancelRequest(_Frame):
    """Cancel one in-flight request. Answered only after the engine acknowledges."""

    type: Literal["cancel"] = "cancel"
    instance_id: str = Field(min_length=1, max_length=128)
    request_id: str = Field(min_length=1, max_length=128)


class UnloadRequest(_Frame):
    """Release an instance's memory. Reported separately from cancellation."""

    type: Literal["unload"] = "unload"
    instance_id: str = Field(min_length=1, max_length=128)


class StopRequest(_Frame):
    """Stop the engine and exit. The adapter answers, then ends."""

    type: Literal["stop"] = "stop"


RequestMessage = Annotated[
    HelloRequest
    | DescribeRequest
    | ProbeRequest
    | InspectRequest
    | PrepareRequest
    | EstimateRequest
    | LoadRequest
    | HealthRequest
    | CancelRequest
    | UnloadRequest
    | StopRequest,
    Field(discriminator="type"),
]


class HelloResponse(_Frame):
    """Chosen protocol version; the host refuses a version it did not offer."""

    type: Literal["hello"] = "hello"
    version: int = Field(ge=1, description="Version the adapter selected.")


class DescribeResponse(_Frame):
    """The package's engine version and the model families it claims to serve."""

    type: Literal["describe"] = "describe"
    engine_version: str = Field(min_length=1, max_length=_MAX_TEXT_CHARS)
    model_families: tuple[
        Annotated[str, Field(min_length=1, max_length=_MAX_TEXT_CHARS)], ...
    ] = Field(
        max_length=64,
        description="Families the package claims. A claim is not a load promise.",
    )


class ProbeResponse(_Frame):
    """Whether the package runs here, with the engine's own detail."""

    type: Literal["probe"] = "probe"
    usable: bool
    detail: str = Field(max_length=_MAX_TEXT_CHARS)


InspectResult = Literal["compatible", "unknown", "incompatible"]


class InspectResponse(_Frame):
    """Three-valued metadata compatibility verdict from ``inspect`` (protocol 2)."""

    type: Literal["inspect"] = "inspect"
    result: InspectResult
    reason_code: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-z0-9_]+$",
        description="Machine-readable incompatibility or uncertainty code.",
    )
    detail: str = Field(
        default="",
        max_length=_MAX_TEXT_CHARS,
        description="Bounded operator-readable explanation.",
    )


class PrepareResponse(_Frame):
    """Prepared cache directory and byte usage from ``prepare`` (protocol 2)."""

    type: Literal["prepare"] = "prepare"
    prepared_directory: str = Field(
        min_length=1,
        max_length=4096,
        pattern=_ABSOLUTE_PATH,
        description="Prepared artifact directory inside cache_directory.",
    )
    bytes_used: int = Field(
        ge=0,
        le=64 * 1024**3,
        description="Total bytes occupied in the prepared directory.",
    )
    reused: bool = Field(
        description="True when an intact cached preparation was reused."
    )


class ResourcePoolEstimate(_Strict):
    """Memory need in one pool (host RAM or GPU device) under protocol 2."""

    pool: Literal["host", "gpu"] = Field(
        description="Memory pool: ``host`` for system RAM, ``gpu`` for device memory."
    )
    device_index: int | None = Field(
        default=None,
        ge=0,
        le=63,
        description="Zero-based GPU device index, or null for host / single-device pool.",
    )
    load_bytes: int | None = Field(
        default=None,
        ge=0,
        description="Peak bytes in this pool while loading, or null when unknown.",
    )
    steady_bytes: int | None = Field(
        default=None,
        ge=0,
        description="Bytes held in this pool once serving, or null when unknown.",
    )
    shared_with_host: bool = Field(
        default=False,
        description=(
            "True when this GPU pool aliases unified host memory, so host and "
            "GPU figures are counted once instead of twice."
        ),
    )

    @model_validator(mode="after")
    def _consistent_pool(self) -> Self:
        if self.pool == "host":
            if self.device_index is not None:
                raise ValueError("host pool cannot specify device_index")
            if self.shared_with_host:
                raise ValueError("shared_with_host applies only to gpu pools")
        return self


class EstimateResponse(_Frame):
    """Memory need for one model. ``None`` byte counts mean unknown, never zero.

    The adapter reports need only, never what is free. Protocol 1 uses the
    single-pool fields (``pool``, ``load_bytes``, ``steady_bytes``); Protocol 2
    may instead return ``pools`` with separate host and GPU estimates.
    """

    type: Literal["estimate"] = "estimate"
    pool: Literal["gpu", "host"] | None = Field(
        default=None,
        description=(
            "Where the bytes are taken from (single-pool form): ``gpu`` for "
            "device memory of a cuda, rocm or vulkan lane, ``host`` for system "
            "RAM, which is also where a cpu lane and Apple unified memory are counted."
        ),
    )
    load_bytes: int | None = Field(
        default=None,
        ge=0,
        description="Peak bytes while loading, or null when unknown.",
    )
    steady_bytes: int | None = Field(
        default=None,
        ge=0,
        description="Bytes held once loaded and serving, or null when unknown.",
    )
    pools: tuple[ResourcePoolEstimate, ...] = Field(
        default=(),
        max_length=16,
        description="Multi-pool estimates under control protocol 2.",
    )

    @model_validator(mode="after")
    def _single_or_multi_pool(self) -> Self:
        if self.pool is not None:
            if self.pools:
                raise ValueError("estimate response cannot specify both pool and pools")
            return self
        if not self.pools:
            raise ValueError("estimate response must specify pool or non-empty pools")
        if self.load_bytes is not None or self.steady_bytes is not None:
            raise ValueError(
                "multi-pool estimate response cannot set top-level load_bytes or steady_bytes"
            )
        keys = [(entry.pool, entry.device_index) for entry in self.pools]
        if len(set(keys)) != len(keys):
            raise ValueError(
                "estimate response pools must not repeat pool/device_index"
            )
        return self


class LoadResponse(_Frame):
    """The loopback port serving the loaded model, and the settings actually taken."""

    type: Literal["load"] = "load"
    endpoint_port: int = Field(ge=1, le=65535)
    applied: LoadSettings


class HealthResponse(_Frame):
    """Whether a loaded instance is ready to serve."""

    type: Literal["health"] = "health"
    ready: bool


class CancelResponse(_Frame):
    """The engine acknowledged the cancellation of ``request_id``."""

    type: Literal["cancel"] = "cancel"
    request_id: str = Field(min_length=1, max_length=128)
    acknowledged: bool


class UnloadResponse(_Frame):
    """Whether the instance's memory was released."""

    type: Literal["unload"] = "unload"
    released: bool


class StopResponse(_Frame):
    """The adapter accepted the stop and will exit."""

    type: Literal["stop"] = "stop"


AdapterFailureCode = Literal[
    "load_refused",
    "unsupported_model",
    "settings_invalid",
    "prepare_failed",
    "feature_unsupported",
    "engine_failed",
    "busy",
    "unknown_instance",
    "invalid_request",
    "internal",
]
ErrorCode = AdapterFailureCode


class ErrorResponse(_Frame):
    """A typed refusal. The message is the engine's own reason, bounded."""

    type: Literal["error"] = "error"
    code: AdapterFailureCode
    message: str = Field(max_length=_MAX_TEXT_CHARS)


ResponseMessage = Annotated[
    HelloResponse
    | DescribeResponse
    | ProbeResponse
    | InspectResponse
    | PrepareResponse
    | EstimateResponse
    | LoadResponse
    | HealthResponse
    | CancelResponse
    | UnloadResponse
    | StopResponse
    | ErrorResponse,
    Field(discriminator="type"),
]

_REQUEST_ADAPTER: Final[TypeAdapter[RequestMessage]] = TypeAdapter(RequestMessage)
_RESPONSE_ADAPTER: Final[TypeAdapter[ResponseMessage]] = TypeAdapter(ResponseMessage)
_PROTOCOL_1_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "load_refused",
        "unsupported_model",
        "engine_failed",
        "busy",
        "unknown_instance",
        "invalid_request",
        "internal",
    }
)


def verify_applied_settings(
    requested: LoadSettings,
    applied: LoadSettings,
    *,
    protocol_version: int = 2,
) -> str | None:
    """Return ``None`` when ``applied`` matches ``requested``, or a drift reason."""
    if protocol_version == 1:
        if requested.options:
            return "protocol 1 cannot apply engine package options"
        v1_requested = (
            requested.context_tokens,
            requested.parallel_streams,
            requested.cache_precision,
            requested.drafting,
        )
        v1_applied = (
            applied.context_tokens,
            applied.parallel_streams,
            applied.cache_precision,
            applied.drafting,
        )
        if v1_requested != v1_applied:
            return (
                f"the engine took {_v1_settings_dict(applied)} where "
                f"{_v1_settings_dict(requested)} was admitted"
            )
        return None
    if applied != requested or (
        json.dumps(applied.options, sort_keys=True, separators=(",", ":"))
        != json.dumps(requested.options, sort_keys=True, separators=(",", ":"))
    ):
        return (
            f"the engine took {applied.model_dump()} where "
            f"{requested.model_dump()} was admitted"
        )
    return None


def _v1_settings_dict(settings: LoadSettings) -> dict[str, JsonValue]:
    return {
        "context_tokens": settings.context_tokens,
        "parallel_streams": settings.parallel_streams,
        "cache_precision": settings.cache_precision,
        "drafting": settings.drafting,
    }


def _serialize_message_json(message: _Frame, *, protocol_version: int | None) -> bytes:
    if protocol_version == 1:
        if isinstance(
            message,
            (InspectRequest, InspectResponse, PrepareRequest, PrepareResponse),
        ):
            raise ControlProtocolError(
                "version_unsupported",
                f"{message.type!r} requires control protocol 2",
            )
        if isinstance(message, (EstimateRequest, LoadRequest)):
            if message.settings.options:
                raise ControlProtocolError(
                    "version_unsupported",
                    "control protocol 1 cannot carry engine options",
                )
            payload: dict[str, JsonValue] = {
                "sequence": message.sequence,
                "build_digest": message.build_digest,
                "type": message.type,
                "instance_id": message.instance_id,
                "model": cast("dict[str, JsonValue]", message.model.model_dump()),
                "settings": _v1_settings_dict(message.settings),
            }
            return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(
                "utf-8"
            )
        if isinstance(message, LoadResponse):
            if message.applied.options:
                raise ControlProtocolError(
                    "version_unsupported",
                    "control protocol 1 cannot carry engine options",
                )
            payload = {
                "sequence": message.sequence,
                "build_digest": message.build_digest,
                "type": message.type,
                "endpoint_port": message.endpoint_port,
                "applied": _v1_settings_dict(message.applied),
            }
            return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(
                "utf-8"
            )
        if isinstance(message, EstimateResponse):
            if message.pools or message.pool is None:
                raise ControlProtocolError(
                    "version_unsupported",
                    "multi-pool estimates require control protocol 2",
                )
            payload = {
                "sequence": message.sequence,
                "build_digest": message.build_digest,
                "type": message.type,
                "pool": message.pool,
                "load_bytes": message.load_bytes,
                "steady_bytes": message.steady_bytes,
            }
            return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(
                "utf-8"
            )
        if (
            isinstance(message, ErrorResponse)
            and message.code not in _PROTOCOL_1_ERROR_CODES
        ):
            raise ControlProtocolError(
                "version_unsupported",
                f"error code {message.code!r} requires control protocol 2",
            )

    if isinstance(message, EstimateResponse):
        if message.pool is not None:
            single_payload: dict[str, JsonValue] = {
                "sequence": message.sequence,
                "build_digest": message.build_digest,
                "type": message.type,
                "pool": message.pool,
                "load_bytes": message.load_bytes,
                "steady_bytes": message.steady_bytes,
            }
            return json.dumps(
                single_payload, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        multi_payload: dict[str, JsonValue] = {
            "sequence": message.sequence,
            "build_digest": message.build_digest,
            "type": message.type,
            "pools": [
                cast("dict[str, JsonValue]", pool.model_dump())
                for pool in message.pools
            ],
        }
        return json.dumps(multi_payload, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )

    return message.model_dump_json().encode("utf-8")


def encode_frame(message: _Frame, *, protocol_version: int | None = None) -> bytes:
    """Serialize one control message as a length-prefixed frame.

    When ``protocol_version == 1``, Protocol 2 message types and Protocol 2
    fields (``options``, ``options_digest``, ``pools``) are never emitted.
    Raises ``ControlProtocolError`` with code ``frame_too_large`` when the JSON
    body exceeds ``MAX_CONTROL_FRAME_BYTES``.
    """
    body = _serialize_message_json(message, protocol_version=protocol_version)
    if len(body) > MAX_CONTROL_FRAME_BYTES:
        raise ControlProtocolError(
            "frame_too_large",
            f"control frame of {len(body)} bytes exceeds {MAX_CONTROL_FRAME_BYTES}",
        )
    return _LENGTH_PREFIX.pack(len(body)) + body


def read_frame_body(stream: BinaryIO) -> bytes | None:
    """Read one frame's JSON body, or ``None`` at a clean end of stream.

    An oversized length is refused before any body byte is read. End of stream
    inside a frame raises ``truncated``.
    """
    header = _read_exactly(stream, _LENGTH_PREFIX.size, allow_clean_eof=True)
    if header is None:
        return None
    length = int.from_bytes(header, "big")
    if length > MAX_CONTROL_FRAME_BYTES:
        raise ControlProtocolError(
            "frame_too_large",
            f"control frame announces {length} bytes; the limit is {MAX_CONTROL_FRAME_BYTES}",
        )
    body = _read_exactly(stream, length, allow_clean_eof=False)
    if body is None:  # pragma: no cover - allow_clean_eof=False never returns None
        raise ControlProtocolError("truncated", "control frame body ended early")
    return body


def write_frame(
    stream: BinaryIO, message: _Frame, *, protocol_version: int | None = None
) -> None:
    """Write one control message to ``stream`` and flush it."""
    stream.write(encode_frame(message, protocol_version=protocol_version))
    stream.flush()


def _enforce_v1_wire_frame(body: bytes, message: _Frame) -> None:
    if isinstance(
        message,
        (InspectRequest, InspectResponse, PrepareRequest, PrepareResponse),
    ):
        raise ControlProtocolError(
            "invalid_frame", f"{message.type!r} is not valid in control protocol 1"
        )
    if isinstance(message, EstimateResponse) and message.pools:
        raise ControlProtocolError(
            "invalid_frame", "pools is not valid in control protocol 1"
        )
    if (
        isinstance(message, ErrorResponse)
        and message.code not in _PROTOCOL_1_ERROR_CODES
    ):
        raise ControlProtocolError(
            "invalid_frame",
            f"error code {message.code!r} is not valid in control protocol 1",
        )
    if isinstance(message, (EstimateRequest, LoadRequest, LoadResponse)):
        raw = cast("dict[str, JsonValue]", json.loads(body))
        key = "applied" if isinstance(message, LoadResponse) else "settings"
        nested = raw.get(key)
        if isinstance(nested, dict) and (
            "options" in nested or "options_digest" in nested
        ):
            raise ControlProtocolError(
                "invalid_frame",
                f"{key} cannot carry options fields in control protocol 1",
            )


def decode_request(
    body: bytes, *, protocol_version: int | None = None
) -> RequestMessage:
    """Validate a frame body as a host-to-adapter request."""
    decoded = _decode(_REQUEST_ADAPTER, body)
    if protocol_version == 1:
        _enforce_v1_wire_frame(body, decoded)
    return decoded


def decode_response(
    body: bytes, *, protocol_version: int | None = None
) -> ResponseMessage:
    """Validate a frame body as an adapter-to-host response."""
    decoded = _decode(_RESPONSE_ADAPTER, body)
    if protocol_version == 1:
        _enforce_v1_wire_frame(body, decoded)
    return decoded


def negotiate_version(
    offered: tuple[int, ...],
    supported: tuple[int, ...] = PROTOCOL_VERSIONS_SUPPORTED,
) -> int:
    """Return the highest version both sides support.

    Raises ``ControlProtocolError`` with code ``version_unsupported`` when the
    two sets are disjoint. Core moves this window with its releases; it never
    pins one version.
    """
    common = set(offered) & set(supported)
    if not common:
        raise ControlProtocolError(
            "version_unsupported",
            f"no common control protocol: package offers {sorted(offered)}, "
            f"this build supports {sorted(supported)}",
        )
    return max(common)


def _decode[Message: BaseModel](adapter: TypeAdapter[Message], body: bytes) -> Message:
    try:
        return adapter.validate_json(body)
    except ValidationError as error:
        raise ControlProtocolError(
            "invalid_frame",
            f"control frame failed validation with {error.error_count()} error(s)",
        ) from None


def _read_exactly(
    stream: BinaryIO, count: int, *, allow_clean_eof: bool
) -> bytes | None:
    if count == 0:
        return b""
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            if allow_clean_eof and remaining == count:
                return None
            raise ControlProtocolError(
                "truncated", f"control stream ended with {remaining} bytes outstanding"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
