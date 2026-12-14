"""Control protocol framing, strict validation and version negotiation."""

import io
import json
import struct

import pytest
from pydantic import JsonValue, TypeAdapter

from skulk.engines.protocol import (
    MAX_CONTROL_FRAME_BYTES,
    PROTOCOL_VERSIONS_SUPPORTED,
    ControlProtocolError,
    DescribeResponse,
    ErrorResponse,
    EstimateRequest,
    EstimateResponse,
    HelloRequest,
    InspectRequest,
    InspectResponse,
    LoadRequest,
    LoadResponse,
    LoadSettings,
    ModelIdentity,
    PrepareRequest,
    PrepareResponse,
    ResourcePoolEstimate,
    decode_request,
    decode_response,
    encode_frame,
    negotiate_version,
    read_frame_body,
    verify_applied_settings,
    write_frame,
)

DIGEST = "a" * 64
SETTINGS = LoadSettings(
    context_tokens=32768, parallel_streams=4, cache_precision="f16", drafting=False
)
MODEL = ModelIdentity(
    model_id="Qwen/Example", source_revision="b" * 40, directory="/models/example"
)


def _body(frame: bytes) -> bytes:
    assert int.from_bytes(frame[:4], "big") == len(frame) - 4
    return frame[4:]


def test_request_round_trips_through_a_frame() -> None:
    """A request encodes to one length-prefixed frame and decodes to an equal message."""
    request = HelloRequest(sequence=1, build_digest=DIGEST, versions=(1, 2))
    stream = io.BytesIO()
    write_frame(stream, request)
    stream.seek(0)
    body = read_frame_body(stream)
    assert body is not None
    assert decode_request(body) == request
    assert read_frame_body(stream) is None


def test_response_round_trips_with_nested_settings() -> None:
    """Nested settings survive encoding and validate strictly on the way back."""
    describe = DescribeResponse(
        sequence=7,
        build_digest=DIGEST,
        engine_version="1.3.2",
        model_families=("qwen", "gemma"),
    )
    assert decode_response(_body(encode_frame(describe))) == describe


def test_validated_messages_cannot_exceed_the_frame_limit() -> None:
    """Every field is bounded, so no validated message reaches the frame limit."""
    with pytest.raises(ValueError):
        DescribeResponse(
            sequence=1,
            build_digest=DIGEST,
            engine_version="1",
            model_families=("x" * 1025,),
        )


def test_encoding_refuses_a_frame_over_the_limit() -> None:
    """The encoder refuses an oversize body even if validation was bypassed."""
    oversized = DescribeResponse.model_construct(
        sequence=1,
        build_digest=DIGEST,
        type="describe",
        engine_version="1",
        model_families=tuple("x" * 1000 for _ in range(80)),
    )
    with pytest.raises(ControlProtocolError) as refused:
        encode_frame(oversized)
    assert refused.value.code == "frame_too_large"


def test_reader_refuses_an_announced_oversize_before_reading_the_body() -> None:
    """A hostile length prefix is refused without consuming the body."""
    stream = io.BytesIO(struct.pack(">I", MAX_CONTROL_FRAME_BYTES + 1) + b"x" * 16)
    with pytest.raises(ControlProtocolError) as refused:
        read_frame_body(stream)
    assert refused.value.code == "frame_too_large"
    assert stream.tell() == 4


def test_reader_reports_a_frame_cut_short() -> None:
    """End of stream inside a frame is a truncation, not a clean end."""
    stream = io.BytesIO(struct.pack(">I", 10) + b"abc")
    with pytest.raises(ControlProtocolError) as refused:
        read_frame_body(stream)
    assert refused.value.code == "truncated"


def test_reader_treats_an_empty_stream_as_a_clean_end() -> None:
    """No bytes at a frame boundary means the peer finished normally."""
    assert read_frame_body(io.BytesIO(b"")) is None


def _with(message: dict[str, object]) -> bytes:
    return json.dumps(message).encode()


_BASE: dict[str, object] = {"type": "describe", "sequence": 1, "build_digest": DIGEST}


def test_unknown_field_is_refused() -> None:
    """An extra field means a newer or different contract: refuse, do not guess."""
    with pytest.raises(ControlProtocolError) as refused:
        decode_request(_with({**_BASE, "surprise": True}))
    assert refused.value.code == "invalid_frame"


def test_unknown_message_type_is_refused() -> None:
    """A type this build does not know is refused rather than ignored."""
    with pytest.raises(ControlProtocolError) as refused:
        decode_request(_with({**_BASE, "type": "teleport"}))
    assert refused.value.code == "invalid_frame"


def test_types_are_strict() -> None:
    """A sequence sent as a string is not coerced into a number."""
    with pytest.raises(ControlProtocolError):
        decode_request(_with({**_BASE, "sequence": "1"}))


def test_digest_must_be_sha256_hex() -> None:
    """The build digest is a 64-character lowercase hex string."""
    with pytest.raises(ControlProtocolError):
        decode_request(_with({**_BASE, "build_digest": "A" * 64}))


def test_settings_bounds_are_enforced() -> None:
    """Zero context or streams cannot be admitted by any message."""
    with pytest.raises(ValueError):
        LoadSettings(
            context_tokens=0, parallel_streams=1, cache_precision="f16", drafting=False
        )
    with pytest.raises(ValueError):
        ModelIdentity(model_id="x", source_revision="main", directory="/m")


def test_negotiation_picks_the_highest_common_version() -> None:
    """Both sides' windows intersect at their highest shared version."""
    assert negotiate_version((1, 3, 5), supported=(1, 2, 3)) == 3
    assert negotiate_version((1,)) == 1


def test_disjoint_windows_are_refused() -> None:
    """No shared version means the package does not install on this build."""
    with pytest.raises(ControlProtocolError) as refused:
        negotiate_version((2,), supported=(1,))
    assert refused.value.code == "version_unsupported"


def test_host_supports_protocols_1_and_2() -> None:
    assert PROTOCOL_VERSIONS_SUPPORTED == (1, 2)
    assert negotiate_version((1,)) == 1
    assert negotiate_version((1, 2)) == 2
    assert negotiate_version((2,)) == 2


def test_model_identity_accepts_posix_and_windows_absolute_paths() -> None:
    assert (
        ModelIdentity(
            model_id="org/m", source_revision=None, directory="/var/models/m"
        ).directory
        == "/var/models/m"
    )
    assert (
        ModelIdentity(
            model_id="org/m", source_revision=None, directory=r"C:\models\m"
        ).directory
        == r"C:\models\m"
    )
    assert (
        ModelIdentity(
            model_id="org/m", source_revision=None, directory="D:/models/m"
        ).directory
        == "D:/models/m"
    )
    with pytest.raises(ValueError):
        ModelIdentity(
            model_id="org/m", source_revision=None, directory="relative/models/m"
        )


def test_protocol_1_serialization_omits_v2_fields_and_rejects_v2_messages() -> None:
    """AC11: Protocol 1 wire frames stay 100% strict v1 without options or pools."""
    load_req = LoadRequest(
        sequence=2,
        build_digest=DIGEST,
        instance_id="i1",
        model=MODEL,
        settings=SETTINGS,
    )
    v1_body = _body(encode_frame(load_req, protocol_version=1))
    parsed_v1 = TypeAdapter(dict[str, JsonValue]).validate_json(v1_body)
    v1_settings = parsed_v1["settings"]
    assert isinstance(v1_settings, dict)
    assert set(v1_settings) == {
        "context_tokens",
        "parallel_streams",
        "cache_precision",
        "drafting",
    }
    assert decode_request(v1_body, protocol_version=1) == load_req

    # Non-empty options on protocol 1 are refused instead of silently dropped.
    with_options = LoadRequest(
        sequence=3,
        build_digest=DIGEST,
        instance_id="i1",
        model=MODEL,
        settings=SETTINGS.model_copy(
            update={"options": {"threads": 4}, "options_digest": "e" * 64}
        ),
    )
    with pytest.raises(ControlProtocolError) as opt_err:
        encode_frame(with_options, protocol_version=1)
    assert opt_err.value.code == "version_unsupported"

    # Incoming v2 options fields on a negotiated v1 stream are rejected.
    v2_body = _body(encode_frame(with_options, protocol_version=2))
    with pytest.raises(ControlProtocolError) as wire_err:
        decode_request(v2_body, protocol_version=1)
    assert wire_err.value.code == "invalid_frame"

    # Inspect, Prepare, multi-pool EstimateResponse, and v2 error codes are refused on v1.
    inspect_req = InspectRequest(sequence=4, build_digest=DIGEST, model=MODEL)
    with pytest.raises(ControlProtocolError):
        encode_frame(inspect_req, protocol_version=1)
    with pytest.raises(ControlProtocolError):
        decode_request(_body(encode_frame(inspect_req)), protocol_version=1)

    multi_est = EstimateResponse(
        sequence=5,
        build_digest=DIGEST,
        pools=(
            ResourcePoolEstimate(pool="host", load_bytes=1024, steady_bytes=512),
            ResourcePoolEstimate(
                pool="gpu", device_index=0, load_bytes=4096, steady_bytes=2048
            ),
        ),
    )
    with pytest.raises(ControlProtocolError):
        encode_frame(multi_est, protocol_version=1)
    with pytest.raises(ControlProtocolError):
        decode_response(
            _body(encode_frame(multi_est, protocol_version=2)), protocol_version=1
        )

    v2_err = ErrorResponse(
        sequence=6,
        build_digest=DIGEST,
        code="settings_invalid",
        message="bad option",
    )
    with pytest.raises(ControlProtocolError):
        encode_frame(v2_err, protocol_version=1)
    with pytest.raises(ControlProtocolError):
        decode_response(
            _body(encode_frame(v2_err, protocol_version=2)), protocol_version=1
        )


def test_protocol_2_messages_and_settings_drift_verification() -> None:
    """Protocol 2 round-trips inspect, prepare, multi-pool estimate and options."""
    opts_digest = "f" * 64
    v2_settings = LoadSettings(
        context_tokens=16384,
        parallel_streams=2,
        cache_precision="fp8",
        drafting=True,
        options={"kv_cache_dtype": "fp8"},
        options_digest=opts_digest,
    )
    est_req = EstimateRequest(
        sequence=1,
        build_digest=DIGEST,
        instance_id="inst-1",
        model=MODEL,
        settings=v2_settings,
    )
    assert decode_request(_body(encode_frame(est_req, protocol_version=2))) == est_req

    inspect_resp = InspectResponse(
        sequence=2,
        build_digest=DIGEST,
        result="incompatible",
        reason_code="architecture_unsupported",
        detail="no mamba2 backend",
    )
    assert (
        decode_response(_body(encode_frame(inspect_resp, protocol_version=2)))
        == inspect_resp
    )

    prep_req = PrepareRequest(
        sequence=3,
        build_digest=DIGEST,
        model=MODEL,
        prepare_key="key-123",
        cache_directory="/var/cache/skulk/prep",
        max_bytes=1024 * 1024,
        options={"kv_cache_dtype": "fp8"},
        options_digest=opts_digest,
    )
    assert decode_request(_body(encode_frame(prep_req, protocol_version=2))) == prep_req

    prep_resp = PrepareResponse(
        sequence=3,
        build_digest=DIGEST,
        prepared_directory="/var/cache/skulk/prep/out",
        bytes_used=4096,
        reused=True,
    )
    assert (
        decode_response(_body(encode_frame(prep_resp, protocol_version=2))) == prep_resp
    )

    multi_est = EstimateResponse(
        sequence=4,
        build_digest=DIGEST,
        pools=(
            ResourcePoolEstimate(pool="host", load_bytes=100, steady_bytes=80),
            ResourcePoolEstimate(
                pool="gpu",
                device_index=0,
                load_bytes=200,
                steady_bytes=150,
                shared_with_host=True,
            ),
        ),
    )
    assert (
        decode_response(_body(encode_frame(multi_est, protocol_version=2))) == multi_est
    )

    load_resp = LoadResponse(
        sequence=5,
        build_digest=DIGEST,
        endpoint_port=8123,
        applied=v2_settings,
    )
    assert (
        decode_response(_body(encode_frame(load_resp, protocol_version=2))) == load_resp
    )

    assert verify_applied_settings(v2_settings, v2_settings, protocol_version=2) is None
    drifted_opt = v2_settings.model_copy(update={"options": {"kv_cache_dtype": "fp16"}})
    assert (
        verify_applied_settings(v2_settings, drifted_opt, protocol_version=2)
        is not None
    )
    drifted_digest = v2_settings.model_copy(update={"options_digest": "0" * 64})
    assert (
        verify_applied_settings(v2_settings, drifted_digest, protocol_version=2)
        is not None
    )
