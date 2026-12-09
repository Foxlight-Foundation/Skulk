# pyright: reportPrivateUsage=false
"""Realtime transcription WebSocket compatibility-edge coverage."""

import base64
import sys
from array import array
from collections.abc import AsyncIterator
from threading import Event
from typing import cast

import anyio
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.testclient import WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from skulk.api import realtime as realtime_api
from skulk.api.main import API
from skulk.api.realtime import (
    _MAX_TRANSCRIPT_TEXT_BYTES,
    ConversationMessage,
    RealtimeResponseConfig,
    ServerVadConfig,
)
from skulk.extensions import (
    CapabilityResult,
    CapabilityStreamError,
    CapabilityStreamFrame,
    CapabilityStreamInput,
    CapabilityStreamSession,
    InlineMediaAttachment,
    VadTurnEvent,
    call_failure,
)
from skulk.shared.election import ElectionMessage
from skulk.shared.types.commands import ForwarderCommand, ForwarderDownloadCommand
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import IndexedEvent
from skulk.utils.channels import channel


@pytest.fixture(autouse=True)
def _dashboard_hostname_is_known(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """Treat the test client's host as one of this node's own hostnames.

    The WebSocket Origin check trusts hostnames the node knows as its own,
    never a mere Origin/Host match, which a DNS-rebound page also satisfies.
    """
    monkeypatch.setattr(API, "_self_host_names", {"testserver", "localhost"})


def _pcm16_bytes(values: list[int]) -> bytes:
    samples = array("h", values)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _build_api() -> API:
    """Build an API whose WebSocket provider opener can be replaced per test."""

    command_sender, _ = channel[ForwarderCommand]()
    download_sender, _ = channel[ForwarderDownloadCommand]()
    _, event_receiver = channel[IndexedEvent]()
    _, election_receiver = channel[ElectionMessage]()
    return API(
        NodeId("api-node"),
        port=52415,
        event_receiver=event_receiver,
        command_sender=command_sender,
        download_command_sender=download_sender,
        election_receiver=election_receiver,
        enable_event_log=False,
        mount_dashboard=False,
    )


def _receive_json(websocket: WebSocketTestSession) -> dict[str, object]:
    """Narrow one WebSocket JSON message to an object for strict tests."""

    return cast(dict[str, object], cast(object, websocket.receive_json()))


def _mapping(value: object) -> dict[str, object]:
    """Narrow one nested JSON object."""

    return cast(dict[str, object], value)


def test_server_vad_rejects_impossible_duration_relationships() -> None:
    """Turn thresholds must be reachable before the hard utterance bound."""

    with pytest.raises(ValidationError, match="minimum_speech_ms"):
        ServerVadConfig(
            type="server_vad",
            minimum_speech_ms=1000,
            maximum_utterance_ms=500,
        )
    with pytest.raises(ValidationError, match="silence_duration_ms"):
        ServerVadConfig(
            type="server_vad",
            silence_duration_ms=1000,
            maximum_utterance_ms=500,
        )


async def _empty_frames() -> AsyncIterator[CapabilityStreamFrame]:
    if False:
        yield CapabilityStreamFrame(
            call_id="unused",
            direction="provider_to_caller",
            sequence=0,
            kind="started",
        )


def _install_waiting_session(
    api: API,
    input_frames: list[CapabilityStreamFrame],
    *,
    call_id: str,
    fail_on_complete: bool = False,
) -> None:
    """Install a provider session that remains live until the bridge cancels it."""

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate

        async def send_input(frame: CapabilityStreamFrame) -> None:
            input_frames.append(frame)
            if fail_on_complete and frame.kind == "completed":
                raise RuntimeError("provider commit failed")

        input_stream = CapabilityStreamInput(
            call_id=call_id,
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id=call_id,
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await anyio.sleep_forever()

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id=call_id,
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session


def _install_completed_session(api: API, *, transcript: str, call_id: str) -> None:
    """Install an STT session that completes after its input is committed."""

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del sample_rate
        committed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            if frame.kind == "completed":
                committed.set()

        input_stream = CapabilityStreamInput(
            call_id=call_id,
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id=call_id,
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await committed.wait()
            yield CapabilityStreamFrame(
                call_id=call_id,
                direction="provider_to_caller",
                sequence=1,
                kind="completed",
                payload={"model": model, "text": transcript, "is_partial": False},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id=call_id, ok=True, result={"admitted": True}
            ),
            frames=frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session


def test_realtime_websocket_translates_pcm_and_transcript_lifecycle() -> None:
    """The compatibility edge maps one committed utterance onto provider frames."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        assert model == "org/realtime-stt"
        assert sample_rate == 24_000
        input_completed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            input_frames.append(frame)
            if frame.kind == "completed":
                input_completed.set()

        input_stream = CapabilityStreamInput(
            call_id="ws-call",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="ws-call",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await input_completed.wait()
            yield CapabilityStreamFrame(
                call_id="ws-call",
                direction="provider_to_caller",
                sequence=1,
                kind="chunk",
                payload={"model": model, "text": "hello ", "is_partial": True},
            )
            yield CapabilityStreamFrame(
                call_id="ws-call",
                direction="provider_to_caller",
                sequence=2,
                kind="completed",
                payload={"model": model, "text": "hello world", "is_partial": False},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="ws-call",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)
    audio = b"\x01\x00\x02\x00"

    with client.websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        created = _receive_json(websocket)
        assert created["type"] == "session.created"
        created_session = _mapping(created["session"])
        created_audio = _mapping(created_session["audio"])
        created_input = _mapping(created_audio["input"])
        created_format = _mapping(created_input["format"])
        created_transcription = _mapping(created_input["transcription"])
        assert created_session["type"] == "transcription"
        assert created_format == {"type": "audio/pcm", "rate": 24_000}
        assert created_transcription["model"] == ("org/realtime-stt")

        websocket.send_json(
            {
                "type": "session.update",
                "event_id": "update-1",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24_000},
                            "transcription": {"model": "org/realtime-stt"},
                            "turn_detection": None,
                            "noise_reduction": None,
                        }
                    },
                    "include": [],
                },
            }
        )
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio).decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})

        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"
        delta = _receive_json(websocket)
        assert delta["type"] == "conversation.item.input_audio_transcription.delta"
        assert delta["delta"] == "hello "
        completed = _receive_json(websocket)
        assert completed["type"] == (
            "conversation.item.input_audio_transcription.completed"
        )
        assert completed["transcript"] == "hello world"

    assert [frame.kind for frame in input_frames] == ["started", "chunk", "completed"]
    media = input_frames[1].media
    assert isinstance(media, InlineMediaAttachment)
    assert media.data == audio
    assert media.sample_rate == 24_000


def test_fabric_speech_chain_uses_typed_realtime_session_contract() -> None:
    """The Fabric chain surface composes through the hardened realtime bridge."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    _install_waiting_session(api, input_frames, call_id="fabric-speech-chain")

    with TestClient(api.app).websocket_connect(
        "/v1/fabric/chains/speech?stt_model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        created = _receive_json(websocket)
        assert created["type"] == "session.created"
        created_session = _mapping(created["session"])
        created_audio = _mapping(created_session["audio"])
        created_input = _mapping(created_audio["input"])
        assert _mapping(created_input["transcription"])["model"] == ("org/realtime-stt")
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "transcription": {"model": "org/realtime-stt"},
                            "turn_detection": {"type": "server_vad"},
                        }
                    },
                },
            }
        )
        updated = _receive_json(websocket)
        assert updated["type"] == "session.updated"
        session = _mapping(updated["session"])
        audio = _mapping(session["audio"])
        input_config = _mapping(audio["input"])
        assert input_config["turn_detection"] == {
            "type": "server_vad",
            "aggressiveness": 2,
            "minimum_speech_ms": 120,
            "silence_duration_ms": 400,
            "prefix_padding_ms": 200,
            "maximum_utterance_ms": 30_000,
        }


@pytest.mark.parametrize("max_output_tokens", [0, 4097])
def test_realtime_websocket_rejects_invalid_response_token_limit(
    max_output_tokens: int,
) -> None:
    """Automatic response token ceilings stay inside the public contract."""

    api = _build_api()
    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "transcription": {"model": "org/realtime-stt"},
                        }
                    },
                    "response": {
                        "model": "org/chat",
                        "max_output_tokens": max_output_tokens,
                    },
                },
            }
        )
        error = _receive_json(websocket)
        assert error["type"] == "error"
        assert _mapping(error["error"])["code"] == "invalid_event"


def test_realtime_websocket_denies_dns_rebound_origin_matching_host() -> None:
    """An Origin equal to Host is not trust: a rebound page satisfies both."""

    api = _build_api()
    opened = Event()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        opened.set()
        return CapabilityStreamSession(
            open_result=call_failure("unexpected", "provider_error", "unexpected"),
            frames=_empty_frames(),
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app, base_url="http://attacker.example:52415")

    with (
        pytest.raises(WebSocketDisconnect) as disconnect,
        client.websocket_connect(
            "/v1/realtime?model=org%2Frealtime-stt",
            headers={"origin": "http://attacker.example:52415"},
        ),
    ):
        pass

    assert disconnect.value.code == 1008
    assert not opened.is_set()


def test_fabric_speech_chain_denies_cross_origin_browser_connection() -> None:
    """The composition surface enforces the shared browser-origin policy."""

    api = _build_api()
    opened = Event()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        opened.set()
        return CapabilityStreamSession(
            open_result=call_failure("unexpected", "provider_error", "unexpected"),
            frames=_empty_frames(),
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with (
        pytest.raises(WebSocketDisconnect) as disconnect,
        client.websocket_connect(
            "/v1/fabric/chains/speech?stt_model=org%2Frealtime-stt",
            headers={"origin": "https://untrusted.example"},
        ),
    ):
        pass

    assert disconnect.value.code == 1008
    assert not opened.is_set()


def test_realtime_websocket_generates_text_and_streams_tts_audio() -> None:
    """A completed transcript routes through mounted chat and TTS participants."""

    api = _build_api()

    async def open_stt(model: str, sample_rate: int) -> CapabilityStreamSession:
        assert (model, sample_rate) == ("org/realtime-stt", 24_000)
        committed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            if frame.kind == "completed":
                committed.set()

        input_stream = CapabilityStreamInput(
            call_id="conversation-stt",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="conversation-stt",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await committed.wait()
            yield CapabilityStreamFrame(
                call_id="conversation-stt",
                direction="provider_to_caller",
                sequence=1,
                kind="completed",
                payload={"model": model, "text": "hello", "is_partial": False},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="conversation-stt", ok=True, result={"admitted": True}
            ),
            frames=frames(),
            input=input_stream,
        )

    generated_requests: list[tuple[tuple[ConversationMessage, ...], int, bool]] = []

    async def generate_assistant(
        model: str,
        messages: tuple[ConversationMessage, ...],
        max_output_tokens: int,
        enable_thinking: bool,
    ) -> AsyncIterator[str]:
        assert model == "org/chat"
        generated_requests.append((messages, max_output_tokens, enable_thinking))
        yield "Hello "
        yield "back"

    speech_requests: list[tuple[str, str, str | None]] = []

    async def open_speech(
        model: str,
        text: str,
        voice: str | None,
    ) -> CapabilityStreamSession:
        speech_requests.append((model, text, voice))

        async def frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="conversation-tts",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            yield CapabilityStreamFrame(
                call_id="conversation-tts",
                direction="provider_to_caller",
                sequence=1,
                kind="chunk",
                payload={"format": "mp3"},
                media=InlineMediaAttachment(
                    data=b"audio", media_type="audio/mpeg", codec="mp3"
                ),
            )
            yield CapabilityStreamFrame(
                call_id="conversation-tts",
                direction="provider_to_caller",
                sequence=2,
                kind="completed",
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="conversation-tts", ok=True, result={"admitted": True}
            ),
            frames=frames(),
        )

    api._open_realtime_transcription_session = open_stt
    api._generate_realtime_assistant = generate_assistant
    api._open_realtime_speech_session = open_speech

    async def validate_response(config: RealtimeResponseConfig) -> None:
        assert config.model == "org/chat"

    api._validate_realtime_response_config = validate_response
    client = TestClient(api.app)

    with client.websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "transcription": {"model": "org/realtime-stt"},
                        }
                    },
                    "response": {
                        "model": "org/chat",
                        "tts_model": "org/tts",
                        "voice": "coral",
                        "max_output_tokens": 64,
                        "enable_thinking": True,
                    },
                },
            }
        )
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        assert [_receive_json(websocket)["type"] for _ in range(9)] == [
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed",
            "response.created",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.audio.delta",
            "response.audio.done",
            "response.done",
        ]

    assert generated_requests == [((("user", "hello"),), 64, True)]
    assert speech_requests == [("org/tts", "Hello back", "coral")]


def test_realtime_websocket_cancels_active_assistant_response() -> None:
    """Explicit cancellation terminates generation and emits one terminal event."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    _install_waiting_session(api, input_frames, call_id="cancel-response-stt")

    async def generate_assistant(
        model: str,
        messages: tuple[ConversationMessage, ...],
        max_output_tokens: int,
        enable_thinking: bool,
    ) -> AsyncIterator[str]:
        del model, messages, max_output_tokens, enable_thinking
        await anyio.sleep_forever()
        yield "unreachable"

    api._generate_realtime_assistant = generate_assistant

    async def validate_response(config: RealtimeResponseConfig) -> None:
        assert config.model == "org/chat"

    api._validate_realtime_response_config = validate_response

    async def completed_stt(model: str, sample_rate: int) -> CapabilityStreamSession:
        del sample_rate
        committed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            if frame.kind == "completed":
                committed.set()

        input_stream = CapabilityStreamInput(
            call_id="cancel-response-stt",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="cancel-response-stt",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await committed.wait()
            yield CapabilityStreamFrame(
                call_id="cancel-response-stt",
                direction="provider_to_caller",
                sequence=1,
                kind="completed",
                payload={"model": model, "text": "stop", "is_partial": False},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="cancel-response-stt", ok=True, result={"admitted": True}
            ),
            frames=frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = completed_stt
    client = TestClient(api.app)
    with client.websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "transcription": {"model": "org/realtime-stt"},
                        }
                    },
                    "response": {"model": "org/chat"},
                },
            }
        )
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        for expected in (
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed",
            "response.created",
        ):
            assert _receive_json(websocket)["type"] == expected
        websocket.send_json({"type": "response.cancel"})
        done = _receive_json(websocket)
        assert done["type"] == "response.done"
        assert _mapping(done["response"])["status"] == "cancelled"


def test_realtime_websocket_barge_in_cancels_pending_assistant_response() -> None:
    """Immediate next-turn audio cancels a response before its task can run."""

    api = _build_api()
    _install_completed_session(api, transcript="first", call_id="pending-response-stt")

    async def generate_assistant(
        model: str,
        messages: tuple[ConversationMessage, ...],
        max_output_tokens: int,
        enable_thinking: bool,
    ) -> AsyncIterator[str]:
        del model, messages, max_output_tokens, enable_thinking
        await anyio.sleep_forever()
        yield "unreachable"

    async def validate_response(config: RealtimeResponseConfig) -> None:
        del config

    api._generate_realtime_assistant = generate_assistant
    api._validate_realtime_response_config = validate_response

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {"transcription": {"model": "org/realtime-stt"}}
                    },
                    "response": {"model": "org/chat"},
                },
            }
        )
        assert _receive_json(websocket)["type"] == "session.updated"
        encoded_audio = base64.b64encode(b"\x01\x00").decode("ascii")
        websocket.send_json(
            {"type": "input_audio_buffer.append", "audio": encoded_audio}
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"
        assert _receive_json(websocket)["type"] == (
            "conversation.item.input_audio_transcription.completed"
        )
        websocket.send_json(
            {"type": "input_audio_buffer.append", "audio": encoded_audio}
        )
        assert _receive_json(websocket)["type"] == "response.created"
        done = _receive_json(websocket)
        assert done["type"] == "response.done"
        assert _mapping(done["response"])["status"] == "cancelled"


def test_realtime_websocket_reports_assistant_text_limit_as_failed() -> None:
    """A server-enforced response limit is distinct from user cancellation."""

    api = _build_api()
    _install_completed_session(api, transcript="overflow", call_id="overflow-stt")
    generation_closed = Event()

    async def generate_assistant(
        model: str,
        messages: tuple[ConversationMessage, ...],
        max_output_tokens: int,
        enable_thinking: bool,
    ) -> AsyncIterator[str]:
        del model, messages, max_output_tokens, enable_thinking
        try:
            yield "x" * (_MAX_TRANSCRIPT_TEXT_BYTES + 1)
            await anyio.sleep_forever()
        finally:
            generation_closed.set()

    async def validate_response(config: RealtimeResponseConfig) -> None:
        del config

    api._generate_realtime_assistant = generate_assistant
    api._validate_realtime_response_config = validate_response

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {"transcription": {"model": "org/realtime-stt"}}
                    },
                    "response": {"model": "org/chat"},
                },
            }
        )
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        for expected in (
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed",
            "response.created",
        ):
            assert _receive_json(websocket)["type"] == expected
        error = _receive_json(websocket)
        assert error["type"] == "error"
        assert _mapping(error["error"])["code"] == "response_error"
        done = _receive_json(websocket)
        assert done["type"] == "response.done"
        assert _mapping(done["response"])["status"] == "failed"

    assert generation_closed.is_set()


def test_realtime_websocket_cancels_tts_provider_on_response_abort() -> None:
    """Response cancellation explicitly stops an active Fabric TTS provider."""

    api = _build_api()
    _install_completed_session(api, transcript="speak", call_id="cancel-tts-stt")
    provider_cancelled = Event()

    async def generate_assistant(
        model: str,
        messages: tuple[ConversationMessage, ...],
        max_output_tokens: int,
        enable_thinking: bool,
    ) -> AsyncIterator[str]:
        del model, messages, max_output_tokens, enable_thinking
        yield "hello"

    async def open_speech(
        model: str,
        text: str,
        voice: str | None,
    ) -> CapabilityStreamSession:
        del model, text, voice

        async def frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="cancel-tts",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            yield CapabilityStreamFrame(
                call_id="cancel-tts",
                direction="provider_to_caller",
                sequence=1,
                kind="chunk",
                payload={"format": "mp3"},
                media=InlineMediaAttachment(
                    data=b"audio", media_type="audio/mpeg", codec="mp3"
                ),
            )
            await anyio.sleep_forever()

        async def cancel_output() -> None:
            with anyio.CancelScope(shield=True):
                await anyio.sleep(0.001)
                provider_cancelled.set()
                raise RuntimeError("provider cancellation transport failed")

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="cancel-tts", ok=True, result={"admitted": True}
            ),
            frames=frames(),
            cancel_output=cancel_output,
        )

    async def validate_response(config: RealtimeResponseConfig) -> None:
        del config

    api._generate_realtime_assistant = generate_assistant
    api._open_realtime_speech_session = open_speech
    api._validate_realtime_response_config = validate_response

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {"transcription": {"model": "org/realtime-stt"}}
                    },
                    "response": {"model": "org/chat", "tts_model": "org/tts"},
                },
            }
        )
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        seen: list[str] = []
        while "response.audio.delta" not in seen:
            seen.append(cast(str, _receive_json(websocket)["type"]))
        websocket.send_json({"type": "response.cancel"})
        done = _receive_json(websocket)
        assert done["type"] == "response.done"
        assert _mapping(done["response"])["status"] == "cancelled"

    assert provider_cancelled.is_set()


def test_realtime_websocket_preserves_response_validation_detail() -> None:
    """Participant admission failures retain an actionable HTTP detail."""

    api = _build_api()

    async def generate_assistant(
        model: str,
        messages: tuple[ConversationMessage, ...],
        max_output_tokens: int,
        enable_thinking: bool,
    ) -> AsyncIterator[str]:
        del model, messages, max_output_tokens, enable_thinking
        yield "unused"

    async def validate_response(config: RealtimeResponseConfig) -> None:
        raise HTTPException(
            status_code=404,
            detail=f"No instance found for model {config.model}",
        )

    api._generate_realtime_assistant = generate_assistant
    api._validate_realtime_response_config = validate_response

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "event_id": "response-validation",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {"transcription": {"model": "org/realtime-stt"}}
                    },
                    "response": {"model": "org/missing-chat"},
                },
            }
        )
        error = _receive_json(websocket)
        assert error["type"] == "error"
        detail = _mapping(error["error"])
        assert detail["code"] == "unsupported_session_update"
        assert detail["message"] == "No instance found for model org/missing-chat"
        assert detail["event_id"] == "response-validation"


def test_realtime_websocket_locks_response_config_after_audio() -> None:
    """A raced response update cannot be acknowledged without taking effect."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    _install_waiting_session(api, input_frames, call_id="locked-response-config")

    async def generate_assistant(
        model: str,
        messages: tuple[ConversationMessage, ...],
        max_output_tokens: int,
        enable_thinking: bool,
    ) -> AsyncIterator[str]:
        del model, messages, max_output_tokens, enable_thinking
        yield "unused"

    async def validate_response(config: RealtimeResponseConfig) -> None:
        del config

    api._generate_realtime_assistant = generate_assistant
    api._validate_realtime_response_config = validate_response
    client = TestClient(api.app)
    with client.websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt",
        headers={"origin": "http://testserver"},
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"

        def update(model: str) -> dict[str, object]:
            return {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "transcription": {"model": "org/realtime-stt"},
                        }
                    },
                    "response": {"model": model},
                },
            }

        websocket.send_json(update("org/chat-a"))
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        websocket.send_json(update("org/chat-b"))
        error = _receive_json(websocket)
        assert error["type"] == "error"
        assert _mapping(error["error"])["code"] == "response_config_locked"


def test_realtime_websocket_server_vad_auto_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typed server VAD emits boundaries and preserves the transcript lifecycle."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    release_output = Event()

    class DeterministicDetector:
        frame_bytes = 640

        def __init__(self, config: object) -> None:
            del config
            self.frames = 0

        def process(self, frame: bytes) -> tuple[VadTurnEvent, ...]:
            assert len(frame) == self.frame_bytes
            self.frames += 1
            if self.frames == 1:
                return (VadTurnEvent("speech_started", 0, "minimum_speech"),)
            if self.frames == 3:
                return (VadTurnEvent("speech_stopped", 40, "silence"),)
            return ()

    monkeypatch.setattr(realtime_api, "VoiceActivityDetector", DeterministicDetector)

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        completed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            input_frames.append(frame)
            if frame.kind == "completed":
                completed.set()

        input_stream = CapabilityStreamInput(
            call_id="vad-ws-call",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="vad-ws-call",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await completed.wait()
            while not release_output.is_set():
                await anyio.sleep(0.001)
            yield CapabilityStreamFrame(
                call_id="vad-ws-call",
                direction="provider_to_caller",
                sequence=1,
                kind="completed",
                payload={
                    "model": "org/realtime-stt",
                    "text": "hello",
                    "is_partial": False,
                },
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(call_id="vad-ws-call", ok=True, result={}),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    audio = _pcm16_bytes([1000] * 2400)
    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        vad_session = {
            "type": "transcription",
            "audio": {
                "input": {
                    "transcription": {"model": "org/realtime-stt"},
                    "turn_detection": {"type": "server_vad"},
                },
            },
        }
        websocket.send_json({"type": "session.update", "session": vad_session})
        updated = _receive_json(websocket)
        assert updated["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio).decode("ascii"),
            }
        )
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "event_id": "already-queued-after-vad-boundary",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        websocket.send_json(
            {
                "type": "input_audio_buffer.commit",
                "event_id": "already-queued-commit-after-vad-boundary",
            }
        )
        assert _receive_json(websocket)["type"] == "input_audio_buffer.speech_started"
        assert _receive_json(websocket)["type"] == "input_audio_buffer.speech_stopped"
        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"
        overlap = _receive_json(websocket)
        assert overlap["type"] == "error"
        assert _mapping(overlap["error"])["code"] == "turn_in_progress"
        release_output.set()
        completed = _receive_json(websocket)
        assert (
            completed["type"] == "conversation.item.input_audio_transcription.completed"
        )
        assert completed["transcript"] == "hello"
        websocket.send_json(
            {
                "type": "input_audio_buffer.commit",
                "event_id": "duplicate-after-vad-completion",
            }
        )
        websocket.send_json({"type": "session.update", "session": vad_session})
        assert _receive_json(websocket)["type"] == "session.updated"

    assert [frame.kind for frame in input_frames] == [
        "started",
        "chunk",
        "chunk",
        "chunk",
        "completed",
    ]
    assert sum(frame.kind == "completed" for frame in input_frames) == 1
    forwarded_media = [
        cast(InlineMediaAttachment, frame.media).data
        for frame in input_frames
        if frame.kind == "chunk"
    ]
    assert len(b"".join(forwarded_media)) < len(audio)


def test_realtime_websocket_manual_commit_finishes_locked_vad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manual commit closes active VAD without allowing mid-turn reconfiguration."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []

    class ManualCommitDetector:
        frame_bytes = 640

        def __init__(self, config: object) -> None:
            del config
            self.active = False

        def process(self, frame: bytes) -> tuple[VadTurnEvent, ...]:
            assert len(frame) == self.frame_bytes
            self.active = True
            return (VadTurnEvent("speech_started", 0, "minimum_speech"),)

        def finish(self) -> tuple[VadTurnEvent, ...]:
            if not self.active:
                return ()
            self.active = False
            return (VadTurnEvent("speech_stopped", 20, "input_completed"),)

    monkeypatch.setattr(realtime_api, "VoiceActivityDetector", ManualCommitDetector)
    _install_waiting_session(api, input_frames, call_id="manual-vad")
    audio = _pcm16_bytes([1000] * 480)

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        vad_session = {
            "type": "transcription",
            "audio": {
                "input": {
                    "transcription": {"model": "org/realtime-stt"},
                    "turn_detection": {"type": "server_vad"},
                }
            },
        }
        websocket.send_json({"type": "session.update", "session": vad_session})
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio).decode("ascii"),
            }
        )
        assert _receive_json(websocket)["type"] == "input_audio_buffer.speech_started"

        websocket.send_json({"type": "session.update", "session": vad_session})
        assert _receive_json(websocket)["type"] == "session.updated"
        no_vad_session = {
            **vad_session,
            "audio": {
                "input": {
                    "transcription": {"model": "org/realtime-stt"},
                    "turn_detection": None,
                }
            },
        }
        websocket.send_json({"type": "session.update", "session": no_vad_session})
        locked = _receive_json(websocket)
        assert locked["type"] == "error"
        assert _mapping(locked["error"])["code"] == "turn_detection_locked"

        websocket.send_json({"type": "input_audio_buffer.commit"})
        stopped = _receive_json(websocket)
        assert stopped["type"] == "input_audio_buffer.speech_stopped"
        assert stopped["audio_end_ms"] == 20
        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"

    assert [frame.kind for frame in input_frames] == ["started", "chunk", "completed"]


def test_realtime_websocket_rotates_provider_calls_across_turns() -> None:
    """One socket should serialize distinct bounded provider calls per utterance."""

    api = _build_api()
    turns: list[list[CapabilityStreamFrame]] = []

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        assert model == "org/realtime-stt"
        assert sample_rate == 24_000
        turn_number = len(turns) + 1
        input_frames: list[CapabilityStreamFrame] = []
        turns.append(input_frames)
        completed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            input_frames.append(frame)
            if frame.kind == "completed":
                completed.set()

        input_stream = CapabilityStreamInput(
            call_id=f"turn-{turn_number}",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id=f"turn-{turn_number}",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await completed.wait()
            yield CapabilityStreamFrame(
                call_id=f"turn-{turn_number}",
                direction="provider_to_caller",
                sequence=1,
                kind="completed",
                payload={"text": f"turn {turn_number}"},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id=f"turn-{turn_number}",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    encoded_audio = base64.b64encode(b"\x01\x00\x02\x00").decode("ascii")

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        item_ids: list[str] = []
        previous_item_ids: list[object] = []
        for turn_number in (1, 2):
            websocket.send_json(
                {"type": "input_audio_buffer.append", "audio": encoded_audio}
            )
            websocket.send_json({"type": "input_audio_buffer.commit"})
            committed = _receive_json(websocket)
            assert committed["type"] == "input_audio_buffer.committed"
            item_ids.append(cast(str, committed["item_id"]))
            previous_item_ids.append(committed["previous_item_id"])
            completed = _receive_json(websocket)
            assert completed["type"] == (
                "conversation.item.input_audio_transcription.completed"
            )
            assert completed["item_id"] == item_ids[-1]
            assert completed["transcript"] == f"turn {turn_number}"

    assert item_ids[0] != item_ids[1]
    assert previous_item_ids == [None, item_ids[0]]
    assert len(turns) == 2
    assert [[frame.kind for frame in turn] for turn in turns] == [
        ["started", "chunk", "completed"],
        ["started", "chunk", "completed"],
    ]


def test_realtime_websocket_rejects_invalid_next_turn_session() -> None:
    """A successful reopen without input is an invalid provider result."""

    api = _build_api()
    open_count = 0

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        nonlocal open_count
        del model, sample_rate
        open_count += 1
        if open_count == 2:
            return CapabilityStreamSession(
                open_result=CapabilityResult(
                    call_id="invalid-next-turn",
                    ok=True,
                    result={"admitted": True},
                ),
                frames=_empty_frames(),
            )
        completed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            if frame.kind == "completed":
                completed.set()

        input_stream = CapabilityStreamInput(
            call_id="first-turn",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="first-turn",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await completed.wait()
            yield CapabilityStreamFrame(
                call_id="first-turn",
                direction="provider_to_caller",
                sequence=1,
                kind="completed",
                payload={"text": "first"},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="first-turn",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    encoded_audio = base64.b64encode(b"\x01\x00").decode("ascii")
    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {"type": "input_audio_buffer.append", "audio": encoded_audio}
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"
        assert _receive_json(websocket)["type"] == (
            "conversation.item.input_audio_transcription.completed"
        )
        websocket.send_json(
            {"type": "input_audio_buffer.append", "audio": encoded_audio}
        )
        error = _receive_json(websocket)
        assert error["type"] == "error"
        assert _mapping(error["error"])["code"] == "invalid_result"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            _receive_json(websocket)
        assert disconnect.value.code == 1011


def test_realtime_websocket_rejects_overlapping_turn_audio() -> None:
    """A committed turn must release its provider before another turn starts."""

    api = _build_api()
    release_output = Event()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        completed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            if frame.kind == "completed":
                completed.set()

        input_stream = CapabilityStreamInput(
            call_id="overlap-turn",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="overlap-turn",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await completed.wait()
            while not release_output.is_set():
                await anyio.sleep(0.001)
            yield CapabilityStreamFrame(
                call_id="overlap-turn",
                direction="provider_to_caller",
                sequence=1,
                kind="completed",
                payload={"text": "first"},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="overlap-turn",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    encoded_audio = base64.b64encode(b"\x01\x00").decode("ascii")
    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {"type": "input_audio_buffer.append", "audio": encoded_audio}
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"
        websocket.send_json(
            {"type": "input_audio_buffer.append", "audio": encoded_audio}
        )
        error = _receive_json(websocket)
        assert error["type"] == "error"
        assert _mapping(error["error"])["code"] == "turn_in_progress"
        release_output.set()
        assert _receive_json(websocket)["type"] == (
            "conversation.item.input_audio_transcription.completed"
        )


def test_realtime_websocket_vad_buffers_partial_source_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VAD forwards exact source frames and flushes a final partial on commit."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []

    class NoBoundaryDetector:
        frame_bytes = 640

        def __init__(self, config: object) -> None:
            del config

        def process(self, frame: bytes) -> tuple[VadTurnEvent, ...]:
            assert len(frame) == self.frame_bytes
            return ()

        def finish(self) -> tuple[VadTurnEvent, ...]:
            return ()

    monkeypatch.setattr(realtime_api, "VoiceActivityDetector", NoBoundaryDetector)
    _install_waiting_session(api, input_frames, call_id="partial-vad-source")
    first = _pcm16_bytes([1000] * 240)
    second = _pcm16_bytes([1000] * 360)

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        vad_session = {
            "type": "transcription",
            "audio": {
                "input": {
                    "transcription": {"model": "org/realtime-stt"},
                    "turn_detection": {"type": "server_vad"},
                },
            },
        }
        websocket.send_json({"type": "session.update", "session": vad_session})
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(first).decode("ascii"),
            }
        )
        websocket.send_json({"type": "session.update", "session": vad_session})
        assert _receive_json(websocket)["type"] == "session.updated"
        assert [frame.kind for frame in input_frames] == ["started"]
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(second).decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"

    chunks = [
        cast(InlineMediaAttachment, frame.media).data
        for frame in input_frames
        if frame.kind == "chunk"
    ]
    combined = first + second
    assert chunks == [combined[:960], combined[960:]]


def test_realtime_websocket_manual_flush_does_not_double_commit_vad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial frame that ends a VAD turn is committed exactly once."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []

    class FlushBoundaryDetector:
        frame_bytes = 320

        def __init__(self, config: object) -> None:
            del config

        def process(self, frame: bytes) -> tuple[VadTurnEvent, ...]:
            assert len(frame) == self.frame_bytes
            return (VadTurnEvent("speech_stopped", 10, "silence"),)

        def finish(self) -> tuple[VadTurnEvent, ...]:
            return ()

    monkeypatch.setattr(realtime_api, "VoiceActivityDetector", FlushBoundaryDetector)
    _install_waiting_session(api, input_frames, call_id="flush-vad-boundary")
    audio = _pcm16_bytes([1000] * 240)

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "transcription": {"model": "org/realtime-stt"},
                            "turn_detection": {"type": "server_vad"},
                        }
                    },
                },
            }
        )
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio).decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        assert _receive_json(websocket)["type"] == "input_audio_buffer.speech_stopped"
        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"

    assert [frame.kind for frame in input_frames] == [
        "started",
        "chunk",
        "completed",
    ]


def test_realtime_websocket_manual_flush_stops_after_vad_commit_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed VAD auto-commit closes without continuing the manual commit path."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []

    class FlushBoundaryDetector:
        frame_bytes = 320

        def __init__(self, config: object) -> None:
            del config

        def process(self, frame: bytes) -> tuple[VadTurnEvent, ...]:
            assert len(frame) == self.frame_bytes
            return (VadTurnEvent("speech_stopped", 10, "silence"),)

        def finish(self) -> tuple[VadTurnEvent, ...]:
            return ()

    monkeypatch.setattr(realtime_api, "VoiceActivityDetector", FlushBoundaryDetector)
    _install_waiting_session(
        api,
        input_frames,
        call_id="flush-vad-commit-failure",
        fail_on_complete=True,
    )
    audio = _pcm16_bytes([1000] * 240)

    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "transcription": {"model": "org/realtime-stt"},
                            "turn_detection": {"type": "server_vad"},
                        }
                    },
                },
            }
        )
        assert _receive_json(websocket)["type"] == "session.updated"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio).decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit", "event_id": "commit"})
        assert _receive_json(websocket)["type"] == "input_audio_buffer.speech_stopped"
        error = _receive_json(websocket)
        assert error["type"] == "error"
        assert _mapping(error["error"])["code"] == "input_transport_error"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            _receive_json(websocket)
        assert exc_info.value.code == 1011

    assert [frame.kind for frame in input_frames] == [
        "started",
        "chunk",
        "completed",
        "cancelled",
    ]


def test_realtime_websocket_rejects_invalid_audio_without_forwarding() -> None:
    """Malformed base64 terminates only the socket and never reaches the provider."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    provider_opened = False

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        nonlocal provider_opened
        provider_opened = True
        del model, sample_rate
        raise AssertionError("invalid audio must not open a provider session")

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {"type": "input_audio_buffer.append", "event_id": "bad", "audio": "%%%"}
        )
        error = _receive_json(websocket)
        assert error["type"] == "error"
        error_detail = _mapping(error["error"])
        assert error_detail["code"] == "invalid_audio"
        assert error_detail["event_id"] == "bad"
        try:
            _receive_json(websocket)
        except WebSocketDisconnect as exc:
            assert exc.code == 1008

    assert not provider_opened
    assert input_frames == []


def test_realtime_websocket_rejects_binary_compatibility_events() -> None:
    """The OpenAI-compatible edge requires JSON text frames."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    _install_waiting_session(api, input_frames, call_id="binary-event")
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_bytes(b"\x00\x01")
        error = _receive_json(websocket)
        assert _mapping(error["error"])["code"] == "unsupported_frame"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            _receive_json(websocket)
        assert disconnect.value.code == 1003

    assert input_frames == []


def test_realtime_websocket_rejects_invalid_vad_configuration() -> None:
    """Out-of-contract server VAD settings fail before audio forwarding."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    _install_waiting_session(api, input_frames, call_id="vad-update")
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "transcription_session.update",
                "session": {
                    "input_audio_format": "pcm16",
                    "input_audio_transcription": {"model": "org/realtime-stt"},
                    "turn_detection": {"type": "server_vad", "aggressiveness": 5},
                },
            }
        )
        error = _receive_json(websocket)
        assert _mapping(error["error"])["code"] == "invalid_event"

    assert input_frames == []


def test_realtime_websocket_denies_cross_origin_browser_connection() -> None:
    """Browser sockets cannot cross origins even though SDK clients omit Origin."""

    api = _build_api()
    opened = Event()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        opened.set()
        return CapabilityStreamSession(
            open_result=call_failure("unexpected", "provider_error", "unexpected"),
            frames=_empty_frames(),
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with (
        pytest.raises(WebSocketDisconnect) as disconnect,
        client.websocket_connect(
            "/v1/realtime?model=org%2Frealtime-stt",
            headers={"origin": "https://untrusted.example"},
        ),
    ):
        pass

    assert disconnect.value.code == 1008
    assert not opened.is_set()


def test_realtime_websocket_defers_provider_until_first_audio() -> None:
    """An idle connected client must not reserve mounted STT capacity."""

    api = _build_api()
    opened = Event()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        opened.set()
        return CapabilityStreamSession(
            open_result=call_failure("unexpected", "provider_error", "unexpected"),
            frames=_empty_frames(),
        )

    api._open_realtime_transcription_session = open_session
    with TestClient(api.app).websocket_connect(
        "/v1/realtime?model=org%2Frealtime-stt"
    ) as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        assert not opened.is_set()

    assert not opened.is_set()


def test_realtime_websocket_surfaces_provider_admission_failure() -> None:
    """A typed provider rejection becomes an error event and retryable close."""

    api = _build_api()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        return CapabilityStreamSession(
            open_result=call_failure("rejected", "overloaded", "all runners busy"),
            frames=_empty_frames(),
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        error = _receive_json(websocket)
        assert error["type"] == "error"
        assert _mapping(error["error"])["code"] == "overloaded"
        try:
            _receive_json(websocket)
        except WebSocketDisconnect as exc:
            assert exc.code == 1013


def test_realtime_websocket_surfaces_unexpected_provider_open_failure() -> None:
    """An opener exception becomes a typed error and internal-error close."""

    api = _build_api()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        raise OSError("simulated provider transport failure")

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        error = _receive_json(websocket)
        assert error["type"] == "error"
        assert _mapping(error["error"])["code"] == "provider_open_error"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            _receive_json(websocket)
        assert disconnect.value.code == 1011


def test_realtime_websocket_surfaces_provider_failure_before_commit() -> None:
    """Runner loss is reported immediately even while client input remains open."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate

        async def send_input(frame: CapabilityStreamFrame) -> None:
            input_frames.append(frame)

        input_stream = CapabilityStreamInput(
            call_id="provider-failed",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="provider-failed",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            yield CapabilityStreamFrame(
                call_id="provider-failed",
                direction="provider_to_caller",
                sequence=1,
                kind="failed",
                error=CapabilityStreamError(
                    code="transport_error",
                    message="serving runner disconnected",
                ),
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="provider-failed",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        failed = _receive_json(websocket)
        assert failed["type"] == "conversation.item.input_audio_transcription.failed"
        assert _mapping(failed["error"])["code"] == "transport_error"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            _receive_json(websocket)
        assert disconnect.value.code == 1011

    assert [frame.kind for frame in input_frames] == ["started", "chunk", "cancelled"]


def test_realtime_websocket_surfaces_unexpected_provider_output_failure() -> None:
    """An iterator exception becomes a typed terminal failure and close."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate

        async def send_input(frame: CapabilityStreamFrame) -> None:
            input_frames.append(frame)

        input_stream = CapabilityStreamInput(
            call_id="output-exception",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="output-exception",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            raise OSError("simulated provider iterator failure")

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="output-exception",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        failed = _receive_json(websocket)
        assert failed["type"] == "conversation.item.input_audio_transcription.failed"
        assert _mapping(failed["error"])["code"] == "provider_output_error"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            _receive_json(websocket)
        assert disconnect.value.code == 1011

    assert [frame.kind for frame in input_frames] == ["started", "chunk", "cancelled"]


def test_realtime_websocket_rejects_oversized_final_transcript() -> None:
    """A final transcript cannot exceed the bounded server-event payload."""

    api = _build_api()
    input_completed = Event()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate

        async def send_input(frame: CapabilityStreamFrame) -> None:
            if frame.kind == "completed":
                input_completed.set()

        input_stream = CapabilityStreamInput(
            call_id="oversized-output",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="oversized-output",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            while not input_completed.is_set():
                await anyio.sleep(0.001)
            yield CapabilityStreamFrame(
                call_id="oversized-output",
                direction="provider_to_caller",
                sequence=1,
                kind="completed",
                payload={"text": "x" * (_MAX_TRANSCRIPT_TEXT_BYTES + 1)},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="oversized-output",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})
        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"
        failed = _receive_json(websocket)
        assert failed["type"] == "conversation.item.input_audio_transcription.failed"
        assert _mapping(failed["error"])["code"] == "provider_output_too_large"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            _receive_json(websocket)
        assert disconnect.value.code == 1011


def test_realtime_websocket_drains_partial_output_before_commit() -> None:
    """Pre-commit transcript output stays bounded without blocking Fabric drain."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    partials_drained = Event()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate
        input_completed = anyio.Event()

        async def send_input(frame: CapabilityStreamFrame) -> None:
            input_frames.append(frame)
            if frame.kind == "completed":
                input_completed.set()

        input_stream = CapabilityStreamInput(
            call_id="precommit-partials",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="precommit-partials",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            for sequence in range(1, 301):
                yield CapabilityStreamFrame(
                    call_id="precommit-partials",
                    direction="provider_to_caller",
                    sequence=sequence,
                    kind="chunk",
                    payload={"model": "org/realtime-stt", "text": "x"},
                )
            partials_drained.set()
            await input_completed.wait()
            yield CapabilityStreamFrame(
                call_id="precommit-partials",
                direction="provider_to_caller",
                sequence=301,
                kind="completed",
                payload={"model": "org/realtime-stt", "text": "x" * 300},
            )

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="precommit-partials",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        assert partials_drained.wait(timeout=1.0)
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit"})

        assert _receive_json(websocket)["type"] == "input_audio_buffer.committed"
        for _ in range(300):
            delta = _receive_json(websocket)
            assert delta["type"] == (
                "conversation.item.input_audio_transcription.delta"
            )
            assert delta["delta"] == "x"
        completed = _receive_json(websocket)
        assert completed["type"] == (
            "conversation.item.input_audio_transcription.completed"
        )
        assert completed["transcript"] == "x" * 300

    assert [frame.kind for frame in input_frames] == [
        "started",
        "chunk",
        "chunk",
        "completed",
    ]


def test_realtime_websocket_surfaces_provider_input_transport_failure() -> None:
    """A failed Fabric input send becomes a typed socket error, not an ASGI escape."""

    api = _build_api()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate

        async def send_input(frame: CapabilityStreamFrame) -> None:
            if frame.kind == "chunk":
                raise anyio.ClosedResourceError

        input_stream = CapabilityStreamInput(
            call_id="input-failed",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            yield CapabilityStreamFrame(
                call_id="input-failed",
                direction="provider_to_caller",
                sequence=0,
                kind="started",
            )
            await anyio.sleep_forever()

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="input-failed",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "event_id": "audio-1",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )
        error = _receive_json(websocket)
        error_detail = _mapping(error["error"])
        assert error_detail["code"] == "input_transport_error"
        assert error_detail["event_id"] == "audio-1"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            _receive_json(websocket)
        assert disconnect.value.code == 1011


def test_realtime_websocket_disconnect_cancels_provider_input() -> None:
    """Closing the browser socket promptly cancels the provider direction."""

    api = _build_api()
    input_frames: list[CapabilityStreamFrame] = []
    output_cancelled = Event()

    async def open_session(model: str, sample_rate: int) -> CapabilityStreamSession:
        del model, sample_rate

        async def send_input(frame: CapabilityStreamFrame) -> None:
            input_frames.append(frame)

        input_stream = CapabilityStreamInput(
            call_id="disconnect",
            deadline_at=anyio.current_time() + 10.0,
            send_frame=send_input,
        )
        await input_stream.start()

        async def output_frames() -> AsyncIterator[CapabilityStreamFrame]:
            try:
                yield CapabilityStreamFrame(
                    call_id="disconnect",
                    direction="provider_to_caller",
                    sequence=0,
                    kind="started",
                )
                await anyio.sleep_forever()
            finally:
                output_cancelled.set()

        return CapabilityStreamSession(
            open_result=CapabilityResult(
                call_id="disconnect",
                ok=True,
                result={"admitted": True},
            ),
            frames=output_frames(),
            input=input_stream,
        )

    api._open_realtime_transcription_session = open_session
    client = TestClient(api.app)

    with client.websocket_connect("/v1/realtime?model=org%2Frealtime-stt") as websocket:
        assert _receive_json(websocket)["type"] == "session.created"
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x01\x00").decode("ascii"),
            }
        )

    assert output_cancelled.is_set()
    assert [frame.kind for frame in input_frames] == ["started", "chunk", "cancelled"]
