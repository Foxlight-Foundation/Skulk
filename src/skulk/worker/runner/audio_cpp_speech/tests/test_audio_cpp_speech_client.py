"""The speech client speaks the audio.cpp server's routes over real HTTP."""

import base64
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar, cast

import numpy as np
import pytest

from skulk.worker.runner.audio_cpp_speech.client import (
    STREAM_FLUSH_SILENCE_SECONDS,
    AudioCppSpeechClient,
    SpeechServerError,
)
from skulk.worker.runner.audio_cpp_speech.codec import pcm16_to_wav, wav_to_pcm16
from skulk.worker.runner.audio_cpp_speech.server import (
    PRIMARY_MODEL_ID,
    STREAMING_MODEL_ID,
)

_PCM = (np.arange(480, dtype="<i2") * 10).tobytes()


class _Handler(BaseHTTPRequestHandler):
    """A stand-in audio.cpp server: the documented routes, canned results."""

    protocol_version = "HTTP/1.1"
    live_received: ClassVar[list[bytes]] = []
    fail_stream: ClassVar[bool] = False
    cut_stream: ClassVar[bool] = False

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep test output quiet."""

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", "0")))

    def _json(self, status: int, payload: object) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _events(self, events: list[object]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for event in events:
            line = event if isinstance(event, str) else json.dumps(event)
            self.wfile.write(f"data: {line}\n\n".encode())
            self.wfile.flush()
        self.close_connection = True

    def do_POST(self) -> None:  # noqa: N802 - http.server's method name
        """Answer one request the way the documented server does."""
        route = self.path.split("?", 1)[0]
        if route == "/v1/audio/transcriptions/live":
            self._live()
            return
        body = self._body()
        if route == "/v1/audio/speech":
            request = cast("dict[str, object]", json.loads(body))
            if request.get("input") == "refuse":
                self._json(400, {"error": {"message": "unknown option frobnicate"}})
            elif request.get("stream_format") == "sse":
                assert request["response_format"] == "pcm"
                events: list[object] = [
                    {
                        "type": "speech.audio.delta",
                        "audio": base64.b64encode(_PCM[:400]).decode(),
                    },
                ]
                if type(self).fail_stream:
                    events.append({"type": "error", "error": {"message": "out of memory"}})
                elif not type(self).cut_stream:
                    events += [
                        {
                            "type": "speech.audio.delta",
                            "audio": base64.b64encode(_PCM[400:]).decode(),
                        },
                        {"type": "speech.audio.done", "timing": {"ttft_ms": 80}},
                        "[DONE]",
                    ]
                self._events(events)
            else:
                wav = pcm16_to_wav(_PCM, 24000)
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.end_headers()
                self.wfile.write(wav)
        elif route in ("/v1/audio/transcriptions", "/v1/audio/transcriptions/details"):
            assert b'name="file"; filename="audio.wav"' in body
            assert f'name="model"\r\n\r\n{PRIMARY_MODEL_ID}'.encode() in body or (
                f'name="model"\r\n\r\n{STREAMING_MODEL_ID}'.encode() in body
            )
            if b'name="stream"\r\n\r\ntrue' in body:
                self._events(
                    [
                        {"type": "transcript.text.delta", "delta": "hello "},
                        {"type": "transcript.text.delta", "delta": "world"},
                        {"type": "transcript.text.done", "text": "hello world"},
                        "[DONE]",
                    ]
                )
            elif route.endswith("/details"):
                self._json(
                    200,
                    {
                        "text": "hello world",
                        "language": "en",
                        "words": [
                            {"word": "hello", "start_sample": 0, "end_sample": 8000},
                            {"word": "world", "start_sample": 8000, "end_sample": 16000},
                        ],
                        "sample_rate": 16000,
                    },
                )
            else:
                language = b'name="language"\r\n\r\nen' in body
                self._json(200, {"text": " hello world ", "language_sent": language})
        else:
            self._json(404, {"error": "no such route"})

    def _live(self) -> None:
        """Read audio chunk by chunk and answer each chunk before the next."""
        assert self.headers.get("Transfer-Encoding") == "chunked"
        assert f"model={STREAMING_MODEL_ID}" in self.path
        assert "sample_rate=16000" in self.path
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(event: object) -> None:
            data = f"data: {json.dumps(event)}\n\n".encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        count = 0
        while True:
            size = int(self.rfile.readline().strip() or b"0", 16)
            if size == 0:
                self.rfile.readline()
                break
            type(self).live_received.append(self.rfile.read(size))
            self.rfile.readline()
            count += 1
            emit({"type": "transcript.text.delta", "delta": f"w{count} "})
        emit({"type": "transcript.text.done", "text": "done"})
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.close_connection = True


class _QuietServer(ThreadingHTTPServer):
    """A client that drops its connection on purpose is not worth a traceback."""

    def handle_error(self, request: object, client_address: object) -> None:
        """Ignore the reset a deliberately aborted session causes."""


@pytest.fixture
def client() -> Iterator[AudioCppSpeechClient]:
    """Serve the stand-in on a loopback port for one test."""
    _Handler.live_received = []
    _Handler.fail_stream = False
    _Handler.cut_stream = False
    server = _QuietServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = cast("tuple[str, int]", server.server_address)[1]
    try:
        yield AudioCppSpeechClient(f"http://127.0.0.1:{port}", port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_complete_synthesis_returns_the_wav_as_pcm(
    client: AudioCppSpeechClient,
) -> None:
    """An offline entry answers with one WAV; the caller gets PCM and its rate."""
    pcm, rate = client.synthesize({"model": PRIMARY_MODEL_ID, "input": "hi"})

    assert (pcm, rate) == (_PCM, 24000)


def test_streamed_synthesis_yields_each_delta_until_done(
    client: AudioCppSpeechClient,
) -> None:
    """A streaming entry's audio arrives in the order and pieces it was sent."""
    pieces = list(client.synthesize_stream({"model": PRIMARY_MODEL_ID, "input": "hi"}))

    assert pieces == [_PCM[:400], _PCM[400:]]


def test_refused_request_carries_the_servers_reason(
    client: AudioCppSpeechClient,
) -> None:
    """The caller sees why the server refused, not only a status code."""
    with pytest.raises(SpeechServerError, match="HTTP 400: unknown option frobnicate"):
        client.synthesize({"model": PRIMARY_MODEL_ID, "input": "refuse"})
    with pytest.raises(SpeechServerError, match="unknown option frobnicate"):
        list(client.synthesize_stream({"model": PRIMARY_MODEL_ID, "input": "refuse"}))


def test_error_event_inside_a_stream_fails_the_request(
    client: AudioCppSpeechClient,
) -> None:
    """HTTP 200 at the start of a stream does not mean the run succeeded."""
    _Handler.fail_stream = True

    with pytest.raises(SpeechServerError, match="out of memory"):
        list(client.synthesize_stream({"model": PRIMARY_MODEL_ID, "input": "hi"}))


def test_stream_that_ends_without_completion_is_an_error(
    client: AudioCppSpeechClient,
) -> None:
    """A cut stream is never taken for a short, complete utterance."""
    _Handler.cut_stream = True

    with pytest.raises(SpeechServerError, match="without a completion event"):
        list(client.synthesize_stream({"model": PRIMARY_MODEL_ID, "input": "hi"}))


def test_transcription_uploads_the_wav_and_returns_the_json(
    client: AudioCppSpeechClient,
) -> None:
    """Whole-file transcription is a multipart upload with optional fields."""
    wav = pcm16_to_wav(_PCM, 16000)

    plain = client.transcribe(model=PRIMARY_MODEL_ID, wav=wav, language="en")
    detailed = client.transcribe(model=PRIMARY_MODEL_ID, wav=wav, details=True)

    assert plain == {"text": " hello world ", "language_sent": True}
    assert detailed["sample_rate"] == 16000
    assert len(cast("list[object]", detailed["words"])) == 2


def test_streamed_transcription_yields_deltas(client: AudioCppSpeechClient) -> None:
    """A streaming entry's transcript arrives as deltas, ending at completion."""
    wav = pcm16_to_wav(_PCM, 16000)

    assert list(client.transcribe_stream(model=STREAMING_MODEL_ID, wav=wav)) == [
        "hello ",
        "world",
    ]


def test_live_transcription_reads_text_while_it_sends_audio(
    client: AudioCppSpeechClient,
) -> None:
    """Text for the first audio arrives before the input is closed."""
    live = client.open_live(model=STREAMING_MODEL_ID, sample_rate=16000)
    assert live.input_sample_rate == 16000

    live.feed(np.asarray([0.0, 0.5, -0.5], dtype=np.float32))
    received: list[str] = []
    for _ in range(100):
        received += live.step(max_decode_tokens=8)
        if received:
            break
    assert received == ["w1 "]
    assert not live.done

    live.close()
    for _ in range(200):
        received += live.step(max_decode_tokens=16)
        if live.done:
            break
    assert live.done
    assert received == ["w1 ", "w2 "]
    assert np.frombuffer(_Handler.live_received[0], dtype="<i2").tolist() == [
        0,
        16383,
        -16383,
    ]
    # The second chunk is the flush silence sent before the terminating chunk.
    assert _Handler.live_received[1] == b"\x00\x00" * int(
        STREAM_FLUSH_SILENCE_SECONDS * 16000
    )
    live.abort()


def test_live_transcription_reports_a_dropped_session(
    client: AudioCppSpeechClient,
) -> None:
    """After an abort the session is finished and takes no more audio."""
    live = client.open_live(model=STREAMING_MODEL_ID, sample_rate=16000)
    live.abort()

    assert live.done
    with pytest.raises(SpeechServerError, match="already closed"):
        live.feed(np.zeros(4, dtype=np.float32))


def test_wav_round_trip_downmixes_stereo() -> None:
    """Stereo from the server is averaged to the mono PCM Skulk emits."""
    import io
    import wave

    stereo = np.asarray([[100, 300], [-200, -400]], dtype="<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(22050)
        writer.writeframes(stereo.tobytes())

    pcm, rate = wav_to_pcm16(buffer.getvalue())

    assert rate == 22050
    assert np.frombuffer(pcm, dtype="<i2").tolist() == [200, -300]
