"""HTTP client for the speech routes of a local audio.cpp server.

Every call goes to a loopback server this runner started. Requests are JSON
or multipart; streamed results arrive as server-sent events. Live
transcription sends audio and reads text on one connection at the same time,
which ordinary HTTP client libraries do not do, so that one route is spoken
over a plain socket here.
"""

from __future__ import annotations

import base64
import contextlib
import json
import queue
import select
import socket
import threading
import time
from collections.abc import Callable, Generator, Mapping
from typing import Final, cast, final
from urllib.parse import urlencode

import httpx
import numpy as np

from skulk.worker.runner.audio_cpp_speech.codec import (
    float_to_pcm16,
    silence_pcm16,
    wav_to_pcm16,
)

_REQUEST_SECONDS: Final = 15 * 60.0
_MAX_RESPONSE_BYTES: Final = 512 * 1024 * 1024
_LIVE_CHUNK_BYTES: Final = 1024 * 1024
_LIVE_CONNECT_SECONDS: Final = 10.0
_LIVE_WRITE_BYTES: Final = 1024
"""Size of one write to a live session. A socket reports room once it can
take about this much, so a write of this size after that report does not
wait."""
_LIVE_SOCKET_SEND_BUFFER: Final = 1024 * 1024
"""Requested loopback send buffer for a live session.

Linux autotunes loopback TCP buffers into the megabytes; Windows Winsock
defaults ``SO_SNDBUF`` to 64 KiB (~2 s of 16 kHz PCM16). Raising it buffers
early speech smoothly when the server swaps from its resident offline entry to
its streaming entry on first live use.
"""
_LIVE_SEND_SECONDS: Final = 60.0
"""Longest a live session waits for the server to take audio it was sent.

Swapping a multi-gigabyte model such as Voxtral Mini 4B from its offline entry
to ``skulk-speech-stream`` pauses socket reads for 9-25 s on CPU and
integrated Vulkan hardware before ingest begins. Cancellation is still polled
every 100 ms while waiting for socket room, so a cancelled task drops its
connection immediately without holding the runner thread.
"""

STREAM_FLUSH_SILENCE_SECONDS: Final = 2.0
"""Silence sent after the last audio of a streaming transcription.

A streaming transcription model writes each word a moment after it hears it.
Measured with Voxtral Realtime on both an AMD and an NVIDIA machine, input
that ended with the last spoken word lost its final one or two words, and two
seconds of trailing silence delivered the whole sentence.
"""


class SpeechServerError(RuntimeError):
    """The audio.cpp server refused or failed a speech request."""


def _error_text(status: int, body: bytes) -> str:
    """Return the server's own reason for a failed request, bounded."""
    text = body.decode("utf-8", errors="replace").strip()
    try:
        decoded = cast("object", json.loads(text))
    except ValueError:
        decoded = None
    if isinstance(decoded, dict):
        payload = cast("dict[str, object]", decoded)
        error = payload.get("error", payload.get("message"))
        if isinstance(error, dict):
            error = cast("dict[str, object]", error).get("message")
        if isinstance(error, str) and error:
            text = error
    return f"audio.cpp speech server returned HTTP {status}: {text[:400]}"


def _event(line: str) -> dict[str, object] | None:
    """Decode one server-sent ``data:`` line, or ``None`` for anything else.

    Raises:
        SpeechServerError: The line carries an error event.
    """
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        decoded = cast("object", json.loads(payload))
    except ValueError:
        return None
    if not isinstance(decoded, dict):
        return None
    event = cast("dict[str, object]", decoded)
    if event.get("type") == "error" or "error" in event:
        detail = event.get("error", event.get("message"))
        if isinstance(detail, dict):
            detail = cast("dict[str, object]", detail).get("message")
        raise SpeechServerError(
            f"audio.cpp speech server reported: {str(detail)[:400]}"
        )
    return event


class _TranscriptStart:
    """Drops the whitespace a model puts before the first word of a transcript.

    Voxtral Realtime begins its first streamed piece with a space. A whole-file
    transcript is trimmed, so the streamed one starts at the first word too.
    """

    def __init__(self) -> None:
        self._started = False

    def take(self, delta: str) -> str:
        """Return a piece of transcript, without leading space while none has begun."""
        if self._started:
            return delta
        delta = delta.lstrip()
        self._started = bool(delta)
        return delta


@final
class LiveTranscription:
    """One incremental transcription: audio goes in while text comes out.

    Satisfies the speech shell's realtime session protocol. Audio is written
    to the request body as it arrives, and a reader thread collects the text
    deltas the server sends back on the same connection.
    """

    def __init__(
        self,
        *,
        port: int,
        model: str,
        sample_rate: int,
        language: str | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._cancelled = cancelled
        self._deltas: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._finished = threading.Event()
        self._error: Exception | None = None
        self._input_closed = False
        self._aborted = False
        self._lock = threading.Lock()
        query: dict[str, str | int] = {
            "model": model,
            "sample_rate": sample_rate,
            "channels": 1,
            "sample_format": "s16le",
        }
        if language:
            query["language"] = language
        self._socket = socket.create_connection(
            ("127.0.0.1", port), timeout=_LIVE_CONNECT_SECONDS
        )
        self._socket.settimeout(None)
        with contextlib.suppress(OSError):
            self._socket.setsockopt(
                socket.SOL_SOCKET, socket.SO_SNDBUF, _LIVE_SOCKET_SEND_BUFFER
            )
        head = (
            f"POST /v1/audio/transcriptions/live?{urlencode(query)} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Content-Type: application/octet-stream\r\n"
            "Accept: text/event-stream\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n"
        )
        self._socket.sendall(head.encode("ascii"))
        self._reader = threading.Thread(
            target=self._read, name="audio-cpp-speech-live", daemon=True
        )
        self._reader.start()

    @property
    def input_sample_rate(self) -> int:
        """Sample rate, in hertz, of the audio ``feed`` expects."""
        return self._sample_rate

    @property
    def done(self) -> bool:
        """Whether the transcript completed and every delta was handed out.

        A session that ended in an error is never done: the next ``step``
        raises the error, so a caller polling until done cannot take text
        received before a failure for a finished transcript.
        """
        return self._finished.is_set() and self._deltas.empty() and self._error is None

    def _write(self, data: bytes) -> None:
        """Write bytes to the connection without ever blocking for long.

        The socket is asked whether it has room before each small write, and
        the wait for room is bounded, so a server that stops reading fails
        the session instead of holding the runner's task thread. The pieces
        are small enough that a write the socket has room for never waits.
        """
        view = memoryview(data)
        deadline = time.monotonic() + _LIVE_SEND_SECONDS
        while view:
            if self._aborted or (self._cancelled is not None and self._cancelled()):
                if not self._aborted:
                    self.abort()
                raise SpeechServerError("the live transcription was dropped")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SpeechServerError(
                    "the audio.cpp speech server stopped accepting live audio"
                )
            try:
                _readable, writable, _failed = select.select(
                    [], [self._socket], [], min(remaining, 0.1)
                )
                if not writable:
                    continue
                sent = self._socket.send(view[:_LIVE_WRITE_BYTES])
            except (OSError, ValueError) as error:
                raise self._error or SpeechServerError(
                    f"the audio.cpp speech server closed the live session: {error}"
                ) from error
            view = view[sent:]
            # Progress resets the wait: the bound is on a stalled server, not
            # on how long a large write takes.
            deadline = time.monotonic() + _LIVE_SEND_SECONDS

    def _send(self, pcm: bytes) -> None:
        """Write PCM as HTTP chunks, bounded so one frame is never oversized."""
        for start in range(0, len(pcm), _LIVE_CHUNK_BYTES):
            piece = pcm[start : start + _LIVE_CHUNK_BYTES]
            self._write(f"{len(piece):x}\r\n".encode("ascii") + piece + b"\r\n")

    def feed(self, samples: np.ndarray) -> None:
        """Send mono float samples at the session's sample rate."""
        if self._input_closed:
            raise SpeechServerError("the live transcription input is already closed")
        if samples.size:
            self._send(float_to_pcm16(samples))

    def step(self, *, max_decode_tokens: int) -> list[str]:
        """Return the text deltas received since the last call.

        While input is open this never waits: the caller feeds audio in
        frames as short as 20 ms and must keep up with real time. Once the
        input is closed it waits briefly when nothing has arrived, so a
        caller that polls until ``done`` does not spin. ``max_decode_tokens``
        is not used: the server decodes at its own pace.

        Raises:
            SpeechServerError: The server reported an error or dropped the
                connection, once every delta before it has been handed out.
        """
        _ = max_decode_tokens
        deltas: list[str] = []
        with contextlib.suppress(queue.Empty):
            if self._input_closed and not self._finished.is_set():
                deltas.append(self._deltas.get(timeout=0.05))
            while True:
                deltas.append(self._deltas.get_nowait())
        if not deltas and self._error is not None and self._deltas.empty():
            raise self._error
        return deltas

    def close(self) -> None:
        """End the input: send the flush silence, then the terminating chunk."""
        with self._lock:
            if self._input_closed:
                return
            self._input_closed = True
        self._send(silence_pcm16(STREAM_FLUSH_SILENCE_SECONDS, self._sample_rate))
        self._write(b"0\r\n\r\n")

    def abort(self) -> None:
        """Drop the connection; the server ends the session as an error."""
        with self._lock:
            self._input_closed = True
            # Set before the socket closes: the reader then knows the read
            # error that follows is this deliberate drop, not a failure.
            self._aborted = True
        with contextlib.suppress(OSError):
            self._socket.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self._socket.close()
        self._finished.set()

    def _read(self) -> None:
        """Collect text deltas until the server ends the response."""
        try:
            with self._socket.makefile("rb") as stream:
                status_line = stream.readline().decode("latin-1").strip()
                parts = status_line.split(" ", 2)
                status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
                chunked = False
                while (line := stream.readline()) not in (b"\r\n", b"\n", b""):
                    name, _, value = line.decode("latin-1").partition(":")
                    if (
                        name.strip().lower() == "transfer-encoding"
                        and "chunked" in value.lower()
                    ):
                        chunked = True
                if status != 200:
                    raise SpeechServerError(_error_text(status, stream.read(4096)))
                pending = b""
                transcript_start = _TranscriptStart()
                while True:
                    if chunked:
                        size_line = stream.readline()
                        if not size_line:
                            break
                        size = int(size_line.split(b";", 1)[0].strip() or b"0", 16)
                        if size == 0:
                            break
                        data = stream.read(size)
                        stream.readline()
                    else:
                        data = stream.readline()
                        if not data:
                            break
                    pending += data
                    *lines, pending = pending.split(b"\n")
                    for raw in lines:
                        event = _event(raw.decode("utf-8", errors="replace").strip())
                        if event is None:
                            continue
                        if event.get("type") == "transcript.text.delta":
                            delta = event.get("delta")
                            if isinstance(delta, str) and (
                                piece := transcript_start.take(delta)
                            ):
                                self._deltas.put(piece)
                        elif event.get("type") == "transcript.text.done":
                            return
                # The response ended, and the server never said the transcript
                # was complete. A cut transcript must not pass for a whole one.
                raise SpeechServerError(
                    "the speech server ended the live transcript without a "
                    "completion event"
                )
        except Exception as error:  # noqa: BLE001 - reported to the caller in step()
            if not self._aborted:
                self._error = (
                    error
                    if isinstance(error, SpeechServerError)
                    else SpeechServerError(f"live transcription failed: {error}")
                )
        finally:
            self._finished.set()


_REAL_HTTPX_CLIENT = httpx.Client


@final
class AudioCppSpeechClient:
    """Requests against one running audio.cpp speech server."""

    def __init__(self, base_url: str, port: int) -> None:
        self.base_url = base_url
        self.port = port
        self._timeout = httpx.Timeout(_REQUEST_SECONDS, connect=10.0)
        self._pooled_client: httpx.Client | None = None

    @contextlib.contextmanager
    def _borrow_client(self) -> Generator[httpx.Client, None, None]:
        if httpx.Client is not _REAL_HTTPX_CLIENT:
            with httpx.Client(timeout=self._timeout) as client:
                yield client
            return
        if self._pooled_client is None or self._pooled_client.is_closed:
            self._pooled_client = _REAL_HTTPX_CLIENT(
                timeout=self._timeout,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            )
        yield self._pooled_client

    def close(self) -> None:
        """Close the pooled HTTP client when the speech runner stops."""
        if self._pooled_client is not None and not self._pooled_client.is_closed:
            self._pooled_client.close()
        self._pooled_client = None

    def synthesize(self, body: Mapping[str, object]) -> tuple[bytes, int]:
        """Return one complete synthesis as mono PCM16 and its sample rate.

        For a model entry in offline mode: the server answers with one WAV.
        """
        with self._borrow_client() as client:
            response = client.post(f"{self.base_url}/v1/audio/speech", json=dict(body))
        if response.status_code != 200:
            raise SpeechServerError(_error_text(response.status_code, response.content))
        return wav_to_pcm16(response.content)

    def synthesize_stream(
        self, body: Mapping[str, object]
    ) -> Generator[bytes, None, None]:
        """Yield mono PCM16 pieces as a streaming model entry produces them.

        The iterator ends after the server's completion event. Closing it
        early drops the connection.

        Raises:
            SpeechServerError: The request was refused, the stream carried an
                error event, or it ended without a completion event.
        """
        request = {**body, "response_format": "pcm", "stream_format": "sse"}
        with (
            self._borrow_client() as client,
            client.stream(
                "POST",
                f"{self.base_url}/v1/audio/speech",
                json=request,
                headers={"Accept": "text/event-stream"},
            ) as response,
        ):
            if response.status_code != 200:
                raise SpeechServerError(
                    _error_text(response.status_code, response.read())
                )
            received = 0
            for line in response.iter_lines():
                event = _event(line)
                if event is None:
                    continue
                if event.get("type") == "speech.audio.delta":
                    audio = event.get("audio")
                    if isinstance(audio, str) and audio:
                        piece = base64.b64decode(audio)
                        received += len(piece)
                        if received > _MAX_RESPONSE_BYTES:
                            raise SpeechServerError(
                                "the speech server sent more audio than the limit"
                            )
                        yield piece
                elif event.get("type") == "speech.audio.done":
                    return
        raise SpeechServerError(
            "the speech server ended the stream without a completion event"
        )

    def _transcription_form(
        self, *, model: str, language: str | None, prompt: str | None, stream: bool
    ) -> dict[str, str]:
        form = {"model": model}
        if language:
            form["language"] = language
        if prompt:
            form["prompt"] = prompt
        if stream:
            form["stream"] = "true"
        return form

    def transcribe(
        self,
        *,
        model: str,
        wav: bytes,
        language: str | None = None,
        prompt: str | None = None,
        details: bool = False,
    ) -> dict[str, object]:
        """Transcribe one uploaded WAV and return the server's JSON result.

        Args:
            model: Server entry in offline mode.
            wav: The recording, as WAV.
            language: Language hint, passed through to the model.
            prompt: Recognition context, passed through to the model.
            details: Ask for word and segment timings where the model
                produces them.
        """
        route = "/v1/audio/transcriptions" + ("/details" if details else "")
        with self._borrow_client() as client:
            response = client.post(
                f"{self.base_url}{route}",
                data=self._transcription_form(
                    model=model, language=language, prompt=prompt, stream=False
                ),
                files={"file": ("audio.wav", wav, "audio/wav")},
            )
        if response.status_code != 200:
            raise SpeechServerError(_error_text(response.status_code, response.content))
        decoded = cast("object", response.json())
        if not isinstance(decoded, dict):
            raise SpeechServerError("the speech server returned a malformed transcript")
        return cast("dict[str, object]", decoded)

    def transcribe_stream(
        self,
        *,
        model: str,
        wav: bytes,
        language: str | None = None,
        prompt: str | None = None,
    ) -> Generator[str, None, None]:
        """Yield transcript deltas for one uploaded WAV from a streaming entry.

        Raises:
            SpeechServerError: The request was refused, the stream carried an
                error event, or it ended without a completion event.
        """
        with (
            self._borrow_client() as client,
            client.stream(
                "POST",
                f"{self.base_url}/v1/audio/transcriptions",
                data=self._transcription_form(
                    model=model, language=language, prompt=prompt, stream=True
                ),
                files={"file": ("audio.wav", wav, "audio/wav")},
                headers={"Accept": "text/event-stream"},
            ) as response,
        ):
            if response.status_code != 200:
                raise SpeechServerError(
                    _error_text(response.status_code, response.read())
                )
            transcript_start = _TranscriptStart()
            for line in response.iter_lines():
                event = _event(line)
                if event is None:
                    continue
                if event.get("type") == "transcript.text.delta":
                    delta = event.get("delta")
                    if isinstance(delta, str) and (
                        piece := transcript_start.take(delta)
                    ):
                        yield piece
                elif event.get("type") == "transcript.text.done":
                    return
        raise SpeechServerError(
            "the speech server ended the transcript without a completion event"
        )

    def open_live(
        self,
        *,
        model: str,
        sample_rate: int,
        language: str | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> LiveTranscription:
        """Open an incremental transcription on a streaming model entry."""
        return LiveTranscription(
            port=self.port,
            model=model,
            sample_rate=sample_rate,
            language=language,
            cancelled=cancelled,
        )
