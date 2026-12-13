# pyright: reportPrivateUsage=false
"""The audio.cpp speech runner turns speech tasks into server requests."""

import base64
import hashlib
import json
import os
import time
from collections.abc import Generator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import numpy as np
import pytest
from anyio import WouldBlock

from skulk.shared.backends import ENGINE_UNAVAILABLE_FAILURE_MARKER
from skulk.shared.models.memory_estimate import (
    backend_offloads_to_vram,
    estimate_speech_workspace,
)
from skulk.shared.models.model_cards import AudioResponseFormat, ModelCard, ModelId
from skulk.shared.types.audio import (
    AudioTranscriptionTaskParams,
    RealtimeAudioInputFrame,
    RealtimeAudioTranscriptionTaskParams,
    SpeechSynthesisTaskParams,
)
from skulk.shared.types.chunks import AudioChunk, ErrorChunk, TranscriptionChunk
from skulk.shared.types.common import CommandId, NodeId
from skulk.shared.types.events import ChunkGenerated, Event
from skulk.shared.types.tasks import (
    AudioTranscription,
    RealtimeAudioTranscription,
    SpeechSynthesis,
    Task,
    TaskId,
)
from skulk.shared.types.worker.instances import BoundInstance, InstanceId
from skulk.shared.types.worker.runners import RunnerId, RunnerReady
from skulk.worker.runner.audio_cpp_speech import runner as speech_runner
from skulk.worker.runner.audio_cpp_speech.codec import pcm16_to_wav, wav_to_pcm16
from skulk.worker.runner.audio_cpp_speech.runner import (
    Runner,
    request_option_names,
    speech_binary_for_lane,
    synthesis_body,
    transcription_result,
)
from skulk.worker.runner.audio_cpp_speech.server import (
    PRIMARY_MODEL_ID,
    STREAMING_MODEL_ID,
    speech_server_config,
)

_MODEL = ModelId("audio-cpp/speech-test")
_INSTANCE = InstanceId("speech-instance-1")
_PIECES = [b"\x01\x00" * 100, b"\x02\x00" * 100]


class _Sender:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def send(self, item: Event) -> None:
        self.events.append(item)


class _Tasks:
    def __init__(self, items: list[Task]) -> None:
        self._items = items

    def __enter__(self):
        return iter(self._items)

    def __exit__(self, *_args: object) -> bool:
        return False


class _Cancellations:
    def __init__(self, cancelled: list[TaskId] | None = None) -> None:
        self.cancelled = cancelled or []

    def receive_nowait(self) -> TaskId:
        if not self.cancelled:
            raise WouldBlock
        return self.cancelled.pop(0)


class _Frames:
    def __init__(self, frames: list[RealtimeAudioInputFrame]) -> None:
        self.frames = frames

    def receive_timeout(self, _timeout: float) -> RealtimeAudioInputFrame:
        if not self.frames:
            raise WouldBlock
        return self.frames.pop(0)


class _Server:
    base_url = "http://127.0.0.1:1"
    port = 1

    def __init__(self) -> None:
        self.running = True
        self.starts = 0
        self.teardowns = 0

    def alive(self) -> bool:
        return self.running

    def log_tail(self) -> str:
        return "server log tail"

    def start(self) -> None:
        self.starts += 1
        self.running = True

    def teardown(self) -> None:
        self.teardowns += 1
        self.running = False


class _Live:
    input_sample_rate = 16000

    def __init__(self) -> None:
        self.done = False
        self.closed = False
        self.aborted = False
        self.fed: list[np.ndarray] = []

    def feed(self, samples: np.ndarray) -> None:
        self.fed.append(samples)

    def step(self, *, max_decode_tokens: int) -> list[str]:
        _ = max_decode_tokens
        if not self.closed:
            return ["hel"] if len(self.fed) == 1 else []
        if not self.done:
            self.done = True
            return ["lo"]
        return []

    def close(self) -> None:
        self.closed = True

    def abort(self) -> None:
        self.aborted = True


class _Client:
    def __init__(self) -> None:
        self.bodies: list[dict[str, object]] = []
        self.transcriptions: list[dict[str, object]] = []
        self.live = _Live()
        self.live_requests: list[tuple[str, int]] = []
        self.block_seconds = 0.0
        self.stream_gap_seconds = 0.0
        self.stall_seconds = 0.0
        self.streams_closed = 0

    def synthesize(self, body: dict[str, object]) -> tuple[bytes, int]:
        self.bodies.append(body)
        time.sleep(self.block_seconds)
        return b"".join(_PIECES), 22050

    def synthesize_stream(
        self, body: dict[str, object]
    ) -> Generator[bytes, None, None]:
        self.bodies.append(body)
        try:
            for piece in _PIECES:
                yield piece
                time.sleep(self.stream_gap_seconds)
            # A server that has stalled sends nothing more.
            time.sleep(self.stall_seconds)
        finally:
            self.streams_closed += 1

    def transcribe(self, **request: object) -> dict[str, object]:
        self.transcriptions.append(request)
        return {"text": " hello world ", "language": "en"}

    def transcribe_stream(self, **request: object) -> Generator[str, None, None]:
        self.transcriptions.append(request)
        yield from ("hello ", "world")

    def open_live(
        self,
        *,
        model: str,
        sample_rate: int,
        language: str | None = None,
        cancelled: object = None,
    ) -> _Live:
        _ = (language, cancelled)
        self.live_requests.append((model, sample_rate))
        return self.live


def _runner(
    tmp_path: Path,
    *,
    kind: str = "tts",
    streaming: bool = True,
    tasks: list[Task] | None = None,
    cancelled: list[TaskId] | None = None,
) -> tuple[Runner, _Sender, _Client, _Server]:
    sender = _Sender()
    bound = SimpleNamespace(
        instance=SimpleNamespace(),
        bound_runner_id=RunnerId("speech-runner-1"),
        bound_shard=SimpleNamespace(
            world_size=1,
            model_card=SimpleNamespace(model_id=_MODEL),
            device_rank=0,
        ),
        bound_node_id=NodeId("node-1"),
    )
    runner = Runner(
        bound_instance=cast(BoundInstance, cast(object, bound)),
        event_sender=cast("object", sender),  # pyright: ignore[reportArgumentType]
        task_receiver=cast("object", _Tasks(tasks or [])),  # pyright: ignore[reportArgumentType]
        cancel_receiver=cast("object", _Cancellations(cancelled)),  # pyright: ignore[reportArgumentType]
    )
    client, server = _Client(), _Server()
    runner.work_dir = tmp_path / "work"
    runner.server = cast("object", server)  # pyright: ignore[reportAttributeAccessIssue]
    runner.client = cast("object", client)  # pyright: ignore[reportAttributeAccessIssue]
    runner._kind = "tts" if kind == "tts" else "stt"
    runner._streaming = streaming
    runner._sample_rate = 24000 if kind == "tts" else 16000
    runner._option_names = frozenset({"language", "temperature", "seed"})
    runner.current_status = RunnerReady()
    return runner, sender, client, server


def _synthesis(
    *, stream: bool = False, response_format: AudioResponseFormat = AudioResponseFormat.Wav
) -> SpeechSynthesis:
    return SpeechSynthesis(
        instance_id=_INSTANCE,
        command_id=CommandId("speech-command"),
        task_params=SpeechSynthesisTaskParams(
            model=_MODEL,
            input_text="Hello there.",
            response_format=response_format,
            stream=stream,
        ),
    )


def _transcription(
    audio: bytes = b"RIFF0000WAVEdata", **overrides: object
) -> AudioTranscription:
    return AudioTranscription(
        instance_id=_INSTANCE,
        command_id=CommandId("transcription-command"),
        task_params=AudioTranscriptionTaskParams(
            model=_MODEL,
            audio_data=base64.b64encode(audio).decode("ascii"),
            audio_sha256=hashlib.sha256(audio).hexdigest(),
            **overrides,  # pyright: ignore[reportArgumentType]
        ),
    )


def _unchanged(
    data: bytes, *, sample_rate: int | None = None, converted_rate: int | None = None
) -> bytes:
    """Stand in for the WAV conversion when the test's bytes are already WAV."""
    _ = sample_rate, converted_rate
    return data


def _chunks(sender: _Sender, kind: type) -> list[object]:
    return [
        event.chunk
        for event in sender.events
        if isinstance(event, ChunkGenerated) and isinstance(event.chunk, kind)
    ]


def test_synthesis_body_sends_only_options_the_family_declares() -> None:
    """A control the model does not have is left out, not sent to be refused."""
    params = SpeechSynthesisTaskParams(
        model=_MODEL,
        input_text="Hello.",
        voice="alba",
        speed=1.25,
        lang_code="en",
        temperature=0.7,
        top_k=40,
        seed=4294967295,
    )

    body = synthesis_body(
        params,
        option_names=frozenset({"language", "temperature", "seed"}),
        reference_path=None,
        reference_text=None,
    )

    assert body == {
        "model": PRIMARY_MODEL_ID,
        "input": "Hello.",
        "voice": "alba",
        "speed": 1.25,
        "options": {"language": "en", "temperature": 0.7, "seed": "4294967295"},
    }


def test_zero_temperature_turns_sampling_off_where_the_family_can() -> None:
    """Qwen3 TTS refuses temperature 0 while sampling; greedy is do_sample off."""
    body = synthesis_body(
        SpeechSynthesisTaskParams(model=_MODEL, input_text="Hi.", temperature=0.0),
        option_names=frozenset(
            {"temperature", "do_sample", "subtalker_do_sample", "top_k"}
        ),
        reference_path=None,
        reference_text=None,
    )

    assert body["options"] == {"do_sample": False, "subtalker_do_sample": False}


def test_zero_temperature_becomes_the_smallest_positive_one_otherwise() -> None:
    """Fish Audio has no greedy switch and accepts only temperatures above 0."""
    body = synthesis_body(
        SpeechSynthesisTaskParams(model=_MODEL, input_text="Hi.", temperature=0.0),
        option_names=frozenset({"temperature", "top_k"}),
        reference_path=None,
        reference_text=None,
    )

    options = body["options"]
    assert isinstance(options, dict)
    declared = cast("dict[str, object]", options)
    temperature = declared["temperature"]
    assert isinstance(temperature, float)
    assert 0 < temperature <= 1e-5
    # Fish Audio's repetition fallback ignores temperature; top_k 1 is greedy.
    assert declared["top_k"] == 1


def test_positive_temperature_keeps_sampling() -> None:
    """Only a greedy request touches do_sample; the family default stays."""
    body = synthesis_body(
        SpeechSynthesisTaskParams(model=_MODEL, input_text="Hi.", temperature=0.4),
        option_names=frozenset({"temperature", "do_sample", "subtalker_do_sample"}),
        reference_path=None,
        reference_text=None,
    )

    assert body["options"] == {"temperature": 0.4}


def test_synthesis_body_names_a_reference_recording_by_path(tmp_path: Path) -> None:
    """A reference recording replaces the named voice."""
    reference = tmp_path / "voice.wav"

    body = synthesis_body(
        SpeechSynthesisTaskParams(model=_MODEL, input_text="Hi.", voice="alba", speed=1),
        option_names=frozenset(),
        reference_path=reference,
        reference_text="The reference words.",
    )

    assert body == {
        "model": PRIMARY_MODEL_ID,
        "input": "Hi.",
        "voice_ref": str(reference),
        "reference_text": "The reference words.",
    }


def test_request_option_names_come_from_the_pinned_spec(tmp_path: Path) -> None:
    """The family's own spec says which request options exist."""
    (tmp_path / "qwen3_tts.json").write_text(
        json.dumps(
            {"options": {"request": [{"name": "language"}, {"name": "seed"}, {}]}}
        )
    )

    assert request_option_names(tmp_path, "qwen3_tts") == {"language", "seed"}
    assert request_option_names(tmp_path, "absent") == frozenset()


def test_transcription_result_groups_timed_words_into_phrases() -> None:
    """Word offsets arrive as samples and leave as phrases timed in seconds."""
    words = [
        {"word": word, "start_sample": index * 8000, "end_sample": (index + 1) * 8000, "confidence": 0.0}
        for index, word in enumerate(["Hello", "world.", "Second", "sentence", "here"])
    ]

    text, language, segments = transcription_result(
        {"text": " Hello world. Second sentence here ", "words": words, "sample_rate": 16000},
        "en",
    )

    assert (text, language) == ("Hello world. Second sentence here", "en")
    assert segments == [
        {"id": 0, "text": "Hello world.", "start": 0.0, "end": 1.0},
        {"id": 1, "text": "Second sentence here", "start": 1.0, "end": 2.5},
    ]
    # A model that produced its own segments keeps them, in place of words.
    _text, _language, phrases = transcription_result(
        {
            "text": "hello world",
            "segments": [{"text": "hello world", "start_sample": 0, "end_sample": 16000}],
            "words": words,
            "sample_rate": 16000,
        },
        None,
    )
    assert phrases == [{"id": 0, "text": "hello world", "start": 0.0, "end": 1.0}]
    # Without a sample rate the offsets cannot be converted, so none are given.
    assert transcription_result({"text": "x", "words": words}, None)[2] == []


def test_phrase_text_comes_from_the_transcript_not_the_joined_words() -> None:
    """A word list that glues numbers to their neighbours does not reach subtitles."""
    glued = ["On", "the14th", "of", "March2026,", "the", "team", "measured37", "requests."]
    words = [
        {"word": word, "start_sample": index * 8000, "end_sample": (index + 1) * 8000}
        for index, word in enumerate([*glued, "Dr.", "Alvarez", "asked."])
    ]
    transcript = (
        "On the 14th of March 2026, the team measured 37 requests. Dr. Alvarez asked."
    )

    _text, _language, segments = transcription_result(
        {"text": transcript, "words": words, "sample_rate": 16000}, None
    )

    assert [segment["text"] for segment in segments] == [
        "On the 14th of March 2026, the team measured 37 requests.",
        "Dr.",
        "Alvarez asked.",
    ]
    assert (segments[0]["start"], segments[0]["end"]) == (0.0, 4.0)
    # Words that are not the transcript's own characters are joined as before.
    _text, _language, fallback = transcription_result(
        {"text": "something else entirely", "words": words[:3], "sample_rate": 16000},
        None,
    )
    assert [segment["text"] for segment in fallback] == ["On the14th of"]


def test_long_unpunctuated_speech_is_cut_by_length() -> None:
    """A phrase never runs past fourteen words or seven seconds."""
    words = [
        {"word": f"w{index}", "start_sample": index * 16000, "end_sample": (index + 1) * 16000}
        for index in range(20)
    ]

    _text, _language, segments = transcription_result(
        {"text": "", "words": words, "sample_rate": 16000}, None
    )

    assert [(segment["start"], segment["end"]) for segment in segments] == [
        (0.0, 7.0),
        (7.0, 14.0),
        (14.0, 20.0),
    ]


def test_server_config_gives_each_kind_the_entries_it_needs(tmp_path: Path) -> None:
    """One resident model; a streaming transcriber gets a second entry."""
    common = {
        "port": 9,
        "backend": "vulkan",
        "model_path": tmp_path / "model.gguf",
        "family": "parakeet_tdt",
        "model_specs": tmp_path,
        "threads": 1,
    }

    tts = speech_server_config(kind="tts", streaming=True, **common)  # pyright: ignore[reportArgumentType]
    stt = speech_server_config(kind="stt", streaming=True, **common)  # pyright: ignore[reportArgumentType]
    plain = speech_server_config(kind="stt", streaming=False, **common)  # pyright: ignore[reportArgumentType]

    assert tts["host"] == "127.0.0.1" and tts["max_loaded_models"] == 1
    assert [(m["id"], m["task"], m["mode"]) for m in cast("list[dict[str, str]]", tts["models"])] == [
        (PRIMARY_MODEL_ID, "tts", "streaming")
    ]
    stt_models = cast("list[dict[str, object]]", stt["models"])
    assert [(m["id"], m["task"], m["mode"]) for m in stt_models] == [
        (PRIMARY_MODEL_ID, "asr", "offline"),
        (STREAMING_MODEL_ID, "asr", "streaming"),
    ]
    assert "live_ingest" in stt_models[1] and "live_ingest" not in stt_models[0]
    assert len(cast("list[object]", plain["models"])) == 1
    with pytest.raises(ValueError, match="unsupported"):
        speech_server_config(kind="tts", streaming=True, **{**common, "backend": "metal"})  # pyright: ignore[reportArgumentType]


def test_complete_synthesis_from_a_streaming_model_is_one_wav(tmp_path: Path) -> None:
    """A streaming session also serves a caller who wants the whole clip."""
    runner, sender, client, _server = _runner(tmp_path, tasks=[_synthesis()])

    runner.main()

    audio = cast("list[AudioChunk]", _chunks(sender, AudioChunk))
    assert len(audio) == 1 and audio[0].finish_reason == "stop"
    pcm, rate = wav_to_pcm16(base64.b64decode(audio[0].data))
    assert (pcm, rate) == (b"".join(_PIECES), 24000)
    assert client.bodies == [{"model": PRIMARY_MODEL_ID, "input": "Hello there."}]


def test_complete_synthesis_from_an_offline_model_uses_the_servers_rate(
    tmp_path: Path,
) -> None:
    """Without a streaming mode the server's own WAV decides the sample rate."""
    runner, sender, _client, _server = _runner(
        tmp_path, streaming=False, tasks=[_synthesis()]
    )

    runner.main()

    audio = cast("list[AudioChunk]", _chunks(sender, AudioChunk))
    assert audio[0].sample_rate == 22050
    assert wav_to_pcm16(base64.b64decode(audio[0].data))[1] == 22050


def test_streamed_pcm_is_passed_on_piece_by_piece(tmp_path: Path) -> None:
    """Raw PCM needs no encoder, so each piece leaves as it arrives."""
    runner, sender, _client, _server = _runner(
        tmp_path,
        tasks=[_synthesis(stream=True, response_format=AudioResponseFormat.Pcm)],
    )

    runner.main()

    audio = cast("list[AudioChunk]", _chunks(sender, AudioChunk))
    assert [base64.b64decode(chunk.data) for chunk in audio] == [*_PIECES, b""]
    assert [chunk.is_partial for chunk in audio] == [True, True, False]
    assert audio[-1].finish_reason == "stop"
    assert [chunk.chunk_index for chunk in audio] == [0, 1, 2]


def test_streamed_container_audio_is_encoded_in_longer_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container format costs an encoder run, so short pieces are joined."""
    encoded: list[int] = []

    def encode(pcm: bytes, _rate: int, _format: AudioResponseFormat) -> bytes:
        encoded.append(len(pcm))
        return b"MP3" + pcm[:2]

    monkeypatch.setattr(speech_runner, "encode_pcm16", encode)
    runner, sender, _client, _server = _runner(
        tmp_path,
        tasks=[_synthesis(stream=True, response_format=AudioResponseFormat.Mp3)],
    )

    runner.main()

    assert encoded == [sum(len(piece) for piece in _PIECES)]
    audio = cast("list[AudioChunk]", _chunks(sender, AudioChunk))
    assert len(audio) == 2 and audio[-1].data == ""


def test_bundled_voice_is_converted_once_and_request_audio_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bundled voice stays staged; an uploaded reference lives one request."""
    source = tmp_path / "reference.mp3"
    source.write_bytes(b"mp3 bytes")
    conversions: list[bytes] = []

    def convert(
        data: bytes,
        *,
        sample_rate: int | None = None,
        converted_rate: int | None = None,
    ) -> bytes:
        _ = sample_rate, converted_rate
        conversions.append(data)
        return pcm16_to_wav(b"\x00\x00" * 8, 24000)

    def profile(_name: str) -> SimpleNamespace:
        return SimpleNamespace(
            id="skulk", sha256="a" * 64, audio_path=source, transcript="Bundled words."
        )

    monkeypatch.setattr(speech_runner, "to_wav", convert)
    monkeypatch.setattr(speech_runner, "bundled_reference_voice_profile", profile)
    runner, _sender, client, _server = _runner(tmp_path)
    bundled = SpeechSynthesis(
        instance_id=_INSTANCE,
        command_id=CommandId("c1"),
        task_params=SpeechSynthesisTaskParams(
            model=_MODEL, input_text="One.", reference_voice_profile="skulk"
        ),
    )
    uploaded = SpeechSynthesis(
        instance_id=_INSTANCE,
        command_id=CommandId("c2"),
        task_params=SpeechSynthesisTaskParams(
            model=_MODEL,
            input_text="Two.",
            reference_audio_present=True,
            reference_audio_sha256=hashlib.sha256(b"upload").hexdigest(),
            reference_audio_data=b"upload",
            reference_text="Uploaded words.",
        ),
    )

    runner._run_tts(bundled)
    runner._run_tts(bundled)
    runner._run_tts(uploaded)

    assert conversions == [b"mp3 bytes", b"upload"]
    first, second, third = (Path(str(body["voice_ref"])) for body in client.bodies)
    assert first == second and first.is_file()
    # Staged recordings are readable by this account only.
    if os.name == "nt":
        from skulk.utils.runtime_files import examine, is_private_directory

        custody = examine(first)
        assert custody.owned and custody.exclusive
        assert is_private_directory(first.parent)
    else:
        assert first.stat().st_mode & 0o777 == 0o600
        assert first.parent.stat().st_mode & 0o777 == 0o700
    assert client.bodies[0]["reference_text"] == "Bundled words."
    assert client.bodies[2]["reference_text"] == "Uploaded words."
    assert not third.exists()


def test_transcription_uploads_once_and_trims_the_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole-file transcription is one request on the offline entry."""
    monkeypatch.setattr(speech_runner, "to_wav", _unchanged)
    runner, sender, client, _server = _runner(
        tmp_path, kind="stt", tasks=[_transcription(language="en", prompt="Skulk")]
    )

    runner.main()

    transcripts = cast("list[TranscriptionChunk]", _chunks(sender, TranscriptionChunk))
    assert [(c.text, c.language, c.finish_reason) for c in transcripts] == [
        ("hello world", "en", "stop")
    ]
    assert client.transcriptions == [
        {
            "model": PRIMARY_MODEL_ID,
            "wav": b"RIFF0000WAVEdata",
            "language": "en",
            "prompt": "Skulk",
            "details": True,
        }
    ]


def test_translation_and_a_corrupt_upload_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What this engine cannot do, or cannot trust, fails with its reason."""
    monkeypatch.setattr(speech_runner, "to_wav", _unchanged)
    corrupt = _transcription()
    corrupt = corrupt.model_copy(
        update={
            "task_id": TaskId("corrupt"),
            "task_params": corrupt.task_params.model_copy(
                update={"audio_sha256": "0" * 64}
            ),
        }
    )
    runner, sender, client, _server = _runner(
        tmp_path,
        kind="stt",
        tasks=[_transcription(translate_to_english=True), corrupt],
    )

    runner.main()

    errors = cast("list[ErrorChunk]", _chunks(sender, ErrorChunk))
    assert "does not translate" in errors[0].error_message
    assert errors[1].error_message == "Audio payload checksum mismatch"
    assert client.transcriptions == []


def test_streamed_transcription_pads_the_recording_and_emits_deltas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The streaming entry gets the model's rate and trailing silence."""
    recording = pcm16_to_wav(b"\x05\x00" * 1600, 16000)
    rates: list[int | None] = []

    def convert(
        data: bytes,
        *,
        sample_rate: int | None = None,
        converted_rate: int | None = None,
    ) -> bytes:
        _ = converted_rate
        rates.append(sample_rate)
        return data

    monkeypatch.setattr(speech_runner, "to_wav", convert)
    runner, sender, client, _server = _runner(
        tmp_path, kind="stt", tasks=[_transcription(recording, stream=True)]
    )

    runner.main()

    # A streaming entry refuses audio that is not at its own sample rate.
    assert rates == [16000]

    transcripts = cast("list[TranscriptionChunk]", _chunks(sender, TranscriptionChunk))
    assert [(c.text, c.is_partial) for c in transcripts] == [
        ("hello ", True),
        ("world", True),
        ("", False),
    ]
    request = client.transcriptions[0]
    assert request["model"] == STREAMING_MODEL_ID
    pcm, rate = wav_to_pcm16(cast(bytes, request["wav"]))
    assert rate == 16000
    assert pcm == b"\x05\x00" * 1600 + b"\x00\x00" * 32000


def test_streaming_transcription_needs_a_streaming_model(tmp_path: Path) -> None:
    """A model with no streaming mode says so; it does not fake deltas."""
    recording = pcm16_to_wav(b"\x05\x00" * 16, 16000)
    realtime = RealtimeAudioTranscription(
        instance_id=_INSTANCE,
        command_id=CommandId("realtime-command"),
        owner_node=NodeId("api-node"),
        task_params=RealtimeAudioTranscriptionTaskParams(
            model=_MODEL, input_sample_rate=16000
        ),
    )
    runner, sender, _client, _server = _runner(
        tmp_path,
        kind="stt",
        streaming=False,
        tasks=[_transcription(recording, stream=True), realtime],
    )

    runner.main()

    errors = cast("list[ErrorChunk]", _chunks(sender, ErrorChunk))
    assert [error.error_message for error in errors] == [
        "the mounted speech model has no streaming transcription mode"
    ] * 2


def test_realtime_session_feeds_audio_and_drops_its_connection(
    tmp_path: Path,
) -> None:
    """The shared realtime loop drives the live session, then it is released."""
    command = CommandId("realtime-command")
    task = RealtimeAudioTranscription(
        instance_id=_INSTANCE,
        command_id=command,
        owner_node=NodeId("api-node"),
        task_params=RealtimeAudioTranscriptionTaskParams(
            model=_MODEL, input_sample_rate=16000
        ),
    )
    runner, sender, client, _server = _runner(tmp_path, kind="stt", tasks=[task])
    runner.realtime_audio_receiver = cast(  # pyright: ignore[reportAttributeAccessIssue]
        "object",
        _Frames(
            [
                RealtimeAudioInputFrame(
                    command_id=command,
                    sequence=1,
                    kind="chunk",
                    data=np.asarray([0, 16384], dtype=np.int16).tobytes(),
                ),
                RealtimeAudioInputFrame(command_id=command, sequence=2, kind="completed"),
            ]
        ),
    )

    runner.main()

    transcripts = cast("list[TranscriptionChunk]", _chunks(sender, TranscriptionChunk))
    assert [(c.text, c.is_partial) for c in transcripts] == [
        ("hel", True),
        ("lo", True),
        ("hello", False),
    ]
    assert client.live_requests == [(STREAMING_MODEL_ID, 16000)]
    assert np.allclose(client.live.fed[0], [0.0, 0.5])
    assert client.live.aborted and runner._live is None


def test_failed_realtime_session_is_dropped_without_sending_more_audio(
    tmp_path: Path,
) -> None:
    """A session whose task failed is aborted, not closed with a flush."""
    command = CommandId("realtime-command")
    task = RealtimeAudioTranscription(
        instance_id=_INSTANCE,
        command_id=command,
        owner_node=NodeId("api-node"),
        task_params=RealtimeAudioTranscriptionTaskParams(
            model=_MODEL, input_sample_rate=16000
        ),
    )
    runner, sender, client, _server = _runner(tmp_path, kind="stt", tasks=[task])
    runner.realtime_audio_receiver = cast(  # pyright: ignore[reportAttributeAccessIssue]
        "object",
        _Frames(
            [
                # Sequence 2 arrives where 1 was expected: the task fails.
                RealtimeAudioInputFrame(
                    command_id=command, sequence=2, kind="chunk", data=b"\x00\x00"
                )
            ]
        ),
    )

    runner.main()

    errors = cast("list[ErrorChunk]", _chunks(sender, ErrorChunk))
    assert "sequence mismatch" in errors[0].error_message
    assert client.live.aborted and not client.live.closed


def test_cancelling_a_blocking_request_restarts_the_server(tmp_path: Path) -> None:
    """A request the server is still computing is abandoned with the server."""
    task = _synthesis()
    runner, sender, client, server = _runner(
        tmp_path, streaming=False, tasks=[task], cancelled=[task.task_id]
    )
    client.block_seconds = 0.4

    runner.main()

    assert (server.teardowns, server.starts) == (1, 1)
    assert _chunks(sender, AudioChunk) == []
    assert _chunks(sender, ErrorChunk) == []


def test_cancelling_a_stalled_stream_restarts_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled stream the server has gone quiet on does not hold the runner."""
    monkeypatch.setattr(speech_runner, "_STREAM_CANCEL_GRACE_SECONDS", 0.2)
    task = _synthesis(stream=True, response_format=AudioResponseFormat.Pcm)
    runner, sender, client, server = _runner(tmp_path, tasks=[task])
    client.stall_seconds = 30.0
    cancel = cast(_Cancellations, cast(object, runner.cancel_receiver))
    original = client.synthesize_stream

    def stream_then_cancel(body: dict[str, object]) -> Generator[bytes, None, None]:
        for index, piece in enumerate(original(body)):
            yield piece
            if index == len(_PIECES) - 1:
                # The caller cancels once the audio so far has gone out; the
                # server then sends nothing more.
                cancel.cancelled.append(task.task_id)

    monkeypatch.setattr(client, "synthesize_stream", stream_then_cancel)
    started = time.monotonic()

    runner.main()

    assert time.monotonic() - started < 10
    assert (server.teardowns, server.starts) == (1, 1)
    audio = cast("list[AudioChunk]", _chunks(sender, AudioChunk))
    # Nothing after the cancellation, and no terminal marker.
    assert len(audio) <= len(_PIECES)
    assert all(chunk.is_partial for chunk in audio)
    assert _chunks(sender, ErrorChunk) == []


def test_cancelling_a_delivering_stream_drops_the_connection_only(
    tmp_path: Path,
) -> None:
    """A stream that is still sending is ended by closing it; no restart."""
    task = _synthesis(stream=True, response_format=AudioResponseFormat.Pcm)
    runner, sender, client, server = _runner(
        tmp_path, tasks=[task], cancelled=[task.task_id]
    )
    client.stream_gap_seconds = 0.05

    runner.main()

    assert (server.teardowns, server.starts) == (0, 0)
    assert _chunks(sender, AudioChunk) == []
    assert client.streams_closed == 1


def test_slow_caller_slows_the_read_from_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pieces the caller has not taken yet are held in a bounded number."""
    monkeypatch.setattr(speech_runner, "_STREAM_QUEUE_ITEMS", 2)
    runner, _sender, _client, _server = _runner(tmp_path)
    produced: list[int] = []

    def source() -> Generator[int, None, None]:
        for index in range(50):
            produced.append(index)
            yield index

    stream = runner._stream_items(TaskId("slow"), source())
    assert next(stream) == 0
    time.sleep(0.5)
    # One taken, two held, and at most one more waiting to be handed over.
    assert len(produced) <= 4
    assert list(stream) == list(range(1, 50))


def test_whole_file_upload_is_converted_at_the_models_rate_only_if_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A WAV keeps its rate; anything converted goes straight to the model's."""
    seen: list[tuple[int | None, int | None]] = []

    def convert(
        data: bytes,
        *,
        sample_rate: int | None = None,
        converted_rate: int | None = None,
    ) -> bytes:
        seen.append((sample_rate, converted_rate))
        return data

    monkeypatch.setattr(speech_runner, "to_wav", convert)
    runner, _sender, _client, _server = _runner(
        tmp_path, kind="stt", tasks=[_transcription()]
    )

    runner.main()

    assert seen == [(None, 16000)]


@pytest.mark.parametrize("streams", [True, False])
def test_only_a_streaming_synthesis_card_must_declare_its_sample_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streams: bool
) -> None:
    """Streamed audio carries no rate; a complete response is a WAV that does."""
    import skulk.download.download_utils as download_utils
    import skulk.provisioning.audio_cpp_speech as provisioning
    from skulk.shared.models.model_cards import AudioCardKind
    from skulk.shared.types.tasks import LoadModel

    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")

    def binary(_compute: str, _build: str | None) -> Path:
        return tmp_path / "audiocpp_server"

    def specs(_binary: Path) -> Path:
        return tmp_path

    def model_path(*_args: object) -> Path:
        return tmp_path

    def artifact(*_args: object) -> Path:
        return model

    def compute(_backend: str | None) -> str:
        return "vulkan"

    def family(_path: Path) -> str:
        return "fish_audio"

    monkeypatch.setattr(speech_runner, "speech_compute", compute)
    monkeypatch.setattr(speech_runner, "speech_binary_for_lane", binary)
    monkeypatch.setattr(speech_runner, "read_audio_cpp_family", family)
    monkeypatch.setattr(provisioning, "audio_cpp_speech_model_specs", specs)
    monkeypatch.setattr(download_utils, "build_model_path", model_path)
    monkeypatch.setattr(download_utils, "resolve_artifact_file", artifact)
    runner, _sender, _client, _server = _runner(tmp_path)
    runner.shard_metadata = cast(  # pyright: ignore[reportAttributeAccessIssue]
        "object",
        SimpleNamespace(
            resolved_backend="audio_cpp_speech-vulkan",
            resolved_engine_build=None,
            model_card=SimpleNamespace(
                model_id=_MODEL,
                family="fish_qwen3_omni",
                gguf_file="model.gguf",
                source_revision="a" * 40,
                artifact_bundle=None,
                audio=SimpleNamespace(
                    kind=AudioCardKind.TextToSpeech,
                    sample_rates=[],
                    supports_streaming=streams,
                    supports_realtime=False,
                ),
            ),
        ),
    )

    if streams:
        with pytest.raises(
            RuntimeError, match="does not declare its output sample rate"
        ):
            runner._load_model(LoadModel(instance_id=_INSTANCE))
        return

    started: list[dict[str, object]] = []

    class _Server:
        base_url = "http://127.0.0.1:1"
        port = 1

        def __init__(self, **settings: object) -> None:
            started.append(settings)

        def start(self) -> None:
            return None

    def option_names(_specs: Path, _family: str) -> frozenset[str]:
        return frozenset()

    def client(_base_url: str, _port: int) -> object:
        return SimpleNamespace()

    monkeypatch.setattr(speech_runner, "AudioCppSpeechServer", _Server)
    monkeypatch.setattr(speech_runner, "request_option_names", option_names)
    monkeypatch.setattr(speech_runner, "AudioCppSpeechClient", client)

    runner._load_model(LoadModel(instance_id=_INSTANCE))

    assert [(s["kind"], s["streaming"]) for s in started] == [("tts", False)]
    assert isinstance(runner.current_status, RunnerReady)


def test_inference_without_a_running_server_ends_the_runner(tmp_path: Path) -> None:
    """A dead server is not papered over; the supervisor replaces the runner."""
    runner, _sender, _client, server = _runner(tmp_path, tasks=[_synthesis()])
    server.running = False

    with pytest.raises(RuntimeError, match="is not running: server log tail"):
        runner.main()


def test_lane_without_a_server_carries_the_not_installed_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker gives the instance up instead of relaunching into the gap."""
    for name in (
        "SKULK_AUDIO_CPP_SPEECH_BIN",
        "SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN",
        "SKULK_AUDIO_CPP_SPEECH_CUDA_BIN",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(RuntimeError, match=ENGINE_UNAVAILABLE_FAILURE_MARKER):
        speech_binary_for_lane("vulkan", None)


def test_speech_lanes_reserve_working_memory_from_the_right_pool() -> None:
    """A GPU lane admits against VRAM and carries the measured reserve."""
    speech = cast(ModelCard, cast(object, SimpleNamespace(audio=object(), tasks=[], capabilities=[])))
    text = cast(ModelCard, cast(object, SimpleNamespace(audio=None, tasks=[], capabilities=[])))

    assert (
        estimate_speech_workspace(speech, resolved_backend="audio_cpp_speech-vulkan").in_bytes
        == 2 * 1024**3
    )
    assert estimate_speech_workspace(speech, resolved_backend="mlx_audio-metal").in_bytes == 0
    assert estimate_speech_workspace(text, resolved_backend="audio_cpp_speech-cuda").in_bytes == 0
    assert backend_offloads_to_vram("audio_cpp_speech-cuda")
    assert backend_offloads_to_vram("audio_cpp_speech-vulkan")
    assert not backend_offloads_to_vram("audio_cpp_speech-cpu")


def test_windows_speech_server_binds_lifetime_job_and_codec_checks_exe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows speech servers enroll suspended into a kill-on-close job and avoid os.killpg."""
    import sys as sys_mod

    from skulk.worker.runner.audio_cpp_speech import codec as speech_codec
    from skulk.worker.runner.audio_cpp_speech import server as speech_server

    monkeypatch.setattr(speech_server.sys, "platform", "win32")
    private_dirs: list[Path] = []

    def fake_private_dir(path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        private_dirs.append(path)
        return path

    import skulk.utils.runtime_files as runtime_files

    monkeypatch.setattr(runtime_files, "private_directory", fake_private_dir)
    monkeypatch.setattr(speech_server, "_free_loopback_port", lambda: 54321)

    events: list[str] = []

    class FakeJob:
        def close(self) -> None:
            events.append("job.close")

    class FakePopen:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            self.command = command
            flags = kwargs.get("creationflags", 0)
            self.creationflags: int = flags if isinstance(flags, int) else 0
            self.pid = 4242
            self._rc: int | None = None
            events.append("popen")

        def poll(self) -> int | None:
            return self._rc

        def kill(self) -> None:
            self._rc = 1
            events.append("process.kill")

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            self._rc = 1
            events.append("process.wait")
            return 1

    def bind_ok(_proc: object) -> FakeJob:
        events.append("bind")
        return FakeJob()

    def bind_fail(_proc: object) -> None:
        return None

    def resume_ok(_proc: object) -> None:
        events.append("resume")

    def no_system_ffmpeg(_name: str) -> str | None:
        return None

    monkeypatch.setattr(speech_server.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(speech_server, "bind_server_to_runner_lifetime", bind_ok)
    monkeypatch.setattr(speech_server, "resume_server_process", resume_ok)

    class FakeResponse:
        status_code = 200

    class FakeHttpClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> "FakeHttpClient":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, _url: str) -> FakeResponse:
            return FakeResponse()

    monkeypatch.setattr(speech_server.httpx, "Client", FakeHttpClient)

    srv = speech_server.AudioCppSpeechServer(
        binary=tmp_path / "bin" / "audiocpp_server.exe",
        model_specs=tmp_path / "model_specs",
        model_path=tmp_path / "model.gguf",
        family="qwen3_tts",
        kind="tts",
        streaming=False,
        backend="cuda",
        work_dir=tmp_path / "work",
    )
    srv.start()
    assert private_dirs == [tmp_path / "work"]
    assert events == ["popen", "bind", "resume"]
    spawned = cast(FakePopen, cast(object, srv.process))
    assert spawned.creationflags & speech_server.WINDOWS_CREATE_SUSPENDED

    srv.teardown()
    assert "job.close" in events

    # Unbound Windows job fails closed during start() instead of leaving an unsupervised GPU child.
    events.clear()
    monkeypatch.setattr(speech_server, "bind_server_to_runner_lifetime", bind_fail)
    with pytest.raises(RuntimeError, match="Windows lifetime job"):
        srv.start()

    # Bundled ffmpeg check on Windows inspects .exe suffix rather than POSIX mode bits.
    monkeypatch.setattr(speech_codec.sys, "platform", "win32")
    monkeypatch.setattr(speech_codec.shutil, "which", no_system_ffmpeg)
    fake_ffmpeg = tmp_path / "ffmpeg.exe"
    fake_ffmpeg.write_bytes(b"MZ ffmpeg")
    class _FfmpegStub(ModuleType):
        @staticmethod
        def get_ffmpeg_exe() -> str:
            return str(fake_ffmpeg)

    monkeypatch.setitem(sys_mod.modules, "imageio_ffmpeg", _FfmpegStub("imageio_ffmpeg"))
    assert speech_codec.ffmpeg_executable() == fake_ffmpeg
