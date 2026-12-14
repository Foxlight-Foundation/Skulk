"""Single-node speech runner backed by a local audio.cpp server.

The task loop and the output contract are the shared speech shell's. This
module is the audio.cpp half: it starts the pinned server for the placed
compute lane, and turns each speech task into requests against it.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Final, TypeVar, cast, final

from skulk.shared.backends import (
    AUDIO_CPP_SPEECH_BUILD_LABEL,
    ENGINE_UNAVAILABLE_FAILURE_MARKER,
)
from skulk.shared.constants import SKULK_CACHE_HOME
from skulk.shared.models.model_cards import (
    AudioCardKind,
    AudioResponseFormat,
    ModelCard,
)
from skulk.shared.models.reference_voices import bundled_reference_voice_profile
from skulk.shared.types.audio import (
    AudioTranscriptionTaskParams,
    RealtimeAudioInputFrame,
    RealtimeAudioTranscriptionTaskParams,
    SpeechSynthesisTaskParams,
)
from skulk.shared.types.common import ModelId
from skulk.shared.types.events import Event
from skulk.shared.types.tasks import (
    AudioTranscription,
    LoadModel,
    RealtimeAudioTranscription,
    SpeechSynthesis,
    Task,
    TaskId,
)
from skulk.shared.types.worker.instances import BoundInstance
from skulk.shared.types.worker.runners import RunnerLoading, RunnerReady
from skulk.utils.channels import MpReceiver, MpSender
from skulk.worker.runner.audio_cpp_speech.client import (
    STREAM_FLUSH_SILENCE_SECONDS,
    AudioCppSpeechClient,
    LiveTranscription,
)
from skulk.worker.runner.audio_cpp_speech.codec import (
    append_silence,
    encode_pcm16,
    to_wav,
)
from skulk.worker.runner.audio_cpp_speech.gguf import read_audio_cpp_family
from skulk.worker.runner.audio_cpp_speech.server import (
    PRIMARY_MODEL_ID,
    STREAMING_MODEL_ID,
    AudioCppSpeechServer,
    SpeechServerKind,
)
from skulk.worker.runner.bootstrap import logger
from skulk.worker.runner.speech.shell import (
    RealtimeSession,
    SpeechRunnerShell,
    TranscriptionResult,
    TranscriptionSegment,
    emit_partial_transcription_chunk,
    emit_streaming_audio_chunks,
    emit_streaming_terminal_audio_chunk,
)

_DEFAULT_STT_SAMPLE_RATE: Final = 16000
_STREAM_SEGMENT_SECONDS: Final = 0.5
"""Shortest audio an encoded stream segment holds. Raw PCM is passed on as it
arrives; a container format costs one encoder run per segment."""

_SYNTHESIS_OPTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("lang_code", "language"),
    ("max_tokens", "max_tokens"),
    ("temperature", "temperature"),
    ("top_p", "top_p"),
    ("top_k", "top_k"),
    ("repetition_penalty", "repetition_penalty"),
    ("seed", "seed"),
    ("instruct", "instruct"),
)
"""Skulk synthesis parameter, and the audio.cpp request option it becomes when
the model family's spec declares that option."""

_GREEDY_TEMPERATURE_FLOOR: Final = 1e-5
"""Temperature sent for a greedy request to a family that has no greedy switch.

A temperature of zero asks for greedy decoding, which the MLX speech engine
honours. audio.cpp families refuse zero while they sample: Qwen3 TTS has
``do_sample`` switches to turn sampling off, but Fish Audio only accepts a
temperature above zero. Its request gets this floor, which its sampler divides
by, plus ``top_k`` 1: the fallback sampler Fish Audio switches to for repeated
tokens uses a fixed temperature, so only the top-k limit makes both samplers
pick the most likely token.
"""

_STREAM_POLL_SECONDS: Final = 0.1
_STREAM_QUEUE_ITEMS: Final = 32
"""Pieces of a server stream held for a caller that has not taken them yet."""
_STREAM_CANCEL_GRACE_SECONDS: Final = 1.0
"""How long an abandoned stream may stay silent before its server is restarted.

A stream that is delivering is cancelled by dropping its connection at its
next piece. One that sends nothing for this long after it was abandoned is
stuck inside the server, which cannot be interrupted over HTTP, so the server
is replaced.
"""

_Result = TypeVar("_Result")
_Item = TypeVar("_Item")


def speech_compute(resolved_backend: str | None) -> str:
    """Return the audio.cpp backend for a placed lane.

    An unstamped shard, or one stamped with the bare engine, takes the best
    lane this node advertises.

    Raises:
        RuntimeError: The placed lane is not a speech lane, or this node no
            longer advertises it.
    """
    from skulk.shared.backends import probe_node_backends

    tags = probe_node_backends()
    if resolved_backend is None or resolved_backend == "audio_cpp_speech":
        for compute in ("cuda", "vulkan", "cpu"):
            if f"audio_cpp_speech-{compute}" in tags:
                return compute
        raise RuntimeError(
            f"{ENGINE_UNAVAILABLE_FAILURE_MARKER}: this node has no ready "
            "audio.cpp speech lane"
        )
    compute = resolved_backend.removeprefix("audio_cpp_speech-")
    if compute not in {"cpu", "vulkan", "cuda"} or compute == resolved_backend:
        raise RuntimeError(f"invalid speech placement backend {resolved_backend}")
    return compute


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def speech_binary_for_lane(compute: str, expected_build: str | None) -> Path:
    """Return the verified speech server that serves one placed lane.

    The lane's own executable is tried before the primary one. Each must
    still answer its probe with the lane's device, and must be the build the
    placement named when it named one. A verified cached package that this
    process has not wired yet is wired first, without any download.

    Raises:
        RuntimeError: No configured or cached server serves the lane. The
            message carries the engine-not-installed marker, so the worker
            gives the instance up instead of relaunching into the same gap.
    """
    from skulk.facts.probe import probe_audio_cpp_speech
    from skulk.provisioning.audio_cpp_speech import (
        bin_env_var_for_variant,
        is_managed_audio_cpp_speech_path,
        rehydrate_cached_audio_cpp_speech,
        verified_cached_audio_cpp_speech_binary,
    )

    rehydrate_cached_audio_cpp_speech()
    variables = tuple(
        dict.fromkeys(
            (
                bin_env_var_for_variant("vulkan" if compute == "vulkan" else "cuda")
                if compute in {"vulkan", "cuda"}
                else bin_env_var_for_variant("cpu"),
                bin_env_var_for_variant("cpu"),
            )
        )
    )
    problems: list[str] = []
    for variable in variables:
        configured = os.environ.get(variable, "").strip()
        if not configured:
            continue
        binary = Path(configured)
        # A server from Skulk's own cache runs only if every cached file,
        # bundled libraries included, still matches the pinned wheel.
        if is_managed_audio_cpp_speech_path(
            binary
        ) and not verified_cached_audio_cpp_speech_binary(binary):
            problems.append(f"{variable}: the cached package failed verification")
            continue
        probe = probe_audio_cpp_speech(str(binary))
        if probe.outcome != "ready" or compute not in probe.computes:
            problems.append(f"{variable}: {probe.detail or f'no {compute} device'}")
            continue
        if expected_build is not None:
            try:
                observed = f"{AUDIO_CPP_SPEECH_BUILD_LABEL}@sha256:{_file_sha256(binary)}"
            except OSError as error:
                problems.append(f"{variable}: {error}")
                continue
            if observed != expected_build:
                problems.append(f"{variable}: not the build this placement named")
                continue
        return binary
    raise RuntimeError(
        f"{ENGINE_UNAVAILABLE_FAILURE_MARKER}: no audio.cpp speech server on this "
        f"node serves the {compute} lane with the placed build"
        + (": " + "; ".join(problems) if problems else "")
    )


def request_option_names(model_specs: Path, family: str) -> frozenset[str]:
    """Return the request options one model family's pinned spec declares."""
    try:
        spec = cast(
            "object",
            json.loads((model_specs / f"{family}.json").read_text(encoding="utf-8")),
        )
    except (OSError, ValueError):
        return frozenset()
    if not isinstance(spec, dict):
        return frozenset()
    options = cast("dict[str, object]", spec).get("options")
    if not isinstance(options, dict):
        return frozenset()
    declared = cast("dict[str, object]", options).get("request")
    if not isinstance(declared, list):
        return frozenset()
    names: set[str] = set()
    for item in cast("list[object]", declared):
        if isinstance(item, dict):
            name = cast("dict[str, object]", item).get("name")
            if isinstance(name, str):
                names.add(name)
    return frozenset(names)


def synthesis_body(
    params: SpeechSynthesisTaskParams,
    *,
    option_names: frozenset[str],
    reference_path: Path | None,
    reference_text: str | None,
) -> dict[str, object]:
    """Build the audio.cpp speech request for one synthesis task.

    A reference recording, when there is one, is named by its server-local
    path. Model controls go in ``options`` only when the family's spec
    declares them, so a control a model does not have is left out instead of
    failing the request. A temperature of zero or below asks for greedy
    decoding: it turns ``do_sample`` (and ``subtalker_do_sample``) off where
    the family declares that switch, and otherwise becomes the smallest
    temperature the family accepts with ``top_k`` 1.
    """
    body: dict[str, object] = {"model": PRIMARY_MODEL_ID, "input": params.input_text}
    if reference_path is not None:
        body["voice_ref"] = str(reference_path)
        if reference_text:
            body["reference_text"] = reference_text
    elif params.voice:
        body["voice"] = params.voice
    if params.speed is not None and params.speed != 1:
        body["speed"] = params.speed
    options: dict[str, object] = {}
    for parameter, option in _SYNTHESIS_OPTIONS:
        value = cast("object", getattr(params, parameter))
        if value is not None and option in option_names:
            # The server reads large integer seeds exactly only from a string.
            options[option] = str(value) if option == "seed" else value
    temperature = options.get("temperature")
    if isinstance(temperature, (int, float)) and temperature <= 0:
        if "do_sample" in option_names:
            del options["temperature"]
            options["do_sample"] = False
            # Qwen3 TTS samples its remaining codebooks separately.
            if "subtalker_do_sample" in option_names:
                options["subtalker_do_sample"] = False
        else:
            options["temperature"] = _GREEDY_TEMPERATURE_FLOOR
            if "top_k" in option_names:
                options["top_k"] = 1
    if options:
        body["options"] = options
    return body


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


_CUE_MAX_WORDS: Final = 14
_CUE_MAX_SECONDS: Final = 7.0
_SENTENCE_END: Final = (".", "?", "!")


def _timed_entries(
    items: object, text_key: str, rate: float
) -> list[tuple[str, float | None, float | None]]:
    """Read the server's timed entries as text with start and end seconds."""
    entries: list[tuple[str, float | None, float | None]] = []
    if not isinstance(items, list):
        return entries
    for item in cast("list[object]", items):
        if not isinstance(item, dict):
            continue
        entry = cast("dict[str, object]", item)
        text = entry.get(text_key)
        start = _number(entry.get("start_sample"))
        end = _number(entry.get("end_sample"))
        entries.append(
            (
                text if isinstance(text, str) else "",
                None if start is None else start / rate,
                None if end is None else end / rate,
            )
        )
    return entries


def _word_spans(transcript: str, words: list[str]) -> list[tuple[int, int]] | None:
    """Locate each timed word in the transcript, whatever the spacing.

    Returns each word's start and end offset in ``transcript``, or ``None``
    when the words are not the transcript's own characters in order.
    """
    spans: list[tuple[int, int]] = []
    position = 0
    for word in words:
        start: int | None = None
        for letter in word:
            if letter.isspace():
                continue
            while position < len(transcript) and transcript[position].isspace():
                position += 1
            if position >= len(transcript) or transcript[position] != letter:
                return None
            if start is None:
                start = position
            position += 1
        spans.append((position, position) if start is None else (start, position))
    return spans


def _phrases_from_words(
    words: list[tuple[str, float | None, float | None]],
    transcript: str = "",
) -> list[TranscriptionSegment]:
    """Group timed words into phrase-length segments.

    A model that times words but reports no segments would otherwise give a
    subtitle one cue per word. A phrase ends at sentence punctuation, or when
    it reaches fourteen words or seven seconds.

    A phrase's text is cut from ``transcript`` when the words can be found in
    it. On hardware, Parakeet's word list joined a number to the word before
    it ("the14th", "March2026,") while its transcript had the spaces, so
    joining the words would put the fault into every subtitle.
    """
    segments: list[TranscriptionSegment] = []
    current: list[tuple[str, float | None, float | None]] = []
    spans = _word_spans(transcript, [word for word, _start, _end in words])
    taken = 0

    def close() -> None:
        nonlocal taken
        if not current:
            return
        first, last = taken, taken + len(current) - 1
        taken += len(current)
        segments.append(
            {
                "id": len(segments),
                "text": (
                    " ".join(word for word, _start, _end in current)
                    if spans is None
                    else transcript[spans[first][0] : spans[last][1]]
                ).strip(),
                "start": current[0][1],
                "end": current[-1][2],
            }
        )
        current.clear()

    for word in words:
        current.append(word)
        start, end = current[0][1], word[2]
        too_long = (
            start is not None and end is not None and end - start >= _CUE_MAX_SECONDS
        )
        if word[0].endswith(_SENTENCE_END) or len(current) >= _CUE_MAX_WORDS or too_long:
            close()
    close()
    return segments


def transcription_result(
    payload: dict[str, object], requested_language: str | None
) -> TranscriptionResult:
    """Convert the server's transcript JSON into Skulk's result shape.

    The model's own segments are used when it produced any; otherwise its
    timed words are grouped into phrases. Offsets arrive as sample counts and
    are converted to seconds with the rate the server states beside them. The
    server's per-word confidence is left out: the models run so far report
    zero for every word, which is not a measurement.
    """
    text = payload.get("text")
    language = payload.get("language")
    rate = _number(payload.get("sample_rate"))
    segments: list[TranscriptionSegment] = []
    if rate is not None and rate > 0:
        own = _timed_entries(payload.get("segments"), "text", rate)
        if own:
            segments = [
                {"id": index, "text": phrase, "start": start, "end": end}
                for index, (phrase, start, end) in enumerate(own)
            ]
        else:
            segments = _phrases_from_words(
                _timed_entries(payload.get("words"), "word", rate),
                text if isinstance(text, str) else "",
            )
    return (
        text.strip() if isinstance(text, str) else "",
        language if isinstance(language, str) else requested_language,
        segments,
    )


@final
class Runner(SpeechRunnerShell):
    """Runner process for one speech model served by an audio.cpp server."""

    realtime_unavailable_message = (
        "the mounted speech model has no streaming transcription mode"
    )

    def __init__(
        self,
        bound_instance: BoundInstance,
        event_sender: MpSender[Event],
        task_receiver: MpReceiver[Task],
        cancel_receiver: MpReceiver[TaskId],
        realtime_audio_receiver: MpReceiver[RealtimeAudioInputFrame] | None = None,
    ) -> None:
        self.server: AudioCppSpeechServer | None = None
        self.client: AudioCppSpeechClient | None = None
        self._kind: SpeechServerKind = "tts"
        self._streaming = False
        self._sample_rate = _DEFAULT_STT_SAMPLE_RATE
        self._option_names: frozenset[str] = frozenset()
        self._live: LiveTranscription | None = None
        self._live_task_id: TaskId | None = None
        self._bundled_voices: dict[str, Path] = {}
        super().__init__(
            bound_instance,
            event_sender,
            task_receiver,
            cancel_receiver,
            realtime_audio_receiver,
        )
        self.work_dir = SKULK_CACHE_HOME / "audio_cpp_speech" / str(self.runner_id)

    # Lifecycle

    def _release_model(self) -> None:
        """Stop the server; its process holds the model."""
        self._abort_live()
        if self.server is not None:
            self.server.teardown()
        self.server = None
        self.client = None

    def _require_loaded(self) -> None:
        """Refuse inference without a running server.

        A server that died is not restarted here: the error ends the runner,
        and the supervisor replaces it with a fresh load.
        """
        if self.server is None or self.client is None or not self.server.alive():
            tail = self.server.log_tail() if self.server is not None else ""
            raise RuntimeError(
                "the audio.cpp speech server is not running" + (f": {tail}" if tail else "")
            )

    def _client(self) -> AudioCppSpeechClient:
        if self.client is None:
            raise RuntimeError("the audio.cpp speech server is not running")
        return self.client

    def _load_model(self, task: LoadModel) -> None:
        """Start the pinned server for the placed lane with the staged model."""
        from skulk.download.download_utils import (
            build_model_path,
            resolve_artifact_file,
        )
        from skulk.provisioning.audio_cpp_speech import (
            AUDIO_CPP_SPEECH_FAMILIES,
            audio_cpp_speech_model_specs,
        )

        logger.info("audio.cpp speech runner loading")
        self.update_status(RunnerLoading())
        self.acknowledge_task(task)

        card: ModelCard = self.shard_metadata.model_card
        audio = card.audio
        if audio is None or audio.kind is None:
            raise RuntimeError(
                f"{card.model_id} does not declare whether it synthesizes or "
                "transcribes; the audio.cpp speech engine needs that from its card"
            )
        if not card.gguf_file:
            raise RuntimeError(
                f"{card.model_id} names no GGUF file for the audio.cpp speech engine"
            )
        compute = speech_compute(self.shard_metadata.resolved_backend)
        binary = speech_binary_for_lane(
            compute, self.shard_metadata.resolved_engine_build
        )
        model_specs = audio_cpp_speech_model_specs(binary)
        artifact_root = (
            card.artifact_bundle.root if card.artifact_bundle is not None else None
        )
        model_path = resolve_artifact_file(
            build_model_path(ModelId(card.model_id), card.source_revision, artifact_root),
            artifact_root,
            card.gguf_file,
        )
        # The file says which audio.cpp family it is. The card's ``family``
        # is Skulk's own word for a model line and is not consulted here.
        try:
            family = read_audio_cpp_family(model_path)
        except ValueError as error:
            raise RuntimeError(
                f"{card.model_id} cannot be served by the audio.cpp speech "
                f"engine: {error}"
            ) from error
        if family not in AUDIO_CPP_SPEECH_FAMILIES:
            raise RuntimeError(
                f"{card.model_id} is an audio.cpp {family!r} model, which the "
                "packaged speech server is not built with "
                f"(it has {', '.join(AUDIO_CPP_SPEECH_FAMILIES)})"
            )
        self._kind = "tts" if audio.kind == AudioCardKind.TextToSpeech else "stt"
        self._streaming = bool(audio.supports_streaming or audio.supports_realtime)
        if self._kind == "tts" and self._streaming and not audio.sample_rates:
            # The server's streamed audio is bare PCM with no rate attached,
            # and families differ (24 kHz, 44.1 kHz). A guess would play the
            # speech at the wrong speed without any error. A model that only
            # returns complete responses needs no declaration: each response
            # is a WAV that states its own rate.
            raise RuntimeError(
                f"{card.model_id} does not declare its output sample rate "
                "(audio.sample_rates); the audio.cpp speech engine cannot "
                "label streamed audio without it"
            )
        self._sample_rate = (
            audio.sample_rates[0] if audio.sample_rates else _DEFAULT_STT_SAMPLE_RATE
        )
        self._option_names = request_option_names(model_specs, family)
        self.server = AudioCppSpeechServer(
            binary=binary,
            model_specs=model_specs,
            model_path=model_path,
            family=family,
            kind=self._kind,
            streaming=self._streaming,
            backend=compute,
            work_dir=self.work_dir,
        )
        self.server.start()
        self.client = AudioCppSpeechClient(self.server.base_url, self.server.port or 0)
        self.current_status = RunnerReady()
        logger.info(
            f"audio.cpp speech runner ready on {compute} in "
            f"{time.time() - self.setup_start_time:.1f}s"
        )

    def _restart_server(self) -> None:
        """Replace the server after a request was abandoned inside it.

        A request the server is still computing cannot be cancelled over
        HTTP, and it holds the model until it finishes. Restarting frees the
        model for the next caller at the cost of one reload.
        """
        if self.server is None:
            return
        self.server.teardown()
        self.server.start()
        self.client = AudioCppSpeechClient(self.server.base_url, self.server.port or 0)

    def _cancellable(self, task_id: TaskId, call: Callable[[], _Result]) -> _Result | None:
        """Run one blocking request, watching for the task's cancellation.

        Returns the request's result, or ``None`` when the task was cancelled;
        the server is then restarted, because it is still computing.
        """
        results: list[_Result] = []
        errors: list[BaseException] = []

        def run() -> None:
            try:
                results.append(call())
            except BaseException as error:  # noqa: BLE001 - re-raised on the caller's thread
                errors.append(error)

        worker = threading.Thread(target=run, name="audio-cpp-speech-request", daemon=True)
        worker.start()
        while worker.is_alive():
            worker.join(timeout=0.1)
            if worker.is_alive() and self._is_cancelled(task_id):
                self._restart_server()
                return None
        if errors:
            raise errors[0]
        return results[0]

    def _stream_items(
        self, task_id: TaskId, stream: Generator[_Item, None, None]
    ) -> Iterator[_Item]:
        """Yield a server stream's items while watching for cancellation.

        Reading a stream blocks until the server sends something, so the
        stream is read on its own thread and the task's cancellation is
        polled here. The iterator ends as soon as the task is cancelled. The
        reader then drops the connection at its next item; if the server
        stays silent past the grace period, the request is stuck inside the
        server, which cannot be interrupted over HTTP, and the server is
        restarted. Errors from the stream are raised to the caller.
        """
        # Bounded, so a caller that is slow to encode or send also slows the
        # read from the server instead of letting audio pile up in memory.
        items: queue.Queue[tuple[str, object]] = queue.Queue(
            maxsize=_STREAM_QUEUE_ITEMS
        )
        stop = threading.Event()

        def offer(entry: tuple[str, object]) -> bool:
            """Hand one entry to the caller, giving up once it has left."""
            while not stop.is_set():
                try:
                    items.put(entry, timeout=_STREAM_POLL_SECONDS)
                except queue.Full:
                    continue
                return True
            return False

        def pump() -> None:
            try:
                with contextlib.closing(stream):
                    for item in stream:
                        if not offer(("item", item)):
                            return
                offer(("end", None))
            except BaseException as error:  # noqa: BLE001 - raised on the caller's thread
                offer(("error", error))

        reader = threading.Thread(
            target=pump, name="audio-cpp-speech-stream", daemon=True
        )
        reader.start()
        try:
            while not self._is_cancelled(task_id):
                try:
                    kind, value = items.get(timeout=_STREAM_POLL_SECONDS)
                except queue.Empty:
                    continue
                if kind == "item":
                    yield cast("_Item", value)
                elif kind == "end":
                    return
                else:
                    raise cast("BaseException", value)
        finally:
            stop.set()
            reader.join(timeout=_STREAM_CANCEL_GRACE_SECONDS)
            if reader.is_alive():
                self._restart_server()

    # Synthesis

    def _reference(
        self, params: SpeechSynthesisTaskParams
    ) -> tuple[Path | None, str | None, bool]:
        """Stage the request's reference recording as a WAV the server can read.

        Returns the WAV's path, its transcript, and whether the file belongs
        to this request alone and must be removed afterwards. A bundled voice
        is converted once and kept for the life of the runner.
        """
        if params.reference_voice_profile is not None:
            profile = bundled_reference_voice_profile(params.reference_voice_profile)
            staged = self._bundled_voices.get(profile.id)
            if staged is None or not staged.is_file():
                staged = self._stage_voice(
                    f"bundled-{profile.sha256[:32]}.wav",
                    to_wav(profile.audio_path.read_bytes()),
                )
                self._bundled_voices[profile.id] = staged
            return staged, profile.transcript, False
        data = params.reference_audio_data
        if data is None and params.reference_audio is not None:
            data = Path(params.reference_audio).read_bytes()
        if data is None:
            return None, None, False
        wav = to_wav(data)
        staged = self._stage_voice(
            f"request-{hashlib.sha256(wav).hexdigest()[:32]}-{os.getpid()}.wav", wav
        )
        return staged, params.reference_text, True

    def _stage_voice(self, name: str, wav: bytes) -> Path:
        """Write a reference recording where only this account can read it.

        A caller's uploaded voice is personal. The directory admits its owner
        only, and the file is created with owner-only permissions whatever
        the process's umask is.
        """
        voices = self.work_dir / "voices"
        staged = voices / name
        if sys.platform == "win32":
            from skulk.utils.runtime_files import private_directory, write_private

            private_directory(voices)
            write_private(staged, wav)
            return staged
        voices.mkdir(mode=0o700, parents=True, exist_ok=True)
        voices.chmod(0o700)
        descriptor = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(wav)
        staged.chmod(0o600)
        return staged

    def _run_tts(self, task: SpeechSynthesis) -> tuple[bytes, int]:
        """Synthesize the whole response and encode it once."""
        params = task.task_params
        client = self._client()
        reference_path, reference_text, request_scoped = self._reference(params)
        try:
            body = synthesis_body(
                params,
                option_names=self._option_names,
                reference_path=reference_path,
                reference_text=reference_text,
            )
            sample_rate = self._sample_rate
            if self._streaming:
                pieces = list(
                    self._stream_items(task.task_id, client.synthesize_stream(body))
                )
                if self._is_cancelled(task.task_id):
                    return b"", sample_rate
                pcm = b"".join(pieces)
            else:
                result = self._cancellable(
                    task.task_id, lambda: client.synthesize(body)
                )
                if result is None:
                    return b"", sample_rate
                pcm, sample_rate = result
            if not pcm:
                raise ValueError("No audio generated")
            return encode_pcm16(pcm, sample_rate, params.response_format), sample_rate
        finally:
            if request_scoped and reference_path is not None:
                with contextlib.suppress(OSError):
                    reference_path.unlink()

    def _stream_tts(self, task: SpeechSynthesis, model_id: ModelId) -> None:
        """Emit encoded audio segments as the server produces them."""
        params = task.task_params
        client = self._client()
        reference_path, reference_text, request_scoped = self._reference(params)
        sample_rate = self._sample_rate
        chunk_index = 0
        pending = bytearray()
        threshold = (
            1
            if params.response_format == AudioResponseFormat.Pcm
            else int(sample_rate * 2 * _STREAM_SEGMENT_SECONDS)
        )

        def flush() -> None:
            nonlocal chunk_index
            # Keep whole samples together: a segment never ends mid-sample.
            usable = len(pending) - (len(pending) % 2)
            if usable == 0:
                return
            segment = bytes(pending[:usable])
            del pending[:usable]
            chunk_index = emit_streaming_audio_chunks(
                event_sender=self.event_sender,
                command_id=task.command_id,
                model_id=model_id,
                encoded_audio=encode_pcm16(segment, sample_rate, params.response_format),
                response_format=params.response_format,
                sample_rate=sample_rate,
                chunk_index=chunk_index,
                is_final=False,
            )

        try:
            body = synthesis_body(
                params,
                option_names=self._option_names,
                reference_path=reference_path,
                reference_text=reference_text,
            )
            if self._streaming:
                for piece in self._stream_items(
                    task.task_id, client.synthesize_stream(body)
                ):
                    pending.extend(piece)
                    if len(pending) >= threshold:
                        flush()
                if self._is_cancelled(task.task_id):
                    return
            else:
                result = self._cancellable(
                    task.task_id, lambda: client.synthesize(body)
                )
                if result is None:
                    return
                pcm, sample_rate = result
                pending.extend(pcm)
            flush()
            if self._is_cancelled(task.task_id):
                return
            if chunk_index == 0:
                raise ValueError("No audio generated")
            emit_streaming_terminal_audio_chunk(
                event_sender=self.event_sender,
                command_id=task.command_id,
                model_id=model_id,
                response_format=params.response_format,
                sample_rate=sample_rate,
                chunk_index=chunk_index,
            )
        finally:
            if request_scoped and reference_path is not None:
                with contextlib.suppress(OSError):
                    reference_path.unlink()

    # Transcription

    def _uploaded_wav(
        self, params: AudioTranscriptionTaskParams, *, sample_rate: int | None = None
    ) -> bytes:
        """Verify the uploaded recording and return it as WAV.

        Args:
            params: The transcription request.
            sample_rate: Resample to this rate and one channel. ``None`` lets
                a complete WAV through at its own rate, which a whole-file
                entry accepts; a recording that has to be converted anyway is
                converted straight to the model's rate, which keeps a long
                compressed recording as small as the model needs.
        """
        if params.audio_data is None:
            raise ValueError("No audio payload received")
        try:
            audio = base64.b64decode(params.audio_data.encode("ascii"), validate=True)
        except binascii.Error as error:
            raise ValueError("Invalid base64 audio payload") from error
        if hashlib.sha256(audio).hexdigest() != params.audio_sha256:
            raise ValueError("Audio payload checksum mismatch")
        return to_wav(audio, sample_rate=sample_rate, converted_rate=self._sample_rate)

    @staticmethod
    def _recognition_context(params: AudioTranscriptionTaskParams) -> str | None:
        return next(
            (text for text in (params.prompt, params.context, params.text) if text),
            None,
        )

    def _run_stt(self, task: AudioTranscription) -> TranscriptionResult:
        """Transcribe the uploaded recording in one request."""
        params = task.task_params
        if params.translate_to_english:
            raise ValueError(
                "the audio.cpp speech engine does not translate; mount a "
                "translation-capable model on a node that serves it"
            )
        client = self._client()
        wav = self._uploaded_wav(params)
        # Always the detailed route: it returns the same text plus the
        # language and timings the model produced, which the API needs for
        # subtitle and verbose formats whether or not the caller set a flag.
        payload = self._cancellable(
            task.task_id,
            lambda: client.transcribe(
                model=PRIMARY_MODEL_ID,
                wav=wav,
                language=params.language,
                prompt=self._recognition_context(params),
                details=True,
            ),
        )
        if payload is None:
            return "", None, []
        return transcription_result(payload, params.language)

    def _stream_stt(self, task: AudioTranscription) -> None:
        """Emit transcript deltas for the uploaded recording as they decode."""
        params = task.task_params
        if self._kind != "stt" or not self._streaming:
            raise RuntimeError(self.realtime_unavailable_message)
        client = self._client()
        # A whole-file entry resamples what it is given. A streaming entry
        # does not: on hardware, Parakeet's refused a 24 kHz recording with
        # "buffered streaming requires mono 16 kHz audio".
        wav = append_silence(
            self._uploaded_wav(params, sample_rate=self._sample_rate),
            STREAM_FLUSH_SILENCE_SECONDS,
        )
        stream = client.transcribe_stream(
            model=STREAMING_MODEL_ID,
            wav=wav,
            language=params.language,
            prompt=self._recognition_context(params),
        )
        for delta in self._stream_items(task.task_id, stream):
            emit_partial_transcription_chunk(
                event_sender=self.event_sender,
                command_id=task.command_id,
                model_id=self.shard_metadata.model_card.model_id,
                text=delta,
            )

    def _abort_live(self) -> None:
        live, self._live = self._live, None
        if live is not None:
            live.abort()

    def _open_realtime_session(
        self, params: RealtimeAudioTranscriptionTaskParams
    ) -> Callable[[], RealtimeSession] | None:
        """Open a live transcription on the model's streaming entry."""
        _ = params
        if self._kind != "stt" or not self._streaming:
            return None
        client = self._client()

        def open_session() -> RealtimeSession:
            task_id = self._live_task_id
            self._live = client.open_live(
                model=STREAMING_MODEL_ID,
                sample_rate=self._sample_rate,
                cancelled=(
                    (lambda: self._is_cancelled(task_id))
                    if task_id is not None
                    else None
                ),
            )
            return self._live

        return open_session

    def _abandon_realtime_session(self, session: RealtimeSession) -> None:
        """Drop a failed or cancelled live session at once.

        Closing it would first send the flush silence and wait for the server
        to take it, which is wasted on a session nobody will read and can
        stall when the server is the reason the task failed.
        """
        _ = session
        self._abort_live()

    def _transcribe_realtime(self, task: RealtimeAudioTranscription) -> None:
        """Run the shared realtime loop, then drop the connection it used."""
        self._live_task_id = task.task_id
        try:
            super()._transcribe_realtime(task)
        finally:
            self._live_task_id = None
            self._abort_live()
