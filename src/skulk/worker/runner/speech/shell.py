"""Engine-neutral shell shared by every single-node speech runner.

A speech runner has two halves. This module holds the half that does not
depend on which engine holds the model: the task loop, status and cancellation
bookkeeping, tracing, error reporting, realtime frame sequencing, and the
data-plane chunk shapes. An engine supplies the other half by subclassing
:class:`SpeechRunnerShell` and implementing the hooks that load a model and
produce audio or text.

The split exists so a second engine can serve the same speech tasks without a
second copy of the lifecycle. Chunk order and content for a given engine result
are decided here, which keeps every engine on one output contract.
"""

from __future__ import annotations

import base64
import contextlib
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import Protocol

import numpy as np
from anyio import ClosedResourceError, EndOfStream, WouldBlock

from skulk.shared.constants import SKULK_MAX_CHUNK_SIZE
from skulk.shared.models.model_cards import AudioResponseFormat
from skulk.shared.tracing import (
    begin_trace_session,
    bind_trace_session,
    pop_trace_session,
    record_trace_marker,
    trace,
)
from skulk.shared.types.audio import (
    RealtimeAudioInputFrame,
    RealtimeAudioTranscriptionTaskParams,
)
from skulk.shared.types.chunks import AudioChunk, ErrorChunk, TranscriptionChunk
from skulk.shared.types.common import CommandId, ModelId
from skulk.shared.types.events import (
    ChunkGenerated,
    Event,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
    TraceEventData,
    TracesCollected,
)
from skulk.shared.types.tasks import (
    CANCEL_ALL_TASKS,
    AudioTranscription,
    LoadModel,
    RealtimeAudioTranscription,
    Shutdown,
    SpeechSynthesis,
    Task,
    TaskId,
    TaskStatus,
)
from skulk.shared.types.worker.instances import BoundInstance
from skulk.shared.types.worker.runners import (
    RunnerIdle,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerShuttingDown,
    RunnerStatus,
)
from skulk.utils.channels import MpReceiver, MpSender
from skulk.worker.runner.bootstrap import logger

AUDIO_BINARY_CHUNK_SIZE = max(1, (SKULK_MAX_CHUNK_SIZE // 4) * 3)

TranscriptionSegment = dict[str, str | int | float | bool | None]
"""One transcript segment as the API formats it."""

TranscriptionResult = tuple[str, str | None, list[TranscriptionSegment]]
"""Transcript text, detected or requested language, and segments."""


class RealtimeSession(Protocol):
    """An incremental transcription session one engine holds for one call.

    The shell feeds mono float samples at ``input_sample_rate`` and asks for
    text after every frame. After ``close`` it keeps calling ``step`` until
    ``done`` is true, so an engine that decodes behind the audio can deliver
    the words it still owes.
    """

    @property
    def input_sample_rate(self) -> int:
        """Sample rate, in hertz, the session expects from ``feed``."""
        ...

    @property
    def done(self) -> bool:
        """Whether every word for the closed input has been returned."""
        ...

    def feed(self, samples: np.ndarray) -> None:
        """Append mono float32 samples to the session's input."""
        ...

    def step(self, *, max_decode_tokens: int) -> Iterable[object]:
        """Return the text deltas that are ready, decoding at most this much."""
        ...

    def close(self) -> None:
        """Mark the end of input; later ``step`` calls drain what is left."""
        ...


def base64_audio_parts(encoded_audio: bytes) -> list[str]:
    """Split encoded audio bytes into independently decodable base64 chunks."""
    if not encoded_audio:
        raise ValueError("No audio generated")
    return [
        base64.b64encode(
            encoded_audio[index : index + AUDIO_BINARY_CHUNK_SIZE]
        ).decode("ascii")
        for index in range(0, len(encoded_audio), AUDIO_BINARY_CHUNK_SIZE)
    ]


def emit_audio_chunks(
    *,
    event_sender: MpSender[Event],
    command_id: CommandId,
    model_id: ModelId,
    encoded_audio: bytes,
    response_format: AudioResponseFormat,
    sample_rate: int,
) -> None:
    """Emit encoded audio bytes as terminal data-plane chunks."""
    data_chunks = base64_audio_parts(encoded_audio)
    for chunk_index, chunk_data in enumerate(data_chunks):
        is_last = chunk_index == len(data_chunks) - 1
        event_sender.send(
            ChunkGenerated(
                command_id=command_id,
                chunk=AudioChunk(
                    model=model_id,
                    data=chunk_data,
                    chunk_index=chunk_index,
                    total_chunks=len(data_chunks),
                    format=response_format,
                    sample_rate=sample_rate,
                    finish_reason="stop" if is_last else None,
                ),
            )
        )


def emit_streaming_audio_chunks(
    *,
    event_sender: MpSender[Event],
    command_id: CommandId,
    model_id: ModelId,
    encoded_audio: bytes,
    response_format: AudioResponseFormat,
    sample_rate: int,
    chunk_index: int,
    is_final: bool,
) -> int:
    """Emit one streaming TTS segment as one or more audio data-plane chunks."""
    data_chunks = base64_audio_parts(encoded_audio)
    next_index = chunk_index
    for data_part_index, chunk_data in enumerate(data_chunks):
        is_last_part = data_part_index == len(data_chunks) - 1
        event_sender.send(
            ChunkGenerated(
                command_id=command_id,
                chunk=AudioChunk(
                    model=model_id,
                    data=chunk_data,
                    chunk_index=next_index,
                    total_chunks=None,
                    format=response_format,
                    sample_rate=sample_rate,
                    is_partial=not (is_final and is_last_part),
                    finish_reason="stop" if is_final and is_last_part else None,
                ),
            )
        )
        next_index += 1
    return next_index


def emit_streaming_terminal_audio_chunk(
    *,
    event_sender: MpSender[Event],
    command_id: CommandId,
    model_id: ModelId,
    response_format: AudioResponseFormat,
    sample_rate: int,
    chunk_index: int,
) -> None:
    """Emit a zero-byte terminal marker after streamed TTS audio segments."""
    event_sender.send(
        ChunkGenerated(
            command_id=command_id,
            chunk=AudioChunk(
                model=model_id,
                data="",
                chunk_index=chunk_index,
                total_chunks=None,
                format=response_format,
                sample_rate=sample_rate,
                is_partial=False,
                finish_reason="stop",
            ),
        )
    )


def emit_transcription_chunk(
    *,
    event_sender: MpSender[Event],
    command_id: CommandId,
    model_id: ModelId,
    text: str,
    language: str | None,
    segments: list[TranscriptionSegment],
) -> None:
    """Emit one terminal transcript chunk for a completed STT request."""
    event_sender.send(
        ChunkGenerated(
            command_id=command_id,
            chunk=TranscriptionChunk(
                model=model_id,
                text=text,
                language=language,
                segments=segments,
                finish_reason="stop",
            ),
        )
    )


def emit_partial_transcription_chunk(
    *,
    event_sender: MpSender[Event],
    command_id: CommandId,
    model_id: ModelId,
    text: str,
) -> None:
    """Emit one non-terminal delta from a true realtime STT session."""

    event_sender.send(
        ChunkGenerated(
            command_id=command_id,
            chunk=TranscriptionChunk(
                model=model_id,
                text=text,
                is_partial=True,
            ),
        )
    )


def resample_pcm16(data: bytes, *, from_rate: int, to_rate: int) -> np.ndarray:
    """Decode mono PCM16 and linearly resample to the model session rate."""

    pcm16 = np.frombuffer(data, dtype=np.int16)
    samples = pcm16.astype(np.float32) / 32768.0
    if from_rate == to_rate or samples.size == 0:
        return samples
    output_size = int(round(samples.size * to_rate / from_rate))
    if output_size <= 1:
        return samples[:output_size].astype(np.float32, copy=False)
    source = np.linspace(0.0, 1.0, num=samples.size, endpoint=False, dtype=np.float64)
    target = np.linspace(0.0, 1.0, num=output_size, endpoint=False, dtype=np.float64)
    return np.interp(target, source, samples).astype(np.float32)


def audio_upload_suffix(filename: str | None, content_type: str | None) -> str:
    """Pick a stable temp-file suffix for audio decoders that inspect extensions."""
    if filename is not None:
        _, suffix = os.path.splitext(filename)
        if suffix:
            return suffix
    return {
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/mpeg": ".mp3",
        "audio/mp3": ".mp3",
        "audio/flac": ".flac",
        "audio/ogg": ".ogg",
        "audio/webm": ".webm",
        "audio/mp4": ".mp4",
        "audio/x-m4a": ".m4a",
    }.get(content_type or "", ".audio")


class SpeechRunnerShell(ABC):
    """Task loop and output contract of a single-node speech runner.

    A subclass owns one engine. It loads the model, turns a synthesis task into
    encoded audio, turns a transcription task into text, and may open a
    realtime session. Everything a caller can observe besides that content is
    produced here.
    """

    realtime_unavailable_message = (
        "mounted STT model does not expose a realtime streaming session"
    )
    """Error text sent when ``_open_realtime_session`` returns ``None``."""

    def __init__(
        self,
        bound_instance: BoundInstance,
        event_sender: MpSender[Event],
        task_receiver: MpReceiver[Task],
        cancel_receiver: MpReceiver[TaskId],
        realtime_audio_receiver: MpReceiver[RealtimeAudioInputFrame] | None = None,
    ) -> None:
        self.event_sender = event_sender
        self.task_receiver = task_receiver
        self.cancel_receiver = cancel_receiver
        self.realtime_audio_receiver = realtime_audio_receiver
        self.bound_instance = bound_instance

        self.instance, self.runner_id, self.shard_metadata = (
            bound_instance.instance,
            bound_instance.bound_runner_id,
            bound_instance.bound_shard,
        )

        if self.shard_metadata.world_size != 1:
            raise RuntimeError(
                "Speech runner requires single-node placement, got "
                f"world_size={self.shard_metadata.world_size}"
            )
        self.setup_start_time = time.time()
        self.cancelled_tasks = set[TaskId]()
        self.current_status: RunnerStatus = RunnerIdle()
        self.seen = set[TaskId]()
        self._task_failed = False
        self.update_status(RunnerIdle())

    @abstractmethod
    def _load_model(self, task: LoadModel) -> None:
        """Load the staged model and leave ``current_status`` at ready."""

    @abstractmethod
    def _release_model(self) -> None:
        """Drop the loaded model during shutdown."""

    @abstractmethod
    def _require_loaded(self) -> None:
        """Raise when an inference task arrives before a model is loaded."""

    @abstractmethod
    def _run_tts(self, task: SpeechSynthesis) -> tuple[bytes, int]:
        """Return the complete encoded response and its sample rate."""

    @abstractmethod
    def _stream_tts(self, task: SpeechSynthesis, model_id: ModelId) -> None:
        """Emit encoded audio segments as the engine produces them."""

    @abstractmethod
    def _run_stt(self, task: AudioTranscription) -> TranscriptionResult:
        """Transcribe the uploaded audio and return the complete result."""

    @abstractmethod
    def _stream_stt(self, task: AudioTranscription) -> None:
        """Emit transcript deltas for the uploaded audio as they are decoded."""

    @abstractmethod
    def _open_realtime_session(
        self, params: RealtimeAudioTranscriptionTaskParams
    ) -> Callable[[], RealtimeSession] | None:
        """Return a function that opens a realtime session, or ``None``.

        ``None`` means the loaded model cannot transcribe incrementally. The
        returned function runs inside the task's error handling, so a session
        that fails to open is reported to the caller like any other failure.
        """

    def update_status(self, status: RunnerStatus) -> None:
        """Publish the runner's current lifecycle status."""
        self.current_status = status
        self.event_sender.send(
            RunnerStatusUpdated(
                runner_id=self.runner_id, runner_status=self.current_status
            )
        )

    def send_task_status(self, task: Task, status: TaskStatus) -> None:
        """Publish a task status update."""
        self.event_sender.send(
            TaskStatusUpdated(task_id=task.task_id, task_status=status)
        )

    def acknowledge_task(self, task: Task) -> None:
        """Tell the worker this runner accepted the task."""
        self.event_sender.send(TaskAcknowledged(task_id=task.task_id))

    def _drain_cancellations(self) -> None:
        while True:
            try:
                cancelled = self.cancel_receiver.receive_nowait()
            except WouldBlock:
                break
            self.cancelled_tasks.add(cancelled)

    def _is_cancelled(self, task_id: TaskId) -> bool:
        self._drain_cancellations()
        return (
            task_id in self.cancelled_tasks or CANCEL_ALL_TASKS in self.cancelled_tasks
        )

    def main(self) -> None:
        """Run the speech task loop until shutdown."""
        with self.task_receiver as tasks:
            for task in tasks:
                if task.task_id in self.seen:
                    logger.warning("repeat speech task - potential error")
                    continue
                self.seen.add(task.task_id)
                self.cancelled_tasks.discard(CANCEL_ALL_TASKS)
                self._task_failed = False
                self.send_task_status(task, TaskStatus.Running)
                self.handle_task(task)
                was_cancelled = self._is_cancelled(task.task_id)
                if was_cancelled:
                    self.send_task_status(task, TaskStatus.Cancelled)
                elif self._task_failed:
                    self.send_task_status(task, TaskStatus.Failed)
                else:
                    self.send_task_status(task, TaskStatus.Complete)
                self.update_status(self.current_status)

                if isinstance(self.current_status, RunnerShutdown):
                    break

    def handle_task(self, task: Task) -> None:
        """Execute one lifecycle or speech inference task."""
        match task:
            case LoadModel() if isinstance(self.current_status, RunnerIdle):
                self._load_model(task)
            case SpeechSynthesis() if isinstance(self.current_status, RunnerReady):
                self._synthesize(task)
            case AudioTranscription() if isinstance(self.current_status, RunnerReady):
                self._transcribe(task)
            case RealtimeAudioTranscription() if isinstance(
                self.current_status, RunnerReady
            ):
                self._transcribe_realtime(task)
            case Shutdown():
                logger.info("speech runner shutting down")
                self.update_status(RunnerShuttingDown())
                self.acknowledge_task(task)
                self._release_model()
                self.current_status = RunnerShutdown()
            case _:
                raise RuntimeError(
                    "speech runner received unsupported task "
                    f"{task.__class__.__name__} in status "
                    f"{self.current_status.__class__.__name__}"
                )

    def _send_collected_traces(self, task_id: TaskId) -> None:
        """Hand the finished task's trace events to the supervisor."""
        traces = pop_trace_session(task_id)
        self.event_sender.send(
            TracesCollected(
                task_id=task_id,
                rank=self.shard_metadata.device_rank,
                traces=[
                    TraceEventData(
                        name=trace_event.name,
                        start_us=trace_event.start_us,
                        duration_us=trace_event.duration_us,
                        rank=trace_event.rank,
                        category=trace_event.category,
                        node_id=trace_event.node_id,
                        model_id=trace_event.model_id,
                        task_kind=trace_event.task_kind,
                        tags=list(trace_event.tags),
                        attrs=trace_event.attrs,
                    )
                    for trace_event in traces
                ],
            )
        )

    def _synthesize(self, task: SpeechSynthesis) -> None:
        """Run one text-to-speech task and emit audio chunks."""
        self.update_status(RunnerRunning())
        self.acknowledge_task(task)
        self._require_loaded()
        model_id = self.shard_metadata.model_card.model_id

        if task.trace_enabled:
            begin_trace_session(
                task.task_id,
                rank=self.shard_metadata.device_rank,
                node_id=str(self.bound_instance.bound_node_id),
                model_id=str(model_id),
                task_kind="speech",
                tags=["tts"],
            )
            record_trace_marker(
                "queued",
                self.shard_metadata.device_rank,
                task_id=task.task_id,
            )

        try:
            with bind_trace_session(task.task_id), trace(
                "tts_generate", self.shard_metadata.device_rank, "speech"
            ):
                if task.task_params.stream:
                    self._stream_tts(task, model_id)
                    encoded_audio: bytes | None = None
                    sample_rate: int | None = None
                else:
                    encoded_audio, sample_rate = self._run_tts(task)
            if self._is_cancelled(task.task_id):
                return
            if task.trace_enabled:
                record_trace_marker(
                    "finish",
                    self.shard_metadata.device_rank,
                    task_id=task.task_id,
                )
            if encoded_audio is not None and sample_rate is not None:
                emit_audio_chunks(
                    event_sender=self.event_sender,
                    command_id=task.command_id,
                    model_id=model_id,
                    encoded_audio=encoded_audio,
                    response_format=task.task_params.response_format,
                    sample_rate=sample_rate,
                )
        except Exception as exc:
            self._task_failed = True
            if task.trace_enabled:
                record_trace_marker(
                    "error",
                    self.shard_metadata.device_rank,
                    task_id=task.task_id,
                    tags=["error"],
                    attrs={"message": str(exc)},
                )
            logger.opt(exception=exc).warning("speech synthesis failed")
            self.event_sender.send(
                ChunkGenerated(
                    command_id=task.command_id,
                    chunk=ErrorChunk(
                        model=model_id,
                        error_message=str(exc),
                    ),
                )
            )
        finally:
            if task.trace_enabled:
                self._send_collected_traces(task.task_id)
            self.current_status = RunnerReady()

    def _transcribe(self, task: AudioTranscription) -> None:
        """Run one non-streaming speech-to-text task and emit transcript output."""
        self.update_status(RunnerRunning())
        self.acknowledge_task(task)
        self._require_loaded()
        model_id = self.shard_metadata.model_card.model_id

        if task.trace_enabled:
            begin_trace_session(
                task.task_id,
                rank=self.shard_metadata.device_rank,
                node_id=str(self.bound_instance.bound_node_id),
                model_id=str(model_id),
                task_kind="speech",
                tags=["stt"],
            )
            record_trace_marker(
                "queued",
                self.shard_metadata.device_rank,
                task_id=task.task_id,
            )

        try:
            with bind_trace_session(task.task_id), trace(
                "stt_generate", self.shard_metadata.device_rank, "speech"
            ):
                if task.task_params.stream:
                    self._stream_stt(task)
                    text = ""
                    language = None
                    segments: list[TranscriptionSegment] = []
                else:
                    text, language, segments = self._run_stt(task)
            if self._is_cancelled(task.task_id):
                return
            if task.trace_enabled:
                record_trace_marker(
                    "finish",
                    self.shard_metadata.device_rank,
                    task_id=task.task_id,
                )
            emit_transcription_chunk(
                event_sender=self.event_sender,
                command_id=task.command_id,
                model_id=model_id,
                text=text,
                language=language,
                segments=segments,
            )
        except Exception as exc:
            self._task_failed = True
            if task.trace_enabled:
                record_trace_marker(
                    "error",
                    self.shard_metadata.device_rank,
                    task_id=task.task_id,
                    tags=["error"],
                    attrs={"message": str(exc)},
                )
            logger.opt(exception=exc).warning("speech transcription failed")
            self.event_sender.send(
                ChunkGenerated(
                    command_id=task.command_id,
                    chunk=ErrorChunk(
                        model=model_id,
                        error_message=str(exc),
                    ),
                )
            )
        finally:
            if task.trace_enabled:
                self._send_collected_traces(task.task_id)
            self.current_status = RunnerReady()

    def _receive_realtime_frame(
        self,
        command_id: CommandId,
    ) -> RealtimeAudioInputFrame | None:
        """Receive the next frame for the runner's single active STT call."""
        try:
            if self.realtime_audio_receiver is None:
                raise RuntimeError("speech runner has no realtime audio IPC receiver")
            frame = self.realtime_audio_receiver.receive_timeout(0.1)
        except WouldBlock:
            return None
        except (ClosedResourceError, EndOfStream) as exc:
            raise RuntimeError("realtime audio IPC closed during session") from exc
        if frame.command_id == command_id:
            return frame
        # Admission permits only one realtime call per serving runner. Retaining
        # a stale frame from a cancelled/previous command would have no future
        # consumer and could amplify IPC backpressure across later sessions.
        logger.debug(
            "Dropping realtime audio frame for inactive command "
            f"{frame.command_id} while serving {command_id}"
        )
        return None

    def _emit_realtime_deltas(
        self,
        task: RealtimeAudioTranscription,
        model_id: ModelId,
        deltas: Iterable[object],
        full_text: list[str],
    ) -> None:
        """Send each non-empty delta and keep it for the final transcript."""
        for delta in deltas:
            text = str(delta)
            if not text:
                continue
            full_text.append(text)
            emit_partial_transcription_chunk(
                event_sender=self.event_sender,
                command_id=task.command_id,
                model_id=model_id,
                text=text,
            )

    def _transcribe_realtime(self, task: RealtimeAudioTranscription) -> None:
        """Feed PCM frames into the engine's incremental streaming session."""

        self.update_status(RunnerRunning())
        self.acknowledge_task(task)
        self._require_loaded()
        model_id = self.shard_metadata.model_card.model_id
        params = task.task_params
        open_session = self._open_realtime_session(params)
        if open_session is None:
            self._task_failed = True
            self.event_sender.send(
                ChunkGenerated(
                    command_id=task.command_id,
                    chunk=ErrorChunk(
                        model=model_id,
                        error_message=self.realtime_unavailable_message,
                    ),
                )
            )
            self.current_status = RunnerReady()
            return

        session: RealtimeSession | None = None
        full_text: list[str] = []
        expected_sequence = 1
        completed = False
        try:
            session = open_session()
            input_sample_rate = int(session.input_sample_rate)
            while True:
                if self._is_cancelled(task.task_id):
                    return
                frame = self._receive_realtime_frame(task.command_id)
                if frame is None:
                    continue
                if frame.sequence != expected_sequence:
                    raise RuntimeError(
                        "realtime audio sequence mismatch: expected "
                        f"{expected_sequence}, received {frame.sequence}"
                    )
                expected_sequence += 1
                if frame.kind == "cancelled":
                    self.cancelled_tasks.add(task.task_id)
                    return
                if frame.kind == "completed":
                    session.close()
                    for _ in range(4096):
                        self._emit_realtime_deltas(
                            task,
                            model_id,
                            session.step(max_decode_tokens=16),
                            full_text,
                        )
                        if bool(session.done):
                            completed = True
                            break
                        if self._is_cancelled(task.task_id):
                            return
                    if not completed:
                        raise RuntimeError(
                            "realtime STT session did not finish after input close"
                        )
                    emit_transcription_chunk(
                        event_sender=self.event_sender,
                        command_id=task.command_id,
                        model_id=model_id,
                        text="".join(full_text),
                        language=None,
                        segments=[],
                    )
                    return

                samples = resample_pcm16(
                    frame.data,
                    from_rate=params.input_sample_rate,
                    to_rate=input_sample_rate,
                )
                session.feed(samples)
                self._emit_realtime_deltas(
                    task, model_id, session.step(max_decode_tokens=8), full_text
                )
        except Exception as exc:
            self._task_failed = True
            logger.opt(exception=exc).warning("realtime speech transcription failed")
            self.event_sender.send(
                ChunkGenerated(
                    command_id=task.command_id,
                    chunk=ErrorChunk(model=model_id, error_message=str(exc)),
                )
            )
        finally:
            if session is not None and not completed:
                with contextlib.suppress(Exception):
                    self._abandon_realtime_session(session)
            self.current_status = RunnerReady()

    def _abandon_realtime_session(self, session: RealtimeSession) -> None:
        """Release a session whose task failed or was cancelled.

        The default closes it. An engine whose ``close`` does more work to
        finish cleanly overrides this to drop the session instead.
        """
        session.close()
