import contextlib
import multiprocessing as mp
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Protocol, Self

import anyio
from anyio import (
    BrokenResourceError,
    ClosedResourceError,
    WouldBlock,
    to_thread,
)
from loguru import logger

from skulk.engines.load_results import LoadObservation, observe_load
from skulk.routing.trace_data import TraceDataPacket
from skulk.shared.backends import engine_of, package_engine_of
from skulk.shared.load_failure import known_load_failure
from skulk.shared.log_summaries import summarize_task_for_log
from skulk.shared.models.model_cards import ModelId, card_serves_speech
from skulk.shared.types.audio import RealtimeAudioInputFrame
from skulk.shared.types.chunks import (
    DataChunk,
    EmbeddingChunk,
    ErrorChunk,
    GenerationChunk,
    MusicChunk,
    MusicEditingChunk,
    SeparationChunk,
    VideoChunk,
)
from skulk.shared.types.common import CommandId, NodeId
from skulk.shared.types.diagnostics import (
    MlxMemorySnapshot,
    RunnerDiagnosticContext,
    RunnerDiagnosticUpdate,
    RunnerFlightRecorderEntry,
    RunnerLifecycleMilestone,
    RunnerPhaseName,
    RunnerSupervisorDiagnostics,
    RunnerTaskDiagnostics,
)
from skulk.shared.types.events import (
    ChunkGenerated,
    Event,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskDeleted,
    TaskFailed,
    TaskStatusUpdated,
    TracesCollected,
)
from skulk.shared.types.native_music import NativeMusicMemoryObservation
from skulk.shared.types.streaming import StreamFrameKind, is_terminal_stream_frame_kind
from skulk.shared.types.tasks import (
    CANCEL_ALL_TASKS,
    AudioSeparation,
    AudioTranscription,
    ImageEdits,
    ImageGeneration,
    MusicEditing,
    MusicGeneration,
    RealtimeAudioTranscription,
    SpeechSynthesis,
    Task,
    TaskId,
    TaskStatus,
    TextEmbedding,
    TextGeneration,
    VideoGeneration,
)
from skulk.shared.types.worker.instances import BoundInstance
from skulk.shared.types.worker.runners import (
    RunnerConnecting,
    RunnerFailed,
    RunnerIdle,
    RunnerLoading,
    RunnerReady,
    RunnerRunning,
    RunnerShuttingDown,
    RunnerStatus,
    RunnerWarmingUp,
)
from skulk.shared.types.worker.shards import RpcDonorShardMetadata, ShardMetadata
from skulk.utils.channels import (
    MpReceiver,
    MpSender,
    Sender,
    local_mp_channel,
    mp_channel,
)
from skulk.utils.task_group import TaskGroup
from skulk.worker.runner.ace_step.context import NativeMusicRunnerContext
from skulk.worker.runner.bootstrap import (
    WEDGE_EXIT_CODE,
    WEDGE_FAILURE_MARKER,
    entrypoint,
)
from skulk.worker.runner.demucs.context import SeparationRunnerContext
from skulk.worker.runner.diagnostics import (
    record_runner_phase,
    scoped_runner_diagnostics,
)
from skulk.worker.runner.image_models.output import is_primary_image_output_node

_TRACE_ROUTE_CAPACITY = 256
_TRACE_ROUTE_TTL_SECONDS = 5 * 60.0
_NATIVE_FAILURE_MESSAGE_MAX_CHARS = 1024

PREFILL_TIMEOUT_SECONDS = 60
DECODE_TIMEOUT_SECONDS = 5
_TERMINAL_TASK_STATUSES = {
    TaskStatus.Cancelled,
    TaskStatus.Complete,
    TaskStatus.Failed,
    TaskStatus.TimedOut,
}


def _trace_expected_ranks(bound_instance: BoundInstance) -> tuple[int, ...]:
    """Return only ranks whose runners execute tasks and can emit traces."""

    return tuple(
        sorted(
            shard.device_rank
            for shard in bound_instance.instance.shard_assignments.runner_to_shard.values()
            if not isinstance(shard, RpcDonorShardMetadata)
        )
    )


def _stream_frame_kind(chunk: GenerationChunk) -> StreamFrameKind:
    """Classify one runner payload within the explicit stream lifecycle."""

    if isinstance(chunk, ErrorChunk):
        return "failed"
    if isinstance(chunk, EmbeddingChunk):
        return "completed"
    if getattr(chunk, "finish_reason", None) is not None:
        return "completed"
    return "chunk"


def _now_utc_iso() -> str:
    """Return a compact UTC timestamp for live runner diagnostics."""

    return datetime.now(tz=timezone.utc).isoformat()


def _summarize_task(task: Task) -> str:
    """Return a compact task summary for logs."""
    return summarize_task_for_log(task)


class _RunnerProcessHandle(Protocol):
    """Minimal process-handle contract shared by ``mp.Process`` and in-process threads."""

    @property
    def pid(self) -> int | None: ...
    @property
    def exitcode(self) -> int | None: ...
    def start(self) -> None: ...
    def is_alive(self) -> bool: ...
    def join(self, timeout: float | None = None) -> None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def close(self) -> None: ...


class _TeardownCapableRunner(Protocol):
    def main(self) -> None: ...
    def _teardown_server(self) -> None: ...


InProcessServedEngine = Literal[
    "llama_server",
    "vllm",
    "rpc_donor",
    "audio_cpp",
    "comfy",
]


def inprocess_served_engine(
    bound_instance: BoundInstance,
    *,
    separation_context: SeparationRunnerContext | None,
    native_music_context: NativeMusicRunnerContext | None,
    engine_package_awaited: bool,
) -> InProcessServedEngine | None:
    """Return the served engine name if this runner can supervise in-process.

    External-subprocess proxy runners (``llama_server``, ``vllm``, ``rpc_donor``,
    ``audio_cpp``, and ``comfy``) already isolate their GPU/C++ runtime in a
    dedicated OS child process and have interruptible startup. Supervising their
    thin HTTP/TCP proxy loop on a worker thread with zero-pickle
    ``local_mp_channel`` eliminates ~130–230 MB of duplicate Python RSS and ~2 s
    of spawn startup per mounted model while keeping MLX, ``llama_cpp``,
    ``stable_diffusion_cpp`` (which performs file-locked weight hashing/repacking
    before server launch), native media/speech, and all pluggable engine packages
    on dedicated subprocesses.
    """
    raw_toggle = os.environ.get("SKULK_INPROCESS_SERVED_RUNNERS", "1").strip().lower()
    if raw_toggle in ("0", "false", "no", "off"):
        return None
    if (
        separation_context is not None
        or native_music_context is not None
        or engine_package_awaited
    ):
        return None
    shard = bound_instance.bound_shard
    if (
        bound_instance.is_image_model
        or bound_instance.is_separation_model
        or card_serves_speech(shard.model_card)
    ):
        return None
    if isinstance(shard, RpcDonorShardMetadata):
        return "rpc_donor"
    resolved = shard.resolved_backend
    if resolved is None or package_engine_of(resolved) is not None:
        return None
    engine = engine_of(resolved)
    if bound_instance.is_music_model:
        return "audio_cpp" if engine == "audio_cpp" else None
    if bound_instance.is_video_model:
        return "comfy" if engine == "comfy" else None
    if engine == "llama_server":
        return "llama_server"
    if engine == "vllm" and not bound_instance.is_embedding_model:
        return "vllm"
    return None


class InProcessRunnerHandle:
    """Run an external-server proxy runner in a worker thread.

    Presents the same lifecycle surface as ``mp.Process`` so ``RunnerSupervisor``
    needs no special-case teardown or health logic while avoiding a 130–230 MB
    wrapper Python subprocess and pickle IPC.
    """

    def __init__(
        self,
        *,
        engine: InProcessServedEngine,
        bound_instance: BoundInstance,
        event_sender: MpSender[Event],
        diagnostic_sender: MpSender[RunnerDiagnosticUpdate],
        task_receiver: MpReceiver[Task],
        cancel_receiver: MpReceiver[TaskId],
        context_token_limit: int | None,
    ) -> None:
        self._engine = engine
        self._bound_instance = bound_instance
        self._event_sender = event_sender
        self._diagnostic_sender = diagnostic_sender
        self._task_receiver = task_receiver
        self._cancel_receiver = cancel_receiver
        self._context_token_limit = context_token_limit
        self._runner_lock = threading.Lock()
        self._runner: _TeardownCapableRunner | None = None
        self._force_stopped = False
        self._teardown_lock = threading.Lock()
        self._teardown_thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._exitcode: int | None = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"served-runner-{engine}-{str(bound_instance.bound_runner_id)[:8]}",
            daemon=True,
        )

    @property
    def pid(self) -> int | None:
        if self._closed:
            raise ValueError("process object is closed")
        return os.getpid() if self._started else None

    @property
    def exitcode(self) -> int | None:
        if self._closed:
            raise ValueError("process object is closed")
        return self._exitcode

    def start(self) -> None:
        if self._closed:
            raise ValueError("process object is closed")
        self._started = True
        self._thread.start()

    def is_alive(self) -> bool:
        if self._closed:
            raise ValueError("process object is closed")
        with self._teardown_lock:
            teardown = self._teardown_thread
        return self._thread.is_alive() or (teardown is not None and teardown.is_alive())

    def join(self, timeout: float | None = None) -> None:
        if self._closed:
            raise ValueError("process object is closed")
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        if self._started:
            self._thread.join(timeout=timeout)
        with self._teardown_lock:
            teardown = self._teardown_thread
        if teardown is not None and teardown.is_alive():
            remaining = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            teardown.join(timeout=remaining)

    def _run_serialized_teardown(self, runner: _TeardownCapableRunner) -> None:
        with contextlib.suppress(Exception):
            runner._teardown_server()  # pyright: ignore[reportPrivateUsage]

    def _force_stop(self, signal_code: int) -> None:
        # Must stay non-blocking: RunnerSupervisor.run() invokes terminate()/kill()
        # directly on the node's asyncio event loop thread, whereas _teardown_server()
        # waits up to 15s for the external llama-server/vllm subprocess to exit.
        with self._runner_lock:
            self._force_stopped = True
            runner = self._runner
        with contextlib.suppress(Exception):
            self._task_receiver.close()
        if runner is not None:
            with self._teardown_lock:
                existing = self._teardown_thread
                if existing is None or not existing.is_alive():
                    teardown = threading.Thread(
                        target=self._run_serialized_teardown,
                        args=(runner,),
                        name=f"served-teardown-{self._engine}-{str(self._bound_instance.bound_runner_id)[:8]}",
                        daemon=True,
                    )
                    self._teardown_thread = teardown
                    teardown.start()
        if self._exitcode is None:
            self._exitcode = signal_code

    def terminate(self) -> None:
        self._force_stop(-int(signal.SIGTERM))

    def kill(self) -> None:
        self._force_stop(-int(getattr(signal, "SIGKILL", signal.SIGTERM)))

    def close(self) -> None:
        if self.is_alive():
            raise ValueError("Cannot close an alive runner thread")
        self._closed = True

    def _run(self) -> None:
        shard = self._bound_instance.bound_shard
        context = RunnerDiagnosticContext(
            instance_id=self._bound_instance.instance.instance_id,
            runner_id=self._bound_instance.bound_runner_id,
            node_id=self._bound_instance.bound_node_id,
            model_id=shard.model_card.model_id,
            rank=shard.device_rank,
            world_size=shard.world_size,
            start_layer=shard.start_layer,
            end_layer=shard.end_layer,
            n_layers=shard.n_layers,
            pid=os.getpid(),
        )
        with scoped_runner_diagnostics(self._diagnostic_sender, context):
            record_runner_phase(
                "created",
                event="runner_process_started",
                detail=f"inprocess_{self._engine}",
                attrs={
                    "start_layer": shard.start_layer,
                    "end_layer": shard.end_layer,
                    "n_layers": shard.n_layers,
                },
            )
            try:
                runner: _TeardownCapableRunner
                if self._engine == "llama_server":
                    from skulk.worker.runner.llama_server.runner import (
                        Runner as LlamaServerRunner,
                    )

                    runner = LlamaServerRunner(
                        self._bound_instance,
                        self._event_sender,
                        self._task_receiver,
                        self._cancel_receiver,
                        context_token_limit=self._context_token_limit,
                    )
                elif self._engine == "vllm":
                    from skulk.worker.runner.vllm.runner import (
                        Runner as VllmRunner,
                    )

                    runner = VllmRunner(
                        self._bound_instance,
                        self._event_sender,
                        self._task_receiver,
                        self._cancel_receiver,
                        context_token_limit=self._context_token_limit,
                    )
                elif self._engine == "rpc_donor":
                    from skulk.worker.runner.rpc_donor.runner import (
                        Runner as RpcDonorRunner,
                    )

                    runner = RpcDonorRunner(
                        self._bound_instance,
                        self._event_sender,
                        self._task_receiver,
                        self._cancel_receiver,
                        context_token_limit=self._context_token_limit,
                    )
                elif self._engine == "audio_cpp":
                    from skulk.worker.runner.audio_cpp.runner import (
                        Runner as AudioCppRunner,
                    )

                    runner = AudioCppRunner(
                        self._bound_instance,
                        self._event_sender,
                        self._task_receiver,
                        self._cancel_receiver,
                    )
                else:
                    from skulk.worker.runner.comfy.runner import (
                        Runner as ComfyRunner,
                    )

                    runner = ComfyRunner(
                        self._bound_instance,
                        self._event_sender,
                        self._task_receiver,
                        self._cancel_receiver,
                    )
                with self._runner_lock:
                    self._runner = runner
                    already_stopped = self._force_stopped
                if already_stopped:
                    return
                runner.main()
                if self._exitcode is None:
                    self._exitcode = 0
            except ClosedResourceError:
                logger.info(
                    f"In-process {self._engine} runner communication closed during shutdown"
                )
                if self._exitcode is None:
                    self._exitcode = 0
            except Exception as exc:
                record_runner_phase(
                    "error",
                    event="runner_crashed",
                    detail=f"{type(exc).__name__}: {exc}",
                )
                logger.opt(exception=exc).warning(
                    f"In-process {self._engine} runner {self._bound_instance.bound_runner_id} "
                    f"crashed with critical exception {exc}"
                )
                with contextlib.suppress(Exception):
                    self._event_sender.send(
                        RunnerStatusUpdated(
                            runner_id=self._bound_instance.bound_runner_id,
                            runner_status=RunnerFailed(error_message=str(exc)),
                        )
                    )
                if self._exitcode is None:
                    self._exitcode = 1
            finally:
                with self._runner_lock:
                    runner_ref = self._runner
                    self._runner = None
                if runner_ref is not None:
                    with contextlib.suppress(Exception):
                        runner_ref._teardown_server()  # pyright: ignore[reportPrivateUsage]
                with contextlib.suppress(Exception):
                    self._event_sender.close()
                with contextlib.suppress(Exception):
                    self._task_receiver.close()
                with contextlib.suppress(Exception):
                    self._diagnostic_sender.close()
                logger.info(f"bye from in-process {self._engine} runner")


@dataclass(eq=False)
class RunnerSupervisor:
    shard_metadata: ShardMetadata
    bound_instance: BoundInstance
    runner_process: _RunnerProcessHandle
    initialize_timeout: float
    _ev_recv: MpReceiver[Event]
    _diag_recv: MpReceiver[RunnerDiagnosticUpdate]
    _task_sender: MpSender[Task]
    _event_sender: Sender[Event]
    _cancel_sender: MpSender[TaskId]
    _realtime_audio_sender: MpSender[RealtimeAudioInputFrame] | None = None
    # Data plane (#279 Phase 2): generation output chunks (ChunkGenerated) are
    # diverted here and streamed direct to the owning API node instead of the
    # event log. Production wiring always supplies both senders; the master
    # independently rejects payload events if a malformed participant sends one.
    _data_sender: "Sender[DataChunk] | None" = None
    _on_video_output: "Callable[[CommandId, NodeId | None, VideoChunk], None] | None" = None
    _on_music_output: "Callable[[CommandId, NodeId | None, MusicChunk], None] | None" = None
    _on_music_edit_output: "Callable[[CommandId, NodeId | None, MusicEditingChunk], None] | None" = None
    _on_separation_output: "Callable[[CommandId, NodeId | None, SeparationChunk], None] | None" = None
    _separation_context: SeparationRunnerContext | None = None
    _native_music_context: NativeMusicRunnerContext | None = None
    _trace_sender: "Sender[TraceDataPacket] | None" = None
    _tg: TaskGroup = field(default_factory=TaskGroup, init=False)
    status: RunnerStatus = field(default_factory=RunnerIdle, init=False)
    reached_ready: bool = field(default=False, init=False)
    """Whether this runner ever finished loading and reported itself ready."""
    pending: dict[TaskId, anyio.Event] = field(default_factory=dict, init=False)
    _terminal_waiters: dict[TaskId, anyio.Event] = field(
        default_factory=dict, init=False
    )
    in_progress: dict[TaskId, Task] = field(default_factory=dict, init=False)
    completed: set[TaskId] = field(default_factory=set, init=False)
    cancelled: set[TaskId] = field(default_factory=set, init=False)
    # Tasks this runner ended with a failure or a timeout. The cluster state
    # still shows such a task as running until its terminal status has gone to
    # the master and come back, and in that window the planner would otherwise
    # hand the same task to the runner again. The runner drops a task it has
    # already seen, so the second submit was never acknowledged and the worker
    # stopped planning for good.
    failed: set[TaskId] = field(default_factory=set, init=False)
    # Tasks whose terminal status has already been forwarded to the cluster;
    # duplicates from the runner are suppressed (#278). Bounded by the tasks
    # this runner ever saw (runner lifetime is instance-scoped).
    _terminal_forwarded: set[TaskId] = field(default_factory=set, init=False)
    # Per-command monotonic counter stamped onto each DataChunk so the owning
    # API node can reorder output that the DATA gossip topic may deliver out of
    # order (#279 Phase 2b: multi-node producers reach the API across the mesh).
    # _forward_events reads the runner's events in generation order, so the
    # counter assigned here is the true order.
    _chunk_sequence: dict[CommandId, int] = field(default_factory=dict, init=False)
    # Commands for which the explicit lifecycle start/terminal frames have been
    # emitted. These remain bounded to in-flight commands and are cleared with
    # sequence/owner state on terminal task status.
    _stream_started: set[CommandId] = field(default_factory=set, init=False)
    _stream_terminal: set[CommandId] = field(default_factory=set, init=False)
    # The owning API node for each in-flight serving command (#279 Phase 2).
    # Populated when a serving task is submitted (the master carries the owning
    # API node onto the task), read in _emit to stamp each DataChunk so the Zenoh
    # data plane can address it to that node. Same lifecycle as _chunk_sequence:
    # dropped on the terminal chunk or terminal task status. The API stamps
    # owner_node on every serving command (gossipsub and Zenoh alike), so this is
    # normally populated on both paths; on gossipsub the stamped owner is simply
    # ignored (the bare topic broadcasts). Entries are absent only for tasks that
    # carry no owner_node at all.
    _command_owner: dict[CommandId, NodeId] = field(default_factory=dict, init=False)
    _trace_routes: dict[TaskId, tuple[NodeId, tuple[int, ...], float]] = field(
        default_factory=dict, init=False
    )
    _cancel_watch_runner: anyio.CancelScope = field(
        default_factory=anyio.CancelScope, init=False
    )
    _status_since: str = field(default_factory=_now_utc_iso, init=False)
    _status_since_monotonic: float = field(default_factory=time.monotonic, init=False)
    # Wall-clock baseline for the first-status-report deadline (#272). `status`
    # defaults to RunnerIdle before the runner process ever reports, so it cannot
    # distinguish "reported idle" from "never reported"; this flag does, and the
    # created timestamp bounds how long the worker waits for that first report
    # before giving the instance up (a runner frozen between spawn and its first
    # report would otherwise stall ConnectToGroup forever, with no breaker since
    # the process is alive).
    _created_monotonic: float = field(default_factory=time.monotonic, init=False)
    _first_status_reported: bool = field(default=False, init=False)
    # How this runner's model load ended, read from its ordered statuses. The
    # worker reports it for engine package builds; it decides nothing.
    _load_observation: LoadObservation | None = field(default=None, init=False)
    _last_task_sent_at: str | None = field(default=None, init=False)
    _last_event_received_at: str | None = field(default=None, init=False)
    _last_event_type: str | None = field(default=None, init=False)
    _milestones: deque[RunnerLifecycleMilestone] = field(
        default_factory=lambda: deque(maxlen=32), init=False
    )
    _phase: RunnerPhaseName = field(default="created", init=False)
    _phase_started_at: str = field(default_factory=_now_utc_iso, init=False)
    _phase_started_monotonic: float = field(default_factory=time.monotonic, init=False)
    _last_progress_at: str | None = field(default=None, init=False)
    _active_task_id: str | None = field(default=None, init=False)
    _active_command_id: str | None = field(default=None, init=False)
    _phase_detail: str | None = field(default=None, init=False)
    _last_mlx_memory: MlxMemorySnapshot | None = field(default=None, init=False)
    _native_music_memory: tuple[NativeMusicMemoryObservation, float] | None = field(
        default=None, init=False
    )
    _flight_recorder: deque[RunnerFlightRecorderEntry] = field(
        default_factory=lambda: deque(maxlen=128), init=False
    )

    def __post_init__(self) -> None:
        """Seed the lifecycle buffer with runner-supervisor construction."""

        self._record_milestone("supervisor_created", self.status.__class__.__name__)

    @property
    def has_reported_status(self) -> bool:
        """Whether the runner process has reported at least one status (#272).

        ``status`` defaults to ``RunnerIdle`` before the process ever reports, so
        it is not a reliable "has it come alive" signal on its own; this flag is.
        """
        return self._first_status_reported

    def seconds_since_created(self, now_monotonic: float) -> float:
        """Seconds since this supervisor (and its runner process) was created."""
        return now_monotonic - self._created_monotonic

    @classmethod
    def create(
        cls,
        *,
        bound_instance: BoundInstance,
        event_sender: Sender[Event],
        initialize_timeout: float = 400,
        context_token_limit: int | None = None,
        data_sender: "Sender[DataChunk] | None" = None,
        trace_sender: "Sender[TraceDataPacket] | None" = None,
        on_video_output: "Callable[[CommandId, NodeId | None, VideoChunk], None] | None" = None,
        on_music_output: "Callable[[CommandId, NodeId | None, MusicChunk], None] | None" = None,
        on_music_edit_output: "Callable[[CommandId, NodeId | None, MusicEditingChunk], None] | None" = None,
        on_separation_output: "Callable[[CommandId, NodeId | None, SeparationChunk], None] | None" = None,
        separation_context: SeparationRunnerContext | None = None,
        native_music_context: NativeMusicRunnerContext | None = None,
        engine_package_awaited: bool = False,
    ) -> Self:
        """Spawn the runner subprocess for one shard of a placed instance.

        ``context_token_limit`` is the instance's static context-admission
        ceiling (#145), threaded through the local (same-binary) process
        boundary precisely so no gossiped type needs a new field.

        ``engine_package_awaited`` says the shard's backend is an engine
        package this node offers and has yet to install. The runner then
        starts without the package and reads it when the model loads, which
        the worker allows only after the install has finished.
        """
        if separation_context is not None and native_music_context is not None:
            raise ValueError("one runner cannot own both native model contexts")
        if native_music_context is not None and (
            data_sender is None
            or on_music_output is None
            or on_music_edit_output is None
        ):
            raise ValueError(
                "native music requires addressed generation and edit media delivery"
            )
        served_engine = inprocess_served_engine(
            bound_instance,
            separation_context=separation_context,
            native_music_context=native_music_context,
            engine_package_awaited=engine_package_awaited,
        )
        if served_engine is not None:
            ev_send, ev_recv = local_mp_channel[Event]()
            diag_send, diag_recv = local_mp_channel[RunnerDiagnosticUpdate](
                max_buffer_size=256
            )
            task_sender, task_recv = local_mp_channel[Task](max_buffer_size=256)
            cancel_sender, cancel_recv = local_mp_channel[TaskId]()
            realtime_audio_sender, _realtime_audio_recv = local_mp_channel[
                RealtimeAudioInputFrame
            ](max_buffer_size=256)
            runner_process: _RunnerProcessHandle = InProcessRunnerHandle(
                engine=served_engine,
                bound_instance=bound_instance,
                event_sender=ev_send,
                diagnostic_sender=diag_send,
                task_receiver=task_recv,
                cancel_receiver=cancel_recv,
                context_token_limit=context_token_limit,
            )
        else:
            ev_send, ev_recv = mp_channel[Event](max_buffer_size=1024)
            diag_send, diag_recv = mp_channel[RunnerDiagnosticUpdate](
                max_buffer_size=256
            )
            # Bounded like the sibling channels (#692): cluster-level admission keeps
            # this queue near-empty in health, so the bound only bites when something
            # upstream has already gone wrong -- and then send_async parks in its
            # worker thread (backpressure) instead of growing runner memory silently.
            task_sender, task_recv = mp_channel[Task](max_buffer_size=256)
            cancel_sender, cancel_recv = mp_channel[TaskId](max_buffer_size=256)
            realtime_audio_sender, realtime_audio_recv = mp_channel[
                RealtimeAudioInputFrame
            ](max_buffer_size=256)

            runner_process = mp.Process(
                target=entrypoint,
                args=(
                    bound_instance,
                    ev_send,
                    diag_send,
                    task_recv,
                    cancel_recv,
                    realtime_audio_recv,
                    logger,
                    context_token_limit,
                )
                + (
                    (separation_context, native_music_context)
                    if native_music_context is not None
                    else (separation_context,)
                    if separation_context is not None
                    else ()
                ),
                # Passed only when set, so a runner for any other placement is
                # started with exactly the arguments it always had.
                kwargs={"engine_package_awaited": True}
                if engine_package_awaited
                else {},
                daemon=True,
            )

        shard_metadata = bound_instance.bound_shard

        self = cls(
            bound_instance=bound_instance,
            shard_metadata=shard_metadata,
            runner_process=runner_process,
            initialize_timeout=initialize_timeout,
            _ev_recv=ev_recv,
            _diag_recv=diag_recv,
            _task_sender=task_sender,
            _cancel_sender=cancel_sender,
            _realtime_audio_sender=realtime_audio_sender,
            _event_sender=event_sender,
            _data_sender=data_sender,
            _trace_sender=trace_sender,
            _on_video_output=on_video_output,
            _on_music_output=on_music_output,
            _on_music_edit_output=on_music_edit_output,
            _on_separation_output=on_separation_output,
            _separation_context=separation_context,
            _native_music_context=native_music_context,
        )

        return self

    async def _emit(self, event: Event) -> None:
        """Forward one runner event to the right plane (#279 Phase 2).

        Generation output and trace payloads are diverted to node-addressed data
        topics so they never hit the master's event log. Task lifecycle and
        runner status remain on the ordered control-plane event sender.
        """
        if isinstance(event, TracesCollected):
            route = self._trace_routes.pop(event.task_id, None)
            if route is None or self._trace_sender is None:
                logger.warning(
                    f"Dropping trace payload without an owner route for {event.task_id}"
                )
                return
            owner_node, expected_ranks, _created_at = route
            await self._trace_sender.send(
                TraceDataPacket(
                    owner_node=owner_node,
                    source_node=self.bound_instance.bound_node_id,
                    task_id=event.task_id,
                    rank=event.rank,
                    expected_ranks=expected_ranks,
                    traces=tuple(event.traces),
                )
            )
        elif isinstance(event, ChunkGenerated):
            if self._data_sender is None:
                logger.error(
                    "Dropping generated output because the DATA sender is unavailable "
                    f"(command_id={event.command_id})"
                )
                return
            if not self._owns_data_stream():
                return
            if event.command_id not in self._stream_started:
                await self._send_data_frame(event.command_id, "started")
            if (
                isinstance(event.chunk, VideoChunk)
                and event.chunk.output is not None
                and self._on_video_output is not None
            ):
                # The finished container never rides DATA. Hand the manifest to
                # the worker, which streams the file to the owning API on the
                # OUTPUT_MEDIA plane while the terminal frame below tells the
                # API to expect it.
                self._on_video_output(
                    event.command_id,
                    self._command_owner.get(event.command_id),
                    event.chunk,
                )
            if (
                isinstance(event.chunk, MusicChunk)
                and event.chunk.output is not None
                and self._on_music_output is not None
            ):
                self._on_music_output(
                    event.command_id,
                    self._command_owner.get(event.command_id),
                    event.chunk,
                )
            if (
                isinstance(event.chunk, SeparationChunk)
                and event.chunk.output is not None
                and self._on_separation_output is not None
            ):
                self._on_separation_output(
                    event.command_id,
                    self._command_owner.get(event.command_id),
                    event.chunk,
                )
            if (
                isinstance(event.chunk, MusicEditingChunk)
                and event.chunk.output is not None
                and self._on_music_edit_output is not None
            ):
                self._on_music_edit_output(
                    event.command_id,
                    self._command_owner.get(event.command_id),
                    event.chunk,
                )
            await self._send_data_frame(
                event.command_id,
                _stream_frame_kind(event.chunk),
                event.chunk,
            )
        else:
            await self._event_sender.send(event)

    async def _send_data_frame(
        self,
        command_id: CommandId,
        kind: StreamFrameKind,
        chunk: GenerationChunk | None = None,
    ) -> None:
        """Send one sequenced lifecycle frame to the command's owning API."""

        assert self._data_sender is not None
        sequence = self._chunk_sequence.get(command_id, 0)
        await self._data_sender.send(
            DataChunk(
                command_id=command_id,
                kind=kind,
                chunk=chunk,
                sequence=sequence,
                owner_node=self._command_owner.get(command_id),
            )
        )
        self._chunk_sequence[command_id] = sequence + 1
        if kind == "started":
            self._stream_started.add(command_id)
        if is_terminal_stream_frame_kind(kind):
            self._stream_terminal.add(command_id)

    async def _finish_data_stream(self, task: Task, status: TaskStatus) -> None:
        """Emit a terminal lifecycle frame when task status closes the stream."""

        if (
            self._data_sender is None
            or not self._owns_data_stream()
            or not isinstance(
                task,
                (
                    TextGeneration,
                    ImageGeneration,
                    ImageEdits,
                    VideoGeneration,
                    MusicGeneration,
                    MusicEditing,
                    AudioSeparation,
                    TextEmbedding,
                    SpeechSynthesis,
                    AudioTranscription,
                    RealtimeAudioTranscription,
                ),
            )
        ):
            return
        command_id = task.command_id
        if command_id in self._stream_terminal:
            return
        if command_id not in self._stream_started:
            await self._send_data_frame(command_id, "started")
        if status == TaskStatus.Complete:
            await self._send_data_frame(command_id, "completed")
            return
        kind: StreamFrameKind = (
            "cancelled" if status == TaskStatus.Cancelled else "failed"
        )
        message = {
            TaskStatus.Cancelled: "Runner task was cancelled",
            TaskStatus.Failed: "Runner task failed before completing the command",
            TaskStatus.TimedOut: "Runner task timed out before completing the command",
        }[status]
        await self._send_data_frame(
            command_id,
            kind,
            ErrorChunk(
                model=ModelId(task.task_params.model),
                error_message=message,
            ),
        )

    def _clear_data_stream(self, command_id: CommandId) -> None:
        """Release all bounded producer state for one terminal command."""

        self._chunk_sequence.pop(command_id, None)
        self._command_owner.pop(command_id, None)
        self._stream_started.discard(command_id)
        self._stream_terminal.discard(command_id)

    def _owns_data_stream(self) -> bool:
        """Return whether this runner is the instance's sole DATA producer.

        Distributed ranks execute the command in lockstep, but independent
        network publishers cannot preserve cross-rank lifecycle order. Only
        the runner that emits this model family's output may therefore publish
        lifecycle or payload frames. Text-family runners emit on rank zero;
        image runners emit on their primary terminal pipeline stage.
        """

        if self.bound_instance.is_image_model:
            return is_primary_image_output_node(self.shard_metadata)
        return self.shard_metadata.device_rank == 0

    async def run(self):
        self._record_milestone("process_start_requested")
        # Mark the spawned child as a runner process so pydantic_ext skips
        # OpenAPI attribute-docstring AST parsing (~1.7 s) while the parent
        # API process retains full OpenAPI descriptions. No ``await`` runs
        # between set and restore, so sibling coroutines never see it.
        prev_runner_env = os.environ.get("SKULK_RUNNER_PROCESS")
        os.environ["SKULK_RUNNER_PROCESS"] = "1"
        try:
            self.runner_process.start()
        except BaseException:
            if self._separation_context is not None:
                self._separation_context.source_fence.close()
            if self._native_music_context is not None:
                self._native_music_context.source_fence.close()
            raise
        finally:
            if prev_runner_env is None:
                os.environ.pop("SKULK_RUNNER_PROCESS", None)
            else:
                os.environ["SKULK_RUNNER_PROCESS"] = prev_runner_env
        self._record_milestone(
            "process_started",
            f"pid={self.runner_process.pid}",
        )
        try:
            async with self._tg as tg:
                tg.start_soon(self._watch_runner)
                tg.start_soon(self._forward_events)
                tg.start_soon(self._forward_diagnostics)
        finally:
            # Shield the entire teardown from cancellation. This `finally` runs
            # under cancellation when the worker is torn down on a master-election
            # transition (worker.shutdown() cancels the worker task group, which
            # cancels this run()). Without the shield, the very first `await`
            # below (the process join) re-raises CancelledError immediately, so
            # the runner process is never reaped — it lingers holding its wired
            # GPU memory. The replacement worker then plans CreateRunner for the
            # same shard and the pre-load memory guard sees the not-yet-reclaimed
            # memory, falsely refuses, and #290 deletes the carried instance —
            # i.e. a master failover silently kills a healthy serving instance on
            # a memory-tight node. Reaping the process here (Metal reclaims wired
            # memory on process exit) before shutdown() returns guarantees the
            # replacement worker admits against true post-reclaim availability.
            with anyio.CancelScope(shield=True):
                logger.info("Runner supervisor shutting down")
                if not self._cancel_watch_runner.cancel_called:
                    self._cancel_watch_runner.cancel()
                with contextlib.suppress(ClosedResourceError):
                    self._ev_recv.close()
                with contextlib.suppress(ClosedResourceError):
                    self._diag_recv.close()
                with contextlib.suppress(ClosedResourceError):
                    self._task_sender.close()
                with contextlib.suppress(ClosedResourceError):
                    if self._realtime_audio_sender is not None:
                        self._realtime_audio_sender.close()
                with contextlib.suppress(ClosedResourceError):
                    self._event_sender.close()
                try:
                    self._cancel_sender.send_nowait(CANCEL_ALL_TASKS)
                except ClosedResourceError:
                    pass
                except WouldBlock:
                    logger.warning(
                        "Runner cancel queue full during shutdown; proceeding to process termination"
                    )
                with contextlib.suppress(ClosedResourceError):
                    self._cancel_sender.close()

                backend = self.shard_metadata.resolved_backend or ""
                packaged_engine = package_engine_of(backend) is not None
                # Native image cleanup owns a separate GPU process and may need
                # 30 seconds plus a 15-second forced reap for large BF16 contexts.
                # Packaged engines may finish a 10-second control exchange,
                # unload for 20 seconds, then stop/drain/reap for up to nine.
                # Keep their separate group alive long enough to complete that
                # owned cleanup before interrupting the runner itself.
                shutdown_grace = (
                    50
                    if backend.partition("-")[0] == "stable_diffusion_cpp"
                    else 45
                    if packaged_engine
                    else 5
                )
                await to_thread.run_sync(self.runner_process.join, shutdown_grace)

                if self.runner_process.is_alive():
                    logger.warning(
                        "Runner process didn't shutdown successfully, terminating"
                    )
                    self.runner_process.terminate()
                    # An interrupted unload still closes its adapter in finally;
                    # allow the full stop/drain/reap before escalating to KILL.
                    await to_thread.run_sync(
                        self.runner_process.join, 10 if packaged_engine else 5
                    )
                    # This is overkill but it's not technically bad, just unnecessary.
                    if self.runner_process.is_alive():
                        logger.critical(
                            "Runner process didn't respond to SIGTERM, killing"
                        )
                        self.runner_process.kill()
                        await to_thread.run_sync(self.runner_process.join, 5)
                else:
                    logger.info("Runner process successfully terminated")

                # close() raises ValueError on a still-running process. A process
                # surviving SIGKILL + join is rare (uninterruptible sleep), but
                # since the teardown is now shielded and reliably runs, guard the
                # close so an unexpected straggler can't raise out of the failover
                # teardown and destabilize worker.shutdown().
                if self.runner_process.is_alive():
                    logger.error(
                        "Runner process still alive after SIGKILL; skipping "
                        "close() to avoid ValueError (likely uninterruptible)."
                    )
                else:
                    self.runner_process.close()
                    if self._separation_context is not None:
                        # Native descendants retain their own duplicate until
                        # actual exit, even if this runner was forcibly killed.
                        self._separation_context.source_fence.close()
                    if self._native_music_context is not None:
                        self._native_music_context.source_fence.close()

    def shutdown(self):
        self._record_milestone("shutdown_requested")
        self._tg.cancel_tasks()

    async def start_task(self, task: Task, *, wait_for_terminal: bool = False) -> None:
        """Submit a task and wait for its acknowledgement or terminal status.

        Args:
            task: Runner task to submit over the process boundary.
            wait_for_terminal: When true, do not return after acknowledgement;
                wait until the runner's terminal task status has been forwarded.
                Shutdown uses this to prevent supervisor cancellation from racing
                and dropping its completion event.
        """
        if task.task_id in self.pending:
            logger.warning(
                "Skipping invalid task "
                f"{_summarize_task(task)} as it has already been submitted"
            )
            return
        if task.task_id in self.completed:
            logger.warning(
                "Skipping invalid task "
                f"{_summarize_task(task)} as it has already been completed"
            )
            return
        if task.task_id in self.failed:
            logger.warning(
                "Skipping invalid task "
                f"{_summarize_task(task)} as it has already ended in failure"
            )
            return
        logger.info(f"Starting task {_summarize_task(task)}")
        event = anyio.Event()
        self.pending[task.task_id] = event
        terminal_event = anyio.Event() if wait_for_terminal else None
        if terminal_event is not None:
            self._terminal_waiters[task.task_id] = terminal_event
        self.in_progress[task.task_id] = task
        # Record the owning API node so _emit can address this command's output
        # chunks to it over the Zenoh data plane (#279 Phase 2). Set before the
        # task is dispatched to the runner, which is what may begin emitting.
        if (
            isinstance(
                task,
                (
                    TextGeneration,
                    ImageGeneration,
                    ImageEdits,
                    VideoGeneration,
                    MusicGeneration,
                    MusicEditing,
                    AudioSeparation,
                    TextEmbedding,
                    SpeechSynthesis,
                    AudioTranscription,
                    RealtimeAudioTranscription,
                ),
            )
            and task.owner_node is not None
            and self._owns_data_stream()
        ):
            self._command_owner[task.command_id] = task.owner_node
        if (
            isinstance(
                task,
                (
                    TextGeneration,
                    ImageGeneration,
                    ImageEdits,
                    VideoGeneration,
                    MusicGeneration,
                    MusicEditing,
                    AudioSeparation,
                    TextEmbedding,
                    SpeechSynthesis,
                    AudioTranscription,
                ),
            )
            and task.trace_enabled
        ):
            now = time.monotonic()
            for stale_task_id in [
                task_id
                for task_id, (_owner, _ranks, created_at) in self._trace_routes.items()
                if created_at <= now - _TRACE_ROUTE_TTL_SECONDS
            ]:
                self._trace_routes.pop(stale_task_id, None)
            if len(self._trace_routes) >= _TRACE_ROUTE_CAPACITY:
                oldest_task_id = min(
                    self._trace_routes,
                    key=lambda task_id: self._trace_routes[task_id][2],
                )
                self._trace_routes.pop(oldest_task_id, None)
            if task.owner_node is not None:
                self._trace_routes[task.task_id] = (
                    task.owner_node,
                    _trace_expected_ranks(self.bound_instance),
                    now,
                )
        self._last_task_sent_at = _now_utc_iso()
        self._record_milestone(
            "task_sent",
            f"{task.__class__.__name__}:{task.task_id}",
        )
        try:
            await self._task_sender.send_async(task)
        except ClosedResourceError:
            self.pending.pop(task.task_id, None)
            self.in_progress.pop(task.task_id, None)
            self._terminal_waiters.pop(task.task_id, None)
            logger.warning(
                f"Task {_summarize_task(task)} dropped, runner closed communication."
            )
            self._record_milestone(
                "task_send_failed",
                f"{task.__class__.__name__}:{task.task_id}",
            )
            return
        try:
            await event.wait()
            if terminal_event is not None:
                await terminal_event.wait()
        finally:
            self._terminal_waiters.pop(task.task_id, None)

    async def send_realtime_audio(self, frame: RealtimeAudioInputFrame) -> None:
        """Forward one bounded PCM frame to this runner process."""

        if self._realtime_audio_sender is None:
            raise RuntimeError("runner has no realtime audio IPC sender")
        try:
            await self._realtime_audio_sender.send_async(frame)
        except (ClosedResourceError, ValueError, OSError) as exc:
            await self._check_runner(exc)

    async def cancel_task(self, task_id: TaskId):
        if task_id in self.completed:
            logger.info(f"Unable to cancel {task_id} as it has been completed")
            self.cancelled.add(task_id)
            return
        self.cancelled.add(task_id)
        self._record_milestone("cancel_requested", str(task_id))
        self._record_supervisor_phase(
            "cancel_requested",
            event="supervisor_cancel_requested",
            detail=str(task_id),
            task_id=str(task_id),
        )
        with anyio.move_on_after(0.5) as scope:
            try:
                await self._cancel_sender.send_async(task_id)
            except ClosedResourceError:
                # typically occurs when trying to shut down a failed instance
                logger.warning(
                    f"Cancelling task {task_id} failed, runner closed communication"
                )
        if scope.cancel_called:
            logger.error("RunnerSupervisor cancel pipe blocked")
            await self._check_runner(TimeoutError("cancel pipe blocked"))

    async def _forward_events(self):
        # The runner pipe orders its public error before terminal status, but
        # DATA and indexed control delivery may reorder after this boundary.
        # Retain only active native task diagnostics until their final status
        # so one ordered event carries both the failure and its bounded cause.
        native_failure_messages: dict[TaskId, str] = {}
        try:
            with self._ev_recv as events:
                async for event in events:
                    self._last_event_received_at = _now_utc_iso()
                    self._last_event_type = event.__class__.__name__
                    self._record_milestone("event_received", self._last_event_type)
                    if isinstance(event, RunnerStatusUpdated):
                        self._note_load_end(event.runner_status)
                        self.status = event.runner_status
                        if isinstance(event.runner_status, RunnerReady):
                            self.reached_ready = True
                        self._first_status_reported = True
                        self._status_since = _now_utc_iso()
                        self._status_since_monotonic = time.monotonic()
                        self._record_milestone(
                            "status_changed",
                            event.runner_status.__class__.__name__,
                        )
                    if isinstance(event, TaskAcknowledged):
                        pending = self.pending.pop(event.task_id, None)
                        if pending is not None:
                            pending.set()
                        self._record_milestone("task_acknowledged", str(event.task_id))
                        continue
                    if (
                        isinstance(event, ChunkGenerated)
                        and isinstance(event.chunk, ErrorChunk)
                        and event.chunk.error_message
                    ):
                        for task in self.in_progress.values():
                            if (
                                isinstance(task, (MusicEditing, AudioSeparation))
                                and task.command_id == event.command_id
                            ):
                                native_failure_messages.setdefault(
                                    task.task_id,
                                    event.chunk.error_message[
                                        :_NATIVE_FAILURE_MESSAGE_MAX_CHARS
                                    ],
                                )
                                break
                    if (
                        isinstance(event, TaskStatusUpdated)
                        and event.task_status in _TERMINAL_TASK_STATUSES
                    ):
                        # A terminal status is forwarded AT MOST ONCE per task.
                        # The runner may legitimately re-report a terminal
                        # outcome (e.g. a cancellation acknowledged again after
                        # a duplicate cancel dispatch); re-forwarding minted
                        # unbounded TaskStatusUpdated+TaskDeleted event pairs
                        # into the cluster log (#278).
                        if event.task_id in self._terminal_forwarded:
                            self._record_milestone(
                                "terminal_status_suppressed", str(event.task_id)
                            )
                            continue
                        self._terminal_forwarded.add(event.task_id)
                        # If a task has just been completed, we should be working on it.
                        assert isinstance(
                            self.status,
                            (
                                RunnerRunning,
                                RunnerWarmingUp,
                                RunnerLoading,
                                RunnerConnecting,
                                RunnerShuttingDown,
                            ),
                        )
                        # Emit an explicit terminal frame before dropping the
                        # task->command mapping. This covers no-payload completion,
                        # cancellation, failure, and timeout paths.
                        ending_task = self.in_progress.get(event.task_id)
                        native_failure_message = native_failure_messages.pop(
                            event.task_id, None
                        )
                        if isinstance(
                            ending_task,
                            (
                                TextGeneration,
                                ImageGeneration,
                                ImageEdits,
                                VideoGeneration,
                                MusicGeneration,
                                MusicEditing,
                                AudioSeparation,
                                TextEmbedding,
                                SpeechSynthesis,
                                AudioTranscription,
                                RealtimeAudioTranscription,
                            ),
                        ):
                            await self._finish_data_stream(
                                ending_task, event.task_status
                            )
                            self._clear_data_stream(ending_task.command_id)
                        self.in_progress.pop(event.task_id, None)
                        if event.task_status == TaskStatus.Complete:
                            self.completed.add(event.task_id)
                            self._record_milestone("task_completed", str(event.task_id))
                        elif event.task_status == TaskStatus.Cancelled:
                            self.cancelled.add(event.task_id)
                            self._record_milestone("task_cancelled", str(event.task_id))
                        else:
                            self.failed.add(event.task_id)
                            self._record_milestone(
                                "task_terminal",
                                f"{event.task_status.value}:{event.task_id}",
                            )
                        if (
                            isinstance(ending_task, (MusicEditing, AudioSeparation))
                            and event.task_status == TaskStatus.Failed
                            and native_failure_message is not None
                        ):
                            await self._event_sender.send(
                                TaskFailed(
                                    task_id=event.task_id,
                                    error_type="native_execution_failed",
                                    error_message=native_failure_message,
                                )
                            )
                        else:
                            await self._event_sender.send(event)
                        if event.task_status == TaskStatus.Cancelled:
                            # Cancelled tasks need an explicit event-sourced delete
                            # because local API cleanup suppresses TaskFinished
                            # until the runner has acknowledged cancellation.
                            self._record_milestone("task_deleted", str(event.task_id))
                            await self._event_sender.send(
                                TaskDeleted(task_id=event.task_id)
                            )
                        terminal_waiter = self._terminal_waiters.get(event.task_id)
                        if terminal_waiter is not None:
                            terminal_waiter.set()
                        continue
                    # Catch-all: runner-produced events, including the per-token
                    # ChunkGenerated output, which _emit diverts to the data
                    # plane (#279 Phase 2).
                    await self._emit(event)
            # The runner ended its event stream, so it is exiting. Check it now,
            # as a broken stream is checked, instead of leaving the exit to the
            # five-second liveness watch.
            await self._check_runner(RuntimeError("Runner closed its event stream"))
        except (ClosedResourceError, BrokenResourceError) as e:
            await self._check_runner(e)
        finally:
            for tid in self.pending:
                self.pending[tid].set()

    async def _forward_diagnostics(self) -> None:
        """Consume local-only runner diagnostic updates without forwarding them."""

        try:
            with self._diag_recv as diagnostics:
                async for update in diagnostics:
                    self._apply_diagnostic_update(update)
        except (ClosedResourceError, BrokenResourceError):
            return

    async def _watch_runner(self) -> None:
        with self._cancel_watch_runner:
            while True:
                await anyio.sleep(5)
                if not self.runner_process.is_alive():
                    await self._check_runner(RuntimeError("Runner found to be dead"))

    async def _check_runner(self, e: Exception) -> None:
        self._record_milestone("runner_check", e.__class__.__name__)
        if not self._cancel_watch_runner.cancel_called:
            self._cancel_watch_runner.cancel()
        logger.info("Checking runner's status")
        if self.runner_process.is_alive():
            logger.info("Runner was found to be alive, attempting to join process")
            await to_thread.run_sync(self.runner_process.join, 5)
        rc = self.runner_process.exitcode
        logger.info(f"Runner exited with exit code {rc}")
        if rc == 0:
            return

        if isinstance(rc, int) and rc < 0:
            sig = -rc
            try:
                cause = f"signal={sig} ({signal.strsignal(sig)})"
            except Exception:
                cause = f"signal={sig}"
        elif rc == WEDGE_EXIT_CODE:
            # The deadline watchdog declared a GPU wedge and hard-exited.
            # Mark it so the worker gives the instance up instead of
            # relaunching: a wedge-exit leaks wired GPU memory (~one shard
            # per attempt, reboot-only recovery), so retries kill the node.
            cause = (
                f"{WEDGE_FAILURE_MARKER}: deadline watchdog declared a GPU "
                "wedge (faulted Metal eval); wired memory may have leaked"
            )
        else:
            cause = f"exitcode={rc}"

        logger.opt(exception=e).error(f"Runner terminated with {cause}")

        for task in self.in_progress.values():
            if isinstance(
                task,
                (
                    TextGeneration,
                    ImageGeneration,
                    ImageEdits,
                    VideoGeneration,
                    MusicGeneration,
                    MusicEditing,
                    AudioSeparation,
                    TextEmbedding,
                    SpeechSynthesis,
                    AudioTranscription,
                    RealtimeAudioTranscription,
                ),
            ):
                failure_message = f"Runner shutdown before completing command ({cause})"
                with anyio.CancelScope(shield=True):
                    if self._data_sender is not None and not self._owns_data_stream():
                        # A non-output rank must not become a competing DATA
                        # publisher, but its death still invalidates the whole
                        # distributed task. Fail it on the ordered control plane
                        # so every owning API terminates the command promptly.
                        await self._event_sender.send(
                            TaskFailed(
                                task_id=task.task_id,
                                error_type="runner_terminated",
                                error_message=failure_message,
                            )
                        )
                    else:
                        await self._emit(
                            ChunkGenerated(
                                command_id=task.command_id,
                                chunk=ErrorChunk(
                                    model=self.shard_metadata.model_card.model_id,
                                    error_message=failure_message,
                                ),
                            )
                        )
                self._clear_data_stream(task.command_id)

        try:
            # The event stream closes after a runner reports its load failure.
            # Preserve that diagnosis across the ordinary exit-code notification.
            failure = (
                known_load_failure(self.status.error_message)
                if rc == 1 and isinstance(self.status, RunnerFailed)
                else None
            )
            status = RunnerFailed(
                error_message=failure.message if failure else f"Terminated ({cause})"
            )
            self._note_load_end(status)
            self.status = status
            with anyio.CancelScope(shield=True):
                await self._event_sender.send(
                    RunnerStatusUpdated(
                        runner_id=self.bound_instance.bound_runner_id,
                        runner_status=status,
                    )
                )
        except (ClosedResourceError, BrokenResourceError):
            logger.warning(
                "Event sender already closed, unable to report runner failure"
            )
        self.shutdown()

    @property
    def load_observation(self) -> LoadObservation | None:
        """How this runner's model load ended, or ``None`` while it has not."""
        return self._load_observation

    def _note_load_end(self, new: RunnerStatus) -> None:
        """Keep the end of a model load when ``new`` is one; call before assigning."""
        observed = observe_load(self.status, new, now_unix_ms=int(time.time() * 1000))
        if observed is not None:
            self._load_observation = observed

    def _record_milestone(self, name: str, detail: str | None = None) -> None:
        """Append a bounded live milestone for diagnostics."""

        self._milestones.append(
            RunnerLifecycleMilestone(at=_now_utc_iso(), name=name, detail=detail)
        )

    def _diagnostic_context(self) -> RunnerDiagnosticContext:
        """Build the stable runner context used by supervisor-authored entries."""

        # A crashed-and-reaped runner's process object is CLOSED; reading
        # .pid raises ValueError. Diagnostics must never take down the
        # worker plan-step — cancelling a task on a dead runner is exactly
        # when these entries matter most (launch E2E smoke 2026-06-05:
        # warmup crash -> cancel -> closed-pid ValueError -> node down).
        try:
            runner_pid = self.runner_process.pid
        except ValueError:
            runner_pid = None

        return RunnerDiagnosticContext(
            node_id=str(self.bound_instance.bound_node_id),
            runner_id=str(self.bound_instance.bound_runner_id),
            pid=runner_pid,
            instance_id=str(self.bound_instance.instance.instance_id),
            model_id=str(self.shard_metadata.model_card.model_id),
            rank=self.shard_metadata.device_rank,
            world_size=self.shard_metadata.world_size,
            start_layer=self.shard_metadata.start_layer,
            end_layer=self.shard_metadata.end_layer,
            n_layers=self.shard_metadata.n_layers,
        )

    def _record_supervisor_phase(
        self,
        phase: RunnerPhaseName,
        *,
        event: str,
        detail: str | None = None,
        task_id: str | None = None,
        command_id: str | None = None,
    ) -> None:
        """Record a supervisor-authored phase entry when runner IPC cannot help."""

        update = RunnerDiagnosticUpdate(
            at=_now_utc_iso(),
            phase=phase,
            event=event,
            detail=detail,
            context=self._diagnostic_context(),
            task_id=task_id,
            command_id=command_id,
        )
        self._apply_diagnostic_update(update)

    def native_music_memory_snapshot(self) -> NativeMusicMemoryObservation | None:
        """Read one current owned native observation without probing or allocation credit.

        Dead/closed runner processes and stale local receipt or native sample
        clocks withdraw this transient view. Actual device/child sequence was
        verified by the resident reader before emitting diagnostic IPC.
        """
        current = self._native_music_memory
        if current is None or self._native_music_context is None:
            return None
        observation, received = current
        if (
            time.monotonic() - received > 5
            or not -30_000
            <= time.time_ns() // 1_000_000 - observation.capacity.sampled_at_unix_ms
            <= 5_000
        ):
            return None
        try:
            if not self.runner_process.is_alive():
                return None
        except ValueError:
            return None
        return observation

    def _observe_native_music_memory(self, update: RunnerDiagnosticUpdate) -> None:
        """Validate current local runner and immutable payload/lane before refresh."""
        context = self._native_music_context
        observed = update.native_music_memory
        expected_context = self._diagnostic_context()
        if (
            context is None
            or observed is None
            or expected_context.pid is None
            or update.context != expected_context
        ):
            return
        try:
            observed = NativeMusicMemoryObservation.model_validate_json(
                observed.model_dump_json()
            )
        except ValueError:
            return
        if (
            observed.payload_sha256 != context.runtime.wheel.payload_sha256
            or observed.device != context.runtime.device
            or not -30_000
            <= time.time_ns() // 1_000_000 - observed.capacity.sampled_at_unix_ms
            <= 5_000
            or self._native_music_memory is not None
            and observed.capacity.sampled_at_unix_ms
            <= self._native_music_memory[0].capacity.sampled_at_unix_ms
        ):
            return
        self._native_music_memory = observed, time.monotonic()

    def _apply_diagnostic_update(self, update: RunnerDiagnosticUpdate) -> None:
        """Update live supervisor diagnostics from one runner diagnostic event."""

        if update.native_music_memory is not None:
            # Half-second native measurements are not phase transitions or a
            # retained history. Keep one owned sample for periodic resources.
            self._observe_native_music_memory(update)
            return
        if update.phase != self._phase:
            self._phase = update.phase
            self._phase_started_at = update.at
            self._phase_started_monotonic = time.monotonic()
        self._last_progress_at = update.at
        if update.task_id is not None:
            self._active_task_id = update.task_id
        if update.command_id is not None:
            self._active_command_id = update.command_id
        self._phase_detail = update.detail
        if update.mlx_memory is not None:
            self._last_mlx_memory = update.mlx_memory
        self._flight_recorder.append(
            RunnerFlightRecorderEntry(
                at=update.at,
                phase=update.phase,
                event=update.event,
                detail=update.detail,
                attrs=update.attrs,
                context=update.context,
                task_id=update.task_id,
                command_id=update.command_id,
                mlx_memory=update.mlx_memory,
            )
        )
        self._record_milestone(
            f"phase:{update.phase}",
            update.detail or update.event,
        )

    def _task_diagnostics(self, task: Task) -> RunnerTaskDiagnostics:
        """Return a compact diagnostics view for a runner task."""

        command_id: str | None = None
        model_id = str(self.shard_metadata.model_card.model_id)
        if isinstance(
            task,
            (
                TextGeneration,
                ImageGeneration,
                ImageEdits,
                VideoGeneration,
                MusicGeneration,
                MusicEditing,
                AudioSeparation,
                TextEmbedding,
                SpeechSynthesis,
                AudioTranscription,
            ),
        ):
            command_id = str(task.command_id)
            model_id = str(task.task_params.model)
        return RunnerTaskDiagnostics(
            task_id=str(task.task_id),
            task_kind=task.__class__.__name__,
            task_status=str(task.task_status.value),
            instance_id=str(task.instance_id),
            command_id=command_id,
            runner_id=str(self.bound_instance.bound_runner_id),
            model_id=model_id,
        )

    def process_alive(self) -> bool:
        """Return whether the runner subprocess is still running.

        Teardown closes the process object once a finished runner is reaped,
        after which ``is_alive()`` raises; a closed process is dead.
        """

        try:
            return self.runner_process.is_alive()
        except ValueError:
            return False

    def diagnostics(self) -> RunnerSupervisorDiagnostics:
        """Return live read-only diagnostics for this runner supervisor."""

        try:
            pid = self.runner_process.pid
            process_alive = self.runner_process.is_alive()
            exit_code = self.runner_process.exitcode
        except ValueError:
            # The process object is closed once a finished runner has been
            # reaped; the supervisor's own record is still worth reading.
            pid, process_alive, exit_code = None, False, None
        return RunnerSupervisorDiagnostics(
            runner_id=str(self.bound_instance.bound_runner_id),
            instance_id=str(self.bound_instance.instance.instance_id),
            node_id=str(self.bound_instance.bound_node_id),
            model_id=str(self.shard_metadata.model_card.model_id),
            device_rank=self.shard_metadata.device_rank,
            world_size=self.shard_metadata.world_size,
            start_layer=self.shard_metadata.start_layer,
            end_layer=self.shard_metadata.end_layer,
            n_layers=self.shard_metadata.n_layers,
            pid=pid,
            process_alive=process_alive,
            exit_code=exit_code,
            status_kind=self.status.__class__.__name__,
            status_since=self._status_since,
            seconds_in_status=time.monotonic() - self._status_since_monotonic,
            phase=self._phase,
            phase_started_at=self._phase_started_at,
            seconds_in_phase=time.monotonic() - self._phase_started_monotonic,
            last_progress_at=self._last_progress_at,
            active_task_id=self._active_task_id,
            active_command_id=self._active_command_id,
            phase_detail=self._phase_detail,
            last_mlx_memory=self._last_mlx_memory,
            flight_recorder=list(self._flight_recorder),
            pending_task_ids=[str(task_id) for task_id in self.pending],
            in_progress_tasks=[
                self._task_diagnostics(task) for task in self.in_progress.values()
            ],
            completed_task_count=len(self.completed),
            cancelled_task_ids=[str(task_id) for task_id in self.cancelled],
            last_task_sent_at=self._last_task_sent_at,
            last_event_received_at=self._last_event_received_at,
            last_event_type=self._last_event_type,
            milestones=list(self._milestones),
        )
