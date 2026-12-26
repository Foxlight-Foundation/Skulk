import contextlib
import os
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import mlx.core as mx
from anyio import WouldBlock
from mlx_lm.tokenizer_utils import TokenizerWrapper

from skulk.api.types import GenerationStats
from skulk.shared.models.capabilities import is_gemma4_family
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    multi_node_speculation_disabled,
)
from skulk.shared.tracing import (
    begin_trace_session,
    pop_trace_session,
    record_trace_marker,
)
from skulk.shared.types.chunks import (
    ErrorChunk,
    TokenChunk,
    ToolCallChunk,
)
from skulk.shared.types.common import ModelId
from skulk.shared.types.events import (
    ChunkGenerated,
    Event,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
    TraceEventData,
    TracesCollected,
)
from skulk.shared.types.mlx import Model
from skulk.shared.types.tasks import (
    ConnectToGroup,
    LoadModel,
    Shutdown,
    StartWarmup,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from skulk.shared.types.worker.instances import BoundInstance
from skulk.shared.types.worker.runner_response import (
    GenerationResponse,
    ToolCallResponse,
)
from skulk.shared.types.worker.runners import (
    RunnerConnected,
    RunnerConnecting,
    RunnerFailed,
    RunnerIdle,
    RunnerLoaded,
    RunnerLoading,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerShuttingDown,
    RunnerStatus,
    RunnerWarmingUp,
)
from skulk.utils.channels import MpReceiver, MpSender, local_mp_channel
from skulk.worker.engines.mlx.cache import KVPrefixCache, get_kv_cache_backend
from skulk.worker.engines.mlx.utils_mlx import (
    initialize_mlx,
    load_mlx_items,
)

if TYPE_CHECKING:
    from skulk.worker.engines.mlx.vision import VisionProcessor
from skulk.worker.runner.bootstrap import (
    GROUP_CONNECT_STALL_DIAGNOSIS,
    deadline_watchdog,
    logger,
    resolve_group_connect_deadline_seconds,
    resolve_warmup_deadline_seconds,
)
from skulk.worker.runner.diagnostics import record_runner_phase, runner_phase
from skulk.worker.runner.llm_inference.batch_generator import (
    BatchGenerator,
    DualModeGenerator,
    InferenceGenerator,
    SequentialGenerator,
)

from .batch_generator import Cancelled, Finished
from .tool_parsers import (
    UNMARKED_TOOL_DIALECT,
    infer_close_scan,
    make_mlx_parser,
    make_text_dialect_parser,
)


def _should_skip_llm_warmup(
    group_size: int,
    model_id: ModelId,
    model_card: ModelCard | None,
) -> bool:
    """Return whether the synthetic warmup request should be bypassed.

    Gemma 4 distributed warmup has proven less reliable than the actual request
    path in MLX/VLM pipeline mode. Bypass only that known-problem family by
    default; the env escape hatch remains constrained to single-node runs so a
    partially configured cluster cannot strand peers in warmup collectives.
    """
    if group_size > 1 and is_gemma4_family(model_card, model_id=model_id):
        logger.warning(
            "Skipping distributed Gemma 4 synthetic warmup; marking runner ready "
            f"(model_id={model_id}, group_size={group_size})"
        )
        return True

    # Temporary escape hatch for debug sessions where we want runners to reach
    # Ready without issuing the synthetic warmup request. Normal behavior keeps
    # warmup enabled unless SKULK_SKIP_LLM_WARMUP=1 is set explicitly.
    if os.environ.get("SKULK_SKIP_LLM_WARMUP") != "1":
        return False
    if group_size > 1:
        logger.warning(
            "Ignoring SKULK_SKIP_LLM_WARMUP=1 for distributed warmup "
            f"(group_size={group_size}); synthetic warmup must stay consistent "
            "across all ranks"
        )
        return False
    return True


class ExitCode(str, Enum):
    AllTasksComplete = "AllTasksComplete"
    Shutdown = "Shutdown"


class Runner:
    def __init__(
        self,
        bound_instance: BoundInstance,
        event_sender: MpSender[Event],
        task_receiver: MpReceiver[Task],
        cancel_receiver: MpReceiver[TaskId],
        context_token_limit: int | None = None,
    ):
        self.event_sender = event_sender
        self.task_receiver = task_receiver
        self.cancel_receiver = cancel_receiver
        self.bound_instance = bound_instance
        # Static per-instance context ceiling for request admission (#145),
        # computed by the worker from gossiped node memory before spawn so
        # every rank of a multi-node instance enforces the identical limit.
        self.context_token_limit = context_token_limit

        self.instance, self.runner_id, self.shard_metadata = (
            self.bound_instance.instance,
            self.bound_instance.bound_runner_id,
            self.bound_instance.bound_shard,
        )
        self.model_id = self.shard_metadata.model_card.model_id
        self.device_rank = self.shard_metadata.device_rank

        logger.info("hello from the runner")
        if getattr(self.shard_metadata, "immediate_exception", False):
            raise Exception("Fake exception - runner failed to spin up.")
        if timeout := getattr(self.shard_metadata, "should_timeout", 0):
            time.sleep(timeout)

        from skulk.worker.engines.mlx.constants import ENGINE_MEMORY_SETTINGS

        if ENGINE_MEMORY_SETTINGS.configuration_error is not None:
            raise ValueError(
                f"MLX cache configuration is invalid: {ENGINE_MEMORY_SETTINGS.configuration_error}"
            )
        if (
            self.shard_metadata.memory_settings is not None
            and self.shard_metadata.memory_settings != ENGINE_MEMORY_SETTINGS
        ):
            raise ValueError(
                "Actual MLX cache policy differs from placement; refresh resources and retry"
            )

        self.setup_start_time = time.time()

        self.generator: Builder | InferenceGenerator = Builder(
            self.model_id,
            self.event_sender,
            self.cancel_receiver,
            self.shard_metadata.model_card,
            context_token_limit=self.context_token_limit,
        )

        self.seen: set[TaskId] = set()
        self.active_tasks: dict[
            TaskId,
            TextGeneration,
        ] = {}
        self._generator_step_count = 0

        logger.info("runner created")
        self.update_status(RunnerIdle())

    @staticmethod
    def _summarize_text_generation_task(task: TextGeneration) -> str:
        """Return a compact log summary for text generation tasks."""
        params = task.task_params
        return (
            "TextGeneration("
            f"task_id={task.task_id!r}, "
            f"command_id={task.command_id!r}, "
            f"model={params.model!r}, "
            f"input_messages={len(params.input)}, "
            f"chat_template_messages={len(params.chat_template_messages or [])}, "
            f"images={len(params.images)}, "
            f"cached_image_indices={sorted(params.image_hashes.keys())}, "
            f"total_input_chunks={params.total_input_chunks}, "
            f"image_count={params.image_count}, "
            f"stream={params.stream}, "
            f"reasoning_effort={params.reasoning_effort!r}, "
            f"enable_thinking={params.enable_thinking!r})"
        )

    def _lifecycle_context(self) -> str:
        """Return stable runner identity fields for lifecycle logs."""
        return (
            f"instance_id={self.instance.instance_id}, "
            f"runner_id={self.runner_id}, "
            f"node_id={self.bound_instance.bound_node_id}, "
            f"device_rank={self.shard_metadata.device_rank}, "
            f"world_size={self.shard_metadata.world_size}, "
            f"layers={self.shard_metadata.start_layer}:{self.shard_metadata.end_layer}"
        )

    def update_status(self, status: RunnerStatus):
        self.current_status = status
        self.event_sender.send(
            RunnerStatusUpdated(
                runner_id=self.runner_id, runner_status=self.current_status
            )
        )

    def send_task_status(self, task_id: TaskId, task_status: TaskStatus):
        self.event_sender.send(
            TaskStatusUpdated(task_id=task_id, task_status=task_status)
        )

    def acknowledge_task(self, task: Task):
        command_id = str(task.command_id) if isinstance(task, TextGeneration) else None
        record_runner_phase(
            "task_submission",
            event="task_acknowledged",
            detail=task.__class__.__name__,
            task_id=task.task_id,
            command_id=command_id,
        )
        self.event_sender.send(TaskAcknowledged(task_id=task.task_id))

    def main(self):
        with self.task_receiver:
            for task in self.task_receiver:
                if task.task_id in self.seen:
                    logger.warning("repeat task - potential error")
                    continue
                self.seen.add(task.task_id)
                self.handle_first_task(task)
                if isinstance(self.current_status, RunnerShutdown):
                    break

    def handle_first_task(self, task: Task):
        self.send_task_status(task.task_id, TaskStatus.Running)

        match task:
            case ConnectToGroup() if isinstance(
                self.current_status, (RunnerIdle, RunnerFailed)
            ):
                assert isinstance(self.generator, Builder)
                logger.info(f"runner connecting ({self._lifecycle_context()})")
                self.update_status(RunnerConnecting())
                self.acknowledge_task(task)

                # Ring init with strict=True blocks FOREVER when a neighbor
                # socket fails the post-TCP rank handshake (#265) — without
                # this deadline the instance never becomes ready and the
                # cluster loops request-timeout/cancel indefinitely. Expiry
                # exits via the wedge path: the worker gives the instance up
                # on the first failure (#260) and a fresh placement mints a
                # new ring port, which also clears stale-socket collisions.
                with (
                    deadline_watchdog(
                        resolve_group_connect_deadline_seconds(),
                        f"Group connect for {self.model_id}",
                        diagnosis=GROUP_CONNECT_STALL_DIAGNOSIS,
                    ),
                    runner_phase(
                        "connect_group",
                        detail="initialize_mlx",
                        task_id=task.task_id,
                        include_memory=True,
                    ),
                ):
                    self.generator.group = initialize_mlx(self.bound_instance)

                self.send_task_status(task.task_id, TaskStatus.Complete)
                self.update_status(RunnerConnected())
                logger.info("runner connected")

            # we load the model if it's connected with a group, or idle without a group. we should never tell a model to connect if it doesn't need to
            case LoadModel() if isinstance(self.generator, Builder) and (
                (
                    isinstance(self.current_status, RunnerConnected)
                    and self.generator.group is not None
                )
                or (
                    isinstance(self.current_status, RunnerIdle)
                    and self.generator.group is None
                )
            ):
                total_layers = (
                    self.shard_metadata.end_layer - self.shard_metadata.start_layer
                )
                logger.info(f"runner loading ({self._lifecycle_context()})")

                self.update_status(
                    RunnerLoading(layers_loaded=0, total_layers=total_layers)
                )
                self.acknowledge_task(task)

                def on_model_load_timeout() -> None:
                    self.update_status(
                        RunnerFailed(error_message="Model loading timed out")
                    )
                    time.sleep(0.5)

                def on_layer_loaded(layers_loaded: int, total: int) -> None:
                    self.update_status(
                        RunnerLoading(layers_loaded=layers_loaded, total_layers=total)
                    )

                assert (
                    ModelTask.TextGeneration in self.shard_metadata.model_card.tasks
                ), f"Incorrect model task(s): {self.shard_metadata.model_card.tasks}"
                with runner_phase(
                    "load_model",
                    detail="load_mlx_items",
                    task_id=task.task_id,
                    include_memory=True,
                ):
                    (
                        self.generator.inference_model,
                        self.generator.tokenizer,
                        self.generator.vision_processor,
                        self.generator.mtp_weights,
                        self.generator.assistant_model,
                    ) = load_mlx_items(
                        self.bound_instance,
                        self.generator.group,
                        on_timeout=on_model_load_timeout,
                        on_layer_loaded=on_layer_loaded,
                    )

                    self.generator = self.generator.build()
                record_runner_phase(
                    "load_model",
                    event="loaded",
                    detail="builder_complete",
                    task_id=task.task_id,
                    include_memory=True,
                )

                self.send_task_status(task.task_id, TaskStatus.Complete)
                self.update_status(RunnerLoaded())
                logger.info(f"runner loaded ({self._lifecycle_context()})")

            case StartWarmup() if isinstance(self.current_status, RunnerLoaded):
                assert isinstance(self.generator, InferenceGenerator)
                logger.info(f"runner warming up ({self._lifecycle_context()})")

                self.update_status(RunnerWarmingUp())
                self.acknowledge_task(task)

                warmup_generator = self.generator
                group_size = warmup_generator.group_size()
                if _should_skip_llm_warmup(
                    group_size,
                    self.model_id,
                    self.shard_metadata.model_card,
                ):
                    logger.warning(
                        "Skipping LLM warmup and marking runner ready "
                        "(temporary debug bypass; unset SKULK_SKIP_LLM_WARMUP "
                        "or set it to 0 to restore synthetic warmup)"
                    )
                else:
                    # A wedged warmup (faulted Metal eval parked forever at
                    # 0% CPU) used to leave the runner in RunnerWarmingUp
                    # indefinitely, silently blocking ALL dispatch on the
                    # node. The watchdog hard-exits the runner instead; the
                    # supervisor reports RunnerFailed and the node keeps
                    # working.
                    with (
                        deadline_watchdog(
                            resolve_warmup_deadline_seconds(),
                            f"Warmup of {self.model_id}",
                        ),
                        runner_phase(
                            "warmup",
                            detail="warmup_generator",
                            task_id=task.task_id,
                            attrs={"group_size": group_size},
                            include_memory=True,
                        ),
                    ):
                        warmup_generator.warmup()

                logger.info(
                    f"runner initialized in {time.time() - self.setup_start_time} seconds"
                )

                self.send_task_status(task.task_id, TaskStatus.Complete)
                self.update_status(RunnerReady())
                record_runner_phase(
                    "idle",
                    event="runner_ready",
                    task_id=task.task_id,
                    include_memory=True,
                )
                logger.info(f"runner ready ({self._lifecycle_context()})")

            case TextGeneration() if isinstance(self.current_status, RunnerReady):
                return_code = self.handle_generation_tasks(starting_task=task)
                if return_code == ExitCode.Shutdown:
                    return

            case Shutdown():
                self.shutdown(task)
                return

            case _:
                raise ValueError(
                    f"Received {task.__class__.__name__} outside of state machine in {self.current_status=}"
                )

    def shutdown(self, task: Task):
        logger.info("runner shutting down")
        record_runner_phase(
            "shutdown_cleanup",
            event="runner_shutdown_requested",
            task_id=task.task_id,
            include_memory=True,
        )
        self.update_status(RunnerShuttingDown())
        self.acknowledge_task(task)
        if isinstance(self.generator, InferenceGenerator):
            self.generator.close()
        record_runner_phase(
            "shutdown_cleanup",
            event="clear_cache_begin",
            task_id=task.task_id,
            include_memory=True,
        )
        mx.clear_cache()
        import gc

        gc.collect()
        record_runner_phase(
            "shutdown_cleanup",
            event="clear_cache_complete",
            task_id=task.task_id,
            include_memory=True,
        )
        self.send_task_status(task.task_id, TaskStatus.Complete)
        self.update_status(RunnerShutdown())

    def submit_text_generation(self, task: TextGeneration):
        assert isinstance(self.generator, InferenceGenerator)
        record_runner_phase(
            "task_submission",
            event="submit_text_generation",
            detail=self._summarize_text_generation_task(task),
            task_id=task.task_id,
            command_id=str(task.command_id),
            attrs={
                "images": len(task.task_params.images),
                "cached_image_indices": sorted(task.task_params.image_hashes.keys()),
            },
        )
        if task.trace_enabled:
            begin_trace_session(
                task.task_id,
                rank=self.device_rank,
                node_id=str(self.bound_instance.bound_node_id),
                model_id=str(self.model_id),
                task_kind="text",
                tags=["text_generation"],
            )
            record_trace_marker("queued", self.device_rank, task_id=task.task_id)
        self.active_tasks[task.task_id] = task
        self.generator.submit(task)

    def _flush_trace_session(self, task_id: TaskId) -> None:
        traces = pop_trace_session(task_id)
        self.event_sender.send(
            TracesCollected(
                task_id=task_id,
                rank=self.device_rank,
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

    def _flush_unfinished_trace_sessions(self) -> None:
        """Best-effort flush of any active traced tasks still in flight.

        Runs on the exception/abort path of ``handle_generation_tasks``. Without
        it, a raised ``generator.step()`` (parsing exception, model error,
        Shutdown received mid-flight) would leave ``_trace_sessions`` entries
        behind on the runner and prevent this rank's owner-addressed trace
        packet from being emitted. The aborted marker tells the API-side merge
        that this rank's trace is not a clean completion.
        """
        for task_id, task in list(self.active_tasks.items()):
            if not task.trace_enabled:
                continue
            with contextlib.suppress(Exception):
                record_trace_marker(
                    "aborted",
                    self.device_rank,
                    task_id=task_id,
                    tags=["error", "trace_abort"],
                )
            with contextlib.suppress(Exception):
                self._flush_trace_session(task_id)

    def handle_generation_tasks(self, starting_task: TextGeneration):
        assert isinstance(self.current_status, RunnerReady)
        assert isinstance(self.generator, InferenceGenerator)

        logger.info(
            "received chat request: "
            f"{self._summarize_text_generation_task(starting_task)}"
        )
        self.update_status(RunnerRunning())
        logger.info("runner running")
        self.acknowledge_task(starting_task)
        self.seen.add(starting_task.task_id)

        self.submit_text_generation(starting_task)

        try:
            return self._run_generation_loop()
        finally:
            # Flush traces on every exit path including exceptions —
            # without this the owning API never receives this rank's terminal
            # trace payload for a task whose step() raised.
            self._flush_unfinished_trace_sessions()

    def _drain_queued_tasks(self) -> "ExitCode | None":
        """Non-blockingly admit all immediately queued tasks before the next step.

        Draining the full queue (instead of one task after each decode step)
        lets concurrent bursts enter ``BatchGenerator`` / ``DualModeGenerator``
        together on step 1 for batched prefill and adaptive MTP-vs-batch routing.
        """
        while True:
            try:
                task = self.task_receiver.receive_nowait()
            except WouldBlock:
                return None

            if task.task_id in self.seen:
                logger.warning("repeat task - potential error")
                continue
            self.seen.add(task.task_id)

            match task:
                case TextGeneration():
                    self.acknowledge_task(task)
                    self.submit_text_generation(task)
                case Shutdown():
                    self.shutdown(task)
                    return ExitCode.Shutdown
                case _:
                    raise ValueError(
                        f"Received {task.__class__.__name__} outside of state machine in {self.current_status=}"
                    )

    def _run_generation_loop(self) -> "ExitCode":
        # Re-assert here so type narrowing flows into the loop body — the
        # caller already asserts these but pyright narrowing doesn't
        # transit a method-call boundary.
        assert isinstance(self.current_status, RunnerRunning)
        assert isinstance(self.generator, InferenceGenerator)
        if self._drain_queued_tasks() == ExitCode.Shutdown:
            return ExitCode.Shutdown
        while self.active_tasks:
            self._generator_step_count += 1
            active_ids = [str(task_id) for task_id in self.active_tasks]
            if self._generator_step_count == 1 or self._generator_step_count % 25 == 0:
                record_runner_phase(
                    "decode_stream",
                    event="generator_step_enter",
                    attrs={
                        "active_task_ids": active_ids,
                        "active_task_count": len(active_ids),
                        "step_count": self._generator_step_count,
                    },
                )
            results = self.generator.step()
            if self._generator_step_count == 1 or self._generator_step_count % 25 == 0:
                record_runner_phase(
                    "decode_stream",
                    event="generator_step_exit",
                    attrs={
                        "active_task_ids": active_ids,
                        "active_task_count": len(active_ids),
                        "step_count": self._generator_step_count,
                    },
                )

            finished: list[TaskId] = []
            for task_id, result in results:
                match result:
                    case Cancelled():
                        task = self.active_tasks.get(task_id)
                        if task is not None and task.trace_enabled:
                            record_trace_marker(
                                "cancel", self.device_rank, task_id=task_id
                            )
                        record_runner_phase(
                            "cancel_observed",
                            event="cancelled_result",
                            task_id=task_id,
                            command_id=str(task.command_id)
                            if task is not None
                            else None,
                            include_memory=True,
                        )
                        self.send_task_status(task_id, TaskStatus.Cancelled)
                        finished.append(task_id)
                    case Finished():
                        task = self.active_tasks.get(task_id)
                        if task is not None and task.trace_enabled:
                            record_trace_marker(
                                "finish", self.device_rank, task_id=task_id
                            )
                        record_runner_phase(
                            "completion",
                            event="finished_result",
                            task_id=task_id,
                            command_id=str(task.command_id)
                            if task is not None
                            else None,
                            include_memory=True,
                        )
                        self.send_task_status(task_id, TaskStatus.Complete)
                        finished.append(task_id)
                    case _:
                        self.send_response(result, self.active_tasks[task_id])

            for task_id in finished:
                task = self.active_tasks.get(task_id)
                if task is not None and task.trace_enabled:
                    self._flush_trace_session(task_id)
                self.active_tasks.pop(task_id, None)

            if self._drain_queued_tasks() == ExitCode.Shutdown:
                return ExitCode.Shutdown

        self.update_status(RunnerReady())
        record_runner_phase("idle", event="runner_ready", include_memory=True)
        logger.info("runner ready")

        return ExitCode.AllTasksComplete

    def _stamp_stats(
        self, stats: GenerationStats | None, task_id: TaskId
    ) -> GenerationStats | None:
        """Stamp runner ground truth onto a generation's terminal stats (#596).

        The in-process MLX runner reports its serving node, backend, task-local
        batching mode, and in-flight-at-admission count exactly like served
        runners do. Task-local truth matters for multimodal instances: text
        requests batch while image-bearing requests use sequential reference
        generation. Without provenance the API's performance-envelope tap must
        guess, which can classify a serialized request as batched or hide a
        batching regression. ``None`` passes through unchanged because only
        terminal chunks carry stats.
        """
        if stats is None:
            return None
        generator = self.generator
        batches = (
            generator.batches_for(task_id)
            if isinstance(generator, InferenceGenerator)
            else False
        )
        in_flight = (
            generator.admission_concurrency(task_id)
            if isinstance(generator, InferenceGenerator)
            else 1
        )
        return stats.model_copy(
            update={
                "serving_node": str(self.bound_instance.bound_node_id),
                "serving_backend": self.shard_metadata.resolved_backend,
                "in_flight_at_admission": max(1, in_flight),
                "serving_batches": batches,
            }
        )

    def send_response(
        self,
        response: GenerationResponse | ToolCallResponse,
        task: TextGeneration,
    ):
        match response:
            case GenerationResponse():
                if response.finish_reason == "error" and task.trace_enabled:
                    record_trace_marker(
                        "error",
                        self.device_rank,
                        task_id=task.task_id,
                        tags=["error"],
                        attrs={"message": response.text},
                    )
                if self.device_rank == 0 and response.finish_reason == "error":
                    self.event_sender.send(
                        ChunkGenerated(
                            command_id=task.command_id,
                            chunk=ErrorChunk(
                                error_message=response.text,
                                model=self.model_id,
                            ),
                        )
                    )

                elif self.device_rank == 0:
                    assert response.finish_reason not in (
                        "error",
                        "tool_calls",
                        "function_call",
                    )
                    self.event_sender.send(
                        ChunkGenerated(
                            command_id=task.command_id,
                            chunk=TokenChunk(
                                model=self.model_id,
                                text=response.text,
                                token_id=response.token,
                                usage=response.usage,
                                finish_reason=response.finish_reason,
                                stats=self._stamp_stats(response.stats, task.task_id),
                                logprob=response.logprob,
                                top_logprobs=response.top_logprobs,
                                is_thinking=response.is_thinking,
                            ),
                        )
                    )
            case ToolCallResponse():
                if task.trace_enabled:
                    record_trace_marker(
                        "tool_call_emitted",
                        self.device_rank,
                        task_id=task.task_id,
                        category="tooling",
                        tags=["tool_call"],
                        attrs={"tool_call_count": len(response.tool_calls)},
                    )
                if self.device_rank == 0:
                    self.event_sender.send(
                        ChunkGenerated(
                            command_id=task.command_id,
                            chunk=ToolCallChunk(
                                tool_calls=response.tool_calls,
                                model=self.model_id,
                                usage=response.usage,
                                stats=self._stamp_stats(response.stats, task.task_id),
                            ),
                        )
                    )


@dataclass
class Builder:
    model_id: ModelId
    event_sender: MpSender[Event]
    cancel_receiver: MpReceiver[TaskId]
    model_card: ModelCard | None = None
    inference_model: Model | None = None
    tokenizer: TokenizerWrapper | None = None
    group: mx.distributed.Group | None = None
    vision_processor: "VisionProcessor | None" = None
    mtp_weights: dict[str, mx.array] | None = None
    assistant_model: object | None = None
    # Static per-instance context ceiling for request admission (#145).
    context_token_limit: int | None = None

    def build(
        self,
    ) -> InferenceGenerator:
        assert self.model_id
        # Some valid MLX model wrappers can be falsey, so bootstrap should only
        # reject missing objects here rather than truthy-but-non-empty values.
        assert self.inference_model is not None
        assert self.tokenizer is not None

        vision_processor = self.vision_processor

        tool_parser = None
        logger.info(
            f"model has_tool_calling={self.tokenizer.has_tool_calling} using tokens {self.tokenizer.tool_call_start}, {self.tokenizer.tool_call_end}"
        )
        if (
            self.tokenizer.tool_call_start
            and self.tokenizer.tool_call_end
            and self.tokenizer.tool_parser  # type: ignore
        ):
            if self.tokenizer.tool_parser == UNMARKED_TOOL_DIALECT:  # type: ignore
                tool_parser = make_text_dialect_parser(
                    self.tokenizer.tool_call_start,
                    self.tokenizer.tool_call_end,
                )
            else:
                chat_template = getattr(self.tokenizer, "chat_template", None) or ""
                tool_parser = make_mlx_parser(
                    self.tokenizer.tool_call_start,
                    self.tokenizer.tool_call_end,
                    self.tokenizer.tool_parser,  # type: ignore
                    # Template truth at the wiring seam decides whether the
                    # closer scan may skip quoted argument content; the
                    # markers alone cannot (Qwen3 XML and Hermes JSON share
                    # <tool_call>, with different quoting rules).
                    close_scan=infer_close_scan(
                        self.tokenizer.tool_call_start,
                        chat_template if isinstance(chat_template, str) else "",
                    ),
                )

        kv_prefix_cache = KVPrefixCache(self.group)

        device_rank = 0 if self.group is None else self.group.rank()
        kv_backend = get_kv_cache_backend()
        # mlx_quantized now uses BatchableQuantizedKVCache / BatchQuantizedKVCache
        # and supports full BatchGenerator continuous batching. Remaining
        # custom quantized backends stay sequential until they implement merge/extract.
        force_sequential_for_kv_backend = kv_backend in (
            "turboquant",
            "turboquant_adaptive",
            "optiq",
        )
        force_sequential_for_gemma4 = self.group is not None and is_gemma4_family(
            self.model_card, model_id=self.model_id
        )
        # MLX-LM's BatchGenerator cannot yet carry native VLM position/model
        # state per sequence. Card-declared vision models therefore need the
        # dual-mode coordinator: text batches normally, while image-bearing
        # requests use mutually exclusive reference generation. Independent
        # constraints below still force the whole instance sequential.
        needs_reference_vision = (
            self.model_card is not None and self.model_card.vision is not None
        )
        # CARD-derived, never asset-derived: on multi-node placements only the
        # decider rank loads drafter weights (#254), so keying this off local
        # assets would put the decider on SequentialGenerator and every other
        # rank on BatchGenerator — divergent prefill splits and collective
        # schedules that wedge the pipeline (GPU timeout). The card is
        # identical on every rank; a placement-blocked card (#217) skips
        # speculation symmetrically and may batch.
        _runtime = self.model_card.runtime if self.model_card is not None else None
        _world_size = 1 if self.group is None else self.group.size()
        # Rank symmetry only matters when there ARE peer ranks: single-rank
        # runners keep the asset-derived decision (a card-declared sidecar
        # whose download failed should still be allowed to batch).
        card_declares_speculation = (
            _world_size > 1
            and _runtime is not None
            and (
                (_runtime.mtp_sidecar_repo is not None and _runtime.mtp_heads)
                or _runtime.assistant_model_repo is not None
            )
            and not multi_node_speculation_disabled(_runtime, _world_size)
        )
        # Single-node embedded MTP can pair SequentialGenerator (MTP speculative
        # decode for c=1) with BatchGenerator (continuous batching for c>=2)
        # via DualModeGenerator. Multi-node MTP and assistant-model drafting
        # stay strictly sequential for cross-rank symmetry.
        adaptive_single_node_mtp = (
            self.group is None
            and self.mtp_weights is not None
            and self.assistant_model is None
            and not card_declares_speculation
        )
        force_sequential_for_mtp = (
            card_declares_speculation
            or self.assistant_model is not None
            or (self.mtp_weights is not None and not adaptive_single_node_mtp)
        )
        no_batch_requested = os.environ.get("SKULK_NO_BATCH")
        if (
            no_batch_requested
            or force_sequential_for_kv_backend
            or force_sequential_for_gemma4
            or force_sequential_for_mtp
        ):
            if force_sequential_for_kv_backend and not no_batch_requested:
                logger.warning(
                    "Quantized KV cache backend does not yet support "
                    "batch/history mode; forcing SequentialGenerator "
                    f"(kv_backend={kv_backend})"
                )
                logger.info(f"using SequentialGenerator (kv_backend={kv_backend})")
            elif force_sequential_for_gemma4 and not no_batch_requested:
                logger.warning(
                    "Gemma 4 is not compatible with distributed BatchGenerator "
                    "mode yet; forcing SequentialGenerator"
                )
                logger.info("using SequentialGenerator (model_family=gemma4)")
            elif force_sequential_for_mtp and not no_batch_requested:
                logger.info(
                    "MTP speculative decoding requires SequentialGenerator; forcing (mtp_heads=true)"
                )
            else:
                logger.info("using SequentialGenerator (batching disabled)")
            return SequentialGenerator(
                model=self.inference_model,
                tokenizer=self.tokenizer,
                group=self.group,
                tool_parser=tool_parser,
                kv_prefix_cache=kv_prefix_cache,
                model_card=self.model_card,
                model_id=self.model_id,
                device_rank=device_rank,
                cancel_receiver=self.cancel_receiver,
                event_sender=self.event_sender,
                vision_processor=vision_processor,
                mtp_weights=self.mtp_weights,
                assistant_model=self.assistant_model,
                context_token_limit=self.context_token_limit,
            )
        if needs_reference_vision or adaptive_single_node_mtp:
            logger.info(
                "using DualModeGenerator "
                f"(text=BatchGenerator, sequential={'MTP/vision' if adaptive_single_node_mtp else 'vision'})"
            )
            text_cancel_sender, text_cancel_receiver = local_mp_channel[TaskId]()
            vision_cancel_sender, vision_cancel_receiver = local_mp_channel[TaskId]()
            return DualModeGenerator(
                text_generator=BatchGenerator(
                    model=self.inference_model,
                    tokenizer=self.tokenizer,
                    group=self.group,
                    tool_parser=tool_parser,
                    kv_prefix_cache=kv_prefix_cache,
                    model_card=self.model_card,
                    model_id=self.model_id,
                    device_rank=device_rank,
                    cancel_receiver=text_cancel_receiver,
                    event_sender=self.event_sender,
                    vision_processor=vision_processor,
                    context_token_limit=self.context_token_limit,
                ),
                vision_generator=SequentialGenerator(
                    model=self.inference_model,
                    tokenizer=self.tokenizer,
                    group=self.group,
                    tool_parser=tool_parser,
                    kv_prefix_cache=kv_prefix_cache,
                    model_card=self.model_card,
                    model_id=self.model_id,
                    device_rank=device_rank,
                    cancel_receiver=vision_cancel_receiver,
                    event_sender=self.event_sender,
                    vision_processor=vision_processor,
                    mtp_weights=self.mtp_weights,
                    context_token_limit=self.context_token_limit,
                ),
                group=self.group,
                cancel_receiver=self.cancel_receiver,
                text_cancel_sender=text_cancel_sender,
                vision_cancel_sender=vision_cancel_sender,
                prefer_sequential_for_single_text=adaptive_single_node_mtp,
            )
        logger.info("using BatchGenerator")
        return BatchGenerator(
            model=self.inference_model,
            tokenizer=self.tokenizer,
            group=self.group,
            tool_parser=tool_parser,
            kv_prefix_cache=kv_prefix_cache,
            model_card=self.model_card,
            model_id=self.model_id,
            device_rank=device_rank,
            cancel_receiver=self.cancel_receiver,
            event_sender=self.event_sender,
            vision_processor=vision_processor,
            mtp_weights=self.mtp_weights,
            context_token_limit=self.context_token_limit,
        )
