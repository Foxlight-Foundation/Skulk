# pyright: reportAny=false
"""Generic runner for an installed engine package.

One runner serves any packaged engine. It holds no engine name: it starts the
package's adapter, asks it to load the placement's model with the admitted
settings stated outright, and then proxies text generation straight to the
loopback endpoint the load returned. Lifecycle (load, health, cancel, unload,
stop) travels the adapter's control channel; tokens never do.

Protocol 1 / Schema 1 packages speak the frozen Chat Dialect v1 (single-stream
text, reasoning, and final usage). Protocol 2 / Schema 2 packages negotiate
their declared ``chat`` operation features from their signed ``descriptor.json``
(``text``, ``usage``, ``reasoning``, ``tools``, ``images``, ``logprobs``,
``multi_stream``) and may serve up to their admitted ``parallel_streams``
concurrently over the loopback endpoint:

* ``POST /v1/chat/completions`` with ``stream`` true and
  ``stream_options.include_usage`` true.
* Standard sampling fields (only those set by the caller), thinking/reasoning
  controls, plus declared ``tools`` / ``tool_choice`` / ``parallel_tool_calls``,
  ``logprobs`` / ``top_logprobs``, and OpenAI ``image_url`` data URIs spliced
  from verified local ``VISION_MEDIA`` bytes (never placed in ``State`` or the
  event log).
* Response: OpenAI server-sent events (or, under Protocol 2, an optional
  non-streamed ``application/json`` completion). Each event carries the response
  ``id``; deltas may carry ``content``, ``reasoning_content`` / ``reasoning``,
  ``tool_calls``, and per-token ``logprobs``; the final event before ``[DONE]``
  carries ``usage`` with an empty ``choices`` list.
* Successful streamed completion requires both a finish event and ``[DONE]``.
  EOF without either is an incomplete response, never an implicit stop.
* Cancellation is observed independently of incoming output. Before a response
  id exists, or when cancellation cannot be confirmed, the owned adapter is
  retired before the generation permit can be reused.
* A refusal is an HTTP error whose JSON body is ``{"error": {"message",
  "type", "code"}}``, or an in-stream error event with no choices. A 400 whose
  ``code`` or ``type`` is ``context_length_exceeded`` is a context overflow.

Requests outside the build's negotiated features are refused early by the API
with HTTP 400 before a streaming 200 is committed (``skulk.engines.dialect``);
the check here stays the final guard for any request that arrives another way.

A load the engine refuses, or one that took settings other than the admitted
ones, fails with ``ENGINE_LOAD_REFUSED_FAILURE_MARKER`` so the worker does not
relaunch it: loading again on this node and build repeats the answer. The
worker reports the refusal and the master places the model on another engine.
"""

import contextlib
import json
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast, final

import anyio
import httpx
from anyio.to_thread import run_sync as run_in_worker_thread

from skulk.api.types import GenerationStats, LogprobsContentItem, TopLogprobItem, Usage
from skulk.engines.adapter import (
    AdapterFailedError,
    AdapterRefusedError,
    AdapterSession,
)
from skulk.engines.compatibility import evaluate_card_descriptor_compatibility
from skulk.engines.compatibility_profiles import negotiate_profiled_operation
from skulk.engines.descriptor import EngineOptionsError
from skulk.engines.dialect import (
    V1_CHAT_OPERATION_FEATURES,
    DialectStreamError,
    DialectStreamParser,
    chat_request_body,
    dialect_usage,
    format_engine_error,
    logprob_content_items,
    negotiated_chat_features,
    parse_chat_completion_response,
    unsupported_request_reason,
)
from skulk.engines.estimate import (
    bind_descriptor_load_settings,
    normalize_engine_estimate,
)
from skulk.engines.launch import (
    ENGINE_STATE_DIR,
    adapter_session,
    engine_state_directory,
    plan_adapter_launch,
)
from skulk.engines.protocol import verify_applied_settings
from skulk.provisioning.engine_install import InstalledEngine
from skulk.shared.backends import (
    ENGINE_UNAVAILABLE_FAILURE_MARKER,
    engine_load_refusal,
)
from skulk.shared.constants import CONTEXT_LENGTH_EXCEEDED_PREFIX
from skulk.shared.models.model_cards import card_serves_speech
from skulk.shared.types.chunks import ErrorChunk, TokenChunk, ToolCallChunk
from skulk.shared.types.common import CommandId, ModelId
from skulk.shared.types.events import (
    ChunkGenerated,
    Event,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.tasks import (
    LoadModel,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from skulk.shared.types.worker.instances import BoundInstance
from skulk.shared.types.worker.runners import (
    RunnerIdle,
    RunnerLoading,
    RunnerReady,
    RunnerShutdown,
    RunnerShuttingDown,
    RunnerStatus,
)
from skulk.shared.types.worker.shards import RpcDonorShardMetadata
from skulk.utils.channels import MpReceiver, MpSender
from skulk.worker.runner.bootstrap import logger
from skulk.worker.runner.diagnostics import record_runner_phase, runner_phase
from skulk.worker.runner.engine_package.request import (
    MAX_WAITING_REQUESTS,
    WAITING_LIMIT_MESSAGE,
    package_load_request,
    resolve_parallel_streams,
)
from skulk.worker.runner.generation_stats import (
    StreamStatsClock,
    blocking_call_stats,
    usage_count,
)
from skulk.worker.runner.llm_inference.scaffolding_scrub import (
    SCAFFOLDING_MARKERS,
    StreamingScaffoldingScrub,
)
from skulk.worker.runner.served_concurrency import ServedConcurrentDispatch

_HEALTH_DEADLINE_SECONDS: Final = 10.0
_CANCEL_DEADLINE_SECONDS: Final = 10.0
_UNLOAD_DEADLINE_SECONDS: Final = 20.0
_MAX_RESPONSE_ID_CHARS: Final = 128
_CANCELLATION_POLL_SECONDS: Final = 0.05
_SCAFFOLDING_MARKERS_LONGEST_FIRST: Final = tuple(
    sorted(SCAFFOLDING_MARKERS, key=len, reverse=True)
)
_LONGEST_SCAFFOLDING_MARKER: Final = max(
    len(marker) for marker in SCAFFOLDING_MARKERS
)


def _partial_scaffolding_suffix_length(text: str) -> int:
    for length in range(min(_LONGEST_SCAFFOLDING_MARKER - 1, len(text)), 0, -1):
        tail = text[-length:]
        if any(marker.startswith(tail) for marker in SCAFFOLDING_MARKERS):
            return length
    return 0


@final
@dataclass(frozen=True)
class _HeldLogprobToken:
    text: str
    logprob: float | None
    top_logprobs: list[TopLogprobItem] | None
    logprobs_content: list[LogprobsContentItem] | None = None


def _strip_marker_spans(
    segments: list[_HeldLogprobToken],
    *,
    max_end: int | None = None,
) -> list[_HeldLogprobToken]:
    """Remove complete scaffolding markers ending at or before ``max_end`` while keeping per-token logprobs."""
    if not segments:
        return []
    current = list(segments)
    limit = sum(len(seg.text) for seg in current) if max_end is None else max_end
    if limit <= 0:
        return current
    while current and limit > 0:
        changed = False
        for marker in _SCAFFOLDING_MARKERS_LONGEST_FIRST:
            marker_len = len(marker)
            while current and limit >= marker_len:
                text = "".join(seg.text for seg in current)
                idx = text.find(marker, 0, limit)
                if idx == -1:
                    break
                changed = True
                end = idx + marker_len
                next_segments: list[_HeldLogprobToken] = []
                pos = 0
                for seg in current:
                    seg_end = pos + len(seg.text)
                    if seg_end <= idx or pos >= end:
                        next_segments.append(seg)
                    else:
                        left = seg.text[: max(0, idx - pos)]
                        right = seg.text[max(0, end - pos) :]
                        remaining = left + right
                        if remaining:
                            next_segments.append(
                                _HeldLogprobToken(
                                    text=remaining,
                                    logprob=seg.logprob,
                                    top_logprobs=seg.top_logprobs,
                                    logprobs_content=seg.logprobs_content,
                                )
                            )
                    pos = seg_end
                current = next_segments
                limit -= marker_len
        if not changed:
            break
    return current


@final
class _LogprobScaffoldingScrub:
    """Scaffolding scrub that preserves per-token logprobs without splitting tokens."""

    def __init__(self) -> None:
        self._pending: deque[_HeldLogprobToken] = deque()

    def feed(
        self,
        text: str,
        logprob: float | None,
        top_logprobs: list[TopLogprobItem] | None,
        logprobs_content: list[LogprobsContentItem] | None = None,
    ) -> list[_HeldLogprobToken]:
        if not text:
            return []
        self._pending.append(
            _HeldLogprobToken(
                text=text,
                logprob=logprob,
                top_logprobs=top_logprobs,
                logprobs_content=logprobs_content,
            )
        )
        # Compute hold-back on the unmodified raw text BEFORE stripping so short
        # markers that prefix longer ones (e.g. `<｜DSML｜` or `<atem:`) stay
        # intact while the longer marker may still arrive.
        raw = "".join(seg.text for seg in self._pending)
        keep = _partial_scaffolding_suffix_length(raw)
        safe_end = len(raw) - keep
        if safe_end <= 0:
            return []
        self._pending = deque(
            _strip_marker_spans(list(self._pending), max_end=safe_end)
        )
        if not self._pending:
            return []
        combined = "".join(seg.text for seg in self._pending)
        keep_after = max(keep, _partial_scaffolding_suffix_length(combined))
        emit_len = len(combined) - keep_after
        if emit_len <= 0:
            return []
        emittable: list[_HeldLogprobToken] = []
        remaining = emit_len
        while self._pending and len(self._pending[0].text) <= remaining:
            head = self._pending.popleft()
            emittable.append(head)
            remaining -= len(head.text)
        return emittable

    def flush(self) -> list[_HeldLogprobToken]:
        if not self._pending:
            return []
        emittable = _strip_marker_spans(list(self._pending))
        self._pending.clear()
        return emittable


def _scrub_json_content_chunks(
    chunks: list[TokenChunk],
    *,
    model_id: ModelId,
    allow_logprobs: bool,
) -> list[TokenChunk]:
    """Apply the no-tools scaffolding scrub to non-thinking JSON completion chunks."""
    out: list[TokenChunk] = []
    logprob_scrub = _LogprobScaffoldingScrub() if allow_logprobs else None
    text_scrub = None if allow_logprobs else StreamingScaffoldingScrub()

    def flush_scrub() -> None:
        if logprob_scrub is not None:
            for piece in logprob_scrub.flush():
                out.append(
                    TokenChunk(
                        model=model_id,
                        text=piece.text,
                        token_id=-1,
                        usage=None,
                        logprob=piece.logprob,
                        top_logprobs=piece.top_logprobs,
                        logprobs_content=piece.logprobs_content,
                    )
                )
        elif text_scrub is not None:
            tail = text_scrub.flush()
            if tail:
                out.append(
                    TokenChunk(model=model_id, text=tail, token_id=-1, usage=None)
                )

    for chunk in chunks:
        if chunk.is_thinking:
            flush_scrub()
            out.append(chunk)
            continue
        if logprob_scrub is not None:
            for piece in logprob_scrub.feed(
                chunk.text,
                chunk.logprob,
                chunk.top_logprobs,
                chunk.logprobs_content,
            ):
                out.append(
                    TokenChunk(
                        model=model_id,
                        text=piece.text,
                        token_id=-1,
                        usage=None,
                        logprob=piece.logprob,
                        top_logprobs=piece.top_logprobs,
                        logprobs_content=piece.logprobs_content,
                    )
                )
        elif text_scrub is not None:
            clean = text_scrub.feed(chunk.text)
            if clean:
                out.append(
                    TokenChunk(model=model_id, text=clean, token_id=-1, usage=None)
                )
    flush_scrub()
    return out

__all__ = [
    "Runner",
    "chat_request_body",
    "raise_for_engine_status",
    "raise_for_stream_error",
    "response_id",
    "unsupported_request_reason",
    "unsupported_placement_reason",
]


def response_id(line: str) -> str | None:
    """Read the response ``id`` from one server-sent event line, if it has one."""
    if not line.startswith("data:"):
        return None
    data = line[len("data:") :].strip()
    if not data or data == "[DONE]":
        return None
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict):
        return None
    found = cast("dict[str, object]", event).get("id")
    if isinstance(found, str) and 0 < len(found) <= _MAX_RESPONSE_ID_CHARS:
        return found
    return None


def raise_for_engine_status(response: httpx.Response) -> None:
    """Raise for an HTTP refusal, keeping the engine's own bounded reason.

    Reads the error body before the streamed connection closes. A context
    overflow is prefixed with the API's sentinel so the caller receives a 400.
    """
    if response.is_success:
        return
    response.read()
    try:
        body = cast(object, response.json())
    except ValueError:
        body = None
    detail = (
        cast("dict[str, object]", body).get("error") if isinstance(body, dict) else None
    )
    reason, overflow = format_engine_error(
        detail if detail is not None else response.text, response.reason_phrase
    )
    explanation = f"the engine answered {response.status_code}: {reason}"
    if response.status_code == 400 and overflow:
        explanation = f"{CONTEXT_LENGTH_EXCEEDED_PREFIX} {explanation}"
    raise RuntimeError(explanation)


def raise_for_stream_error(line: str) -> None:
    """Raise when a stream event is the engine's error event.

    An engine can accept the request, open the stream and only then refuse it
    (a prompt past the window) or fail while generating. It says so with one
    event whose object has an ``error`` member and no choices. Read as an
    ordinary event that line carries no text, so the caller would receive an
    empty reply that looks finished. A context overflow keeps the API's
    sentinel, as it does when the engine answers 400 before the stream opens.
    """
    if not line.startswith("data:") or '"error"' not in line:
        return
    try:
        event = cast(object, json.loads(line[len("data:") :]))
    except ValueError:
        return
    if not isinstance(event, dict):
        return
    fields = cast("dict[str, object]", event)
    detail = fields.get("error")
    if not detail or fields.get("choices"):
        return
    reason, overflow = format_engine_error(detail, "no reason given")
    explanation = f"the engine ended the reply with an error: {reason}"
    if overflow:
        explanation = f"{CONTEXT_LENGTH_EXCEEDED_PREFIX} {explanation}"
    raise RuntimeError(explanation)


def unsupported_placement_reason(bound_instance: BoundInstance) -> str | None:
    """Say why a placement is outside what a packaged engine serves, if it is.

    Packaged engines serve single-node text generation. Any other kind of
    placement stamped onto one is refused before an adapter is started.
    """
    shard = bound_instance.bound_shard
    if shard.world_size != 1 or isinstance(shard, RpcDonorShardMetadata):
        return "an engine package serves a model on one node"
    kinds = (
        ("source separation", bound_instance.is_separation_model),
        ("music", bound_instance.is_music_model),
        ("video", bound_instance.is_video_model),
        ("image", bound_instance.is_image_model),
        ("embedding", bound_instance.is_embedding_model),
        ("speech", card_serves_speech(shard.model_card)),
    )
    for name, matches in kinds:
        if matches:
            return f"an engine package serves text generation, not {name}"
    return None


class Runner(ServedConcurrentDispatch):
    """Serve one text placement on an installed engine package.

    Shares the served engines' dispatch loop: generation is admitted up to the
    negotiated ``parallel_streams`` (1 for Protocol 1 / single-stream builds,
    up to the descriptor and host limit for multi-stream Protocol 2 builds) and
    further requests wait in the loop's bounded queue, oldest first, where a
    cancelled one is dropped before it reaches the engine. Lifecycle tasks run
    on the dispatch thread, and an idle poll asks the adapter for the instance's
    health so a dead engine ends the runner instead of leaving it advertised as
    ready.
    """

    def __init__(
        self,
        bound_instance: BoundInstance,
        event_sender: MpSender[Event],
        task_receiver: MpReceiver[Task],
        cancel_receiver: MpReceiver[TaskId],
        installed: InstalledEngine | None,
        context_token_limit: int | None = None,
        *,
        find_installed: Callable[[], InstalledEngine | None] | None = None,
        state_root: Path = ENGINE_STATE_DIR,
    ) -> None:
        """Prepare a runner for one placement. Nothing is started until ``LoadModel``.

        ``installed`` is ``None`` when the worker is still installing the
        package: it starts the runner first so the model downloads meanwhile,
        and sends ``LoadModel`` only once the install has finished. The
        package is then read with ``find_installed`` at load.

        Raises:
            RuntimeError: Marked as a refused load when the placement is of a
                kind a packaged engine does not serve.
            ValueError: When neither a package nor a way to find one is given.
        """
        if installed is None and find_installed is None:
            raise ValueError("an engine package runner needs a package or a lookup")
        self.event_sender = event_sender
        self.task_receiver = task_receiver
        self.cancel_receiver = cancel_receiver
        self.bound_instance = bound_instance
        self.context_token_limit = context_token_limit
        self.instance, self.runner_id, self.shard_metadata = (
            bound_instance.instance,
            bound_instance.bound_runner_id,
            bound_instance.bound_shard,
        )
        unsupported = unsupported_placement_reason(bound_instance)
        if unsupported is not None:
            raise RuntimeError(engine_load_refusal("unsupported_task", unsupported))
        self._installed = installed
        self._find_installed = find_installed
        self._state_root = state_root
        self._instance_key = str(self.instance.instance_id)
        self._state_directory = (
            None if installed is None else self._instance_state_directory(installed)
        )
        self._protocol_version: int = 1
        self._chat_dialect_version: int = 1
        self._declared_chat_features: frozenset[str] = negotiated_chat_features(
            installed.descriptor if installed is not None else None
        )
        self.setup_start_time = time.time()
        self.cancelled_tasks: set[TaskId] = set()
        self.seen: set[TaskId] = set()
        initial_streams = resolve_parallel_streams(
            installed.descriptor if installed is not None else None
        )
        # The engine serves up to its admitted parallel_streams at a time, and
        # excess requests wait in the loop's own bounded queue so the worker's
        # planning loop never blocks and queued requests can be cancelled
        # before reaching the engine.
        self._init_concurrent_dispatch(
            initial_streams,
            "engine-package-gen",
            queue_admitted=True,
            max_admitted_queue=MAX_WAITING_REQUESTS,
            admission_limit_message=WAITING_LIMIT_MESSAGE,
        )
        self._stack = contextlib.ExitStack()
        self._session: AdapterSession | None = None
        # The control channel carries one exchange at a time. Health comes
        # from the dispatch thread and cancel from generation threads.
        self._control_lock = threading.Lock()
        self.base_url: str | None = None
        self.current_status: RunnerStatus = RunnerIdle()
        if installed is None:
            logger.info(
                "engine package runner created; its engine package is still "
                "being installed"
            )
        else:
            logger.info(
                f"engine package runner created for {installed.claims.engine_id} "
                f"({installed.claims.lane}, build {installed.digest[:12]})"
            )
        self.update_status(RunnerIdle())

    def _instance_state_directory(self, installed: InstalledEngine) -> Path:
        """One directory per instance, so two instances of one build never
        share a home, a temporary directory or a log."""
        return (
            engine_state_directory(installed.digest, root=self._state_root)
            / "instances"
            / self._instance_key
        )

    def _package(self) -> tuple[InstalledEngine, Path]:
        """The installed package and this instance's directory, found at load if need be.

        Raises:
            RuntimeError: Marked as a missing engine, which the worker gives
                up on instead of relaunching, when the package the worker
                installed for this placement cannot be found.
        """
        installed = self._installed
        if installed is None and self._find_installed is not None:
            installed = self._find_installed()
            if installed is not None:
                logger.info(
                    "engine package runner found its package: "
                    f"{installed.claims.engine_id} ({installed.claims.lane}, "
                    f"build {installed.digest[:12]})"
                )
        if installed is None:
            backend = self.shard_metadata.resolved_backend or ""
            raise RuntimeError(
                f"{ENGINE_UNAVAILABLE_FAILURE_MARKER}: the engine package for "
                f"backend {backend[:64]!r} was not installed when its model "
                "was loaded"
            )
        self._installed = installed
        if self._state_directory is None:
            self._state_directory = self._instance_state_directory(installed)
        return installed, self._state_directory

    # --- runner-contract plumbing ---------------------------------------------

    def update_status(self, status: RunnerStatus) -> None:
        """Record and broadcast the runner's status."""
        self.current_status = status
        self.event_sender.send(
            RunnerStatusUpdated(
                runner_id=self.runner_id, runner_status=self.current_status
            )
        )

    def send_task_status(self, task: Task, status: TaskStatus) -> None:
        """Broadcast one task's status."""
        self.event_sender.send(
            TaskStatusUpdated(task_id=task.task_id, task_status=status)
        )

    def acknowledge_task(self, task: Task) -> None:
        """Tell the worker this runner has taken a task."""
        record_runner_phase(
            "task_submission",
            event="task_acknowledged",
            detail=task.__class__.__name__,
            task_id=task.task_id,
        )
        self.event_sender.send(TaskAcknowledged(task_id=task.task_id))

    def main(self) -> None:
        """Run the shared dispatch loop until shutdown."""
        self.run_dispatch_loop()

    def handle_task(self, task: Task) -> None:
        """Serve the inline lifecycle path; generation and shutdown are the loop's."""
        match task:
            case LoadModel() if isinstance(self.current_status, RunnerIdle):
                self._load_model(task)
            case _:
                raise RuntimeError(
                    "engine package runner received unsupported task "
                    f"{task.__class__.__name__} in status "
                    f"{self.current_status.__class__.__name__}"
                )

    # --- load, health, teardown -----------------------------------------------

    def _load_model(self, task: Task) -> None:
        self.update_status(RunnerLoading())
        self.acknowledge_task(task)
        installed, state_directory = self._package()
        chat_op = None
        profile = None
        if installed.descriptor is not None:
            operation = negotiate_profiled_operation(installed.descriptor, "chat")
            chat_op = operation.negotiated
            profile = operation.profile
            if not chat_op.supported:
                raise RuntimeError(
                    engine_load_refusal(
                        chat_op.refusal_code or "feature_unsupported",
                        chat_op.reason
                        or "the package does not support chat on this host",
                    )
                )
        try:
            model, raw_settings = package_load_request(
                self.shard_metadata,
                self.context_token_limit,
                installed.claims.drafting,
                descriptor=installed.descriptor,
            )
            settings = bind_descriptor_load_settings(raw_settings, installed.descriptor)
        except EngineOptionsError as error:
            raise RuntimeError(engine_load_refusal(error.code, error.message)) from None
        try:
            with runner_phase(
                "load_model",
                detail="engine_package_load",
                task_id=task.task_id,
                attrs={
                    "engine": installed.claims.engine_id,
                    "n_ctx": settings.context_tokens,
                },
            ):
                launch = plan_adapter_launch(installed, state_directory=state_directory)
                selection = None
                if installed.descriptor is not None and profile is not None:
                    from skulk.engines.profile_authority import revalidate_profile
                    from skulk.engines.selection_receipt import write_selection_receipt

                    if self.shard_metadata.resolved_engine_build != installed.digest:
                        raise RuntimeError("Engine profile build changed")
                    selection = revalidate_profile(
                        self.shard_metadata,
                        installed.descriptor,
                        self.context_token_limit,
                        overhead_bytes=installed.claims.conservative_overhead_bytes,
                    )
                    write_selection_receipt(
                        state_directory,
                        model=model,
                        lane=installed.claims.lane,
                        build_digest=installed.digest,
                        selection=selection,
                    )
                elif self.shard_metadata.engine_profile is not None:
                    raise RuntimeError("Engine profile no longer available")
                session = self._stack.enter_context(adapter_session(launch))
                self._session = session
                protocol_version = session.version or 1
                if profile is not None and protocol_version < 2:
                    raise RuntimeError("Profiled load requires protocol 2")
                expected_features = (
                    frozenset(self.shard_metadata.engine_chat_features)
                    if self.shard_metadata.engine_chat_features is not None
                    else negotiated_chat_features(installed.descriptor)
                )
                if protocol_version < 2:
                    if settings.options:
                        raise RuntimeError(
                            engine_load_refusal(
                                "settings_invalid",
                                "adapter negotiated control protocol 1, which cannot apply engine options",
                            )
                        )
                    v2_only = expected_features - V1_CHAT_OPERATION_FEATURES
                    if v2_only:
                        missing = ", ".join(sorted(v2_only))
                        raise RuntimeError(
                            engine_load_refusal(
                                "feature_unsupported",
                                "adapter negotiated control protocol 1, which cannot serve declared chat features "
                                f"({missing})",
                            )
                        )
                    if settings.parallel_streams > 1:
                        settings = settings.model_copy(update={"parallel_streams": 1})
                    declared_features = (
                        expected_features & V1_CHAT_OPERATION_FEATURES
                        if installed.descriptor is not None
                        else V1_CHAT_OPERATION_FEATURES
                    )
                    chat_dialect_version = 1
                else:
                    declared_features = negotiated_chat_features(installed.descriptor)
                    chat_dialect_version = (
                        min(protocol_version, chat_op.interface_version)
                        if chat_op is not None
                        else 1
                    )
                if (
                    installed.descriptor is not None
                    and installed.descriptor.inspect.supported
                    and protocol_version >= 2
                ):
                    static_verdict = evaluate_card_descriptor_compatibility(
                        self.shard_metadata.model_card,
                        installed.descriptor,
                        operation="chat",
                    )
                    required = profile is not None and profile.requires_inspection
                    if profile is not None and static_verdict.result == "incompatible":
                        raise RuntimeError("Profile evidence changed before inspection")
                    if required or static_verdict.result == "unknown":
                        try:
                            inspected = session.inspect(
                                model=model,
                                options=settings.options,
                                deadline_seconds=float(
                                    installed.descriptor.inspect.timeout_seconds
                                ),
                            )
                        except AdapterRefusedError as refused:
                            if refused.code == "unsupported_model":
                                raise RuntimeError(
                                    engine_load_refusal(refused.code, refused.reason)
                                ) from None
                            inspected = None
                        except AdapterFailedError:
                            inspected = None
                        if inspected is not None and inspected.result == "incompatible":
                            raise RuntimeError(
                                engine_load_refusal(
                                    "unsupported_model",
                                    inspected.detail
                                    or inspected.reason_code
                                    or "model checkpoint is incompatible with this build",
                                )
                            )
                        # A genuine unknown from the adapter can proceed to its
                        # independent load guard. A failed or timed-out exchange
                        # cannot satisfy a requirement on this exact session.
                        if required and (
                            inspected is None
                            or inspected.reason_code == "inspect_timeout"
                            or not session.alive
                        ):
                            raise RuntimeError(
                                "Required package inspection did not complete"
                            )
                        if not session.alive:
                            # An inspect timeout terminates the hung adapter
                            # process group and degrades compatibility to
                            # unknown rather than inventing incompatible (CM3).
                            # Open a fresh session to proceed with admitted load.
                            self._stack.close()
                            self._stack = contextlib.ExitStack()
                            if selection is not None:
                                from skulk.engines.profile_authority import (
                                    revalidate_profile,
                                )
                                from skulk.engines.selection_receipt import (
                                    write_selection_receipt,
                                )

                                # The old process could write its own state. Discard
                                # it completely, reauthorize and start with a new receipt.
                                shutil.rmtree(state_directory)
                                launch = plan_adapter_launch(
                                    installed, state_directory=state_directory
                                )
                                selection = revalidate_profile(
                                    self.shard_metadata,
                                    installed.descriptor,
                                    self.context_token_limit,
                                    overhead_bytes=installed.claims.conservative_overhead_bytes,
                                )
                                write_selection_receipt(
                                    state_directory,
                                    model=model,
                                    lane=installed.claims.lane,
                                    build_digest=installed.digest,
                                    selection=selection,
                                )
                            session = self._stack.enter_context(adapter_session(launch))
                            self._session = session
                policy = self.shard_metadata.memory_settings
                if policy is not None and policy.file_reservation is not None:
                    from skulk.worker.runner.engine_package.residency import (
                        verify_file_load,
                    )

                    verify_file_load(
                        installed,
                        self.shard_metadata,
                        settings,
                        Path(model.directory),
                        state_directory,
                    )
                    report = session.estimate(
                        instance_id=self._instance_key, model=model, settings=settings
                    )
                    estimate = normalize_engine_estimate(
                        report,
                        lane=installed.claims.lane,
                        weight_bytes=self.shard_metadata.model_card.storage_size.in_bytes,
                        conservative_overhead_bytes=installed.claims.conservative_overhead_bytes,
                        unified_memory=True,
                    )
                    if not estimate.fits_file_profile(policy.file_reservation.profile):
                        raise RuntimeError(
                            "Whole-file estimate changed before load. Replan this placement."
                        )
                if selection is not None:
                    from skulk.engines.selection_receipt import verify_selection_bytes

                    if session.version != 2:
                        raise RuntimeError("Profiled load requires protocol 2")
                    verify_selection_bytes(model, selection)
                try:
                    loaded = session.load(
                        instance_id=self._instance_key, model=model, settings=settings
                    )
                except AdapterRefusedError as refused:
                    raise RuntimeError(
                        engine_load_refusal(refused.code, refused.reason)
                    ) from None
                drift = verify_applied_settings(
                    settings,
                    loaded.applied,
                    protocol_version=protocol_version,
                )
                if drift is not None:
                    # The engine sized itself differently from what admission
                    # counted. Serving on would overbook or under-serve.
                    raise RuntimeError(engine_load_refusal("settings_changed", drift))
        except Exception:
            self._teardown_server()
            raise
        self._protocol_version = protocol_version
        self._chat_dialect_version = chat_dialect_version
        self._declared_chat_features = declared_features
        if loaded.applied.parallel_streams != self._max_concurrency:
            self._reconfigure_concurrency(loaded.applied.parallel_streams)
        self.base_url = f"http://127.0.0.1:{loaded.endpoint_port}"
        self.current_status = RunnerReady()
        record_runner_phase("idle", event="runner_ready", task_id=task.task_id)
        logger.info(
            "engine package runner ready in "
            f"{time.time() - self.setup_start_time:.1f}s "
            f"(url={self.base_url}, parallel_streams={loaded.applied.parallel_streams})"
        )

    def _ensure_server_alive(self) -> None:
        """Raise when the adapter or its engine is no longer serving.

        Raising ends the runner process; the supervisor reports the crash
        instead of leaving a ready runner in front of a dead engine.
        """
        session = self._session
        if session is None or isinstance(
            self.current_status, (RunnerShuttingDown, RunnerShutdown)
        ):
            return
        try:
            with self._control_lock:
                health = session.health(
                    instance_id=self._instance_key,
                    deadline_seconds=_HEALTH_DEADLINE_SECONDS,
                )
        except (AdapterFailedError, AdapterRefusedError) as error:
            record_runner_phase("error", event="server_exited", detail=str(error))
            raise RuntimeError(
                f"engine package adapter failed its health check: {error}"
            ) from None
        if not health.ready:
            record_runner_phase("error", event="server_exited", detail="not ready")
            raise RuntimeError("engine package reports its model is no longer serving")

    def _teardown_server(self) -> None:
        """Unload, stop the adapter's whole process group, and clear instance state."""
        session, self._session = self._session, None
        stack, self._stack = self._stack, contextlib.ExitStack()
        self.base_url = None
        try:
            if session is not None and session.alive:
                with (
                    contextlib.suppress(AdapterFailedError, AdapterRefusedError),
                    self._control_lock,
                ):
                    session.unload(
                        instance_id=self._instance_key,
                        deadline_seconds=_UNLOAD_DEADLINE_SECONDS,
                    )
        finally:
            # SIGTERM raises InterruptedError on the runner's main thread.
            # Even an interrupted unload must close the separate adapter group.
            try:
                # Cancellation may retire an unaddressable adapter from a
                # generation thread; lifecycle exchanges share the same fence.
                with self._control_lock:
                    stack.close()
            except Exception as error:  # noqa: BLE001 - reported; teardown continues
                # Keep the log if the owned process group could not be drained.
                logger.opt(exception=error).error(
                    "engine package adapter did not stop cleanly"
                )
            else:
                if self._state_directory is not None:
                    shutil.rmtree(self._state_directory, ignore_errors=True)

    # --- generation -----------------------------------------------------------

    def _generate(self, task: Task) -> None:
        # Runs on a pool worker thread; runner status is the dispatch loop's.
        assert isinstance(task, TextGeneration)
        model_id = self.shard_metadata.model_card.model_id
        command_id = task.command_id
        declared_features = self._declared_chat_features
        record_runner_phase(
            "task_submission",
            event="submit_text_generation",
            task_id=task.task_id,
            command_id=str(command_id),
            attrs={"tools": bool(task.task_params.tools)},
        )
        try:
            unsupported = unsupported_request_reason(
                task.task_params, declared_features=declared_features
            )
            if unsupported is not None:
                raise RuntimeError(unsupported)
            record_runner_phase(
                "decode_stream",
                event="request_started",
                task_id=task.task_id,
                command_id=str(command_id),
            )
            body = chat_request_body(
                task.task_params,
                model_id,
                declared_features=declared_features,
                dialect_version=self._chat_dialect_version,
            )
            self._stream(task, body, declared_features)
        except Exception as error:  # noqa: BLE001 - surfaced as an ErrorChunk
            record_runner_phase(
                "error",
                event="generation_failed",
                detail=f"{type(error).__name__}: {error}",
                task_id=task.task_id,
                command_id=str(command_id),
            )
            # A protocol/HTTP error is also a failed task, not merely an error
            # frame followed by the dispatcher's default successful status.
            self._mark_generation_failed(task.task_id)
            logger.opt(exception=error).warning("engine package generation failed")
            self.event_sender.send(
                ChunkGenerated(
                    command_id=command_id,
                    chunk=ErrorChunk(model=model_id, error_message=str(error)),
                )
            )
        else:
            record_runner_phase(
                "cancel_observed"
                if self._was_cancelled(task.task_id)
                else "completion",
                event="generation_finished",
                task_id=task.task_id,
                command_id=str(command_id),
            )

    def _stream(
        self,
        task: TextGeneration,
        body: dict[str, Any],
        declared_features: AbstractSet[str] = V1_CHAT_OPERATION_FEATURES,
    ) -> None:
        """Run cancellable HTTP I/O on this generation's worker thread."""
        anyio.run(self._stream_async, task, body, declared_features)

    async def _stream_async(
        self,
        task: TextGeneration,
        body: dict[str, Any],
        declared_features: AbstractSet[str] = V1_CHAT_OPERATION_FEATURES,
    ) -> None:
        """Observe cancellation independently of output and own its cleanup."""
        base_url = self.base_url
        if base_url is None:
            raise RuntimeError("the engine package is not loaded")
        model_id = self.shard_metadata.model_card.model_id
        command_id = task.command_id
        clock = StreamStatsClock()
        request_started = time.perf_counter()
        admission_in_flight = self._admission_concurrency(task.task_id)
        parser = DialectStreamParser()
        allow_tools = "tools" in declared_features and bool(task.task_params.tools)
        allow_logprobs = "logprobs" in declared_features and (
            task.task_params.logprobs or task.task_params.top_logprobs is not None
        )
        engine_request: str | None = None
        completed = False
        declared_failure = False
        settlement_attempted = False
        stream_error: Exception | None = None
        non_stream_result: (
            tuple[list[TokenChunk], TokenChunk | ToolCallChunk] | None
        ) = None
        logprob_scrub = (
            _LogprobScaffoldingScrub()
            if (not task.task_params.tools and allow_logprobs)
            else None
        )
        scrub = (
            StreamingScaffoldingScrub()
            if (not task.task_params.tools and logprob_scrub is None)
            else None
        )
        # A queued or prefilling request can stay silent indefinitely. Only an
        # actual cancellation interrupts it; this is not a generation timeout.
        timeout = httpx.Timeout(connect=15.0, read=None, write=30.0, pool=None)

        async def settle_engine_request() -> None:
            """Settle once, including uncertain outcomes; never replay control calls."""
            nonlocal settlement_attempted
            if not settlement_attempted:
                # Once recorded, settlement must actually start and drain even
                # when normal stream shutdown cancels the observer concurrently.
                with anyio.CancelScope(shield=True):
                    settlement_attempted = True
                    await run_in_worker_thread(self._cancel_at_engine, engine_request)

        with anyio.CancelScope() as stream_scope:

            async def observe_cancellation() -> None:
                """Fence control cancellation before interrupting the HTTP read."""
                nonlocal stream_error
                try:
                    while not self._is_cancelled(task.task_id):
                        await anyio.sleep(_CANCELLATION_POLL_SECONDS)
                    # A synchronous control exchange must not block the event
                    # loop, and its owned thread must finish before slot reuse.
                    await settle_engine_request()
                except Exception as error:  # noqa: BLE001 - report failed cleanup
                    if stream_error is None:
                        stream_error = error
                finally:
                    # Async transport cancellation closes even a silent HTTP
                    # read after the engine has acknowledged or been retired.
                    stream_scope.cancel()

            async with anyio.create_task_group() as monitors:
                monitors.start_soon(observe_cancellation)
                try:
                    async with (
                        httpx.AsyncClient(timeout=timeout) as client,
                        client.stream(
                            "POST", f"{base_url}/v1/chat/completions", json=body
                        ) as response,
                    ):
                        if not response.is_success:
                            declared_failure = True
                            await response.aread()
                        raise_for_engine_status(response)
                        content_type = (
                            response.headers.get("content-type", "")
                            .split(";", 1)[0]
                            .strip()
                            .lower()
                        )
                        if (
                            self._protocol_version >= 2
                            and content_type == "application/json"
                        ):
                            await response.aread()
                            raw_json = cast(object, response.json())
                            if not isinstance(raw_json, dict):
                                raise RuntimeError(
                                    "the engine returned a non-object JSON chat response"
                                )
                            payload_dict = cast("dict[str, Any]", raw_json)
                            raw_id = payload_dict.get("id")
                            if (
                                isinstance(raw_id, str)
                                and 0 < len(raw_id) <= _MAX_RESPONSE_ID_CHARS
                            ):
                                engine_request = raw_id
                            wall_seconds = time.perf_counter() - request_started
                            raw_usage = payload_dict.get("usage")
                            stats_base = blocking_call_stats(
                                raw_usage, wall_seconds, None
                            )
                            stats = (
                                self.stamp_runner_stats(
                                    stats_base.model_copy(
                                        update={"peak_memory_usage": Memory.from_bytes(0)}
                                    ),
                                    admission_in_flight,
                                )
                                if stats_base is not None
                                else None
                            )
                            try:
                                parsed_chunks, parsed_terminal, _ = (
                                    parse_chat_completion_response(
                                        payload_dict,
                                        model_id=model_id,
                                        allow_tools=allow_tools,
                                        allow_logprobs=allow_logprobs,
                                        stats=stats,
                                    )
                                )
                            except DialectStreamError:
                                # Declared error envelope is a terminal protocol
                                # outcome; malformed JSON replies stay unsettled.
                                declared_failure = True
                                raise
                            non_stream_result = (parsed_chunks, parsed_terminal)
                            completed = True
                        else:
                            async for line in response.aiter_lines():
                                if engine_request is None:
                                    engine_request = response_id(line)
                                if self._is_cancelled(task.task_id):
                                    # Let the monitor send the one control exchange;
                                    # never publish more output for this caller.
                                    await anyio.sleep(0)
                                    continue
                                try:
                                    delta = parser.feed_line(line)
                                except DialectStreamError:
                                    # A declared refusal is already a terminal
                                    # protocol outcome, unlike transport loss.
                                    declared_failure = True
                                    raise
                                if delta is None:
                                    continue
                                if delta.done:
                                    completed = True
                                    break
                                if delta.reasoning or delta.content or delta.tool_calls:
                                    clock.mark_piece()
                                if delta.reasoning:
                                    self._send_token(
                                        command_id,
                                        model_id,
                                        delta.reasoning,
                                        is_thinking=True,
                                    )
                                if delta.content:
                                    lp_entries = delta.logprobs
                                    if logprob_scrub is not None:
                                        if (
                                            lp_entries
                                            and "".join(
                                                lp.token for lp in lp_entries
                                            )
                                            == delta.content
                                        ):
                                            for lp in lp_entries:
                                                lp_items = (
                                                    logprob_content_items((lp,))
                                                    if lp.bytes is not None
                                                    else None
                                                )
                                                for piece in logprob_scrub.feed(
                                                    lp.token,
                                                    lp.logprob,
                                                    lp.top_logprobs,
                                                    lp_items,
                                                ):
                                                    self._send_token(
                                                        command_id,
                                                        model_id,
                                                        piece.text,
                                                        logprob=piece.logprob,
                                                        top_logprobs=piece.top_logprobs,
                                                        logprobs_content=piece.logprobs_content,
                                                    )
                                        elif lp_entries:
                                            for piece in logprob_scrub.feed(
                                                delta.content,
                                                None,
                                                None,
                                                logprob_content_items(lp_entries),
                                            ):
                                                self._send_token(
                                                    command_id,
                                                    model_id,
                                                    piece.text,
                                                    logprob=piece.logprob,
                                                    top_logprobs=piece.top_logprobs,
                                                    logprobs_content=piece.logprobs_content,
                                                )
                                        else:
                                            for piece in logprob_scrub.feed(
                                                delta.content, None, None
                                            ):
                                                self._send_token(
                                                    command_id,
                                                    model_id,
                                                    piece.text,
                                                    logprob=piece.logprob,
                                                    top_logprobs=piece.top_logprobs,
                                                    logprobs_content=piece.logprobs_content,
                                                )
                                    elif allow_logprobs and lp_entries:
                                        if (
                                            "".join(lp.token for lp in lp_entries)
                                            == delta.content
                                        ):
                                            for lp in lp_entries:
                                                self._send_token(
                                                    command_id,
                                                    model_id,
                                                    lp.token,
                                                    logprob=lp.logprob,
                                                    top_logprobs=lp.top_logprobs,
                                                    logprobs_content=(
                                                        logprob_content_items((lp,))
                                                        if lp.bytes is not None
                                                        else None
                                                    ),
                                                )
                                        else:
                                            self._send_token(
                                                command_id,
                                                model_id,
                                                delta.content,
                                                logprobs_content=logprob_content_items(
                                                    lp_entries
                                                ),
                                            )
                                    else:
                                        emitted = (
                                            scrub.feed(delta.content)
                                            if scrub is not None
                                            else delta.content
                                        )
                                        if emitted:
                                            self._send_token(
                                                command_id, model_id, emitted
                                            )
                except Exception as error:  # noqa: BLE001 - preserve the engine cause
                    # Retain the original refusal/overflow instead of wrapping
                    # it in a task-group ExceptionGroup and losing API meaning.
                    if stream_error is None:
                        stream_error = error
                finally:
                    monitors.cancel_scope.cancel()
        if stream_error is not None:
            if not declared_failure and not completed:
                await settle_engine_request()
            raise stream_error
        if self._is_cancelled(task.task_id):
            if not completed:
                await settle_engine_request()
            return
        if non_stream_result is not None:
            content_chunks, terminal = non_stream_result
            if not allow_tools:
                content_chunks = _scrub_json_content_chunks(
                    content_chunks,
                    model_id=model_id,
                    allow_logprobs=allow_logprobs,
                )
            for chunk in content_chunks:
                self.event_sender.send(
                    ChunkGenerated(command_id=command_id, chunk=chunk)
                )
            self.event_sender.send(
                ChunkGenerated(command_id=command_id, chunk=terminal)
            )
            return
        if not completed or not parser.done or parser.finish_reason is None:
            # HTTP EOF does not confirm the engine stopped its work. Keep the
            # permit until control cancellation or owned retirement settles it.
            if not completed:
                await settle_engine_request()
            raise RuntimeError(
                "the engine closed an incomplete response before its finish and [DONE] events"
            )
        if logprob_scrub is not None:
            for piece in logprob_scrub.flush():
                self._send_token(
                    command_id,
                    model_id,
                    piece.text,
                    logprob=piece.logprob,
                    top_logprobs=piece.top_logprobs,
                    logprobs_content=piece.logprobs_content,
                )
        elif scrub is not None:
            tail = scrub.flush()
            if tail:
                self._send_token(command_id, model_id, tail)
        terminal = parser.finalize(
            model_id,
            allow_tools=allow_tools,
            usage=dialect_usage(parser.last_usage),
            stats=self._final_stats(clock, parser.last_usage, admission_in_flight),
        )
        self.event_sender.send(ChunkGenerated(command_id=command_id, chunk=terminal))

    def _final_stats(
        self,
        clock: StreamStatsClock,
        usage: dict[str, Any] | None,
        admission_in_flight: int,
    ) -> GenerationStats:
        """Build a generation's stats from the engine's usage and the stream clock.

        The prompt rate covers only newly processed tokens, so a cached prefix
        cannot inflate it, while the reported prompt count stays the request's
        true size. Peak memory is reported as zero, meaning unmeasured: the
        weights live in the engine process, which the adapter owns.
        """
        prompt_total = usage_count(usage, "prompt_tokens") or 0
        completion = usage_count(usage, "completion_tokens")
        processed = prompt_total
        details = None if usage is None else usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached = usage_count(cast("dict[str, Any]", details), "cached_tokens")
            if cached is not None and 0 < cached <= prompt_total:
                processed = prompt_total - cached
        base = clock.stats(
            prompt_tokens=processed,
            generation_tokens=completion if completion is not None else clock.pieces,
        ).model_copy(
            update={
                "prompt_tokens": prompt_total,
                "peak_memory_usage": Memory.from_bytes(0),
            }
        )
        return self.stamp_runner_stats(base, admission_in_flight)

    def _cancel_at_engine(self, engine_request: str | None) -> None:
        """Cancel the exact request or retire an instance that cannot confirm it.

        Before a response id exists there is no addressable control request.
        Stopping that owned adapter prevents work surviving the freed permit;
        its failed health check then asks the supervisor to replace the runner.
        """
        session = self._session
        if session is None:
            return
        with self._control_lock:
            if engine_request is not None:
                try:
                    cancelled = session.cancel(
                        instance_id=self._instance_key,
                        request_id=engine_request,
                        deadline_seconds=_CANCEL_DEADLINE_SECONDS,
                    )
                except AdapterFailedError:
                    # Failed exchanges retire the group; withdraw its endpoint
                    # before queued work can reuse this generation's permit.
                    self.base_url = None
                    return
                except AdapterRefusedError:
                    pass
                else:
                    if (
                        cancelled.acknowledged
                        and cancelled.request_id == engine_request
                    ):
                        return
            # An absent id, refusal or unconfirmed answer cannot leave the
            # engine consuming resources while a later request reuses its slot.
            self.base_url = None
            session.close()

    def _send_token(
        self,
        command_id: CommandId,
        model_id: ModelId,
        text: str,
        *,
        is_thinking: bool = False,
        finish_reason: Literal["stop", "length", "content_filter"] | None = None,
        usage: Usage | None = None,
        stats: GenerationStats | None = None,
        logprob: float | None = None,
        top_logprobs: list[TopLogprobItem] | None = None,
        logprobs_content: list[LogprobsContentItem] | None = None,
    ) -> None:
        """Emit one token chunk; an empty chunk is sent only as the terminal one."""
        if not text and finish_reason is None:
            return
        self.event_sender.send(
            ChunkGenerated(
                command_id=command_id,
                chunk=TokenChunk(
                    model=model_id,
                    text=text,
                    token_id=-1,  # the proxied stream does not expose token ids
                    usage=usage,
                    finish_reason=finish_reason,
                    is_thinking=is_thinking,
                    stats=stats,
                    logprob=logprob,
                    top_logprobs=top_logprobs,
                    logprobs_content=logprobs_content,
                ),
            )
        )
