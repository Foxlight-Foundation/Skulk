"""Local-only runner diagnostic flight-recorder helpers.

This module intentionally bypasses the event-sourced cluster state. It is an
always-on, bounded, best-effort signal path from runner subprocesses back to
their supervisors so wedged native/MLX phases remain visible even when traces
are disabled or cannot flush.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from importlib import import_module
from typing import cast

from anyio import ClosedResourceError, WouldBlock

from skulk.shared.types.diagnostics import (
    MlxMemorySnapshot,
    RunnerDiagnosticContext,
    RunnerDiagnosticUpdate,
    RunnerDiagnosticValue,
    RunnerPhaseName,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.native_music import NativeMusicMemoryObservation
from skulk.shared.types.tasks import TaskId
from skulk.utils.channels import MpSender

_diagnostic_sender: MpSender[RunnerDiagnosticUpdate] | None = None
_diagnostic_context: RunnerDiagnosticContext | None = None
_known_wired_limit_bytes: int | None = None
_thread_diagnostics = threading.local()


def _active_diagnostics() -> tuple[
    MpSender[RunnerDiagnosticUpdate] | None, RunnerDiagnosticContext | None
]:
    """Return thread-scoped diagnostics for in-process runners, else process globals."""
    thread_sender = cast(
        MpSender[RunnerDiagnosticUpdate] | None,
        getattr(_thread_diagnostics, "sender", None),
    )
    thread_context = cast(
        RunnerDiagnosticContext | None,
        getattr(_thread_diagnostics, "context", None),
    )
    if thread_sender is not None and thread_context is not None:
        return thread_sender, thread_context
    return _diagnostic_sender, _diagnostic_context


def current_runner_diagnostics() -> tuple[
    MpSender[RunnerDiagnosticUpdate] | None, RunnerDiagnosticContext | None
]:
    """Return the active runner diagnostic binding for the current thread or process."""
    return _active_diagnostics()


@contextlib.contextmanager
def scoped_runner_diagnostics(
    sender: MpSender[RunnerDiagnosticUpdate] | None,
    context: RunnerDiagnosticContext,
) -> Iterator[None]:
    """Bind runner diagnostics to the current thread without clobbering globals."""
    prev_sender = getattr(_thread_diagnostics, "sender", None)
    prev_context = getattr(_thread_diagnostics, "context", None)
    _thread_diagnostics.sender = sender
    _thread_diagnostics.context = context
    try:
        yield
    finally:
        _thread_diagnostics.sender = prev_sender
        _thread_diagnostics.context = prev_context


def _now_utc_iso() -> str:
    """Return the current UTC timestamp for diagnostic events."""

    return datetime.now(tz=timezone.utc).isoformat()


def configure_runner_diagnostics(
    sender: MpSender[RunnerDiagnosticUpdate] | None,
    context: RunnerDiagnosticContext,
) -> None:
    """Configure process-local runner diagnostic emission.

    Args:
        sender: Multiprocessing sender owned by the runner subprocess.
        context: Stable identity fields to attach to every diagnostic event.
    """

    global _diagnostic_context, _diagnostic_sender
    _diagnostic_sender = sender
    _diagnostic_context = context


def remember_wired_limit_bytes(value: int | None) -> None:
    """Remember the last configured MLX wired limit when the caller knows it."""

    global _known_wired_limit_bytes
    _known_wired_limit_bytes = value


def _memory_from_callable(module: object, name: str) -> Memory | None:
    getter = getattr(module, name, None)
    if not callable(getter):
        return None
    try:
        value = getter()
    except Exception:
        return None
    if isinstance(value, (int, float)):
        return Memory.from_bytes(int(value))
    return None


def capture_mlx_memory_snapshot() -> MlxMemorySnapshot | None:
    """Return a best-effort MLX/Metal memory snapshot for the current process."""

    if sys.platform != "darwin":
        # Diagnostics must not initialize an unused native engine on Linux.
        # Metal memory APIs are relevant only to Apple runner processes.
        return None
    for module_name in ("mlx.core", "mlx.core.metal"):
        try:
            module = import_module(module_name)
        except Exception:
            continue

        active = _memory_from_callable(module, "get_active_memory")
        cache = _memory_from_callable(module, "get_cache_memory")
        peak = _memory_from_callable(module, "get_peak_memory")
        if active is None and cache is None and peak is None:
            continue
        return MlxMemorySnapshot(
            generated_at=_now_utc_iso(),
            active=active,
            cache=cache,
            peak=peak,
            wired_limit=Memory.from_bytes(_known_wired_limit_bytes)
            if _known_wired_limit_bytes is not None
            else None,
            source=module_name,
        )
    return None


def _normalize_attr_value(value: object) -> RunnerDiagnosticValue | None:
    """Coerce diagnostic attrs into the bounded JSON-safe schema."""

    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return value
    if isinstance(value, (list, tuple)):
        normalized = [str(item) for item in cast(Sequence[object], value)]
        return normalized
    if value is None:
        return None
    return str(value)


def normalize_attrs(
    attrs: dict[str, object] | None,
) -> dict[str, RunnerDiagnosticValue]:
    """Return attrs filtered to values supported by diagnostic models."""

    if attrs is None:
        return {}
    normalized: dict[str, RunnerDiagnosticValue] = {}
    for key, value in attrs.items():
        normalized_value = _normalize_attr_value(value)
        if normalized_value is not None:
            normalized[str(key)] = normalized_value
    return normalized


def _task_id_string(task_id: TaskId | str | None) -> str | None:
    return None if task_id is None else str(task_id)


def record_native_music_memory(observation: NativeMusicMemoryObservation) -> None:
    """Forward a current native observation over non-blocking local diagnostic IPC.

    The resident reader has verified actual child, payload, device and sequence.
    This separate observation is consumed before phase/history processing by
    its owning supervisor. A full channel drops a sample without stalling native
    output; later samples refresh it and stale observations grant no capacity.
    """
    sender, context = _active_diagnostics()
    if sender is None or context is None:
        return
    update = RunnerDiagnosticUpdate(
        at=_now_utc_iso(),
        phase="idle",
        event="native_music_memory",
        context=context.model_copy(update={"pid": os.getpid()}),
        native_music_memory=observation,
    )
    with contextlib.suppress(WouldBlock, ClosedResourceError, OSError, ValueError):
        sender.send_nowait(update)


def record_runner_phase(
    phase: RunnerPhaseName,
    *,
    event: str = "phase",
    detail: str | None = None,
    attrs: dict[str, object] | None = None,
    task_id: TaskId | str | None = None,
    command_id: str | None = None,
    include_memory: bool = False,
) -> None:
    """Emit one non-blocking runner diagnostic update if configured."""

    sender, context = _active_diagnostics()
    if sender is None or context is None:
        return

    update = RunnerDiagnosticUpdate(
        at=_now_utc_iso(),
        phase=phase,
        event=event,
        detail=detail,
        attrs=normalize_attrs(attrs),
        context=context.model_copy(update={"pid": os.getpid()}),
        task_id=_task_id_string(task_id),
        command_id=command_id,
        mlx_memory=capture_mlx_memory_snapshot() if include_memory else None,
    )
    with contextlib.suppress(WouldBlock, ClosedResourceError, OSError, ValueError):
        sender.send_nowait(update)


@contextlib.contextmanager
def runner_phase(
    phase: RunnerPhaseName,
    *,
    detail: str | None = None,
    attrs: dict[str, object] | None = None,
    task_id: TaskId | str | None = None,
    command_id: str | None = None,
    include_memory: bool = False,
) -> Iterator[None]:
    """Record phase entry and exit around a runner operation."""

    record_runner_phase(
        phase,
        event="enter",
        detail=detail,
        attrs=attrs,
        task_id=task_id,
        command_id=command_id,
        include_memory=include_memory,
    )
    try:
        yield
    except BaseException as exc:
        if type(exc).__name__ == "PrefillCancelled":
            record_runner_phase(
                "cancel_observed",
                event="prefill_cancelled",
                detail=detail,
                attrs=attrs,
                task_id=task_id,
                command_id=command_id,
                include_memory=True,
            )
        else:
            record_runner_phase(
                "error",
                event="exception",
                detail=f"{type(exc).__name__}: {exc}",
                attrs=attrs,
                task_id=task_id,
                command_id=command_id,
                include_memory=True,
            )
        raise
    else:
        record_runner_phase(
            phase,
            event="exit",
            detail=detail,
            attrs=attrs,
            task_id=task_id,
            command_id=command_id,
            include_memory=include_memory,
        )
