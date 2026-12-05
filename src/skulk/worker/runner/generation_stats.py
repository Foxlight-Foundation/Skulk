"""Generation statistics for runner engines that stream detokenized text.

The MLX engine counts tokens and phases natively inside its generation loop
and attaches a :class:`~skulk.api.types.GenerationStats` to the terminal
chunk; the API forwards it to clients (the bench/harness ``generation_stats``
surface) and the field-telemetry tap reads it. The llama.cpp engines
(in-process ``llama_cpp`` and the served ``llama_server`` proxy) stream
detokenized text without those measurements, which left every request from
them stats-less (#532): dashboards, diagnostics, and the results ledger were
blind to token throughput on GPU/Linux nodes.

This module provides the shared pieces those engines need:

- :class:`StreamStatsClock`: wall-clock phase timing (request start -> first
  streamed piece = prefill; first piece -> last piece = decode), mirroring
  the MLX convention of ``generation_tps = generated tokens / decode wall
  time``.
- :func:`stats_from_llama_server_timings`: exact statistics from
  ``llama-server``'s native ``timings`` object when the server provides it.
- :func:`process_peak_memory`: peak RSS of the runner process, the nearest
  llama.cpp analog of MLX's ``mx.get_peak_memory()`` (weights are mapped
  into process memory; GPU-side VRAM is not visible from here).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, cast, final

import psutil
from loguru import logger

from skulk.api.types import (
    CompletionTokensDetails,
    GenerationStats,
    PromptTokensDetails,
    Usage,
)
from skulk.shared.types.memory import Memory

if sys.platform != "win32":
    # POSIX-only; the guard keeps this module loadable on Windows.
    import resource


def _windows_peak_working_set(pid: int | None = None) -> Memory | None:
    """Read Win32 ``PeakWorkingSetSize`` via ``psutil`` on Windows."""
    try:
        info = psutil.Process(pid).memory_info()
    except (psutil.Error, OSError):
        return None
    peak: object = getattr(info, "peak_wset", None)
    if isinstance(peak, int) and peak > 0:
        return Memory.from_bytes(peak)
    rss = int(info.rss)
    return Memory.from_bytes(rss) if rss > 0 else None


def process_peak_memory() -> Memory:
    """Peak resident set size of this process as a :class:`Memory`.

    ``ru_maxrss`` is reported in bytes on macOS and kilobytes on Linux; on
    Windows ``psutil`` exposes ``PeakWorkingSetSize`` directly in bytes.
    Correct for the in-process ``llama_cpp`` engine only; the served
    ``llama_server`` proxy must measure its child instead
    (:func:`subprocess_peak_memory`), because the model and KV cache live
    there, not in the proxy.
    """
    if sys.platform == "win32":
        return _windows_peak_working_set() or Memory.from_bytes(0)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    # int() guards the strict Memory model against platforms whose resource
    # stubs type ru_maxrss as a float.
    return Memory.from_bytes(int(peak))


def parse_vm_hwm(status_text: str) -> Memory | None:
    """Extract the ``VmHWM`` (peak RSS) line from a ``/proc/<pid>/status`` body.

    Split out from :func:`subprocess_peak_memory` so the parse is testable
    off-Linux. Returns ``None`` when the field is absent or malformed.
    """
    for line in status_text.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return Memory.from_bytes(int(parts[1]) * 1024)
            return None
    return None


def subprocess_peak_memory(pid: int) -> Memory | None:
    """Peak RSS of another process (Linux ``/proc/<pid>/status`` or Win32 ``peak_wset``).

    The served ``llama_server`` engine holds its weights and KV cache in an
    external subprocess, so the proxy's own RSS would misattribute memory in
    telemetry (PR #536 review). Returns ``None`` when unmeasurable or when the
    process has already exited; callers report unmeasured (zero) rather than a
    misleading proxy figure.
    """
    if sys.platform == "win32":
        return _windows_peak_working_set(pid)
    try:
        status_text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    return parse_vm_hwm(status_text)


@final
class StreamStatsClock:
    """Phase timer for a single streamed generation.

    Construct immediately before submitting the request, call
    :meth:`mark_piece` once per streamed token piece, and call :meth:`stats`
    when emitting the terminal chunk. Prefill is measured as request start to
    first piece and decode as first piece to last piece, so the derived rates
    match what the MLX engine reports for the same phases.

    ``now`` is injectable for tests; production uses ``time.perf_counter``.
    """

    def __init__(self, now: Callable[[], float] = time.perf_counter) -> None:
        self._now = now
        self._start = now()
        self._first: float | None = None
        self._last: float | None = None
        self._pieces = 0

    def mark_piece(self) -> None:
        """Record one streamed token piece arriving now."""
        moment = self._now()
        if self._first is None:
            self._first = moment
        self._last = moment
        self._pieces += 1

    @property
    def pieces(self) -> int:
        """Number of streamed token pieces recorded so far."""
        return self._pieces

    def stats(self, prompt_tokens: int, generation_tokens: int) -> GenerationStats:
        """Build final statistics from recorded phases and caller token counts.

        A stream that produced no pieces (or a single piece, making the decode
        span zero) reports 0.0 for the affected rate rather than inventing
        one: a zero reads as "unmeasured this request" while a fabricated
        rate would poison ledger medians.
        """
        first = self._first if self._first is not None else self._start
        last = self._last if self._last is not None else first
        prefill_seconds = max(first - self._start, 0.0)
        decode_seconds = max(last - first, 0.0)
        prompt_tps = prompt_tokens / prefill_seconds if prefill_seconds > 0 else 0.0
        generation_tps = (
            generation_tokens / decode_seconds if decode_seconds > 0 else 0.0
        )
        return GenerationStats(
            prompt_tps=prompt_tps,
            generation_tps=generation_tps,
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
            peak_memory_usage=process_peak_memory(),
        )


def stats_from_llama_server_timings(
    timings: dict[str, object],
) -> GenerationStats | None:
    """Convert ``llama-server``'s ``timings`` object into :class:`GenerationStats`.

    ``llama-server`` measures phases inside the engine (``prompt_n`` /
    ``prompt_ms`` for prefill, ``predicted_n`` / ``predicted_ms`` for decode),
    which is strictly more accurate than proxy-side wall clocks, so it wins
    whenever present. Returns ``None`` when the object does not carry the
    expected numeric fields (older servers, or a shape change), letting the
    caller fall back to wall-clock measurement.
    """

    def _number(key: str) -> float | None:
        value = timings.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    prompt_n = _number("prompt_n")
    prompt_ms = _number("prompt_ms")
    predicted_n = _number("predicted_n")
    predicted_ms = _number("predicted_ms")
    if prompt_n is None or predicted_n is None:
        return None
    # On a slot-cache hit llama-server reports only the newly processed prompt
    # suffix as prompt_n, with the cached prefix in cache_n; the request's
    # true prompt size is their sum. The rates stay over processed tokens
    # only (prompt_ms measures exactly that work).
    cache_n = _number("cache_n") or 0.0
    prompt_tps = (
        prompt_n / (prompt_ms / 1000.0)
        if prompt_ms is not None and prompt_ms > 0
        else 0.0
    )
    generation_tps = (
        predicted_n / (predicted_ms / 1000.0)
        if predicted_ms is not None and predicted_ms > 0
        else 0.0
    )
    return GenerationStats(
        prompt_tps=prompt_tps,
        generation_tps=generation_tps,
        prompt_tokens=int(prompt_n + cache_n),
        generation_tokens=int(predicted_n),
        peak_memory_usage=process_peak_memory(),
    )


def served_stream_stats(
    clock: StreamStatsClock,
    timings: dict[str, object] | None,
    *,
    batching: bool,
) -> GenerationStats:
    """Resolve a served stream's final statistics honestly under batching.

    Single-stream serving keeps the engine's own phase timings: they measure
    prefill and decode inside the engine and beat any proxy wall clock. Under
    multi-slot batching (``--parallel``) the engine's per-slot eval timings
    count only the slot's ACTIVE time, not wall time per stream, so the
    derived per-stream rates overstate reality by roughly the batch width
    (measured ~4x at 64 slots); consumers (stats surfaces, performance
    envelopes, the results ledger) read them as wall rates. In that mode the
    proxy's wall clock provides the rates while the engine's exact token
    counts are kept.

    Args:
        clock: The proxy-side stream clock (one piece marked per token).
        timings: The engine's final ``timings`` object, when it sent one.
        batching: Whether the serving engine decodes concurrent requests
            together (configured max concurrency above one).

    Returns:
        Statistics whose rates are wall-honest for the serving mode.
    """
    from_timings = (
        stats_from_llama_server_timings(timings) if timings is not None else None
    )
    if from_timings is not None and not batching:
        return from_timings
    if from_timings is not None:
        # The prompt RATE covers only newly processed tokens (a slot-cache
        # hit's cached prefix cost no prefill work and would inflate the wall
        # rate), while the reported prompt COUNT stays the request's true
        # prompt size, matching stats_from_llama_server_timings' convention.
        raw_processed = timings.get("prompt_n") if timings is not None else None
        processed_prompt = (
            int(raw_processed)
            if isinstance(raw_processed, (int, float))
            and not isinstance(raw_processed, bool)
            else from_timings.prompt_tokens
        )
        wall = clock.stats(
            prompt_tokens=processed_prompt,
            generation_tokens=from_timings.generation_tokens,
        )
        return wall.model_copy(update={"prompt_tokens": from_timings.prompt_tokens})
    return clock.stats(prompt_tokens=0, generation_tokens=clock.pieces)


def blocking_call_stats(
    usage: object,
    wall_seconds: float,
    processed_prompt_tokens: int | None = None,
) -> GenerationStats | None:
    """Statistics for a non-streamed (blocking) completion from its ``usage``.

    A blocking call exposes exact token counts but no phase split, so both
    rates are effective end-to-end rates over the whole request wall time
    (necessarily under-reporting each phase's true speed - still honest, and
    far better than the null that hid llama.cpp throughput entirely, #532).
    Returns ``None`` when ``usage`` lacks integer token counts.

    Args:
        usage: The response ``usage`` object with integer token counts.
        wall_seconds: Whole-request wall time.
        processed_prompt_tokens: When known (the engine's ``prompt_n``), the
            prompt RATE covers only these newly processed tokens so a
            slot-cache hit's cached prefix cannot inflate it; the reported
            prompt COUNT stays the request's true size from ``usage``.
    """
    if not isinstance(usage, dict):
        return None
    usage_map = cast("dict[str, object]", usage)
    prompt_tokens = usage_map.get("prompt_tokens")
    completion_tokens = usage_map.get("completion_tokens")
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    rate_window = wall_seconds if wall_seconds > 0 else 0.0
    rate_prompt = (
        processed_prompt_tokens
        if processed_prompt_tokens is not None
        else prompt_tokens
    )
    return GenerationStats(
        prompt_tps=rate_prompt / rate_window if rate_window else 0.0,
        generation_tps=completion_tokens / rate_window if rate_window else 0.0,
        prompt_tokens=prompt_tokens,
        generation_tokens=completion_tokens,
        peak_memory_usage=process_peak_memory(),
    )


def resolve_stream_token_counts(
    context_tokens: int,
    position_at_first_piece: int | None,
    pieces: int,
) -> tuple[int, int]:
    """Resolve (prompt_tokens, generation_tokens) for an in-process stream.

    Text-chunk counting alone undercounts generation whenever the binding
    buffers several sampled tokens into one streamed delta to complete a
    valid UTF-8 sequence (emoji, CJK, byte-fallback tokens). The KV position
    is the token-level truth: when the first piece arrives the engine has
    evaluated exactly the prompt (the just-sampled token is not yet
    appended), and the final position spans prompt plus all generated tokens
    except the last sampled one — hence the +1. The piece count still serves
    as a floor so a surprising binding-internal ordering can only make the
    count more conservative, never negative.

    Falls back to piece counting (prompt by subtraction) when positions were
    unavailable, and to zeros when there is no signal at all.
    """
    if position_at_first_piece is not None and context_tokens > 0:
        prompt_tokens = max(position_at_first_piece, 0)
        generation_tokens = max(context_tokens - position_at_first_piece + 1, pieces)
        return prompt_tokens, generation_tokens
    if context_tokens > 0:
        return max(context_tokens - pieces, 0), pieces
    return 0, pieces


def usage_count(usage: dict[str, Any] | None, key: str) -> int | None:
    """A non-negative integer token count from a usage object, or ``None``."""
    value = None if usage is None else usage.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _detail_count(usage: dict[str, Any], section: str, key: str, total: int) -> int:
    """One count from a usage detail section, or zero when absent or impossible.

    A count above the total it is part of cannot be true, so it is dropped
    rather than clamped into a number the engine never reported.
    """
    details = usage.get(section)
    if not isinstance(details, dict):
        return 0
    value = usage_count(cast("dict[str, Any]", details), key)
    return value if value is not None and value <= total else 0


def engine_usage(usage: dict[str, Any] | None) -> Usage | None:
    """Turn the engine's own usage report into the standard usage object.

    The engine counts tokens exactly, including how many of a reply's tokens
    were thinking and how much of the prompt it reused. That report is passed
    on as it stands: the stream cannot be counted instead, because one delta
    carries several tokens when the engine drafts. A report without a
    measured prompt gives ``None``, so an unknown count is never published
    as zero and the chat adapter falls back to the generation's stats.
    """
    prompt = usage_count(usage, "prompt_tokens")
    completion = usage_count(usage, "completion_tokens")
    if usage is None or not prompt or completion is None:
        return None
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=PromptTokensDetails(
            cached_tokens=_detail_count(
                usage, "prompt_tokens_details", "cached_tokens", prompt
            )
        ),
        completion_tokens_details=CompletionTokensDetails(
            reasoning_tokens=_detail_count(
                usage, "completion_tokens_details", "reasoning_tokens", completion
            )
        ),
    )


@final
class ReasoningText:
    """The thinking text of one reply, kept so its tokens can be counted.

    llama.cpp does not say how many of a reply's tokens were thinking: its
    usage holds one completion count, and the runner sees thinking only as
    text. The text is therefore collected as it is sent and counted once, when
    the reply ends, with the model's own tokenizer. The markers around a
    thinking block are not part of the text and are not counted.
    """

    def __init__(self) -> None:
        self._pieces: list[str] = []

    def add(self, text: str) -> None:
        """Keep one piece of thinking text.

        Args:
            text: Thinking text sent to the caller.
        """
        if text:
            self._pieces.append(text)

    def count(self, count_tokens: Callable[[str], int]) -> int:
        """Count the tokens of the collected text.

        Args:
            count_tokens: Gives the number of tokens in a text under the
                model's own tokenizer.

        Returns:
            The token count, or zero when no thinking text was sent or the
            tokenizer could not be asked. The reply is already complete by
            then, so a count that cannot be made is logged and reported as
            zero instead of failing the reply.
        """
        text = "".join(self._pieces)
        if not text:
            return 0
        try:
            return max(count_tokens(text), 0)
        except Exception as error:  # noqa: BLE001 - the reply must still end
            logger.warning(
                f"thinking tokens not counted ({type(error).__name__}: {error}); "
                + "reporting zero"
            )
            return 0


def usage_with_reasoning(
    stats: GenerationStats | None, reasoning_tokens: int
) -> Usage | None:
    """Build the standard usage object from a reply's stats and thinking count.

    Follows the chat adapter's own rule for stats: a zero prompt count means
    the prompt was not measured, and no usage is built from it, so an unknown
    count is never published as zero.

    Args:
        stats: The finished generation's stats, or ``None``.
        reasoning_tokens: Tokens of the reply that were thinking.

    Returns:
        The usage object, or ``None`` when the stats cannot support one. A
        thinking count above the reply's own token count cannot be true and
        is cut to it.
    """
    if stats is None:
        return None
    prompt = max(stats.prompt_tokens, 0)
    completion = max(stats.generation_tokens, 0)
    if prompt == 0:
        return None
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=PromptTokensDetails(),
        completion_tokens_details=CompletionTokensDetails(
            reasoning_tokens=min(max(reasoning_tokens, 0), completion)
        ),
    )
