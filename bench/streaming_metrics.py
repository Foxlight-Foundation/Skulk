"""Streaming latency, true concurrent throughput, and process-tree RSS helpers.

Shared by ``bench/skulk_bench.py`` and unit tests so TTFT, inter-token latency
(ITL) percentiles, wall-clock aggregate throughput, and local Skulk process-tree
RSS are computed consistently across benchmark runs.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import cast

import psutil


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute a linear-interpolated percentile (0..100) over ``values``.

    Args:
        values: Numeric samples (must be non-empty).
        pct: Target percentile in ``[0.0, 100.0]``.

    Returns:
        Interpolated percentile value.

    Raises:
        ValueError: If ``values`` is empty or ``pct`` is out of range.
    """
    if not values:
        raise ValueError("percentile requires at least one sample")
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"percentile must be in [0, 100], got {pct}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


@dataclass(frozen=True, slots=True)
class StreamingCompletionMetrics:
    """Latency and throughput metrics from one SSE streaming completion."""

    elapsed_s: float
    ttft_ms: float | None
    itl_mean_ms: float | None
    itl_p50_ms: float | None
    itl_p95_ms: float | None
    itl_p99_ms: float | None
    chunk_count: int
    prompt_tokens: int | None
    completion_tokens: int
    effective_tps: float
    output_text_preview: str

    def to_dict(self) -> dict[str, object]:
        """Serialize metrics into a JSON-compatible dictionary."""
        return {
            "elapsed_s": self.elapsed_s,
            "ttft_ms": self.ttft_ms,
            "itl_mean_ms": self.itl_mean_ms,
            "itl_p50_ms": self.itl_p50_ms,
            "itl_p95_ms": self.itl_p95_ms,
            "itl_p99_ms": self.itl_p99_ms,
            "chunk_count": self.chunk_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "effective_tps": self.effective_tps,
            "output_text_preview": self.output_text_preview,
        }


@dataclass(frozen=True, slots=True)
class BatchThroughputSummary:
    """Wall-clock aggregate and tail-latency summary for a concurrent batch."""

    concurrency: int
    succeeded: int
    errors: int
    batch_wall_clock_s: float
    total_completion_tokens: int
    wall_agg_gen_tps: float
    per_request_mean_tps: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    itl_p95_ms: float | None
    itl_p99_ms: float | None

    def to_dict(self) -> dict[str, object]:
        """Serialize the summary into a JSON-compatible dictionary."""
        return {
            "concurrency": self.concurrency,
            "succeeded": self.succeeded,
            "errors": self.errors,
            "batch_wall_clock_s": self.batch_wall_clock_s,
            "total_completion_tokens": self.total_completion_tokens,
            "wall_agg_gen_tps": self.wall_agg_gen_tps,
            "per_request_mean_tps": self.per_request_mean_tps,
            "ttft_p50_ms": self.ttft_p50_ms,
            "ttft_p95_ms": self.ttft_p95_ms,
            "itl_p95_ms": self.itl_p95_ms,
            "itl_p99_ms": self.itl_p99_ms,
        }


@dataclass(frozen=True, slots=True)
class ProcessTreeRssSnapshot:
    """Aggregate RSS snapshot across local Skulk node and runner processes."""

    process_count: int
    node_rss_bytes: int
    runner_rss_bytes: int
    total_rss_bytes: int
    pids: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize the snapshot into a JSON-compatible dictionary."""
        return {
            "process_count": self.process_count,
            "node_rss_bytes": self.node_rss_bytes,
            "runner_rss_bytes": self.runner_rss_bytes,
            "total_rss_bytes": self.total_rss_bytes,
            "pids": list(self.pids),
        }


def _extract_delta_text(payload: dict[str, object]) -> str:
    """Return any visible content or reasoning delta text in an SSE chunk."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choices_list = cast(list[object], choices)
    first = choices_list[0]
    if not isinstance(first, dict):
        return ""
    first_map = cast(dict[str, object], first)
    delta = first_map.get("delta")
    if not isinstance(delta, dict):
        return ""
    delta_map = cast(dict[str, object], delta)
    parts: list[str] = []
    for key in ("content", "reasoning_content", "reasoning"):
        value = delta_map.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    return "".join(parts)


def parse_sse_stream_lines(
    lines: Iterable[bytes | str],
    *,
    request_start_s: float,
    clock: Callable[[], float] = time.perf_counter,
) -> StreamingCompletionMetrics:
    """Parse an OpenAI-compatible SSE stream into TTFT, ITL, and token metrics.

    Args:
        lines: Raw SSE lines (bytes or decoded strings) yielded as they arrive.
        request_start_s: Timestamp (from ``clock``) immediately before sending
            the HTTP request.
        clock: Monotonic clock function returning seconds.

    Returns:
        Computed ``StreamingCompletionMetrics`` for the completed stream.
    """
    token_timestamps: list[float] = []
    preview_parts: list[str] = []
    preview_len = 0
    prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    saw_done = False
    saw_finish_reason = False

    for raw_line in lines:
        line = (
            raw_line.decode("utf-8", errors="replace")
            if isinstance(raw_line, bytes)
            else raw_line
        ).strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            saw_done = True
            break
        try:
            parsed_obj = cast(object, json.loads(data_str))
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed_obj, dict):
            continue
        parsed = cast(dict[str, object], parsed_obj)

        error_obj = parsed.get("error")
        if error_obj is not None:
            raise RuntimeError(f"In-band SSE error envelope: {error_obj!r}")

        choices_obj = parsed.get("choices")
        if isinstance(choices_obj, list) and choices_obj:
            first_choice = cast(list[object], choices_obj)[0]
            if (
                isinstance(first_choice, dict)
                and cast(dict[str, object], first_choice).get("finish_reason")
                is not None
            ):
                saw_finish_reason = True

        usage_obj = parsed.get("usage")
        if isinstance(usage_obj, dict):
            usage_map = cast(dict[str, object], usage_obj)
            pt = usage_map.get("prompt_tokens")
            ct = usage_map.get("completion_tokens")
            if isinstance(pt, int):
                prompt_tokens = pt
            if isinstance(ct, int):
                usage_completion_tokens = ct

        delta_text = _extract_delta_text(parsed)
        if delta_text:
            token_timestamps.append(clock())
            if preview_len < 200:
                needed = 200 - preview_len
                snippet = delta_text[:needed]
                preview_parts.append(snippet)
                preview_len += len(snippet)

    if not saw_done or not saw_finish_reason:
        raise RuntimeError(
            "Truncated SSE stream: "
            f"saw_done={saw_done}, saw_finish_reason={saw_finish_reason}"
        )

    end_s = clock()
    elapsed_s = max(0.0, end_s - request_start_s)
    ttft_ms = (
        max(0.0, (token_timestamps[0] - request_start_s) * 1000.0)
        if token_timestamps
        else None
    )

    itls_ms = [
        max(0.0, (token_timestamps[i] - token_timestamps[i - 1]) * 1000.0)
        for i in range(1, len(token_timestamps))
    ]
    if itls_ms:
        itl_mean_ms: float | None = sum(itls_ms) / len(itls_ms)
        itl_p50_ms: float | None = percentile(itls_ms, 50.0)
        itl_p95_ms: float | None = percentile(itls_ms, 95.0)
        itl_p99_ms: float | None = percentile(itls_ms, 99.0)
    else:
        itl_mean_ms = None
        itl_p50_ms = None
        itl_p95_ms = None
        itl_p99_ms = None

    chunk_count = len(token_timestamps)
    completion_tokens = (
        usage_completion_tokens if usage_completion_tokens is not None else chunk_count
    )
    decode_window_s = (
        max(0.0, token_timestamps[-1] - token_timestamps[0])
        if len(token_timestamps) >= 2
        else elapsed_s
    )
    effective_tps = (
        completion_tokens / decode_window_s
        if decode_window_s > 0.0 and completion_tokens > 0
        else 0.0
    )

    return StreamingCompletionMetrics(
        elapsed_s=elapsed_s,
        ttft_ms=ttft_ms,
        itl_mean_ms=itl_mean_ms,
        itl_p50_ms=itl_p50_ms,
        itl_p95_ms=itl_p95_ms,
        itl_p99_ms=itl_p99_ms,
        chunk_count=chunk_count,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        effective_tps=effective_tps,
        output_text_preview="".join(preview_parts),
    )


def summarize_concurrent_batch(
    *,
    concurrency: int,
    batch_wall_clock_s: float,
    completion_tokens_per_request: Sequence[int],
    per_request_tps: Sequence[float],
    errors: int = 0,
    ttft_samples_ms: Sequence[float] = (),
    itl_p95_samples_ms: Sequence[float] = (),
    itl_p99_samples_ms: Sequence[float] = (),
) -> BatchThroughputSummary:
    """Summarize a concurrent batch using true wall-clock aggregate throughput.

    Unlike ``mean(per_req_tps) * concurrency`` (which overstates throughput
    when requests finish asymmetrically), ``wall_agg_gen_tps`` divides total
    generated tokens by the batch's actual wall-clock duration.

    Args:
        concurrency: Number of requests launched concurrently.
        batch_wall_clock_s: Total elapsed wall time from batch start to last
            request completion.
        completion_tokens_per_request: Generated token count per completed
            request.
        per_request_tps: Per-request generation tok/s values.
        errors: Number of failed requests in the batch.
        ttft_samples_ms: Optional TTFT readings across completed requests.
        itl_p95_samples_ms: Optional per-request ITL p95 readings.
        itl_p99_samples_ms: Optional per-request ITL p99 readings.

    Returns:
        Aggregated ``BatchThroughputSummary``.
    """
    total_tokens = sum(completion_tokens_per_request)
    wall_agg = (
        total_tokens / batch_wall_clock_s
        if batch_wall_clock_s > 0.0 and total_tokens > 0
        else 0.0
    )
    valid_tps = [t for t in per_request_tps if t > 0.0]
    mean_tps = sum(valid_tps) / len(valid_tps) if valid_tps else 0.0
    return BatchThroughputSummary(
        concurrency=concurrency,
        succeeded=len(completion_tokens_per_request),
        errors=errors,
        batch_wall_clock_s=batch_wall_clock_s,
        total_completion_tokens=total_tokens,
        wall_agg_gen_tps=wall_agg,
        per_request_mean_tps=mean_tps,
        ttft_p50_ms=percentile(ttft_samples_ms, 50.0) if ttft_samples_ms else None,
        ttft_p95_ms=percentile(ttft_samples_ms, 95.0) if ttft_samples_ms else None,
        itl_p95_ms=percentile(itl_p95_samples_ms, 95.0) if itl_p95_samples_ms else None,
        itl_p99_ms=percentile(itl_p99_samples_ms, 99.0) if itl_p99_samples_ms else None,
    )


def _is_skulk_node_cmdline(cmdline: Sequence[str]) -> bool:
    """Return True if a process command line belongs to a Skulk node server."""
    if not cmdline:
        return False
    joined = " ".join(cmdline)
    if "skulk_bench.py" in joined or "perf_scorecard.py" in joined:
        return False
    if (
        "multiprocessing.spawn" in joined
        or "multiprocessing.resource_tracker" in joined
    ):
        return False
    if "llama-server" in joined or "vllm" in joined:
        return False
    first_tail = cmdline[0].rsplit("/", 1)[-1]
    if first_tail == "skulk":
        return True
    for i, part in enumerate(cmdline):
        tail = part.rsplit("/", 1)[-1]
        if tail == "skulk" and i <= 2:
            return True
        if part == "-m" and i + 1 < len(cmdline) and cmdline[i + 1] == "skulk.main":
            return True
    return False


def sample_local_skulk_rss(root_pid: int | None = None) -> ProcessTreeRssSnapshot:
    """Measure aggregate RSS across local Skulk node and child runner processes.

    Args:
        root_pid: Optional explicit PID of the Skulk node process. When ``None``,
            all matching local Skulk node processes and their descendants are
            summed.

    Returns:
        ``ProcessTreeRssSnapshot`` separating node RSS from child runner RSS.
    """
    node_procs: list[psutil.Process] = []
    if root_pid is not None:
        try:
            node_procs.append(psutil.Process(root_pid))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return ProcessTreeRssSnapshot(0, 0, 0, 0, ())
    else:
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmdline_raw = proc.cmdline()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            if _is_skulk_node_cmdline(cmdline_raw):
                node_procs.append(proc)

    seen_pids: set[int] = set()
    node_rss = 0
    runner_rss = 0
    ordered_pids: list[int] = []

    for node in node_procs:
        if node.pid in seen_pids:
            continue
        try:
            rss = int(node.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        seen_pids.add(node.pid)
        ordered_pids.append(node.pid)
        node_rss += rss

        try:
            children = node.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            children = []
        for child in children:
            if child.pid in seen_pids:
                continue
            try:
                child_rss = int(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            seen_pids.add(child.pid)
            ordered_pids.append(child.pid)
            runner_rss += child_rss

    return ProcessTreeRssSnapshot(
        process_count=len(ordered_pids),
        node_rss_bytes=node_rss,
        runner_rss_bytes=runner_rss,
        total_rss_bytes=node_rss + runner_rss,
        pids=tuple(ordered_pids),
    )
