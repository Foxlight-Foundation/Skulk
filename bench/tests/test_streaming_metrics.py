"""Unit tests for Stage 0 streaming metrics, batch summaries, and RSS helpers."""

from __future__ import annotations

import os

import pytest

from bench.streaming_metrics import (
    _is_skulk_node_cmdline,  # pyright: ignore[reportPrivateUsage]
    parse_sse_stream_lines,
    percentile,
    sample_local_skulk_rss,
    summarize_concurrent_batch,
)


def test_percentile_interpolation() -> None:
    """Linear interpolation matches expected p50, p95, and p99 bounds."""
    samples = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(samples, 0.0) == 10.0
    assert percentile(samples, 50.0) == 30.0
    assert percentile(samples, 100.0) == 50.0
    assert pytest.approx(percentile(samples, 95.0), rel=1e-6) == 48.0


def test_parse_sse_stream_lines_computes_ttft_itl_and_usage() -> None:
    """SSE parser captures TTFT, inter-token latencies, reasoning deltas, and usage."""
    # Simulated monotonic timestamps:
    # request_start=10.0, chunk0=10.120 (TTFT=120ms), chunk1=10.140 (ITL=20ms),
    # chunk2=10.180 (ITL=40ms), end=10.200 (elapsed=0.200s)
    timestamps = iter([10.120, 10.140, 10.180, 10.200])
    lines = [
        b": keepalive\n",
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
        b'data: {"choices":[{"delta":{"reasoning":"hmm"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n',
        b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":128,"completion_tokens":3}}\n',
        b"data: [DONE]\n",
    ]

    metrics = parse_sse_stream_lines(
        lines,
        request_start_s=10.0,
        clock=lambda: next(timestamps),
    )

    assert metrics.chunk_count == 3
    assert metrics.prompt_tokens == 128
    assert metrics.completion_tokens == 3
    assert metrics.output_text_preview == "hmmhello world"
    assert metrics.ttft_ms == pytest.approx(120.0, abs=1e-6)
    assert metrics.itl_mean_ms == pytest.approx(30.0, abs=1e-6)
    assert metrics.itl_p50_ms == pytest.approx(30.0, abs=1e-6)
    assert metrics.itl_p95_ms == pytest.approx(39.0, abs=1e-6)
    assert metrics.elapsed_s == pytest.approx(0.200, abs=1e-6)
    assert metrics.effective_tps == pytest.approx(3.0 / 0.060, abs=1e-3)


def test_parse_sse_stream_lines_rejects_inband_errors_and_truncation() -> None:
    """In-band SSE error envelopes and truncated streams must raise."""
    with pytest.raises(RuntimeError, match="In-band SSE error"):
        parse_sse_stream_lines(
            [
                b'data: {"error":{"message":"context exceeded","type":"server_error"}}\n',
                b"data: [DONE]\n",
            ],
            request_start_s=1.0,
            clock=lambda: 1.1,
        )

    with pytest.raises(RuntimeError, match="Truncated SSE stream"):
        parse_sse_stream_lines(
            [b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'],
            request_start_s=1.0,
            clock=lambda: 1.1,
        )

    with pytest.raises(RuntimeError, match="Truncated SSE stream"):
        parse_sse_stream_lines(
            [
                b'data: {"choices":[{"delta":{"content":"no finish"}}]}\n',
                b"data: [DONE]\n",
            ],
            request_start_s=1.0,
            clock=lambda: 1.1,
        )


def test_summarize_concurrent_batch_uses_wall_clock_throughput() -> None:
    """Asymmetric finishes use true wall-clock tok/s instead of mean*concurrency."""
    # Request A: 100 tok in 1s (100 tok/s), Request B: 100 tok in 5s (20 tok/s).
    # Old broken formula: mean(100, 20) * 2 = 120 tok/s.
    # True wall-clock throughput: 200 tok / 5s = 40 tok/s.
    summary = summarize_concurrent_batch(
        concurrency=2,
        batch_wall_clock_s=5.0,
        completion_tokens_per_request=[100, 100],
        per_request_tps=[100.0, 20.0],
        ttft_samples_ms=[50.0, 250.0],
        itl_p95_samples_ms=[12.0, 48.0],
        itl_p99_samples_ms=[15.0, 60.0],
    )
    assert summary.wall_agg_gen_tps == pytest.approx(40.0, abs=1e-6)
    assert summary.per_request_mean_tps == pytest.approx(60.0, abs=1e-6)
    assert summary.ttft_p50_ms == pytest.approx(150.0, abs=1e-6)
    assert summary.itl_p99_ms == pytest.approx(59.55, abs=1e-2)


def test_skulk_cmdline_matching_and_rss_snapshot() -> None:
    """Process matcher distinguishes Skulk nodes from bench scripts and runners."""
    assert _is_skulk_node_cmdline(["/path/.venv/bin/python", "/path/.venv/bin/skulk"])
    assert _is_skulk_node_cmdline(["python3", "-m", "skulk.main"])
    assert not _is_skulk_node_cmdline(["python3", "bench/skulk_bench.py"])
    assert not _is_skulk_node_cmdline(
        ["python3", "-c", "from multiprocessing.spawn import spawn_main"]
    )

    snap = sample_local_skulk_rss(root_pid=os.getpid())
    assert snap.process_count >= 1
    assert snap.node_rss_bytes > 0
    assert snap.total_rss_bytes == snap.node_rss_bytes + snap.runner_rss_bytes
