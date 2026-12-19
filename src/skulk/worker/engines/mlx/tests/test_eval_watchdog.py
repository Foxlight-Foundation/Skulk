"""Tests for the shared persistent watchdog thread in ``eval_with_timeout``."""

from __future__ import annotations

import threading
import time

import mlx.core as mx
import pytest

from skulk.worker.engines.mlx import auto_parallel


def test_eval_with_timeout_reuses_single_watchdog_thread() -> None:
    """Repeated eval calls reuse one daemon watchdog thread instead of spawning per call."""
    # Warm up once to start the singleton thread.
    auto_parallel.eval_with_timeout(mx.array([1.0]), timeout_seconds=10.0)
    watchdog_threads_before = [
        t for t in threading.enumerate() if t.name == "mlx-eval-watchdog"
    ]
    assert len(watchdog_threads_before) == 1
    thread_count_before = threading.active_count()

    x = mx.array([2.0])
    for _ in range(50):
        auto_parallel.eval_with_timeout(x + 1.0, timeout_seconds=10.0)

    watchdog_threads_after = [
        t for t in threading.enumerate() if t.name == "mlx-eval-watchdog"
    ]
    assert len(watchdog_threads_after) == 1
    assert watchdog_threads_after[0] is watchdog_threads_before[0]
    assert threading.active_count() <= thread_count_before + 1


def test_eval_with_timeout_fires_on_timeout_for_short_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled eval triggers ``on_timeout`` and calls ``os._exit(1)`` promptly."""
    release_eval = threading.Event()
    timed_out = threading.Event()
    exit_codes: list[int] = []

    def fake_eval(_item: object) -> None:
        release_eval.wait(timeout=5.0)

    def fake_exit(code: int) -> None:
        exit_codes.append(code)
        release_eval.set()

    monkeypatch.setattr(auto_parallel.mx, "eval", fake_eval)
    monkeypatch.setattr(auto_parallel.os, "_exit", fake_exit)

    t0 = time.monotonic()
    auto_parallel.eval_with_timeout(
        mx.array([1.0]),
        timeout_seconds=0.05,
        on_timeout=timed_out.set,
    )
    elapsed = time.monotonic() - t0

    assert timed_out.is_set()
    assert exit_codes == [1]
    assert elapsed < 1.0
