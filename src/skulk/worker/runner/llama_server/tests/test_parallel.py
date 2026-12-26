# pyright: reportAny=false, reportPrivateUsage=false
"""Tests for llama-server parallel-slot sizing."""

import threading
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from anyio import WouldBlock

from skulk.shared.types.tasks import TaskId
from skulk.worker.runner.llama_server.runner import (
    _RESERVATION_GROWTH_MARGIN_TOKENS,
    _UNBOUNDED_OUTPUT_RESERVATION_TOKENS,
    Runner,
    _ContextLease,
    _effective_server_parallel,
    _llama_server_parallel,
    _request_context_reservation,
    _slot_server_args,
)


def test_vision_with_mtp_degrades_to_serial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the unqualified vision-plus-MTP combination loses concurrency."""

    monkeypatch.setenv("SKULK_LLAMA_SERVER_PARALLEL", "8")
    monkeypatch.delenv("SKULK_LLAMA_SERVER_FORCE_NO_SPEC", raising=False)
    vision_mtp = SimpleNamespace(
        vision=object(),
        runtime=SimpleNamespace(served_spec_type="draft_mtp"),
    )
    vision_plain = SimpleNamespace(
        vision=object(),
        runtime=SimpleNamespace(served_spec_type="none"),
    )
    text_mtp = SimpleNamespace(
        vision=None,
        runtime=SimpleNamespace(served_spec_type="draft_mtp"),
    )

    assert _effective_server_parallel(vision_mtp) == 1
    assert _effective_server_parallel(vision_plain) == 8
    assert _effective_server_parallel(text_mtp) == 8

    monkeypatch.setenv("SKULK_LLAMA_SERVER_FORCE_NO_SPEC", "1")
    assert _effective_server_parallel(vision_mtp) == 8


def test_parallel_defaults_to_sixteen(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unset node serves the fleet-qualified concurrent width.

    The served engine exists to batch requests, and a unified KV buffer keeps
    the full stamped window available to every slot. Shipping one slot made a
    fresh install serial while the release fleet exercised sixteen.
    """
    monkeypatch.delenv("SKULK_LLAMA_SERVER_PARALLEL", raising=False)

    assert _llama_server_parallel() == 16
    assert _slot_server_args(_llama_server_parallel()) == [
        "--parallel",
        "16",
        "--kv-unified",
    ]


def test_parallel_rejects_invalid_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid and non-positive overrides fall back to the shipped width."""
    monkeypatch.setenv("SKULK_LLAMA_SERVER_PARALLEL", "not-an-integer")
    assert _llama_server_parallel() == 16

    monkeypatch.setenv("SKULK_LLAMA_SERVER_PARALLEL", "0")
    assert _llama_server_parallel() == 16

    monkeypatch.setenv("SKULK_LLAMA_SERVER_PARALLEL", "-4")
    assert _llama_server_parallel() == 16


def test_parallel_honors_the_declared_count_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The declared slot count is passed through without a context-derived cap.

    The old cap collapsed a high count to ``floor(n_ctx / 8192)`` because
    llama.cpp sliced the single ``-c`` window into fixed per-slot shares. The
    runner now launches with ``--kv-unified`` above one slot, which removes the
    slicing entirely, so capping would only take away concurrency the operator
    asked for without protecting anything (#689).
    """
    monkeypatch.setenv("SKULK_LLAMA_SERVER_PARALLEL", "8")
    assert _llama_server_parallel() == 8

    # Previously capped to 2 against a 16k window; now honored, because every
    # slot still sees all 16k rather than 8k.
    monkeypatch.setenv("SKULK_LLAMA_SERVER_PARALLEL", "64")
    assert _llama_server_parallel() == 64


def test_serial_slot_args_stay_byte_identical() -> None:
    """One slot launches with exactly the flags previous releases used.

    ``--kv-unified`` changes how slots share the KV buffer, and at one slot
    there is nothing to share, so adding it would only perturb the validated
    single-slot paths (draft-mtp speculation, the RPC driver) and every shipped
    install for no behavioral gain.
    """
    assert _slot_server_args(1) == ["--parallel", "1"]


def test_concurrent_slot_args_request_a_unified_kv_buffer() -> None:
    """Above one slot the runner asks for one shared window, not N slices.

    Without ``--kv-unified``, llama.cpp sets each slot's context to
    ``n_ctx / n_seq_max``, so N slots would serve a fraction of the
    ``context_token_limit`` placement stamped while the API kept admitting
    against the full one (#689).
    """
    assert _slot_server_args(4) == ["--parallel", "4", "--kv-unified"]
    assert _slot_server_args(2) == ["--parallel", "2", "--kv-unified"]


def test_context_reservation_bounds_omitted_output() -> None:
    """An omitted output limit uses remaining context while keeping admission reservation finite."""
    max_output, reservation = _request_context_reservation(
        input_tokens=128,
        requested_max_output_tokens=None,
        context_pool_tokens=32768,
        configured_max_output_tokens=None,
    )

    assert max_output == 32768 - 128
    assert reservation == 128 + _UNBOUNDED_OUTPUT_RESERVATION_TOKENS


def test_context_reservation_honors_explicit_operator_ceiling() -> None:
    """Explicit SKULK_MAX_OUTPUT_TOKENS still bounds omitted max_tokens."""
    max_output, reservation = _request_context_reservation(
        input_tokens=128,
        requested_max_output_tokens=None,
        context_pool_tokens=32768,
        configured_max_output_tokens=2048,
    )

    assert max_output == 2048
    assert reservation == 128 + 2048


def test_context_reservation_clamps_tight_remaining_context() -> None:
    """When prompt leaves only a few tokens, both output and reservation clamp cleanly."""
    max_output, reservation = _request_context_reservation(
        input_tokens=32700,
        requested_max_output_tokens=None,
        context_pool_tokens=32768,
        configured_max_output_tokens=None,
    )

    assert max_output == 68
    assert reservation == 32768


def test_context_reservation_allows_bounded_concurrent_requests() -> None:
    """Small explicit requests reserve only their worst-case KV footprint."""
    max_output, reservation = _request_context_reservation(
        input_tokens=256,
        requested_max_output_tokens=128,
        context_pool_tokens=8192,
    )

    assert max_output == 128
    assert reservation == 384


def test_context_reservation_runs_an_over_window_request_alone() -> None:
    """A request the server must reject cannot overbook the shared pool."""
    max_output, reservation = _request_context_reservation(
        input_tokens=8000,
        requested_max_output_tokens=1024,
        context_pool_tokens=8192,
    )

    assert max_output == 1024
    assert reservation == 8192


def test_context_budget_tracks_only_resource_active_requests() -> None:
    """The weighted gate reserves shared KV and refines concurrency stamps."""
    runner = Runner.__new__(Runner)
    runner._serving_context_tokens = 8192
    runner._context_budget_condition = threading.Condition()
    runner._reserved_context_tokens = 0
    runner._context_active_requests = 0
    runner._context_waiters = deque()
    runner._context_growth_waiters = 0
    runner.server_proc = None
    runner._init_concurrent_dispatch(16, "test")
    runner.cancel_receiver = MagicMock()
    runner.cancel_receiver.receive_nowait.side_effect = WouldBlock
    runner.cancelled_tasks = set()
    first = TaskId("first")
    second = TaskId("second")
    with runner._admission_lock:
        runner._admission_inflight[first] = 1
        runner._admission_inflight[second] = 2

    assert runner._acquire_context_budget(first, 2048)
    assert runner._acquire_context_budget(second, 4096)
    assert runner._reserved_context_tokens == 6144
    assert runner._admission_concurrency(first) == 1
    assert runner._admission_concurrency(second) == 2

    runner._release_context_budget(2048)
    runner._release_context_budget(4096)
    assert runner._reserved_context_tokens == 0
    assert runner._context_active_requests == 0


def test_context_budget_queues_until_capacity_is_released() -> None:
    """A request cannot enter llama-server while its reservation overcommits KV."""
    runner = Runner.__new__(Runner)
    runner._serving_context_tokens = 8192
    runner._context_budget_condition = threading.Condition()
    runner._reserved_context_tokens = 0
    runner._context_active_requests = 0
    runner._context_waiters = deque()
    runner._context_growth_waiters = 0
    runner.server_proc = None
    runner._init_concurrent_dispatch(16, "test")
    runner.cancel_receiver = MagicMock()
    runner.cancel_receiver.receive_nowait.side_effect = WouldBlock
    runner.cancelled_tasks = set()
    first = TaskId("first")
    second = TaskId("second")
    with runner._admission_lock:
        runner._admission_inflight[first] = 1
        runner._admission_inflight[second] = 2

    assert runner._acquire_context_budget(first, 6144)
    waiting_started = threading.Event()
    admitted = threading.Event()

    def acquire_second() -> None:
        waiting_started.set()
        if runner._acquire_context_budget(second, 4096):
            admitted.set()

    waiter = threading.Thread(target=acquire_second)
    waiter.start()
    assert waiting_started.wait(timeout=1)
    assert not admitted.wait(timeout=0.1)

    runner._release_context_budget(6144)
    assert admitted.wait(timeout=1)
    waiter.join(timeout=1)
    runner._release_context_budget(4096)
    assert not waiter.is_alive()


def test_context_budget_does_not_starve_an_earlier_large_request() -> None:
    """Later small reservations cannot bypass the FIFO head indefinitely."""
    runner = Runner.__new__(Runner)
    runner._serving_context_tokens = 8192
    runner._context_budget_condition = threading.Condition()
    runner._reserved_context_tokens = 0
    runner._context_active_requests = 0
    runner._context_waiters = deque()
    runner._context_growth_waiters = 0
    runner.server_proc = None
    runner._init_concurrent_dispatch(16, "test")
    runner.cancel_receiver = MagicMock()
    runner.cancel_receiver.receive_nowait.side_effect = WouldBlock
    runner.cancelled_tasks = set()
    active = TaskId("active")
    large = TaskId("large")
    small = TaskId("small")
    with runner._admission_lock:
        runner._admission_inflight[active] = 1
        runner._admission_inflight[large] = 2
        runner._admission_inflight[small] = 3

    assert runner._acquire_context_budget(active, 4096)
    large_admitted = threading.Event()
    small_admitted = threading.Event()

    def acquire_large() -> None:
        if runner._acquire_context_budget(large, 8192):
            large_admitted.set()

    def acquire_small() -> None:
        if runner._acquire_context_budget(small, 1024):
            small_admitted.set()

    large_waiter = threading.Thread(target=acquire_large)
    large_waiter.start()
    deadline = time.monotonic() + 1
    while len(runner._context_waiters) < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(runner._context_waiters) == 1

    small_waiter = threading.Thread(target=acquire_small)
    small_waiter.start()
    deadline = time.monotonic() + 1
    while len(runner._context_waiters) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(runner._context_waiters) == 2
    assert not small_admitted.is_set()

    runner._release_context_budget(4096)
    assert large_admitted.wait(timeout=1)
    assert not small_admitted.is_set()
    runner._release_context_budget(8192)
    assert small_admitted.wait(timeout=1)
    runner._release_context_budget(1024)
    large_waiter.join(timeout=1)
    small_waiter.join(timeout=1)
    assert not large_waiter.is_alive()
    assert not small_waiter.is_alive()


def test_cancelling_fifo_head_unblocks_the_next_reservation() -> None:
    """A cancelled large waiter cannot strand smaller work behind it."""
    runner = Runner.__new__(Runner)
    runner._serving_context_tokens = 8192
    runner._context_budget_condition = threading.Condition()
    runner._reserved_context_tokens = 0
    runner._context_active_requests = 0
    runner._context_waiters = deque()
    runner._context_growth_waiters = 0
    runner.server_proc = None
    runner._init_concurrent_dispatch(16, "test")
    runner.cancel_receiver = MagicMock()
    runner.cancel_receiver.receive_nowait.side_effect = WouldBlock
    runner.cancelled_tasks = set()
    active = TaskId("active")
    large = TaskId("large")
    small = TaskId("small")
    with runner._admission_lock:
        runner._admission_inflight[active] = 1
        runner._admission_inflight[large] = 2
        runner._admission_inflight[small] = 3

    assert runner._acquire_context_budget(active, 4096)
    large_results: list[bool] = []
    small_admitted = threading.Event()

    def acquire_large() -> None:
        large_results.append(runner._acquire_context_budget(large, 8192))

    def acquire_small() -> None:
        if runner._acquire_context_budget(small, 1024):
            small_admitted.set()

    large_waiter = threading.Thread(target=acquire_large)
    large_waiter.start()
    deadline = time.monotonic() + 1
    while len(runner._context_waiters) < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    small_waiter = threading.Thread(target=acquire_small)
    small_waiter.start()
    deadline = time.monotonic() + 1
    while len(runner._context_waiters) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(runner._context_waiters) == 2

    with runner._cancel_lock:
        runner.cancelled_tasks.add(large)
    with runner._context_budget_condition:
        runner._context_budget_condition.notify_all()

    large_waiter.join(timeout=1)
    assert large_results == [False]
    assert small_admitted.wait(timeout=1)
    runner._release_context_budget(1024)
    runner._release_context_budget(4096)
    small_waiter.join(timeout=1)
    assert not small_waiter.is_alive()


def test_count_input_tokens_uses_llama_server_chat_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admission uses the server's exact rendered prompt token count."""
    response = MagicMock()
    response.json.return_value = {"input_tokens": 42}
    post = MagicMock(return_value=response)
    monkeypatch.setattr(
        "skulk.worker.runner.llama_server.runner.httpx.post",
        post,
    )
    runner = Runner.__new__(Runner)
    runner.base_url = "http://127.0.0.1:12345"
    body = {"messages": [{"role": "user", "content": "hello"}]}

    assert runner._count_input_tokens(body) == 42
    post.assert_called_once_with(
        "http://127.0.0.1:12345/v1/chat/completions/input_tokens",
        json=body,
        timeout=30.0,
    )
    response.raise_for_status.assert_called_once_with()


def test_count_input_tokens_fails_safe_on_malformed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed token counts trigger whole-pool serialization, never a guess."""
    response = MagicMock()
    response.json.return_value = {"input_tokens": "42"}
    monkeypatch.setattr(
        "skulk.worker.runner.llama_server.runner.httpx.post",
        MagicMock(return_value=response),
    )
    runner = Runner.__new__(Runner)
    runner.base_url = "http://127.0.0.1:12345"

    assert runner._count_input_tokens({"messages": []}) is None


def _budget_runner(pool_tokens: int) -> Runner:
    """A runner with only the shared-KV admission state, no server."""
    runner = Runner.__new__(Runner)
    runner._serving_context_tokens = pool_tokens
    runner._context_budget_condition = threading.Condition()
    runner._reserved_context_tokens = 0
    runner._context_active_requests = 0
    runner._context_waiters = deque()
    runner._context_growth_waiters = 0
    runner.server_proc = None
    runner._init_concurrent_dispatch(16, "test")
    runner.cancel_receiver = MagicMock()
    runner.cancel_receiver.receive_nowait.side_effect = WouldBlock
    runner.cancelled_tasks = set()
    return runner


def _admit(runner: Runner, name: str, lease: _ContextLease) -> TaskId:
    task_id = TaskId(name)
    with runner._admission_lock:
        runner._admission_inflight[task_id] = 1
    assert runner._acquire_context_budget(task_id, lease.reserved_tokens)
    return task_id


def test_tool_requests_reserve_their_whole_output() -> None:
    """A non-streamed request cannot be watched, so it cannot rely on growth."""
    max_output, reservation = _request_context_reservation(
        input_tokens=1000,
        requested_max_output_tokens=None,
        context_pool_tokens=32768,
        configured_max_output_tokens=None,
        growable=False,
    )

    assert max_output == 32768 - 1000
    assert reservation == 32768


def test_streamed_reservation_grows_before_it_runs_out() -> None:
    """A long reply asks for the next step while it still has room."""
    runner = _budget_runner(32768)
    lease = _ContextLease(1000, 1000 + 4096, 32768)
    _admit(runner, "long", lease)

    assert runner._ensure_context_headroom(lease, 1000)
    assert lease.reserved_tokens == 1000 + 4096
    # Within the growth margin of its reservation: the next step is granted.
    assert runner._ensure_context_headroom(
        lease, 4096 - _RESERVATION_GROWTH_MARGIN_TOKENS
    )
    assert lease.reserved_tokens == 1000 + 2 * 4096
    assert runner._reserved_context_tokens == lease.reserved_tokens

    runner._release_context_lease(lease)
    assert runner._reserved_context_tokens == 0


def test_growth_never_passes_the_ceiling() -> None:
    """A reply never reserves more than its prompt plus its output limit."""
    runner = _budget_runner(32768)
    lease = _ContextLease(1000, 5096, 7000)
    _admit(runner, "bounded", lease)

    assert runner._ensure_context_headroom(lease, 4096)
    assert lease.reserved_tokens == 7000
    # Fully reserved: llama-server's own max_tokens ends it in time.
    assert runner._ensure_context_headroom(lease, 5999)
    runner._release_context_lease(lease)


def test_a_late_step_that_reaches_the_ceiling_keeps_the_reply_going() -> None:
    """Growth that completes the reservation never cuts the reply short."""
    runner = _budget_runner(32768)
    lease = _ContextLease(1000, 5096, 5100)
    _admit(runner, "late", lease)

    # Past the stop margin when it grows, but the step makes it fully
    # reserved, so llama-server's own max_tokens ends it in time.
    assert runner._ensure_context_headroom(lease, 3100)
    assert lease.reserved_tokens == 5100
    runner._release_context_lease(lease)


def test_a_reply_that_cannot_grow_stops_before_the_pool_runs_out() -> None:
    """With the pool full, the reply ends cleanly instead of exhausting KV."""
    runner = _budget_runner(16384)
    first = _ContextLease(1000, 5096, 16384)
    other = _ContextLease(1000, 11288, 11288)
    _admit(runner, "first", first)
    _admit(runner, "other", other)
    assert runner._reserved_context_tokens == 16384

    # Inside the growth margin but above the stop margin: keep going, and
    # hold new admissions while it waits for room.
    assert runner._ensure_context_headroom(first, 2500)
    assert first.awaiting_growth
    assert runner._context_growth_waiters == 1
    # Within the stop margin: it must end now.
    assert not runner._ensure_context_headroom(first, 3100)

    runner._release_context_lease(first)
    assert runner._context_growth_waiters == 0
    runner._release_context_lease(other)
    assert runner._reserved_context_tokens == 0


def test_growth_takes_a_partial_step_when_that_is_all_the_pool_has() -> None:
    """A reply keeps going on whatever room is free, not only on a full step."""
    runner = _budget_runner(16384)
    lease = _ContextLease(1000, 5096, 16384)
    other = _ContextLease(1000, 8904, 8904)
    _admit(runner, "growing", lease)
    _admit(runner, "other", other)
    assert runner._reserved_context_tokens == 14000

    assert runner._ensure_context_headroom(lease, 3900)
    assert lease.reserved_tokens == 5096 + 2384
    assert runner._reserved_context_tokens == 16384
    assert not lease.awaiting_growth

    runner._release_context_lease(lease)
    runner._release_context_lease(other)
    assert runner._reserved_context_tokens == 0


def test_a_small_partial_step_keeps_the_reply_ahead_of_new_admissions() -> None:
    """A reply still short of its growth margin keeps its priority."""
    runner = _budget_runner(16384)
    lease = _ContextLease(1000, 5096, 16384)
    other = _ContextLease(1000, 11088, 11088)
    _admit(runner, "growing", lease)
    _admit(runner, "other", other)

    # Only 200 cells are free: the reply takes them but is still inside the
    # growth margin, so it keeps holding new admissions.
    assert runner._ensure_context_headroom(lease, 2500)
    assert lease.reserved_tokens == 5096 + 200
    assert lease.awaiting_growth
    assert runner._context_growth_waiters == 1

    runner._release_context_lease(other)
    # The next step restores the margin and gives up the priority.
    assert runner._ensure_context_headroom(lease, 2500)
    assert lease.reserved_tokens == 5296 + 4096
    assert not lease.awaiting_growth
    assert runner._context_growth_waiters == 0

    runner._release_context_lease(lease)
    assert runner._reserved_context_tokens == 0


def test_a_waiting_reply_is_served_before_new_admissions() -> None:
    """Room freed by a finished request goes to the running reply first."""
    runner = _budget_runner(16384)
    first = _ContextLease(1000, 5096, 16384)
    other = _ContextLease(1000, 11288, 11288)
    _admit(runner, "first", first)
    _admit(runner, "other", other)
    assert runner._ensure_context_headroom(first, 2500)
    assert first.awaiting_growth

    newcomer = TaskId("newcomer")
    with runner._admission_lock:
        runner._admission_inflight[newcomer] = 3
    admitted = threading.Event()

    def acquire_newcomer() -> None:
        if runner._acquire_context_budget(newcomer, 2000):
            admitted.set()

    waiter = threading.Thread(target=acquire_newcomer)
    waiter.start()
    runner._release_context_lease(other)
    # The pool now has room, but the growing reply still holds the queue.
    assert not admitted.wait(timeout=0.2)

    assert runner._ensure_context_headroom(first, 2500)
    assert not first.awaiting_growth
    assert admitted.wait(timeout=1)
    waiter.join(timeout=1)
    runner._release_context_budget(2000)
    runner._release_context_lease(first)
    assert runner._reserved_context_tokens == 0
