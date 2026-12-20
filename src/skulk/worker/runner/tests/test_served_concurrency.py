# pyright: reportPrivateUsage=false, reportAny=false
"""Tests for the shared served-runner concurrent-dispatch mixin.

Drives the real ``ServedConcurrentDispatch`` loop over genuine mp channels with a
fake host that stubs the engine-specific hooks (``_generate``, server
liveness/teardown, ``handle_task``). Covers the properties that matter for both
served runners: non-blocking concurrent dispatch, the Ready<->Running status
transitions, the Ready-after-Complete ordering the supervisor asserts, semaphore
backpressure, and cancellation.
"""

import threading
import time
from collections import deque
from typing import Any, cast

import pytest
from anyio import WouldBlock

from skulk.shared.types.common import CommandId, ModelId
from skulk.shared.types.embedding import TextEmbeddingTaskParams
from skulk.shared.types.events import (
    Event,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
)
from skulk.shared.types.tasks import (
    CANCEL_ALL_TASKS,
    LoadModel,
    Shutdown,
    Task,
    TaskId,
    TaskStatus,
    TextEmbedding,
    TextGeneration,
    VideoGeneration,
)
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.video import VideoGenerationTaskParams
from skulk.shared.types.worker.runners import (
    RunnerId,
    RunnerIdle,
    RunnerReady,
    RunnerRunning,
    RunnerStatus,
)
from skulk.utils.channels import mp_channel
from skulk.worker.runner.served_concurrency import ServedConcurrentDispatch


def test_served_runner_bounds_terminal_and_late_cancel_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long-lived served runners retain only recent replay and cancel IDs."""

    host = _FakeHost(max_concurrency=1)
    for index in range(5000):
        task_id = TaskId(f"finished-{index}")
        assert host._remember_task_id(task_id)
        host.cancelled_tasks.add(task_id)
        host._retire_task_id(task_id)
    assert len(host.seen) == 4096
    assert host.cancelled_tasks == set()
    assert not host._remember_task_id(TaskId("finished-4999"))

    active = TaskId("active")
    assert host._remember_task_id(active)

    class CancelReceiver:
        """Deliver a burst of cancellation packets without a process queue."""

        def __init__(self) -> None:
            self.items = deque(
                [active, *(TaskId(f"late-{index}") for index in range(5000))]
            )

        def receive_nowait(self) -> TaskId:
            """Read one pending cancellation or signal an empty receiver."""

            if not self.items:
                raise WouldBlock
            return self.items.popleft()

    monkeypatch.setattr(host, "cancel_receiver", CancelReceiver())
    host._drain_cancellations()
    assert len(host.cancelled_tasks) == 4097
    assert active in host.cancelled_tasks
    host._retire_task_id(active)
    assert active not in host.cancelled_tasks


class _FakeHost(ServedConcurrentDispatch):
    """Minimal host runner: real mixin, stubbed engine hooks + status plumbing."""

    def __init__(self, max_concurrency: int, queue_admitted: bool = False) -> None:
        self.runner_id = RunnerId("fake")
        self.server_dead = False
        self.seen: set[TaskId] = set()
        self.cancelled_tasks: set[TaskId] = set()
        self.current_status: RunnerStatus = RunnerIdle()
        self.events: list[Event] = []
        self._events_lock = threading.Lock()
        self.generate_gate: threading.Event | None = None
        self.started = threading.Semaphore(0)
        self.started_order: list[TaskId] = []
        self.peak_inflight = 0
        self.admission_samples: list[int] = []
        self._samples_lock = threading.Lock()
        self.cancel_status_task_id: TaskId | None = None
        self.cancel_status_started: threading.Event | None = None
        self.cancel_status_release: threading.Event | None = None
        evt_s, self._evt_r = mp_channel[Event]()
        task_s, task_r = mp_channel[Task]()
        cancel_s, cancel_r = mp_channel[TaskId]()
        self.event_sender = evt_s
        self.task_receiver = task_r
        self.cancel_receiver = cancel_r
        self._task_sender = task_s
        self._cancel_sender = cancel_s
        # shard_metadata is only touched on the crash path; a duck-typed stub is
        # enough for these tests.
        self.shard_metadata: Any = type(
            "S", (), {"model_card": type("C", (), {"model_id": ModelId("m")})()}
        )()
        self._init_concurrent_dispatch(max_concurrency, "fake-gen", queue_admitted)

    # engine hooks
    def _generate(self, task: Task) -> None:
        # Record the ADMISSION concurrency (#596): read from the dispatch-loop
        # capture, not the live count, mirroring what the real served runners do.
        with self._samples_lock:
            self.admission_samples.append(self._admission_concurrency(task.task_id))
            self.started_order.append(task.task_id)
        self.started.release()
        self.peak_inflight = max(self.peak_inflight, self._inflight_count())
        if self.generate_gate is not None:
            # Generous hang-guard only: every test sets the gate. A short timeout
            # would let the earliest generation return (and drop the in-flight
            # count) before the test asserts on it under full-suite CPU load.
            self.generate_gate.wait(60)
        # A real _generate polls _is_cancelled per streamed line (which drains the
        # cancel pipe into the shared set); mirror that so cancellation classifies.
        self._is_cancelled(task.task_id)

    def _ensure_server_alive(self) -> None:
        if self.server_dead:
            raise RuntimeError("fake server died")

    def _teardown_server(self) -> None:
        pass

    def _load_model(self, _task: Task) -> None:
        self.current_status = RunnerReady()

    def handle_task(self, task: Task) -> None:
        if isinstance(task, LoadModel):
            self._load_model(task)

    # status plumbing (records events)
    def update_status(self, status: RunnerStatus) -> None:
        self.current_status = status
        with self._events_lock:
            self.events.append(RunnerStatusUpdated(runner_id=self.runner_id, runner_status=status))

    def send_task_status(self, task: Task, status: TaskStatus) -> None:
        if (
            status is TaskStatus.Cancelled
            and task.task_id == self.cancel_status_task_id
            and self.cancel_status_started is not None
            and self.cancel_status_release is not None
        ):
            assert self._has_dispatch_waiters()
            self.cancel_status_started.set()
            assert self.cancel_status_release.wait(10), "cancel status gate timed out"
        with self._events_lock:
            self.events.append(TaskStatusUpdated(task_id=task.task_id, task_status=status))

    def acknowledge_task(self, task: Task) -> None:
        pass

    # test helpers
    def send(self, task: Task) -> None:
        self._task_sender.send(task)

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run_dispatch_loop, daemon=True)
        t.start()
        return t

    def task_statuses(self, status: TaskStatus) -> int:
        with self._events_lock:
            return sum(
                1
                for e in self.events
                if isinstance(e, TaskStatusUpdated) and e.task_status is status
            )


class _VideoFakeHost(_FakeHost):
    """The video engine's shape: renders are the generations, one at a time."""

    _generation_kinds = (VideoGeneration,)

    def acknowledge_task(self, task: Task) -> None:
        with self._events_lock:
            self.events.append(TaskAcknowledged(task_id=task.task_id))

    def acknowledged(self, task_id: TaskId) -> bool:
        with self._events_lock:
            return any(
                isinstance(e, TaskAcknowledged) and e.task_id == task_id
                for e in self.events
            )


def _vgen() -> VideoGeneration:
    return VideoGeneration(
        command_id=CommandId(),
        task_params=VideoGenerationTaskParams(prompt="a fox", model="m", seconds=4),
        instance_id=_iid(),
    )


def _iid() -> Any:
    from skulk.shared.types.worker.instances import InstanceId

    return InstanceId("i")


def _gen() -> TextGeneration:
    return TextGeneration(
        command_id=CommandId(),
        task_params=TextGenerationTaskParams(model=ModelId("m"), input=[]),
        instance_id=_iid(),
    )


def _load_ready(host: _FakeHost) -> None:
    host.current_status = RunnerReady()


def _wait_inflight(host: _FakeHost, target: int, timeout: float = 5.0) -> None:
    """Poll the in-flight count to a target (robust to CPU contention under load)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and host._inflight_count() != target:
        time.sleep(0.02)


def _wait_dispatch_waiters(
    host: _FakeHost, target: int, timeout: float = 5.0
) -> None:
    """Poll accepted-but-not-dispatched generations to a target."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and host._dispatch_waiters != target:
        time.sleep(0.02)


def test_dispatch_runs_generations_concurrently() -> None:
    host = _FakeHost(max_concurrency=4)
    _load_ready(host)
    host.generate_gate = threading.Event()
    t = host.start()
    try:
        for _ in range(3):
            host.send(_gen())
        for _ in range(3):
            assert host.started.acquire(timeout=10)
        _wait_inflight(host, 3)
        assert host._inflight_count() == 3
        assert isinstance(host.current_status, RunnerRunning)
        host.generate_gate.set()
        # Wait for all three generations to reach terminal Complete BEFORE
        # shutting down. Shutdown sets CANCEL_ALL, which correctly reclassifies a
        # still-finishing generation as Cancelled; sending it immediately races
        # the Completes we assert on here (a test-only race, seen under heavy
        # CPU load, not a product bug).
        deadline = time.monotonic() + 10
        while (
            time.monotonic() < deadline
            and host.task_statuses(TaskStatus.Complete) < 3
        ):
            time.sleep(0.02)
        assert host.task_statuses(TaskStatus.Complete) >= 3
    finally:
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_a_repeated_task_is_acknowledged_and_runs_only_once() -> None:
    """A task the loop has already seen is dropped, but still acknowledged.

    The supervisor's submit waits for the acknowledgement with no time limit
    and the worker plans nothing else meanwhile. A repeat that was dropped in
    silence stopped a whole node's worker; this one answers and moves on.
    """

    class AckRecordingHost(_FakeHost):
        def acknowledge_task(self, task: Task) -> None:
            with self._events_lock:
                self.events.append(TaskAcknowledged(task_id=task.task_id))

        def acknowledgements(self, task_id: TaskId) -> int:
            with self._events_lock:
                return sum(
                    1
                    for e in self.events
                    if isinstance(e, TaskAcknowledged) and e.task_id == task_id
                )

    host = AckRecordingHost(max_concurrency=1)
    _load_ready(host)
    t = host.start()
    try:
        first = _gen()
        host.send(first)
        assert host.started.acquire(timeout=10)
        deadline = time.monotonic() + 10
        while (
            time.monotonic() < deadline
            and host.task_statuses(TaskStatus.Complete) < 1
        ):
            time.sleep(0.02)
        assert host.task_statuses(TaskStatus.Complete) == 1

        # The same task arrives again, then a new one behind it.
        host.send(first)
        second = _gen()
        host.send(second)
        assert host.started.acquire(timeout=10)
        deadline = time.monotonic() + 10
        while (
            time.monotonic() < deadline
            and host.task_statuses(TaskStatus.Complete) < 2
        ):
            time.sleep(0.02)

        assert host.acknowledgements(first.task_id) == 2
        assert host.acknowledgements(second.task_id) == 1
        assert host.started_order == [first.task_id, second.task_id]
        assert host.task_statuses(TaskStatus.Complete) == 2
    finally:
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_admission_concurrency_captures_true_burst_spread() -> None:
    """A burst of N yields the 1..N admission spread, not all-N (#596).

    The dispatch loop captures each task's in-flight count at admission, so the
    envelope buckets the true concurrency curve. Sampling live in the worker
    thread would race the pool and collapse every sample onto N.
    """
    host = _FakeHost(max_concurrency=4)
    _load_ready(host)
    host.generate_gate = threading.Event()  # hold every generation in _generate
    t = host.start()
    try:
        for _ in range(4):
            host.send(_gen())
        # All four admitted and blocked in _generate before any finishes.
        for _ in range(4):
            assert host.started.acquire(timeout=10)
        _wait_inflight(host, 4)
        with host._samples_lock:
            samples = sorted(host.admission_samples)
        # Distinct 1..4: each task was counted in-flight at its own admission.
        assert samples == [1, 2, 3, 4], samples
        host.generate_gate.set()
        # Each generation pops its admission entry before it decrements the
        # in-flight count, so draining to 0 guarantees the map is empty (no leak).
        _wait_inflight(host, 0, timeout=10)
        assert host._admission_inflight == {}
    finally:
        host.generate_gate.set()
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_backpressure_caps_submitted() -> None:
    host = _FakeHost(max_concurrency=2)
    _load_ready(host)
    host.generate_gate = threading.Event()
    t = host.start()
    try:
        for _ in range(4):
            host.send(_gen())
        assert host.started.acquire(timeout=10)
        assert host.started.acquire(timeout=10)
        _wait_inflight(host, 2)
        assert not host.started.acquire(timeout=1), "3rd ran despite the 2-permit cap"
        assert host._inflight_count() == 2
        host.generate_gate.set()
        assert host.started.acquire(timeout=10)
        assert host.started.acquire(timeout=10)
        assert host.peak_inflight == 2
    finally:
        host.generate_gate.set()
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_load_broadcasts_ready_after_complete() -> None:
    host = _FakeHost(max_concurrency=2)
    host.current_status = RunnerIdle()
    t = host.start()
    try:
        host.send(LoadModel(instance_id=_iid()))
        complete_at: int | None = None
        ready_at: int | None = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and ready_at is None:
            time.sleep(0.05)
            with host._events_lock:
                for i, e in enumerate(host.events):
                    if (
                        isinstance(e, TaskStatusUpdated)
                        and e.task_status is TaskStatus.Complete
                        and complete_at is None
                    ):
                        complete_at = i
                    if isinstance(e, RunnerStatusUpdated) and isinstance(
                        e.runner_status, RunnerReady
                    ):
                        ready_at = i
        assert ready_at is not None and complete_at is not None
        # Ready must be broadcast AFTER the terminal Complete (supervisor assertion).
        assert complete_at < ready_at
    finally:
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_cancel_marks_cancelled() -> None:
    host = _FakeHost(max_concurrency=2)
    _load_ready(host)
    host.generate_gate = threading.Event()
    t = host.start()
    try:
        gen = _gen()
        host.send(gen)
        assert host.started.acquire(timeout=5)
        host._cancel_sender.send(gen.task_id)
        # let the loop drain the cancel pipe via a peer poll, then release
        time.sleep(0.3)
        host.generate_gate.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if host.task_statuses(TaskStatus.Cancelled) >= 1:
                break
            time.sleep(0.05)
        assert host.task_statuses(TaskStatus.Cancelled) >= 1
    finally:
        host.generate_gate.set()
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_cancel_all_marks_waiting_generation_cancelled_without_dispatch() -> None:
    """A cancel-all during backpressure must not be cleared by the running task."""
    host = _FakeHost(max_concurrency=1)
    _load_ready(host)
    host.generate_gate = threading.Event()
    t = host.start()
    first = _gen()
    waiting = _gen()
    try:
        host.send(first)
        assert host.started.acquire(timeout=10)
        host.send(waiting)
        _wait_dispatch_waiters(host, 1)
        assert host._dispatch_waiters == 1

        host._cancel_sender.send(CANCEL_ALL_TASKS)
        host.generate_gate.set()
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=10)

        assert not t.is_alive()
        assert not host.started.acquire(timeout=0.5), (
            "waiting generation entered the engine after cancel-all"
        )
        with host._events_lock:
            events = list(host.events)
        waiting_statuses = [
            e.task_status
            for e in events
            if isinstance(e, TaskStatusUpdated) and e.task_id == waiting.task_id
        ]
        assert waiting_statuses[-1] is TaskStatus.Cancelled
        waiter_cancelled_at = next(
            index
            for index, event in enumerate(events)
            if isinstance(event, TaskStatusUpdated)
            and event.task_id == waiting.task_id
            and event.task_status is TaskStatus.Cancelled
        )
        ready_after_waiter_cancel = next(
            (
                index
                for index, event in enumerate(events[waiter_cancelled_at + 1 :])
                if isinstance(event, RunnerStatusUpdated)
                and isinstance(event.runner_status, RunnerReady)
            ),
            None,
        )
        assert ready_after_waiter_cancel is not None
    finally:
        host.generate_gate.set()
        if t.is_alive():
            host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
            t.join(timeout=5)


def test_cancelled_width_two_waiter_keeps_runner_active_until_terminal() -> None:
    """A waiter remains active until its terminal status, even with peers running."""
    host = _FakeHost(max_concurrency=2)
    _load_ready(host)
    first_release = threading.Event()
    second_release = threading.Event()
    cancel_status_release = threading.Event()
    cancel_status_started = threading.Event()
    t = host.start()
    first = _gen()
    second = _gen()
    waiting = _gen()
    host.cancel_status_task_id = waiting.task_id
    host.cancel_status_started = cancel_status_started
    host.cancel_status_release = cancel_status_release

    def fake_generate(task: Task) -> None:
        host.started.release()
        if task.task_id == first.task_id:
            assert first_release.wait(10), "first gate timed out"
        elif task.task_id == second.task_id:
            assert second_release.wait(10), "second gate timed out"
        host._is_cancelled(task.task_id)

    host._generate = fake_generate
    try:
        host.send(first)
        host.send(second)
        assert host.started.acquire(timeout=10)
        assert host.started.acquire(timeout=10)
        host.send(waiting)
        _wait_dispatch_waiters(host, 1)
        assert host._dispatch_waiters == 1

        host._cancel_sender.send(CANCEL_ALL_TASKS)
        first_release.set()
        assert cancel_status_started.wait(10)
        second_release.set()
        _wait_inflight(host, 0, timeout=10)
        with host._events_lock:
            events_before_terminal = list(host.events)
        assert not any(
            isinstance(event, RunnerStatusUpdated)
            and isinstance(event.runner_status, RunnerReady)
            for event in events_before_terminal
        )

        cancel_status_release.set()
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=10)
        assert not t.is_alive()
    finally:
        first_release.set()
        second_release.set()
        cancel_status_release.set()
        if t.is_alive():
            host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
            t.join(timeout=5)


def test_stale_cancel_all_cleared_on_drain() -> None:
    host = _FakeHost(max_concurrency=2)
    _load_ready(host)
    with host._cancel_lock:
        host.cancelled_tasks.add(CANCEL_ALL_TASKS)
    host._inflight = 1
    host.current_status = RunnerRunning()
    # a generation finishing drains to idle and must clear the stale CANCEL_ALL
    gen = _gen()
    from concurrent.futures import Future

    fut: Future[None] = Future()
    fut.set_result(None)
    host._finish_generation(gen, fut)
    assert CANCEL_ALL_TASKS not in host.cancelled_tasks
    assert host._inflight == 0
    assert isinstance(host.current_status, RunnerReady)


def _base_stats() -> Any:
    from skulk.api.types import GenerationStats
    from skulk.shared.types.memory import Memory

    return GenerationStats(
        prompt_tps=1.0,
        generation_tps=2.0,
        prompt_tokens=3,
        generation_tokens=4,
        peak_memory_usage=Memory(in_bytes=0),
    )


def test_stamp_runner_stats_records_serving_ground_truth() -> None:
    """A batching served runner stamps its node, backend, in-flight, and mode."""
    from skulk.shared.types.common import NodeId

    host = _FakeHost(max_concurrency=4)
    host.bound_instance = cast(
        Any, type("B", (), {"bound_node_id": NodeId("node-7")})()
    )
    host.shard_metadata = cast(Any, type("S", (), {"resolved_backend": "vllm-cuda"})())

    stamped = host.stamp_runner_stats(_base_stats(), in_flight_at_admission=3)

    assert stamped.serving_node == "node-7"
    assert stamped.serving_backend == "vllm-cuda"
    assert stamped.in_flight_at_admission == 3
    assert stamped.serving_batches is True  # max_concurrency 4 > 1
    # The engine's own measurements survive the stamp.
    assert stamped.generation_tps == 2.0


def test_stamp_runner_stats_serial_reports_not_batching_and_floors_inflight() -> None:
    """A serial served runner reports batches=False and floors in-flight to 1."""
    from skulk.shared.types.common import NodeId

    host = _FakeHost(max_concurrency=1)
    host.bound_instance = cast(
        Any, type("B", (), {"bound_node_id": NodeId("node-1")})()
    )
    host.shard_metadata = cast(
        Any, type("S", (), {"resolved_backend": "llama_server-vulkan"})()
    )

    stamped = host.stamp_runner_stats(_base_stats(), in_flight_at_admission=0)

    assert stamped.serving_batches is False  # max_concurrency 1
    assert stamped.in_flight_at_admission == 1  # floored to >= 1


def test_video_render_queued_behind_another_is_acknowledged_and_cancellable() -> None:
    """The video engine's regression: a render queued behind a running one is
    acknowledged on admission (so the worker keeps planning) and, cancelled
    while it waits, never reaches the server; the running one completes."""
    host = _VideoFakeHost(max_concurrency=1)
    _load_ready(host)
    host.generate_gate = threading.Event()
    t = host.start()
    try:
        first, second = _vgen(), _vgen()
        host.send(first)
        assert host.started.acquire(timeout=5)
        host.send(second)
        # Acknowledged while the first render still holds the only slot.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not host.acknowledged(second.task_id):
            time.sleep(0.02)
        assert host.acknowledged(second.task_id)
        assert host._inflight_count() == 1
        _wait_dispatch_waiters(host, 1)
        host._cancel_sender.send(second.task_id)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and host.task_statuses(TaskStatus.Cancelled) < 1:
            time.sleep(0.05)
        assert host.task_statuses(TaskStatus.Cancelled) == 1
        # The second render was never generated: one start, the first's.
        assert not host.started.acquire(timeout=0.2)
        host.generate_gate.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and host.task_statuses(TaskStatus.Complete) < 1:
            time.sleep(0.05)
        assert host.task_statuses(TaskStatus.Complete) == 1
        _wait_inflight(host, 0)
        assert isinstance(host.current_status, RunnerReady)
    finally:
        host.generate_gate.set()
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_video_renders_queue_behind_the_slot_and_stay_cancellable() -> None:
    """With an admission queue, a width-one engine keeps reading: the second and
    third renders are acknowledged while the first holds the slot, the third
    is cancelled while queued without a generation, and the second runs after
    the first."""
    host = _VideoFakeHost(max_concurrency=1, queue_admitted=True)
    _load_ready(host)
    host.generate_gate = threading.Event()
    t = host.start()
    try:
        first, second, third = _vgen(), _vgen(), _vgen()
        host.send(first)
        assert host.started.acquire(timeout=5)
        host.send(second)
        host.send(third)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not (
            host.acknowledged(second.task_id) and host.acknowledged(third.task_id)
        ):
            time.sleep(0.02)
        assert host.acknowledged(second.task_id) and host.acknowledged(third.task_id)
        # Neither queued render has started: one slot, one start so far.
        assert not host.started.acquire(timeout=0.2)
        host._cancel_sender.send(third.task_id)
        host.generate_gate.set()
        # The first completes, the second starts and completes, the third is
        # cancelled without ever generating.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (
            host.task_statuses(TaskStatus.Complete) < 2
            or host.task_statuses(TaskStatus.Cancelled) < 1
        ):
            time.sleep(0.05)
        assert host.task_statuses(TaskStatus.Complete) == 2
        assert host.task_statuses(TaskStatus.Cancelled) == 1
        # Two starts in all: the first's and the second's, never the third's.
        assert host.started.acquire(timeout=5)
        assert not host.started.acquire(timeout=0.2)
        _wait_inflight(host, 0)
        assert isinstance(host.current_status, RunnerReady)
    finally:
        host.generate_gate.set()
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_video_renders_queue_in_arrival_order_however_many_wait() -> None:
    """The queue has no bound of its own: with one render holding the slot,
    a dozen more are all acknowledged while it runs (the loop never blocks),
    a cancel for one in the middle lands while it waits, and the rest run in
    the order they arrived, none taking the slot ahead of an earlier one."""
    host = _VideoFakeHost(max_concurrency=1, queue_admitted=True)
    _load_ready(host)
    host.generate_gate = threading.Event()
    t = host.start()
    try:
        first = _vgen()
        host.send(first)
        assert host.started.acquire(timeout=5)
        queued = [_vgen() for _ in range(12)]
        for render in queued:
            host.send(render)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not all(
            host.acknowledged(render.task_id) for render in queued
        ):
            time.sleep(0.02)
        assert all(host.acknowledged(render.task_id) for render in queued)
        _wait_dispatch_waiters(host, len(queued))
        # Still one start: nothing queued has run past the held slot.
        assert not host.started.acquire(timeout=0.2)
        dropped = queued[5]
        host._cancel_sender.send(dropped.task_id)
        host.generate_gate.set()
        expected_complete = 1 + len(queued) - 1
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and (
            host.task_statuses(TaskStatus.Complete) < expected_complete
            or host.task_statuses(TaskStatus.Cancelled) < 1
        ):
            time.sleep(0.05)
        assert host.task_statuses(TaskStatus.Complete) == expected_complete
        assert host.task_statuses(TaskStatus.Cancelled) == 1
        with host._samples_lock:
            started = list(host.started_order)
        assert started == [first.task_id] + [
            render.task_id for render in queued if render is not dropped
        ]
        _wait_inflight(host, 0)
        assert isinstance(host.current_status, RunnerReady)
    finally:
        host.generate_gate.set()
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_a_dead_server_ends_the_loop_before_a_queued_render_runs() -> None:
    """A server that died under the running render is caught when the loop
    would dispatch the next queued one: the loop ends (the supervisor restarts
    the runner), the queued renders are failed by the runner itself, and
    none of them is started against nothing."""
    host = _VideoFakeHost(max_concurrency=1, queue_admitted=True)
    _load_ready(host)
    host.generate_gate = threading.Event()
    failure: list[BaseException] = []

    def run() -> None:
        try:
            host.run_dispatch_loop()
        except BaseException as exc:  # noqa: BLE001 - the loop's exit is the assertion
            failure.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    try:
        first, second, third = _vgen(), _vgen(), _vgen()
        host.send(first)
        assert host.started.acquire(timeout=5)
        host.send(second)
        host.send(third)
        _wait_dispatch_waiters(host, 2)
        assert host.acknowledged(second.task_id) and host.acknowledged(third.task_id)
        # The server dies under the first render; the first finishes.
        host.server_dead = True
        host.generate_gate.set()
        t.join(timeout=10)
        assert not t.is_alive()
        assert failure and "fake server died" in str(failure[0])
        assert host.task_statuses(TaskStatus.Complete) == 1
        assert host.task_statuses(TaskStatus.Failed) == 2
        # Only the first ever started.
        assert not host.started.acquire(timeout=0.2)
        assert host._dispatch_waiters == 0
    finally:
        host.server_dead = False
        host.generate_gate.set()
        if t.is_alive():
            host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
            t.join(timeout=5)


def test_a_dead_server_ends_the_loop_on_the_next_task() -> None:
    """A server that died is caught on the next received task, not only on an
    idle poll, so a runner under steady traffic does not keep admitting work
    against nothing."""
    host = _FakeHost(max_concurrency=1)
    _load_ready(host)
    failure: list[BaseException] = []

    def run() -> None:
        try:
            host.run_dispatch_loop()
        except BaseException as exc:  # noqa: BLE001 - the loop's exit is the assertion
            failure.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    try:
        host.server_dead = True
        host.send(_gen())
        t.join(timeout=5)
        assert not t.is_alive()
        assert failure and "fake server died" in str(failure[0])
    finally:
        host.server_dead = False
        if t.is_alive():
            host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
            t.join(timeout=5)


class _EmbeddingFakeHost(_VideoFakeHost):
    """The llama-server embeddings mode: embeddings are the admitted kind."""

    _generation_kinds = (TextEmbedding,)


def test_embedding_tasks_reach_the_engine_through_the_loop() -> None:
    """Regression: admitting TextEmbedding needs the loop's match pattern too.

    Without it an embedding fell through to the lifecycle path and the served
    runner raised "unsupported task", so no GGUF embedding request was served.
    """
    host = _EmbeddingFakeHost(max_concurrency=2)
    _load_ready(host)
    t = host.start()
    try:
        task = TextEmbedding(
            command_id=CommandId(),
            task_params=TextEmbeddingTaskParams(model=ModelId("m"), input_texts=["hi"]),
            instance_id=_iid(),
        )
        host.send(task)
        assert host.started.acquire(timeout=5)
        assert host.started_order == [task.task_id]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and host.task_statuses(TaskStatus.Complete) < 1:
            time.sleep(0.05)
        assert host.acknowledged(task.task_id)
        assert host.task_statuses(TaskStatus.Complete) == 1
    finally:
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)


def test_shutdown_tears_down_server_before_joining_blocked_pool() -> None:
    """External-server runners tear down before pool.shutdown(wait=True) so blocked workers unwind."""
    unblock = threading.Event()
    order: list[str] = []

    class _BlockedOnServerHost(_FakeHost):
        _teardown_before_pool_drain = True

        def _generate(self, task: Task) -> None:
            self.started.release()
            assert unblock.wait(5), "worker stayed blocked because teardown did not run first"
            order.append("worker_exited")
            self._is_cancelled(task.task_id)

        def _teardown_server(self) -> None:
            order.append("teardown")
            unblock.set()

    host = _BlockedOnServerHost(max_concurrency=1)
    _load_ready(host)
    t = host.start()
    try:
        host.send(_gen())
        assert host.started.acquire(timeout=5)
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)
        assert not t.is_alive()
        assert order[:2] == ["teardown", "worker_exited"]
        # Second idempotent teardown runs after pool drain.
        assert order.count("teardown") >= 2
    finally:
        unblock.set()
        if t.is_alive():
            t.join(timeout=5)


def test_receiver_closure_marks_shutting_down_before_teardown_so_recovery_does_not_restart() -> None:
    """Unexpected loop exit must set RunnerShuttingDown before teardown so active tasks do not reload."""
    from skulk.shared.types.worker.runners import RunnerShutdown, RunnerShuttingDown

    unblock = threading.Event()
    reloads: list[str] = []

    class _RecoveringHost(_FakeHost):
        _teardown_before_pool_drain = True

        def _generate(self, task: Task) -> None:
            self.started.release()
            try:
                assert unblock.wait(5)
                self._is_cancelled(task.task_id)
            finally:
                if not isinstance(
                    self.current_status, (RunnerShuttingDown, RunnerShutdown)
                ):
                    reloads.append("reloaded")

        def _teardown_server(self) -> None:
            unblock.set()

    host = _RecoveringHost(max_concurrency=1)
    _load_ready(host)
    t = host.start()
    try:
        host.send(_gen())
        assert host.started.acquire(timeout=5)
        # Simulate unexpected receiver closure (EndOfStream) while task is active.
        host._task_sender.close()
        t.join(timeout=5)
        assert not t.is_alive()
        assert reloads == []
        assert isinstance(host.current_status, RunnerShuttingDown)
    finally:
        unblock.set()
        if t.is_alive():
            t.join(timeout=5)


def test_shutdown_tears_down_replacement_server_published_during_pool_drain() -> None:
    """A server published by an already-running recovery during drain is torn down after drain."""
    initial_teardown_seen = threading.Event()
    replacement_live = [False]
    teardown_calls = [0]

    class _LateReplacementHost(_FakeHost):
        _teardown_before_pool_drain = True

        def _generate(self, task: Task) -> None:
            _ = task
            self.started.release()
            # Wait until the initial pre-drain teardown saw no server, then
            # simulate an in-flight recovery publishing a replacement server.
            assert initial_teardown_seen.wait(5)
            replacement_live[0] = True

        def _teardown_server(self) -> None:
            teardown_calls[0] += 1
            if teardown_calls[0] == 1:
                initial_teardown_seen.set()
            else:
                replacement_live[0] = False

    host = _LateReplacementHost(max_concurrency=1)
    _load_ready(host)
    t = host.start()
    try:
        host.send(_gen())
        assert host.started.acquire(timeout=5)
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        t.join(timeout=5)
        assert not t.is_alive()
        assert replacement_live[0] is False
        assert teardown_calls[0] >= 2
    finally:
        initial_teardown_seen.set()
        if t.is_alive():
            t.join(timeout=5)


def test_shutdown_drains_pool_even_if_initial_teardown_raises() -> None:
    """An exception in pre-drain teardown must still drain active worker threads and re-teardown."""
    worker_finished = threading.Event()
    release_worker = threading.Event()
    teardown_attempts = [0]
    caught: list[BaseException] = []

    class _RaisingTeardownHost(_FakeHost):
        _teardown_before_pool_drain = True

        def _generate(self, task: Task) -> None:
            _ = task
            self.started.release()
            assert release_worker.wait(5)
            worker_finished.set()

        def _teardown_server(self) -> None:
            teardown_attempts[0] += 1
            release_worker.set()
            if teardown_attempts[0] == 1:
                raise InterruptedError("simulated signal during initial teardown")

    host = _RaisingTeardownHost(max_concurrency=1)
    _load_ready(host)

    def _run() -> None:
        try:
            host.run_dispatch_loop()
        except BaseException as exc:  # noqa: BLE001
            caught.append(exc)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        host.send(_gen())
        assert host.started.acquire(timeout=5)
        host._task_sender.close()
        t.join(timeout=5)
        assert not t.is_alive()
        assert worker_finished.is_set()
        assert teardown_attempts[0] >= 2
        assert any(isinstance(exc, InterruptedError) for exc in caught)
    finally:
        release_worker.set()
        if t.is_alive():
            t.join(timeout=5)


def test_server_teardown_escalates_to_kill_on_interrupted_wait(
    monkeypatch: Any,
) -> None:
    """InterruptedError during graceful wait must escalate to SIGKILL instead of orphaning."""
    import signal

    from skulk.worker.runner.comfy.server import ComfyServer
    from skulk.worker.runner.llama_server.runner import Runner as LlamaServerRunner
    from skulk.worker.runner.vllm.runner import Runner as VllmRunner

    class _FakeProc:
        pid = 99999

        def __init__(self) -> None:
            self.terminated = False
            self.killed = False
            self.signals: list[int] = []
            self.wait_calls = 0

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        def send_signal(self, sig: int) -> None:
            self.signals.append(sig)

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise InterruptedError("SIGTERM during graceful wait")
            return 0

    def _record_vllm_signal(_proc: object, sig: int) -> None:
        vllm_signals.append(sig)

    def _record_comfy_signal(_proc: object, sig: int) -> None:
        comfy_signals.append(sig)

    # llama_server
    llama_proc = _FakeProc()
    llama_runner = object.__new__(LlamaServerRunner)
    llama_runner.server_proc = cast(Any, llama_proc)
    llama_runner.server_log = None
    llama_runner._teardown_server()
    assert llama_proc.terminated is True
    assert llama_proc.killed is True

    # vllm
    vllm_proc = _FakeProc()
    vllm_signals: list[int] = []
    vllm_runner = object.__new__(VllmRunner)
    vllm_runner.server_proc = cast(Any, vllm_proc)
    vllm_runner.server_log = None
    monkeypatch.setattr(
        VllmRunner,
        "_signal_server_group",
        staticmethod(_record_vllm_signal),
    )
    monkeypatch.setattr(
        "skulk.worker.runner.vllm.runner.sweep_orphaned_vllm_engines",
        lambda: None,
    )
    vllm_runner._teardown_server()
    assert vllm_signals == [signal.SIGTERM, signal.SIGKILL]

    # comfy
    comfy_proc = _FakeProc()
    comfy_signals: list[int] = []
    comfy_server = object.__new__(ComfyServer)
    comfy_server.process = cast(Any, comfy_proc)
    comfy_server._log = None
    monkeypatch.setattr(
        "skulk.worker.runner.comfy.server._signal_group",
        _record_comfy_signal,
    )
    comfy_server.teardown()
    assert comfy_signals == [signal.SIGTERM, signal.SIGKILL]


def test_shutdown_cancel_all_updates_fast_path_when_cancel_receiver_empty() -> None:
    """Shutdown adding CANCEL_ALL_TASKS directly must flip _is_cancelled fast path."""
    cancelled_seen = threading.Event()
    shutdown_started = threading.Event()

    class _PollingHost(_FakeHost):
        _teardown_before_pool_drain = False

        def _generate(self, task: Task) -> None:
            self.started.release()
            assert shutdown_started.wait(5.0)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if self._is_cancelled(task.task_id):
                    cancelled_seen.set()
                    return
                time.sleep(0.01)

    host = _PollingHost(max_concurrency=1)
    _load_ready(host)
    t = host.start()
    try:
        host.send(_gen())
        assert host.started.acquire(timeout=5)
        host.send(Shutdown(instance_id=_iid(), runner_id=host.runner_id))
        shutdown_started.set()
        assert cancelled_seen.wait(timeout=3.0), (
            "_is_cancelled stayed False after _handle_shutdown set CANCEL_ALL_TASKS"
        )
        t.join(timeout=5)
        assert not t.is_alive()
    finally:
        shutdown_started.set()
        if t.is_alive():
            t.join(timeout=5)
