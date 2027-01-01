# pyright: reportPrivateUsage=false
"""A model that fails to load slowly is given up, not reloaded forever.

A 35 GB model took five minutes to fail its load on one machine. The crash
breaker counts three crashes inside sixty seconds, so it never fired and the
worker reloaded the model without end while its placement stayed "loading".
"""

from types import SimpleNamespace
from typing import cast, override

import anyio
import pytest

from skulk.shared.models.model_cards import ModelId
from skulk.shared.types.commands import (
    FailInstance,
    ForwarderCommand,
    ForwarderDownloadCommand,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import Event, IndexedEvent
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state import State
from skulk.shared.types.tasks import Shutdown, Task
from skulk.shared.types.worker.instances import InstanceId
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerId,
    RunnerReady,
    RunnerStatus,
)
from skulk.utils.channels import channel
from skulk.utils.crash_window import CrashWindow
from skulk.worker import main as worker_main
from skulk.worker.main import Worker
from skulk.worker.runner.runner_supervisor import RunnerSupervisor
from skulk.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)

_MODEL = ModelId("org/large-model")
_INSTANCE = InstanceId("instance")
_RUNNER = RunnerId("runner")
_SECONDS_PER_LOAD = 300.0
_CRASHED = RunnerFailed(error_message="Terminated (exitcode=1)")


class _ReloadingWorker(Worker):
    """Runs the real planner loop over runners that have already ended.

    Each scan stands for one more attempt: a new ended runner takes the
    placement's place, five minutes after the one before.
    """

    def __init__(self, attempts: list[tuple[RunnerStatus, bool]]) -> None:
        commands, self.commands = channel[ForwarderCommand]()
        events, self.events = channel[Event]()
        super().__init__(
            node_id=NodeId("worker"),
            event_receiver=channel[IndexedEvent]()[1],
            event_sender=events,
            command_sender=commands,
            download_command_sender=channel[ForwarderDownloadCommand]()[0],
        )
        self.shard = get_pipeline_shard_metadata(_MODEL, 0)
        instance = get_mlx_ring_instance(
            instance_id=_INSTANCE,
            model_id=_MODEL,
            node_to_runner={self.node_id: _RUNNER},
            runner_to_shard={_RUNNER: self.shard},
        )
        self.state = State(instances={_INSTANCE: instance})
        self.attempts = attempts
        self.finished = anyio.Event()
        self.now = 0.0
        self._crash_breaker = CrashWindow(
            worker_main._RUNNER_CRASH_THRESHOLD,
            worker_main._RUNNER_CRASH_WINDOW_SECONDS,
            clock=lambda: self.now,
        )

    @override
    def _note_engine_package_loads(
        self, node_resources: NodeResources | None = None
    ) -> bool:
        return False

    @override
    async def _plan_next_task_with_staging_guard(self) -> Task | None:
        if not self.attempts:
            self.finished.set()
            return None
        status, reached_ready = self.attempts.pop(0)
        self.now += _SECONDS_PER_LOAD
        ended = SimpleNamespace(
            bound_instance=SimpleNamespace(
                instance=self.state.instances[_INSTANCE], bound_runner_id=_RUNNER
            ),
            shard_metadata=self.shard,
            status=status,
            reached_ready=reached_ready,
            process_alive=lambda: False,
            shutdown=lambda: None,
        )
        self.runners[_RUNNER] = cast(RunnerSupervisor, cast(object, ended))
        return Shutdown(instance_id=_INSTANCE, runner_id=_RUNNER)


async def _failures_sent(
    monkeypatch: pytest.MonkeyPatch, attempts: list[tuple[RunnerStatus, bool]]
) -> list[FailInstance]:
    """Return the give-up commands sent while the attempts play out."""
    monkeypatch.setattr(worker_main, "_PLAN_POLL_SECONDS", 0.001)
    worker = _ReloadingWorker(attempts)
    with anyio.fail_after(5):
        async with anyio.create_task_group() as group:
            group.start_soon(worker.plan_step)
            await worker.finished.wait()
            group.cancel_scope.cancel()
    return [
        sent.command
        for sent in worker.commands.collect()
        if isinstance(sent.command, FailInstance)
    ]


async def test_three_slow_failed_loads_end_the_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The third failure in a row gives up once and says what happened."""
    sent = await _failures_sent(monkeypatch, [(_CRASHED, False)] * 5)

    assert len(sent) == 1
    assert sent[0].instance_id == _INSTANCE
    assert "org/large-model failed to load 3 times in a row" in sent[0].error_message


async def test_two_slow_failed_loads_are_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A load that fails twice still gets its third try."""
    assert await _failures_sent(monkeypatch, [(_CRASHED, False)] * 2) == []


async def test_a_load_that_worked_starts_the_count_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that ran and later crashed is not a model that cannot load."""
    attempts: list[tuple[RunnerStatus, bool]] = [
        (_CRASHED, False),
        (_CRASHED, False),
        (_CRASHED, True),
        (_CRASHED, False),
        (_CRASHED, False),
    ]
    assert await _failures_sent(monkeypatch, attempts) == []


async def test_a_healthy_runner_stopped_for_its_peer_is_not_a_failed_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the computer whose own load failed counts the failure."""
    assert await _failures_sent(monkeypatch, [(RunnerReady(), False)] * 5) == []


async def test_unsupported_projector_ends_once_without_an_oom_guess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deterministic incompatibility is terminal even on the first attempt."""
    from skulk.shared.load_failure import LoadFailure

    incompatible = RunnerFailed(error_message=LoadFailure.PROJECTOR.message)
    sent = await _failures_sent(monkeypatch, [(incompatible, False)] * 3)
    assert len(sent) == 1
    assert sent[0].error_code == "runner_crashed"
    assert sent[0].error_message == LoadFailure.PROJECTOR.message


async def test_retryable_startup_keeps_its_diagnosis_only_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Untrusted details are never mistaken for an exact worker diagnosis."""
    from skulk.shared.load_failure import LoadFailure

    failed = RunnerFailed(error_message=LoadFailure.MEMORY.message)
    spoof = RunnerFailed(error_message=LoadFailure.PROJECTOR.message + " private")
    assert not await _failures_sent(monkeypatch, [(spoof, False), (failed, False)])
    sent = await _failures_sent(monkeypatch, [(failed, False)] * 3)
    assert len(sent) == 1 and sent[0].error_message == LoadFailure.MEMORY.message


async def test_fast_crash_loop_without_evidence_does_not_claim_memory_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generic rapid exit has no reliable memory diagnosis."""
    monkeypatch.setattr(f"{__name__}._SECONDS_PER_LOAD", 1.0)
    sent = await _failures_sent(monkeypatch, [(_CRASHED, False)] * 3)
    assert len(sent) == 1
    assert "memory" not in sent[0].error_message
    assert "engine log" in sent[0].error_message
