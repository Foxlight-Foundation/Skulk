"""A chat can interrupt the worker's sleep without creating a second dispatcher."""

from typing import override

import anyio
import pytest

from skulk.shared.models.model_cards import ModelId
from skulk.shared.types.commands import ForwarderCommand, ForwarderDownloadCommand
from skulk.shared.types.common import CommandId, NodeId
from skulk.shared.types.events import Event, IndexedEvent, TaskCreated
from skulk.shared.types.state import State
from skulk.shared.types.tasks import TaskId, TaskStatus, TextGeneration
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId
from skulk.shared.types.worker.runners import RunnerId
from skulk.utils.channels import channel
from skulk.worker import main as worker_main
from skulk.worker.main import Worker
from skulk.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)


class _ProbeWorker(Worker):
    """Exercise the real event consumer and planner loop up to task selection."""

    def __init__(self, *, local: bool = True) -> None:
        self.incoming, events = channel[IndexedEvent]()
        super().__init__(
            node_id=NodeId("worker"),
            event_receiver=events,
            event_sender=channel[Event]()[0],
            command_sender=channel[ForwarderCommand]()[0],
            download_command_sender=channel[ForwarderDownloadCommand]()[0],
        )
        self.scans = 0
        self.scanned = anyio.Event()
        self.model = ModelId("test/chat")
        self.instance_id = InstanceId("chat")
        runner = RunnerId("runner")
        instance = get_mlx_ring_instance(
            instance_id=self.instance_id,
            model_id=self.model,
            node_to_runner={self.node_id if local else NodeId("remote"): runner},
            runner_to_shard={runner: get_pipeline_shard_metadata(self.model, 0)},
        )
        self.state = State(instances={self.instance_id: instance})

    def chat(self, identifier: str = "request") -> TextGeneration:
        """Build a pending chat for the fixture placement."""
        return TextGeneration(
            task_id=TaskId(identifier),
            command_id=CommandId(identifier),
            instance_id=self.instance_id,
            task_params=TextGenerationTaskParams(
                model=self.model, input=[InputMessage(role="user", content="Hello")]
            ),
        )

    async def admit(self, *requests: TextGeneration) -> None:
        """Apply one batch of indexed events and drain the input."""
        for index, request in enumerate(requests):
            self.incoming.send_nowait(
                IndexedEvent(
                    idx=index, event=TaskCreated(task_id=request.task_id, task=request)
                )
            )
        self.incoming.close()
        async with self._tg:
            await self._event_applier()

    @property
    def signalled(self) -> bool:
        """Return whether the next scan can run before the usual timeout."""
        return self._plan_wakeup.is_set()

    @override
    async def _plan_next_task_with_staging_guard(self) -> None:
        self.scans += 1
        self.scanned.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("prequeued", [False, True])
async def test_local_admission_wakes_same_planner(
    monkeypatch: pytest.MonkeyPatch, prequeued: bool
) -> None:
    """A request arriving before or during the wait never needs a poll."""
    monkeypatch.setattr(worker_main, "_PLAN_POLL_SECONDS", 60.0)
    worker = _ProbeWorker()
    with anyio.fail_after(3):
        async with anyio.create_task_group() as group:
            if not prequeued:
                group.start_soon(worker.plan_step)
                await anyio.sleep(0)
            request = worker.chat()
            # Two distinct tasks queued before startup can share a wakeup.
            # During planning only a repeat of the same task is redundant.
            await worker.admit(
                request, worker.chat("another") if prequeued else request
            )
            if prequeued:
                group.start_soon(worker.plan_step)
            await worker.scanned.wait()
            assert not worker.signalled
            assert worker.scans == 1
            assert len(worker.state.tasks) == (2 if prequeued else 1)
            group.cancel_scope.cancel()


@pytest.mark.asyncio
async def test_periodic_scan_still_runs_without_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same wait has a deadline for maintenance and other task types."""
    monkeypatch.setattr(worker_main, "_PLAN_POLL_SECONDS", 0.01)
    worker = _ProbeWorker()
    with anyio.fail_after(3):
        async with anyio.create_task_group() as group:
            group.start_soon(worker.plan_step)
            await worker.scanned.wait()
            group.cancel_scope.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["echo", "remote", "failed", "running", "cancelled", "chunks", "image"]
)
async def test_unrelated_or_repeated_work_does_not_wake_planner(case: str) -> None:
    """Dispatch echoes, remote work and pending image transfers keep existing behavior."""
    worker = _ProbeWorker(local=case != "remote")
    request = worker.chat()
    if case == "echo":
        worker.state = worker.state.model_copy(
            update={"tasks": {request.task_id: request}}
        )
    elif case in {"failed", "running", "cancelled"}:
        status = TaskStatus(case.capitalize())
        request = request.model_copy(update={"task_status": status})
    elif case in {"chunks", "image"}:
        fields = (
            {"total_input_chunks": 1}
            if case == "chunks"
            else {"image_hashes": {0: "image"}}
        )
        params = request.task_params.model_copy(update=fields)
        request = request.model_copy(update={"task_params": params})
    await worker.admit(request)
    assert not worker.signalled
