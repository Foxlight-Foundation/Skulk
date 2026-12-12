"""Cancellation must survive reordered dispatch and late completion."""

# pyright: reportPrivateUsage=false
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest

from skulk.master.main import _order_text_cancellation
from skulk.master.tests.test_orphaned_task_failures import _instance, _state, _text_task
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import (
    TaskCreated,
    TaskDeleted,
    TaskFailed,
    TaskStatusUpdated,
)
from skulk.shared.types.tasks import CancelTask, TaskId, TaskStatus
from skulk.shared.types.worker.instances import Instance, InstanceId, RunnerId
from skulk.worker.main import Worker


def _ring(ranks: int) -> Instance:
    instance = _instance(InstanceId())
    shards = instance.shard_assignments
    if ranks == 1:
        return instance
    layer = next(iter(shards.runner_to_shard.values()))
    extra = RunnerId()
    updated = shards.model_copy(
        update={
            "runner_to_shard": {**shards.runner_to_shard, extra: layer},
            "node_to_runner": {**shards.node_to_runner, NodeId("extra"): extra},
        }
    )
    return instance.model_copy(update={"shard_assignments": updated})


def test_cancelled_dispatch_cannot_resume() -> None:
    """Ignore a late dispatch and clean up a raced terminal result."""
    instance = _ring(1)
    tid, iid = TaskId(), instance.instance_id
    task = _text_task(tid, iid, TaskStatus.Cancelled)
    state = _state({tid: task}, {iid: instance})
    echo = TaskCreated(task_id=tid, task=_text_task(tid, iid, TaskStatus.Pending))
    assert _order_text_cancellation(state, echo) is None
    for status in TaskStatus:
        event = TaskStatusUpdated(task_id=tid, task_status=status)
        result = _order_text_cancellation(state, event)
        if status in (TaskStatus.Running, TaskStatus.Pending):
            assert result is None
        elif status == TaskStatus.Cancelled:
            assert result is event
        else:
            assert isinstance(result, TaskDeleted) and result.task_id == tid
    failure = TaskFailed(task_id=tid, error_type="test", error_message="example")
    assert isinstance(_order_text_cancellation(state, failure), TaskDeleted)


@pytest.mark.parametrize("ranks", [1, 2])
def test_unrelated_events_and_multi_rank_are_preserved(ranks: int) -> None:
    """Preserve ordinary events and the existing multi-rank protocol."""
    instance = _ring(ranks)
    tid, iid = TaskId(), instance.instance_id
    status = TaskStatus.Cancelled if ranks == 2 else TaskStatus.Pending
    state = _state({tid: _text_task(tid, iid, status)}, {iid: instance})
    for outcome in (TaskStatus.Running, TaskStatus.Complete):
        event = TaskStatusUpdated(task_id=tid, task_status=outcome)
        assert _order_text_cancellation(state, event) is event
    deleted = TaskDeleted(task_id=tid)
    assert _order_text_cancellation(state, deleted) is deleted


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("phase", ["unstarted", "pending", "in_progress", "completed"])
async def test_single_runner_acknowledgement(phase: str, ranks: int) -> None:
    """Only ask the runner to stop work that could still be executing."""
    instance = _ring(ranks)
    tid, iid = TaskId(), instance.instance_id
    original = _text_task(tid, iid, TaskStatus.Cancelled)
    rid = next(iter(instance.shard_assignments.runner_to_shard))
    task = CancelTask(instance_id=iid, cancelled_task_id=tid, runner_id=rid)
    cancelled: set[TaskId] = set()
    send = AsyncMock()
    cancel = AsyncMock()
    runner = SimpleNamespace(
        bound_instance=SimpleNamespace(instance=instance),
        pending={tid} if phase == "pending" else set(),
        in_progress={tid} if phase == "in_progress" else set(),
        completed={tid} if phase == "completed" else set(),
        cancelled=cancelled,
        cancel_task=cancel,
    )
    worker = cast(
        Worker,
        cast(
            object,
            SimpleNamespace(
                state=_state({tid: original}, {iid: instance}),
                runners={rid: runner},
                event_sender=SimpleNamespace(send=send),
            ),
        ),
    )
    handled = await Worker._cancel_single_text(worker, task)
    if ranks == 2:
        assert not handled
        cancel.assert_not_awaited()
        send.assert_not_awaited()
    elif phase in ("pending", "in_progress"):
        assert handled
        cancel.assert_awaited_once_with(tid)
        send.assert_not_awaited()
    else:
        assert handled and cancelled == {tid}
        cancel.assert_not_awaited()
        send.assert_awaited_once()
        sent = send.await_args.args[0] if send.await_args else None
        assert isinstance(sent, TaskDeleted) and sent.task_id == tid
