"""Tests for zero-pickle local_mp_channel and in-process served runner supervision."""

from __future__ import annotations

import multiprocessing as mp
import threading
from typing import cast

import anyio
import pytest
from anyio import ClosedResourceError, EndOfStream

from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import Event, RunnerStatusUpdated
from skulk.shared.types.memory import Memory
from skulk.shared.types.tasks import Task, TaskId
from skulk.shared.types.worker.instances import (
    BoundInstance,
    InstanceId,
    MlxRingInstance,
)
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerId,
    RunnerIdle,
    ShardAssignments,
)
from skulk.shared.types.worker.shards import (
    PipelineShardMetadata,
    RpcDonorShardMetadata,
)
from skulk.utils.channels import MpReceiver, MpSender, channel, local_mp_channel
from skulk.worker.runner.runner_supervisor import (
    InProcessRunnerHandle,
    RunnerSupervisor,
    inprocess_served_engine,
)


def _bound_instance(
    resolved_backend: str | None,
    *,
    donor: bool = False,
    tasks: list[ModelTask] | None = None,
) -> BoundInstance:
    card = ModelCard(
        model_id=ModelId("test/model"),
        storage_size=Memory.from_mb(100),
        n_layers=4,
        hidden_size=256,
        supports_tensor=False,
        tasks=tasks or [ModelTask.TextGeneration],
    )
    shard = (
        RpcDonorShardMetadata(
            model_card=card,
            device_rank=1,
            world_size=2,
            start_layer=0,
            end_layer=4,
            n_layers=4,
            resolved_backend=resolved_backend,
        )
        if donor
        else PipelineShardMetadata(
            model_card=card,
            device_rank=0,
            world_size=1,
            start_layer=0,
            end_layer=4,
            n_layers=4,
            resolved_backend=resolved_backend,
        )
    )
    node_id = NodeId("node-1")
    runner_id = RunnerId("runner-1")
    instance = MlxRingInstance(
        instance_id=InstanceId("inst-1"),
        shard_assignments=ShardAssignments(
            model_id=card.model_id,
            runner_to_shard={runner_id: shard},
            node_to_runner={node_id: runner_id},
        ),
        hosts_by_node={},
        ephemeral_port=50000,
    )
    return BoundInstance(
        instance=instance,
        bound_runner_id=runner_id,
        bound_node_id=node_id,
    )


async def test_local_mp_channel_round_trip_and_eof() -> None:
    sender, receiver = local_mp_channel[int](max_buffer_size=8)
    for i in range(5):
        sender.send(i)
    sender.close()
    got: list[int] = []
    with receiver:
        async for item in receiver:
            got.append(item)
    assert got == [0, 1, 2, 3, 4]
    with pytest.raises((ClosedResourceError, EndOfStream)):
        receiver.receive_nowait()


def test_inprocess_served_engine_selection_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SKULK_INPROCESS_SERVED_RUNNERS", raising=False)
    assert (
        inprocess_served_engine(
            _bound_instance("llama_server-vulkan"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "llama_server"
    )
    assert (
        inprocess_served_engine(
            _bound_instance("vllm-cuda"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "vllm"
    )
    # Embeddings served via llama_server-metal also run in-process.
    assert (
        inprocess_served_engine(
            _bound_instance("llama_server-metal", tasks=[ModelTask.TextEmbedding]),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "llama_server"
    )
    # MLX, llama_cpp, RPC donors, unstamped shards, and pluggable engines stay on mp.Process.
    assert (
        inprocess_served_engine(
            _bound_instance("mlx-metal"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance("llama_cpp-vulkan"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance("llama_server-vulkan", donor=True),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance(None),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance("pkg_strata-cuda"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    # Operator opt-out disables in-process supervision cleanly.
    monkeypatch.setenv("SKULK_INPROCESS_SERVED_RUNNERS", "0")
    assert (
        inprocess_served_engine(
            _bound_instance("llama_server-vulkan"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )


async def test_supervisor_runs_llama_server_in_process_and_tears_down_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RunnerSupervisor uses _InProcessRunnerHandle without spawning mp.Process."""
    monkeypatch.delenv("SKULK_INPROCESS_SERVED_RUNNERS", raising=False)
    teardown_called = threading.Event()
    started_thread_id: list[int] = []

    class _FakeLlamaServerRunner:
        def __init__(
            self,
            bound_instance: BoundInstance,
            event_sender: MpSender[Event],
            task_receiver: MpReceiver[Task],
            cancel_receiver: MpReceiver[TaskId],
            context_token_limit: int | None = None,
        ) -> None:
            del cancel_receiver, context_token_limit
            self._bound = bound_instance
            self._events = event_sender
            self._tasks = task_receiver
            self._events.send(
                RunnerStatusUpdated(
                    runner_id=bound_instance.bound_runner_id,
                    runner_status=RunnerIdle(),
                )
            )

        def main(self) -> None:
            started_thread_id.append(threading.get_ident())
            with self._tasks as tasks:
                for _task in tasks:
                    pass

        def _teardown_server(self) -> None:
            teardown_called.set()

    import skulk.worker.runner.llama_server.runner as llama_mod

    monkeypatch.setattr(llama_mod, "Runner", _FakeLlamaServerRunner)
    bound = _bound_instance("llama_server-vulkan")
    ev_send, ev_recv = channel[Event]()
    supervisor = RunnerSupervisor.create(
        bound_instance=bound,
        event_sender=ev_send,
    )
    assert isinstance(supervisor.runner_process, InProcessRunnerHandle)
    assert not isinstance(supervisor.runner_process, mp.Process)

    async with anyio.create_task_group() as tg:
        tg.start_soon(supervisor.run)
        with anyio.fail_after(2.0):
            first_event = await ev_recv.receive()
        assert isinstance(first_event, RunnerStatusUpdated)
        assert isinstance(first_event.runner_status, RunnerIdle)
        supervisor.shutdown()

    assert started_thread_id and started_thread_id[0] != threading.get_ident()
    assert teardown_called.is_set()
    with pytest.raises(ValueError, match="closed"):
        _ = supervisor.runner_process.exitcode


async def test_inprocess_runner_crash_emits_runner_failed_without_crashing_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SKULK_INPROCESS_SERVED_RUNNERS", raising=False)
    teardown_called = threading.Event()

    class _CrashingVllmRunner:
        def __init__(
            self,
            bound_instance: BoundInstance,
            event_sender: MpSender[Event],
            task_receiver: MpReceiver[Task],
            cancel_receiver: MpReceiver[TaskId],
            context_token_limit: int | None = None,
        ) -> None:
            del (
                bound_instance,
                event_sender,
                task_receiver,
                cancel_receiver,
                context_token_limit,
            )

        def main(self) -> None:
            raise RuntimeError("simulated vllm boom")

        def _teardown_server(self) -> None:
            teardown_called.set()

    import skulk.worker.runner.vllm.runner as vllm_mod

    monkeypatch.setattr(vllm_mod, "Runner", _CrashingVllmRunner)
    bound = _bound_instance("vllm-cuda")
    ev_send, ev_recv = channel[Event]()
    supervisor = RunnerSupervisor.create(
        bound_instance=bound,
        event_sender=ev_send,
    )
    assert isinstance(supervisor.runner_process, InProcessRunnerHandle)

    observed: list[Event] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(supervisor.run)
        with anyio.fail_after(2.0):
            while True:
                ev = await ev_recv.receive()
                observed.append(ev)
                if isinstance(ev, RunnerStatusUpdated) and isinstance(
                    ev.runner_status, RunnerFailed
                ):
                    break
        supervisor.shutdown()

    assert teardown_called.is_set()
    failed = [
        e.runner_status
        for e in observed
        if isinstance(e, RunnerStatusUpdated)
        and isinstance(e.runner_status, RunnerFailed)
    ]
    assert failed and "simulated vllm boom" in (failed[0].error_message or "")
    _ = cast(object, supervisor)
