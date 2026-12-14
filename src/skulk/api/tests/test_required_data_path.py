# pyright: reportPrivateUsage=false
"""Known loss of the selected remote output path must settle ordinary callers."""

from datetime import datetime, timedelta, timezone

import anyio
import httpx
import pytest

import skulk.api.main as api_main
from skulk.api.main import API
from skulk.shared.election import ElectionMessage
from skulk.shared.models.model_cards import ModelCard, ModelTask
from skulk.shared.types.chunks import ErrorChunk, TokenChunk
from skulk.shared.types.commands import (
    Command,
    ForwarderCommand,
    ForwarderDownloadCommand,
    TaskCancelled,
    TaskFinished,
    TextGeneration,
)
from skulk.shared.types.common import CommandId, ModelId, NodeId
from skulk.shared.types.events import IndexedEvent
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state import State
from skulk.shared.types.tasks import TaskId, TaskStatus
from skulk.shared.types.tasks import TextGeneration as GenerationTask
from skulk.shared.types.telemetry import (
    NODE_LIVENESS_TIMEOUT,
    NodeHeartbeat,
    NodeTelemetry,
)
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId, MlxRingInstance
from skulk.shared.types.worker.runners import RunnerId, RunnerReady, ShardAssignments
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.utils.channels import Receiver, channel

_MODEL = ModelId("org/data-path-test")
_API_NODE = NodeId("api-node")
_WORKER = NodeId("worker-node")


def _api(*, local: bool = False) -> tuple[API, Receiver[ForwarderCommand]]:
    """Build an already-installed rank-zero model and real cancellation channel."""
    command_sender, receiver = channel[ForwarderCommand]()
    download_sender, _ = channel[ForwarderDownloadCommand]()
    _, events = channel[IndexedEvent]()
    _, elections = channel[ElectionMessage]()
    api = API(
        _API_NODE,
        port=52415,
        event_receiver=events,
        command_sender=command_sender,
        download_command_sender=download_sender,
        election_receiver=elections,
        enable_event_log=False,
        mount_dashboard=False,
        data_plane_zenoh=True,
    )
    node = _API_NODE if local else _WORKER
    runner = RunnerId("rank-zero")
    card = ModelCard(
        model_id=_MODEL,
        storage_size=Memory.from_bytes(1024),
        n_layers=1,
        hidden_size=16,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    instance = MlxRingInstance(
        instance_id=InstanceId("installed-model"),
        shard_assignments=ShardAssignments(
            model_id=_MODEL,
            node_to_runner={node: runner},
            runner_to_shard={
                runner: PipelineShardMetadata(
                    model_card=card,
                    device_rank=0,
                    world_size=1,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                )
            },
        ),
        hosts_by_node={node: []},
        ephemeral_port=52416,
    )
    api.state = State(
        instances={instance.instance_id: instance}, runners={runner: RunnerReady()}
    )
    return api, receiver


def _resources(
    api: API, node: NodeId, peers: int | None, *, stale: bool = False
) -> None:
    """Advertise resource evidence with an explicit local receipt timestamp."""
    received_at = datetime.now(tz=timezone.utc)
    if stale:
        received_at -= NODE_LIVENESS_TIMEOUT + timedelta(seconds=1)
    api._telemetry_view.apply(
        NodeTelemetry(
            node_id=node,
            info=NodeResources(
                backends=frozenset(),
                data_transport="zenoh",
                zenoh_connected_peers=peers,
            ),
        ),
        received_at=received_at,
    )


def _task(api: API, command_id: CommandId, *, terminal: bool = False) -> None:
    """Replicate the master's actual assignment after dispatch."""
    task = GenerationTask(
        task_id=TaskId(),
        instance_id=InstanceId("installed-model"),
        command_id=command_id,
        task_status=TaskStatus.Complete if terminal else TaskStatus.Running,
        owner_node=_API_NODE,
        task_params=TextGenerationTaskParams(
            model=_MODEL,
            input=[InputMessage(role="user", content="hello")],
        ),
    )
    api.state = api.state.model_copy(update={"tasks": {task.task_id: task}})


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("isolated", [_API_NODE, _WORKER])
async def test_http_known_isolation_ends_before_first_output(
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    isolated: NodeId,
) -> None:
    """Actual Chat HTTP adapters terminate without an output or prefill deadline."""
    monkeypatch.setattr(api_main, "_DATA_PATH_HEALTH_POLL_SECONDS", 0.01, raising=False)
    api, cancellations = _api()
    _resources(api, _API_NODE, 0 if isolated == _API_NODE else 1)
    _resources(api, _WORKER, 0 if isolated == _WORKER else 1)
    dispatched: list[CommandId] = []

    async def send(command: Command) -> None:
        if isinstance(command, TextGeneration):
            dispatched.append(command.command_id)
            _task(api, command.command_id)

    monkeypatch.setattr(api, "_send", send)
    with anyio.fail_after(2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": str(_MODEL),
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": stream,
                },
            )
    assert len(dispatched) == 1
    assert "data_plane_unavailable" in response.text
    assert "SKULK_ZENOH_CONNECT" in response.text
    if stream:
        assert '"error"' in response.text and "data: [DONE]" in response.text
    else:
        assert "error" in response.json() and "choices" not in response.json()
    assert isinstance(cancellations.receive_nowait().command, TaskCancelled)
    assert not api._text_generation_queues


@pytest.mark.parametrize("terminal", [False, True])
async def test_isolation_after_assignment_cleans_up_correct_task_outcome(
    monkeypatch: pytest.MonkeyPatch,
    terminal: bool,
) -> None:
    """A live task is cancelled; a finished task missing its final frame is released."""
    monkeypatch.setattr(api_main, "_DATA_PATH_HEALTH_POLL_SECONDS", 0.01, raising=False)
    api, commands = _api()
    command_id = CommandId("later-isolation")
    finalized: list[Command] = []

    async def send(command: Command) -> None:
        finalized.append(command)

    monkeypatch.setattr(api, "_send", send)
    chunks: list[object] = []
    with anyio.fail_after(2):
        async with anyio.create_task_group() as tasks:

            async def consume() -> None:
                async for chunk in api._token_chunk_stream(command_id):
                    chunks.append(chunk)

            tasks.start_soon(consume)
            while command_id not in api._text_generation_queues:
                await anyio.sleep(0)
            _task(api, command_id, terminal=terminal)
            _resources(api, _API_NODE, 0)
            _resources(api, _WORKER, 0)
    assert len(chunks) == 1 and isinstance(chunks[0], ErrorChunk)
    if terminal:
        assert commands.collect() == []
        assert len(finalized) == 1 and isinstance(finalized[0], TaskFinished)
    else:
        assert isinstance(commands.receive_nowait().command, TaskCancelled)
        assert finalized == []
    assert not api._text_generation_queues
    assert not api._cancelled_command_ids


@pytest.mark.parametrize(
    "evidence",
    [
        "healthy",
        "unknown",
        "missing",
        "stale",
        "unrelated",
        "local",
        "single-advertisement",
        "secondary-rank",
        "other-task",
    ],
)
async def test_no_positive_required_path_failure_keeps_waiting(
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
) -> None:
    """A health poll is not a first-token limit or a global isolation veto."""
    monkeypatch.setattr(api_main, "_DATA_PATH_HEALTH_POLL_SECONDS", 0.01, raising=False)
    monkeypatch.setattr(api_main, "_STREAM_IDLE_TIMEOUT_SECONDS", 0.01)
    api, commands = _api(local=evidence == "local")
    command_id = CommandId("valid-wait")
    _task(api, command_id)
    if evidence != "missing":
        if evidence != "single-advertisement":
            _resources(api, _API_NODE, 0 if evidence == "local" else 1)
        _resources(
            api,
            _WORKER,
            None
            if evidence == "unknown"
            else 0
            if evidence in {"stale", "local", "single-advertisement"}
            else 1,
            stale=evidence == "stale",
        )
    if evidence == "stale":
        # Fresh unrelated liveness must not turn an old resource sample into
        # current evidence that a repaired data plane is still disconnected.
        api._telemetry_view.apply(NodeTelemetry(node_id=_WORKER, info=NodeHeartbeat()))
    if evidence == "unrelated":
        _resources(api, NodeId("unrelated-node"), 0)
    if evidence in {"secondary-rank", "other-task"}:
        instance = api.state.instances[InstanceId("installed-model")]
        other_node = NodeId("other-output-node")
        other_runner = RunnerId("other-runner")
        assignments = instance.shard_assignments
        shard = assignments.runner_to_shard[RunnerId("rank-zero")]
        _resources(api, other_node, 0)
        if evidence == "secondary-rank":
            expanded = assignments.model_copy(
                update={
                    "node_to_runner": {
                        **assignments.node_to_runner,
                        other_node: other_runner,
                    },
                    "runner_to_shard": {
                        **assignments.runner_to_shard,
                        other_runner: shard.model_copy(update={"device_rank": 1}),
                    },
                }
            )
            api.state = api.state.model_copy(
                update={
                    "instances": {
                        instance.instance_id: instance.model_copy(
                            update={"shard_assignments": expanded}
                        ),
                    }
                }
            )
        else:
            other_id = InstanceId("unrelated-instance")
            other_instance = instance.model_copy(
                update={
                    "instance_id": other_id,
                    "shard_assignments": assignments.model_copy(
                        update={
                            "node_to_runner": {other_node: other_runner},
                            "runner_to_shard": {other_runner: shard},
                        }
                    ),
                }
            )
            selected = next(iter(api.state.tasks.values()))
            assert isinstance(selected, GenerationTask)
            other_task = selected.model_copy(
                update={
                    "task_id": TaskId(),
                    "command_id": CommandId("another-command"),
                    "instance_id": other_id,
                }
            )
            api.state = api.state.model_copy(
                update={
                    "instances": {
                        instance.instance_id: instance,
                        other_id: other_instance,
                    },
                    "tasks": {
                        other_task.task_id: other_task,
                        selected.task_id: selected,
                    },
                }
            )
    finalized: list[Command] = []

    async def send(command: Command) -> None:
        finalized.append(command)

    monkeypatch.setattr(api, "_send", send)
    chunks: list[object] = []
    with anyio.fail_after(2):
        async with anyio.create_task_group() as tasks:

            async def consume() -> None:
                async for chunk in api._token_chunk_stream(command_id):
                    chunks.append(chunk)

            tasks.start_soon(consume)
            while command_id not in api._text_generation_queues:
                await anyio.sleep(0)
            await anyio.sleep(0.06)
            assert chunks == []
            await api._text_generation_queues[command_id].send(
                TokenChunk(
                    model=_MODEL,
                    text="healthy response",
                    token_id=1,
                    usage=None,
                    finish_reason="stop",
                )
            )
    assert len(chunks) == 1 and isinstance(chunks[0], TokenChunk)
    assert commands.collect() == []
    assert len(finalized) == 1 and isinstance(finalized[0], TaskFinished)


async def test_caller_cancel_while_waiting_does_not_finish_or_leave_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during a health-polled receive still reaches the real runner."""
    monkeypatch.setattr(api_main, "_DATA_PATH_HEALTH_POLL_SECONDS", 0.01, raising=False)
    api, commands = _api()
    command_id = CommandId("caller-cancel")
    _task(api, command_id)
    finished: list[Command] = []

    async def send(command: Command) -> None:
        finished.append(command)

    monkeypatch.setattr(api, "_send", send)
    with anyio.fail_after(2):
        async with anyio.create_task_group() as tasks:

            async def consume() -> None:
                async for _ in api._token_chunk_stream(command_id):
                    pytest.fail("A caller cancelled before any output")

            tasks.start_soon(consume)
            while command_id not in api._text_generation_queues:
                await anyio.sleep(0)
            tasks.cancel_scope.cancel()
    sent = commands.collect()
    assert len(sent) == 1 and isinstance(sent[0].command, TaskCancelled)
    assert finished == [] and not api._text_generation_queues


async def test_buffered_terminal_wins_over_health_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive telemetry cannot erase output already received successfully."""
    monkeypatch.setattr(api_main, "_DATA_PATH_HEALTH_POLL_SECONDS", 0.01, raising=False)
    api, commands = _api()
    command_id = CommandId("already-buffered")
    _task(api, command_id)

    async def send(_command: Command) -> None:
        return

    monkeypatch.setattr(api, "_send", send)
    stream = api._token_chunk_stream(command_id)
    chunks: list[object] = []
    with anyio.fail_after(2):
        async with anyio.create_task_group() as tasks:

            async def consume() -> None:
                async for chunk in stream:
                    chunks.append(chunk)

            tasks.start_soon(consume)
            while command_id not in api._text_generation_queues:
                await anyio.sleep(0)
            await api._text_generation_queues[command_id].send(
                TokenChunk(
                    model=_MODEL,
                    text="already received",
                    token_id=1,
                    usage=None,
                    finish_reason="stop",
                )
            )
            _resources(api, _API_NODE, 0)
            _resources(api, _WORKER, 0)
    assert len(chunks) == 1 and isinstance(chunks[0], TokenChunk)
    assert commands.collect() == [] and not api._text_generation_queues


async def test_health_polls_do_not_reset_existing_midstream_idle_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated health polls cannot silently disable the post-output idle bound."""
    monkeypatch.setattr(api_main, "_DATA_PATH_HEALTH_POLL_SECONDS", 0.01, raising=False)
    monkeypatch.setattr(api_main, "_STREAM_IDLE_TIMEOUT_SECONDS", 0.05)
    api, commands = _api()
    command_id = CommandId("idle-after-polls")
    _task(api, command_id)
    _resources(api, _API_NODE, 1)
    _resources(api, _WORKER, 1)

    async def send(_command: Command) -> None:
        return

    monkeypatch.setattr(api, "_send", send)
    chunks: list[object] = []
    with anyio.fail_after(2):
        async with anyio.create_task_group() as tasks:

            async def consume() -> None:
                async for chunk in api._token_chunk_stream(command_id):
                    chunks.append(chunk)

            tasks.start_soon(consume)
            while command_id not in api._text_generation_queues:
                await anyio.sleep(0)
            await api._text_generation_queues[command_id].send(
                TokenChunk(
                    model=_MODEL,
                    text="first",
                    token_id=1,
                    usage=None,
                )
            )
    assert len(chunks) == 2 and isinstance(chunks[1], ErrorChunk)
    assert "stalled" in chunks[1].error_message.lower()
    assert len(commands.collect()) == 1 and not api._text_generation_queues
