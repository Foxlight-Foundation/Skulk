# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false
"""Steward candidate walks: best-brain convergence and candidate servability."""

from collections.abc import Mapping
from types import SimpleNamespace

import pytest

from skulk.master.main import Master, steward_candidate_is_servable
from skulk.routing.router import get_node_id_keypair
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelId,
    ModelTask,
    ToolingCardConfig,
)
from skulk.shared.types.commands import (
    ForwarderCommand,
    ForwarderDownloadCommand,
    PlaceInstance,
    StartDownload,
)
from skulk.shared.types.common import NodeId, SessionId
from skulk.shared.types.events import (
    Event,
    GlobalForwarderEvent,
    InstanceDeleted,
    LocalForwarderEvent,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import MemoryUsage
from skulk.shared.types.state import State
from skulk.shared.types.state_sync import StateSyncMessage
from skulk.shared.types.worker.downloads import DownloadCompleted
from skulk.shared.types.worker.instances import (
    Instance,
    InstanceId,
    MlxRingInstance,
    ShardAssignments,
)
from skulk.shared.types.worker.runners import RunnerId, RunnerReady
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.utils.channels import Receiver, channel


def _master() -> tuple[Master, Receiver[ForwarderDownloadCommand], Receiver[Event]]:
    node_id = NodeId(get_node_id_keypair().to_node_id())
    session_id = SessionId(master_node_id=node_id, election_clock=0)
    global_sender, _ = channel[GlobalForwarderEvent]()
    _, command_receiver = channel[ForwarderCommand]()
    _, local_event_receiver = channel[LocalForwarderEvent]()
    state_sync_sender, state_sync_receiver = channel[StateSyncMessage]()
    download_sender, download_receiver = channel[ForwarderDownloadCommand]()
    event_sender, event_receiver = channel[Event]()
    return (
        Master(
            node_id,
            session_id,
            event_sender=event_sender,
            global_event_sender=global_sender,
            local_event_receiver=local_event_receiver,
            command_receiver=command_receiver,
            state_sync_receiver=state_sync_receiver,
            state_sync_sender=state_sync_sender,
            download_command_sender=download_sender,
        ),
        download_receiver,
        event_receiver,
    )


def _instance(
    node_id: NodeId, model_id: str
) -> tuple[MlxRingInstance, PipelineShardMetadata]:
    card = ModelCard(
        model_id=ModelId(model_id),
        storage_size=Memory.from_gb(1),
        n_layers=4,
        hidden_size=16,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    runner_id = RunnerId()
    shard = PipelineShardMetadata(
        model_card=card,
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=4,
        n_layers=4,
    )
    return (
        MlxRingInstance(
            instance_id=InstanceId(),
            shard_assignments=ShardAssignments(
                model_id=card.model_id,
                runner_to_shard={runner_id: shard},
                node_to_runner={node_id: runner_id},
            ),
            hosts_by_node={node_id: []},
            ephemeral_port=12345,
            system_role="steward",
        ),
        shard,
    )


def _memory(available_gb: float) -> MemoryUsage:
    return MemoryUsage(
        ram_total=Memory.from_gb(16),
        ram_available=Memory.from_gb(available_gb),
        swap_total=Memory(),
        swap_available=Memory(),
    )


@pytest.mark.asyncio
async def test_upgrade_stages_then_waits_for_idle_before_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A better brain never creates a standby or interrupts active work."""
    master, download_receiver, event_receiver = _master()
    old, _ = _instance(master.node_id, "org/current")
    candidate, candidate_shard = _instance(master.node_id, "org/better")
    old_runner = next(iter(old.shard_assignments.node_to_runner.values()))
    master.state = State(
        instances={old.instance_id: old},
        runners={old_runner: RunnerReady()},
    )

    async def place_candidate(
        _model_ref: str,
        current_instances: Mapping[InstanceId, Instance],
        node_memory: Mapping[NodeId, MemoryUsage] | None = None,
        node_vram: Mapping[NodeId, Memory] | None = None,
    ) -> dict[InstanceId, Instance]:
        assert old.instance_id not in current_instances
        assert node_memory is not None
        assert node_memory[master.node_id].ram_available.in_gb > 2
        assert node_vram is not None
        return {**current_instances, candidate.instance_id: candidate}

    monkeypatch.setattr(master, "_place_steward_model", place_candidate)
    master._telemetry_view.node_memory[master.node_id] = _memory(2)
    now = [0.0]
    monkeypatch.setattr("skulk.master.main.time.monotonic", lambda: now[0])

    preference = ("org/better", "org/current")
    await master._maintain_steward_upgrade(old.instance_id, preference)
    assert download_receiver.collect() == []

    now[0] = 301.0
    await master._maintain_steward_upgrade(old.instance_id, preference)
    downloads = download_receiver.collect()
    assert len(downloads) == 1
    assert isinstance(downloads[0].command, StartDownload)
    assert str(downloads[0].command.shard_metadata.model_card.model_id) == "org/better"
    assert old.instance_id in master.state.instances

    master.state = master.state.model_copy(
        update={
            "downloads": {
                master.node_id: [
                    DownloadCompleted(
                        node_id=master.node_id,
                        shard_metadata=candidate_shard,
                        total=Memory.from_gb(1),
                    )
                ]
            }
        }
    )
    now[0] = 302.0
    await master._maintain_steward_upgrade(old.instance_id, preference)
    assert event_receiver.collect() == []

    now[0] = 333.0
    await master._maintain_steward_upgrade(old.instance_id, preference)
    events = event_receiver.collect()
    assert any(
        isinstance(event, InstanceDeleted) and event.instance_id == old.instance_id
        for event in events
    )
    assert not any(event.__class__.__name__ == "InstanceCreated" for event in events)


def test_completed_steward_download_requires_exact_shard_metadata() -> None:
    """A stale completion for another shard cannot authorize replacement."""
    master, _download_receiver, _event_receiver = _master()
    candidate, candidate_shard = _instance(master.node_id, "org/better")
    _other, other_shard = _instance(master.node_id, "org/better")
    other_shard = other_shard.model_copy(update={"end_layer": 3})
    master.state = State(
        downloads={
            master.node_id: [
                DownloadCompleted(
                    node_id=master.node_id,
                    shard_metadata=other_shard,
                    total=Memory.from_gb(1),
                )
            ]
        }
    )

    assert candidate.shard_assignments.model_id == other_shard.model_card.model_id
    assert not master._steward_model_download_completed(master.node_id, candidate_shard)


def test_replacement_admission_credits_outgoing_steward_ram_and_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prestaging eligibility can account for memory released at replacement."""
    master, _download_receiver, _event_receiver = _master()
    old, _shard = _instance(master.node_id, "org/current")
    other_node = NodeId(get_node_id_keypair().to_node_id())
    master._telemetry_view.node_memory = {
        master.node_id: _memory(2),
        other_node: _memory(4),
    }

    def fake_usable_vram(*_args: object, **_kwargs: object) -> dict[NodeId, Memory]:
        return {
            master.node_id: Memory.from_gb(2),
            other_node: Memory.from_gb(4),
        }

    def fake_unified_nodes(*_args: object, **_kwargs: object) -> set[NodeId]:
        return set()

    monkeypatch.setattr("skulk.master.main.usable_vram_by_node", fake_usable_vram)
    monkeypatch.setattr(
        "skulk.master.main.unified_memory_gpu_node_ids",
        fake_unified_nodes,
    )

    replacement, vram = master._steward_replacement_memory_inputs(old)

    assert replacement[master.node_id].ram_available.in_gb > 2
    assert replacement[master.node_id].ram_available.in_gb <= 16
    assert replacement[other_node].ram_available.in_gb == 4
    assert vram[master.node_id].in_gb > 2
    assert vram[other_node].in_gb == 4


def _candidate(
    model_id: str,
    *,
    tasks: list[ModelTask] | None = None,
    tool_calling: bool = True,
) -> ModelCard:
    return ModelCard(
        model_id=ModelId(model_id),
        storage_size=Memory.from_gb(1),
        n_layers=4,
        hidden_size=16,
        supports_tensor=False,
        tasks=tasks if tasks is not None else [ModelTask.TextGeneration],
        tooling=(
            ToolingCardConfig(supports_tool_calling=True) if tool_calling else None
        ),
    )


def test_tool_calling_text_card_is_a_servable_steward() -> None:
    assert steward_candidate_is_servable(_candidate("org/brain")) is True


@pytest.mark.parametrize(
    ("tasks", "tool_calling"),
    [
        pytest.param([ModelTask.TextGeneration], False, id="tool-less text"),
        pytest.param([ModelTask.TextEmbedding], True, id="no text generation"),
        pytest.param(
            [ModelTask.TextGeneration, ModelTask.TextEmbedding], True, id="embedding"
        ),
        pytest.param(
            [ModelTask.TextGeneration, ModelTask.TextToImage], True, id="image"
        ),
        pytest.param(
            [ModelTask.TextGeneration, ModelTask.TextToSpeech], True, id="speech"
        ),
    ],
)
def test_cards_the_steward_cannot_run_on_are_not_servable(
    tasks: list[ModelTask], tool_calling: bool
) -> None:
    """Each shape would place a steward that fails every turn."""
    card = _candidate("org/not-a-brain", tasks=tasks, tool_calling=tool_calling)

    assert steward_candidate_is_servable(card) is False


async def _no_card_refresh() -> list[ModelCard]:
    return []


def _unservable_card(model_id: ModelId) -> ModelCard:
    return _candidate(str(model_id), tool_calling=False)


@pytest.mark.asyncio
async def test_unservable_candidate_is_skipped_before_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared placement step refuses the candidate and warns only once."""
    master, _, _ = _master()
    monkeypatch.setattr("skulk.master.main.get_model_cards", _no_card_refresh)
    monkeypatch.setattr("skulk.master.main.get_card", _unservable_card)

    def refuse_placement(command: PlaceInstance, *args: object, **kwargs: object) -> None:
        raise AssertionError("an unservable steward candidate must not be placed")

    monkeypatch.setattr("skulk.master.main.place_instance", refuse_placement)

    assert await master._place_steward_model("org/plain", {}) is None
    assert await master._place_steward_model("org/plain", {}) is None
    assert master._steward_unservable_warned == {"org/plain"}


@pytest.mark.asyncio
async def test_placement_walk_falls_through_to_the_first_servable_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    master, _, _ = _master()
    cards = {
        "org/plain": _candidate("org/plain", tool_calling=False),
        "org/brain": _candidate("org/brain"),
    }
    monkeypatch.setattr(
        "skulk.master.main.load_skulk_config",
        lambda: SimpleNamespace(
            intelligent_fabric=SimpleNamespace(
                enabled=True, steward_models=["org/plain", "org/brain"]
            )
        ),
    )
    monkeypatch.setattr("skulk.master.main.get_model_cards", _no_card_refresh)

    def lookup_card(model_id: ModelId) -> ModelCard | None:
        return cards.get(str(model_id))

    monkeypatch.setattr("skulk.master.main.get_card", lookup_card)
    monkeypatch.setattr("skulk.master.main.time.monotonic", lambda: 1000.0)
    attempted: list[str] = []

    def record_placement(
        command: PlaceInstance, *args: object, **kwargs: object
    ) -> dict[InstanceId, Instance]:
        attempted.append(str(command.model_card.model_id))
        return {}

    monkeypatch.setattr("skulk.master.main.place_instance", record_placement)

    await master._maintain_steward_placement()

    assert attempted == ["org/brain"]


@pytest.mark.asyncio
async def test_upgrade_walk_passes_over_an_unservable_better_brain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A higher-ranked card that cannot serve never becomes an upgrade target."""
    master, download_receiver, _ = _master()
    current, _ = _instance(master.node_id, "org/current")
    runner = next(iter(current.shard_assignments.node_to_runner.values()))
    master.state = State(
        instances={current.instance_id: current},
        runners={runner: RunnerReady()},
    )
    master._telemetry_view.node_memory[master.node_id] = _memory(8)
    monkeypatch.setattr("skulk.master.main.get_model_cards", _no_card_refresh)
    monkeypatch.setattr("skulk.master.main.get_card", _unservable_card)

    def refuse_placement(command: PlaceInstance, *args: object, **kwargs: object) -> None:
        raise AssertionError("an unservable upgrade candidate must not be placed")

    monkeypatch.setattr("skulk.master.main.place_instance", refuse_placement)

    await master._maintain_steward_upgrade(
        current.instance_id, ("org/plain", "org/current")
    )

    assert master._steward_upgrade_model is None
    assert download_receiver.collect() == []


@pytest.mark.asyncio
async def test_steward_waits_until_restart_recovery_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cold restart brings the recorded models back before the steward.

    The steward is not in the restart-recovery record; the invariant places
    it. Placing it during recovery let it take the memory a recorded model
    needed, so the invariant waits while recovery is pending and places the
    steward on the first tick after recovery completes, with no extra pacing.
    """
    master, _, _ = _master()
    monkeypatch.setattr(
        "skulk.master.main.load_skulk_config",
        lambda: SimpleNamespace(
            intelligent_fabric=SimpleNamespace(
                enabled=True, steward_models=["org/brain"]
            )
        ),
    )
    monkeypatch.setattr("skulk.master.main.get_model_cards", _no_card_refresh)
    brain = _candidate("org/brain")

    def lookup_card(model_id: ModelId) -> ModelCard | None:
        return brain if str(model_id) == "org/brain" else None

    monkeypatch.setattr("skulk.master.main.get_card", lookup_card)
    monkeypatch.setattr("skulk.master.main.time.monotonic", lambda: 1000.0)
    attempted: list[str] = []

    def record_placement(
        command: PlaceInstance, *args: object, **kwargs: object
    ) -> dict[InstanceId, Instance]:
        attempted.append(str(command.model_card.model_id))
        return {}

    monkeypatch.setattr("skulk.master.main.place_instance", record_placement)

    master.state = State(restart_recovery_pending=True)
    await master._maintain_steward_placement()
    await master._maintain_steward_placement()
    assert attempted == []

    master.state = State()
    await master._maintain_steward_placement()
    assert attempted == ["org/brain"]


@pytest.mark.asyncio
async def test_steward_upgrade_waits_for_restart_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A running steward does not stage a better brain during recovery."""
    master, _, _ = _master()
    monkeypatch.setattr(
        "skulk.master.main.load_skulk_config",
        lambda: SimpleNamespace(
            intelligent_fabric=SimpleNamespace(
                enabled=True, steward_models=["org/better", "org/current"]
            )
        ),
    )
    upgrades: list[InstanceId] = []

    async def record_upgrade(instance_id: InstanceId, _models: object) -> None:
        upgrades.append(instance_id)

    monkeypatch.setattr(master, "_maintain_steward_upgrade", record_upgrade)
    steward, _ = _instance(master.node_id, "org/current")
    master.state = State(
        instances={steward.instance_id: steward}, restart_recovery_pending=True
    )
    await master._maintain_steward_placement()
    assert upgrades == []

    master.state = master.state.model_copy(update={"restart_recovery_pending": False})
    await master._maintain_steward_placement()
    assert upgrades == [steward.instance_id]
