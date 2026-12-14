"""The master reads the model store again before it refuses a placement's card.

Every node places an alias the store holds with the store's card and learns
that card from a read that can be a minute old. The node that sends a launch
reads the store just before it does, so a master that has not read the store
since it took a newer signed card would refuse a correct placement.
"""

import anyio
import pytest

from skulk.master import main as master_main
from skulk.master.main import Master
from skulk.master.placement import PlacementModelCardIdentityError
from skulk.shared.models.model_cards import ModelCard, ModelTask
from skulk.shared.types.commands import CreateInstance, PlaceInstance
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.memory import Memory
from skulk.shared.types.state import State
from skulk.shared.types.telemetry import TelemetryView
from skulk.shared.types.worker.instances import (
    InstanceId,
    InstanceMeta,
    MlxRingInstance,
    ShardAssignments,
)
from skulk.shared.types.worker.runners import RunnerId
from skulk.shared.types.worker.shards import PipelineShardMetadata, Sharding

MODEL_ID = ModelId("org/model")


def _signed_card(identity_character: str) -> ModelCard:
    """Return one signed generation of the same alias, repository and revision."""
    return ModelCard(
        model_id=MODEL_ID,
        source_revision="b" * 40,
        storage_size=Memory.from_bytes(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        is_custom=False,
        registry_card_id=f"card_{identity_character * 52}",
    )


class _StoreView:
    """This node's catalog card for the alias, and the read that renews it."""

    def __init__(self, held: ModelCard, store_holds: ModelCard) -> None:
        self.held = held
        self.store_holds = store_holds
        self.reads = 0

    def get_card(self, _model_id: ModelId) -> ModelCard:
        """Return the card this node currently places the alias with."""
        return self.held

    async def read_store(self) -> None:
        """Take the card the store holds, as a registry read does."""
        self.reads += 1
        self.held = self.store_holds


def _master(monkeypatch: pytest.MonkeyPatch, view: _StoreView) -> Master:
    """Return a narrow master whose catalog is ``view``."""

    def no_registry_card(_model_id: ModelId) -> None:
        return None

    monkeypatch.setattr(master_main, "get_current_registry_card", no_registry_card)
    monkeypatch.setattr(master_main, "get_card", view.get_card)
    master = object.__new__(Master)
    object.__setattr__(master, "_ordered_model_cards", {})
    object.__setattr__(master, "state", State())
    object.__setattr__(master, "_telemetry_view", TelemetryView())
    object.__setattr__(master, "_runner_loaded_at", {})
    object.__setattr__(master, "refresh_store_cards", view.read_store)
    object.__setattr__(master, "_store_cards_reread_at", None)
    return master


def _quick(card: ModelCard) -> PlaceInstance:
    """Return a quick placement carrying ``card``."""
    return PlaceInstance(
        model_card=card,
        sharding=Sharding.Pipeline,
        instance_meta=InstanceMeta.MlxRing,
        min_nodes=1,
    )


def _exact(card: ModelCard) -> CreateInstance:
    """Return an exact placement whose one shard embeds ``card``."""
    node_id = NodeId("node-1")
    runner_id = RunnerId("runner-1")
    return CreateInstance(
        instance=MlxRingInstance(
            instance_id=InstanceId("instance-1"),
            shard_assignments=ShardAssignments(
                model_id=card.model_id,
                runner_to_shard={
                    runner_id: PipelineShardMetadata(
                        model_card=card,
                        device_rank=0,
                        world_size=1,
                        start_layer=0,
                        end_layer=1,
                        n_layers=1,
                    )
                },
                node_to_runner={node_id: runner_id},
            ),
            hosts_by_node={node_id: []},
            ephemeral_port=52415,
        )
    )


async def test_quick_placement_with_the_stores_newer_card_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A master one read behind the store takes the store's card, then accepts."""
    older, newer = _signed_card("a"), _signed_card("c")
    view = _StoreView(held=older, store_holds=newer)
    master = _master(monkeypatch, view)
    command = _quick(newer)

    with pytest.raises(PlacementModelCardIdentityError, match="no longer matches"):
        master._require_ordered_place_instance_card(command)  # pyright: ignore[reportPrivateUsage]

    await master._reread_store_for_placement_card(command)  # pyright: ignore[reportPrivateUsage]

    assert view.reads == 1
    master._require_ordered_place_instance_card(command)  # pyright: ignore[reportPrivateUsage]


async def test_exact_placement_with_the_stores_newer_card_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact path reads the store on a differing card as the quick path does."""
    older, newer = _signed_card("a"), _signed_card("c")
    view = _StoreView(held=older, store_holds=newer)
    master = _master(monkeypatch, view)
    command = _exact(newer)

    await master._reread_store_for_placement_card(command)  # pyright: ignore[reportPrivateUsage]

    assert view.reads == 1
    master._require_ordered_create_instance_card(command)  # pyright: ignore[reportPrivateUsage]


async def test_matching_card_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ordinary launch never waits on the store in the master's command loop."""
    card = _signed_card("a")
    view = _StoreView(held=card, store_holds=card)
    master = _master(monkeypatch, view)

    await master._reread_store_for_placement_card(_quick(card))  # pyright: ignore[reportPrivateUsage]
    await master._reread_store_for_placement_card(_exact(card))  # pyright: ignore[reportPrivateUsage]

    assert view.reads == 0


async def test_card_the_store_does_not_hold_is_still_refused_and_read_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale launch stays refused, and repeats do not hold the command loop."""
    held, stale = _signed_card("c"), _signed_card("a")
    view = _StoreView(held=held, store_holds=held)
    master = _master(monkeypatch, view)
    command = _quick(stale)

    await master._reread_store_for_placement_card(command)  # pyright: ignore[reportPrivateUsage]
    await master._reread_store_for_placement_card(command)  # pyright: ignore[reportPrivateUsage]

    assert view.reads == 1
    with pytest.raises(PlacementModelCardIdentityError, match="no longer matches"):
        master._require_ordered_place_instance_card(command)  # pyright: ignore[reportPrivateUsage]


async def test_store_that_does_not_answer_is_given_up_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store read that hangs costs the command loop a bounded wait."""
    older, newer = _signed_card("a"), _signed_card("c")
    view = _StoreView(held=older, store_holds=newer)
    master = _master(monkeypatch, view)

    async def never_answers() -> None:
        await anyio.sleep_forever()

    object.__setattr__(master, "refresh_store_cards", never_answers)
    monkeypatch.setattr(master_main, "STORE_CARD_REREAD_SECONDS", 0.01)
    command = _quick(newer)

    with anyio.fail_after(5):
        await master._reread_store_for_placement_card(command)  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(PlacementModelCardIdentityError, match="no longer matches"):
        master._require_ordered_place_instance_card(command)  # pyright: ignore[reportPrivateUsage]


async def test_master_without_a_store_reader_checks_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A master built without the node's reader refuses a differing card at once."""
    older, newer = _signed_card("a"), _signed_card("c")
    view = _StoreView(held=older, store_holds=newer)
    master = _master(monkeypatch, view)
    object.__setattr__(master, "refresh_store_cards", None)
    command = _quick(newer)

    await master._reread_store_for_placement_card(command)  # pyright: ignore[reportPrivateUsage]

    assert view.reads == 0
    with pytest.raises(PlacementModelCardIdentityError, match="no longer matches"):
        master._require_ordered_place_instance_card(command)  # pyright: ignore[reportPrivateUsage]
