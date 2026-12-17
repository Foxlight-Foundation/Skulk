"""Helpers that keep a placement until its own machine returns."""

from datetime import timedelta
from uuid import UUID

from skulk.recovery.departures import (
    DEPARTED_PLACEMENT_LIMIT,
    add_departures,
    copy_key,
    departures_of,
    hosts_back,
    return_failure_event,
    running_copies,
    with_one_more_copy,
)
from skulk.recovery.tests.fixtures import KITE1, KITE2, NOW, sample_instance
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import DepartedPlacementsChanged
from skulk.shared.types.restart_recovery import DepartedPlacement
from skulk.shared.types.state import State

NODE_A, NODE_B = NodeId("node-a"), NodeId("node-b")


def _departed(instance_id: str, model: str = "org/model", **changes: object) -> DepartedPlacement:
    (entry,) = departures_of(
        [sample_instance(instance_id, model, ("node-a",))],
        install_ids={NODE_A: KITE1},
        surviving_copies={},
        now=NOW,
    )
    return entry.model_copy(update=changes)


def test_running_copies_counts_ordinary_instances_by_model_and_width() -> None:
    instances = {
        instance.instance_id: instance
        for instance in (
            sample_instance("one", "org/model", ("node-a",)),
            sample_instance("two", "org/model", ("node-b",)),
            sample_instance("wide", "org/model", ("node-a", "node-b")),
            sample_instance("steward", "org/model", ("node-a",), system_role="steward"),
        )
    }

    assert running_copies(instances) == {("org/model", 1): 2, ("org/model", 2): 1}


def test_a_departure_names_machines_by_the_instance_stamp_first() -> None:
    stamped = sample_instance("stamped", "org/model", ("node-a", "node-b")).model_copy(
        update={"host_install_ids": {NODE_A: KITE1}, "engine_order": ["mlx"], "required_engine": "mlx"}
    )

    (entry,) = departures_of(
        [stamped],
        install_ids={NODE_B: KITE2},
        surviving_copies={("org/model", 2): 3},
        now=NOW,
    )

    assert entry.instance_id == stamped.instance_id
    assert entry.intent.host_install_ids == (KITE1, KITE2)
    assert entry.intent.min_nodes == 2
    assert entry.engine_order == ("mlx",)
    assert entry.intent.required_engine == "mlx"
    assert entry.departed_at == NOW
    assert entry.other_copies == 3


def test_a_placement_with_an_unnamed_machine_or_a_system_role_is_left_out() -> None:
    wide = sample_instance("wide", "org/model", ("node-a", "node-b"))
    steward = sample_instance("steward", "org/steward", ("node-a",), system_role="steward")

    assert (
        departures_of(
            [wide, steward], install_ids={NODE_A: KITE1}, surviving_copies={}, now=NOW
        )
        == []
    )


def test_a_copy_that_departs_later_no_longer_counts_as_running() -> None:
    earlier = _departed("earlier", other_copies=1)
    unrelated = _departed("unrelated", "org/other", other_copies=1)
    later = _departed("later")

    combined = add_departures((earlier, unrelated), [later])

    assert [entry.instance_id for entry in combined] == ["earlier", "unrelated", "later"]
    assert [entry.other_copies for entry in combined] == [0, 1, 0]
    assert add_departures((earlier,), []) == (earlier,)


def test_the_oldest_entries_leave_first() -> None:
    entries = [_departed(f"entry-{index}", f"org/model-{index}") for index in range(40)]

    kept = add_departures(tuple(entries[:30]), entries[30:])

    assert len(kept) == DEPARTED_PLACEMENT_LIMIT
    assert kept[0].instance_id == "entry-8"
    assert kept[-1].instance_id == "entry-39"


def test_hosts_are_back_only_when_every_machine_is() -> None:
    wide = sample_instance("wide", "org/model", ("node-a", "node-b"))
    (entry,) = departures_of(
        [wide], install_ids={NODE_A: KITE1, NODE_B: KITE2}, surviving_copies={}, now=NOW
    )
    new_b = NodeId("node-b-restarted")

    assert hosts_back(entry.intent, {KITE1: NODE_A}) is None
    assert hosts_back(entry.intent, {KITE1: NODE_A, KITE2: new_b}) == {NODE_A, new_b}


def test_a_copy_placed_again_counts_for_the_other_entries_of_its_model() -> None:
    same, other = _departed("same"), _departed("other", "org/other")

    bumped = with_one_more_copy([same, other], copy_key(same.intent))

    assert [entry.other_copies for entry in bumped] == [1, 0]


def test_the_failure_names_the_model_and_the_reason() -> None:
    entry = _departed("gone")

    failure = return_failure_event(entry.intent, "it does not fit.", now=NOW).failure

    assert failure.error_code == "placement_failed"
    assert failure.model_id == entry.intent.model_id
    assert failure.instance_id != entry.instance_id
    assert failure.error_message == (
        "Could not bring back org/model when its machine returned: it does not fit."
    )


def test_the_waiting_list_survives_the_wire() -> None:
    entry = _departed(
        "wire",
        engine_order=("llama_server-vulkan",),
        departed_at=NOW + timedelta(seconds=1),
        other_copies=2,
    )
    event = DepartedPlacementsChanged(departed=(entry,))
    state = State(departed_placements=(entry,))

    assert DepartedPlacementsChanged.model_validate_json(event.model_dump_json(by_alias=True)) == event
    assert State.model_validate_json(state.model_dump_json(by_alias=True)).departed_placements == (entry,)
    assert isinstance(entry.intent.host_install_ids[0], UUID)
