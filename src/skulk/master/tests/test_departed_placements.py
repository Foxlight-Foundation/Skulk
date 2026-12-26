"""A model comes back when the one machine it ran on restarts."""

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest

import skulk.master.main as master_main
from skulk.master.main import Master
from skulk.master.placement import PlacementError, PlacementInfoPendingError
from skulk.recovery.departures import (
    DEPARTED_PLACEMENT_LIMIT,
    RETURN_INFO_WAIT_SECONDS,
    RETURN_SETTLE_SECONDS,
)
from skulk.recovery.record import DEPARTURE_GRACE
from skulk.recovery.tests.fixtures import KITE1, KITE2, sample_instance
from skulk.shared.apply import apply
from skulk.shared.models.model_cards import ModelCard, ModelTask
from skulk.shared.session_carryover import seed_state_for_new_session
from skulk.shared.types.commands import (
    CreateInstance,
    ForwarderCommand,
    ForwarderDownloadCommand,
    PlaceInstance,
)
from skulk.shared.types.common import ModelId, NodeId, SessionId
from skulk.shared.types.events import (
    DepartedPlacementsChanged,
    Event,
    GlobalForwarderEvent,
    IndexedEvent,
    InstanceCreated,
    InstanceFailureRecorded,
    LocalForwarderEvent,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeIdentity
from skulk.shared.types.state import State
from skulk.shared.types.state_sync import StateSyncMessage
from skulk.shared.types.worker.instances import Instance, InstanceId
from skulk.utils.channels import channel

LOCAL = NodeId("local-node")
OLD = NodeId("gpu-before-restart")
NEW = NodeId("gpu-after-restart")
THIRD = NodeId("third-node")
KITE3 = UUID("33333333-3333-4333-8333-333333333333")
START = datetime(2026, 12, 1, 4, 5, 38, tzinfo=timezone.utc)


def _card(model: str) -> ModelCard:
    return ModelCard(
        model_id=ModelId(model),
        storage_size=Memory.from_gb(4),
        n_layers=4,
        hidden_size=8,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )


class _Planner:
    """Stand-in for the placement path: records commands, places one instance each."""

    def __init__(self) -> None:
        self.commands: list[PlaceInstance] = []
        self.stamped: list[set[NodeId] | None] = []
        self.error: Exception | None = None

    def __call__(
        self,
        command: PlaceInstance,
        current: Mapping[InstanceId, Instance],
        *,
        stamped_exclusions: set[NodeId] | None = None,
    ) -> dict[InstanceId, Instance]:
        self.commands.append(command)
        self.stamped.append(stamped_exclusions)
        if self.error is not None:
            raise self.error
        placed = sample_instance(
            f"back-{len(self.commands)}", str(command.model_card.model_id), (str(NEW),)
        )
        return {**current, placed.instance_id: placed}


def _master(
    monkeypatch: pytest.MonkeyPatch,
    *instances: Instance,
    enabled: bool = True,
    restores_placements: bool = True,
    prior: State | None = None,
    catalog: set[str] | None = None,
) -> tuple[Master, _Planner]:
    """A master of a running cluster that holds ``instances``."""
    seed = seed_state_for_new_session(prior if prior is not None else State())
    master = Master(
        LOCAL,
        SessionId(master_node_id=LOCAL, election_clock=1),
        command_receiver=channel[ForwarderCommand]()[1],
        event_sender=channel[Event]()[0],
        local_event_receiver=channel[LocalForwarderEvent]()[1],
        global_event_sender=channel[GlobalForwarderEvent]()[0],
        state_sync_receiver=channel[StateSyncMessage]()[1],
        state_sync_sender=channel[StateSyncMessage]()[0],
        download_command_sender=channel[ForwarderDownloadCommand]()[0],
        initial_state=seed,
        restart_recovery_enabled=enabled,
        restart_recovery_restores_placements=restores_placements,
    )
    master.state = seed.model_copy(
        update={
            "instances": {
                **seed.instances,
                **{instance.instance_id: instance for instance in instances},
            }
        }
    )
    master._telemetry_view.node_identities[LOCAL] = NodeIdentity(node_install_id=KITE1)  # pyright: ignore[reportPrivateUsage]
    planner = _Planner()

    def ordered_card(model_id: ModelId) -> ModelCard | None:
        if catalog is not None and str(model_id) not in catalog:
            return None
        return _card(str(model_id))

    monkeypatch.setattr(master, "_ordered_placement_model_card", ordered_card)
    monkeypatch.setattr(master, "_place_for_steward_action", planner)
    return master, planner


def _identify(master: Master, node: NodeId, machine: UUID) -> None:
    master._telemetry_view.node_identities[node] = NodeIdentity(node_install_id=machine)  # pyright: ignore[reportPrivateUsage]


def _stamped(instance: Instance, machines: Mapping[NodeId, UUID]) -> Instance:
    return instance.model_copy(update={"host_install_ids": dict(machines)})


def _pass(
    master: Master,
    *,
    now: datetime = START,
    connected: set[NodeId],
    timed_out: set[NodeId] | None = None,
    dying: set[InstanceId] | None = None,
) -> list[Event]:
    """Run the pass, and apply what it ordered the way the event log would."""
    events = master._departed_placement_events(  # pyright: ignore[reportPrivateUsage]
        now,
        connected_node_ids=connected,
        timed_out_node_ids=timed_out or set(),
        dying_instance_ids=dying or set(),
    )
    for event in events:
        master.state = apply(
            master.state,
            IndexedEvent(event=event, idx=master.state.last_event_applied_idx + 1),
        )
    return events


def _tear_down(master: Master, *instance_ids: InstanceId) -> None:
    """Apply the dead-node cleanup's removal of the instances."""
    master.state = master.state.model_copy(
        update={
            "instances": {
                instance_id: instance
                for instance_id, instance in master.state.instances.items()
                if instance_id not in instance_ids
            }
        }
    )


def _video_model() -> Instance:
    """One ordinary model on the machine that is about to restart."""
    return _stamped(sample_instance("video", "org/video", (str(OLD),)), {OLD: KITE2})


def test_a_model_is_placed_again_when_its_machine_returns_under_a_new_node_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watched case: the machine restarts, and is back before the teardown."""
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _identify(master, NEW, KITE2)

    # The pass that tears the instance down keeps it, and places nothing yet.
    noted = _pass(master, connected={LOCAL, NEW}, dying={video.instance_id})

    assert [type(event) for event in noted] == [DepartedPlacementsChanged]
    (entry,) = master.state.departed_placements
    assert entry.instance_id == video.instance_id
    assert entry.intent.host_install_ids == (KITE2,)
    assert entry.departed_at == START
    assert planner.commands == []

    # Once the teardown is applied, the model goes back on its machine.
    _tear_down(master, video.instance_id)
    back = _pass(master, now=START + timedelta(seconds=10), connected={LOCAL, NEW})

    assert [type(event) for event in back] == [
        InstanceCreated,
        DepartedPlacementsChanged,
    ]
    assert master.state.departed_placements == ()
    (command,) = planner.commands
    assert str(command.model_card.model_id) == "org/video"
    # Only the machine it ran on is searched, and that is not recorded as an
    # exclusion anyone made.
    assert command.excluded_nodes == [LOCAL]
    assert planner.stamped == [set()]

    # It is placed once.
    assert _pass(master, now=START + timedelta(seconds=20), connected={LOCAL, NEW}) == []
    assert len(planner.commands) == 1


def test_the_master_need_not_have_seen_the_old_node_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A master that started after the node last announced itself still knows
    the machine, from the instance."""
    video = _video_model()
    master, _ = _master(monkeypatch, video)
    assert OLD not in master._telemetry_view.node_identities  # pyright: ignore[reportPrivateUsage]

    _pass(master, connected={LOCAL}, dying={video.instance_id})

    assert master.state.departed_placements[0].intent.host_install_ids == (KITE2,)


def test_an_unstamped_instance_uses_the_identity_the_master_has_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = sample_instance("video", "org/video", (str(OLD),))
    master, _ = _master(monkeypatch, legacy)
    _identify(master, OLD, KITE2)

    _pass(master, connected={LOCAL}, dying={legacy.instance_id})

    assert master.state.departed_placements[0].intent.host_install_ids == (KITE2,)


def test_a_machine_that_was_never_identified_is_not_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = sample_instance("video", "org/video", (str(OLD),))
    master, planner = _master(monkeypatch, legacy)

    assert _pass(master, connected={LOCAL}, dying={legacy.instance_id}) == []
    assert master.state.departed_placements == ()
    assert planner.commands == []


def test_the_steward_is_left_to_its_own_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    steward = _stamped(
        sample_instance("steward", "org/steward", (str(OLD),), system_role="steward"),
        {OLD: KITE2},
    )
    master, _ = _master(monkeypatch, steward)

    assert _pass(master, connected={LOCAL}, dying={steward.instance_id}) == []


def test_a_machine_that_stays_away_is_given_up_on(monkeypatch: pytest.MonkeyPatch) -> None:
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)

    waiting = _pass(
        master, now=START + DEPARTURE_GRACE - timedelta(seconds=1), connected={LOCAL}
    )
    assert waiting == []
    assert len(master.state.departed_placements) == 1

    given_up = _pass(master, now=START + DEPARTURE_GRACE, connected={LOCAL})
    assert given_up == [
        DepartedPlacementsChanged(event_id=given_up[0].event_id, departed=())
    ]
    assert planner.commands == []


def test_a_node_being_timed_out_does_not_count_as_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead node stays in the topology, with its identity, until its timeout
    is applied. The model must not be placed on it."""
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _identify(master, OLD, KITE2)
    _pass(master, connected={LOCAL, OLD}, timed_out={OLD}, dying={video.instance_id})
    _tear_down(master, video.instance_id)

    assert _pass(master, connected={LOCAL, OLD}, timed_out={OLD}) == []
    assert planner.commands == []


def test_another_node_being_timed_out_is_not_searched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node timing out in the pass that brings the model back is still in
    the topology; the search must leave it out like every other node."""
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)

    _pass(
        master,
        now=START + timedelta(minutes=2),
        connected={LOCAL, NEW, THIRD},
        timed_out={THIRD},
    )

    (command,) = planner.commands
    assert command.excluded_nodes == sorted([LOCAL, THIRD])


def test_a_model_someone_placed_again_is_not_placed_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    by_hand = sample_instance("by-hand", "org/video", (str(LOCAL),))
    master.state = master.state.model_copy(
        update={"instances": {by_hand.instance_id: by_hand}}
    )
    _identify(master, NEW, KITE2)

    events = _pass(master, now=START + timedelta(minutes=2), connected={LOCAL, NEW})

    assert [type(event) for event in events] == [DepartedPlacementsChanged]
    assert master.state.departed_placements == ()
    assert planner.commands == []


def test_a_model_placed_by_hand_and_stopped_again_stays_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entry is retired when the copy appears, while the machine is still
    away, so stopping that copy later does not bring the model back."""
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    by_hand = sample_instance("by-hand", "org/video", (str(LOCAL),))
    master.state = master.state.model_copy(
        update={"instances": {by_hand.instance_id: by_hand}}
    )

    retired = _pass(master, now=START + timedelta(minutes=1), connected={LOCAL})

    assert [type(event) for event in retired] == [DepartedPlacementsChanged]
    assert master.state.departed_placements == ()
    _tear_down(master, by_hand.instance_id)
    _identify(master, NEW, KITE2)
    assert _pass(master, now=START + timedelta(minutes=2), connected={LOCAL, NEW}) == []
    assert planner.commands == []


def test_a_machine_first_seen_back_after_the_wait_is_too_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)

    events = _pass(master, now=START + DEPARTURE_GRACE, connected={LOCAL, NEW})

    assert [type(event) for event in events] == [DepartedPlacementsChanged]
    assert master.state.departed_placements == ()
    assert planner.commands == []


def test_a_machine_seen_back_in_time_keeps_its_settling_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)
    planner.error = PlacementError("not enough memory on the node")
    back = START + DEPARTURE_GRACE - timedelta(seconds=10)
    assert _pass(master, now=back, connected={LOCAL, NEW}) == []

    planner.error = None
    events = _pass(master, now=back + timedelta(seconds=20), connected={LOCAL, NEW})

    assert InstanceCreated in [type(event) for event in events]


def test_one_copy_placed_by_hand_stands_in_for_one_lost_copy_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _stamped(sample_instance("first", "org/video", (str(OLD),)), {OLD: KITE2})
    second = _stamped(sample_instance("second", "org/video", (str(OLD),)), {OLD: KITE2})
    master, planner = _master(monkeypatch, first, second)
    _pass(master, connected={LOCAL}, dying={first.instance_id, second.instance_id})
    _tear_down(master, first.instance_id, second.instance_id)
    by_hand = sample_instance("by-hand", "org/video", (str(LOCAL),))
    master.state = master.state.model_copy(
        update={"instances": {by_hand.instance_id: by_hand}}
    )
    _identify(master, NEW, KITE2)

    events = _pass(master, now=START + timedelta(minutes=2), connected={LOCAL, NEW})

    assert [type(event) for event in events] == [
        InstanceCreated,
        DepartedPlacementsChanged,
    ]
    assert len(planner.commands) == 1
    assert master.state.departed_placements == ()


def test_a_second_copy_that_kept_running_does_not_stand_in_for_the_lost_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video_model()
    elsewhere = sample_instance("elsewhere", "org/video", (str(LOCAL),))
    master, planner = _master(monkeypatch, video, elsewhere)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    assert master.state.departed_placements[0].other_copies == 1
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)

    events = _pass(master, now=START + timedelta(minutes=2), connected={LOCAL, NEW})

    assert InstanceCreated in [type(event) for event in events]
    assert len(planner.commands) == 1


def test_two_copies_lost_together_both_come_back(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _stamped(sample_instance("first", "org/video", (str(OLD),)), {OLD: KITE2})
    second = _stamped(sample_instance("second", "org/video", (str(OLD),)), {OLD: KITE2})
    master, planner = _master(monkeypatch, first, second)
    _pass(master, connected={LOCAL}, dying={first.instance_id, second.instance_id})
    _tear_down(master, first.instance_id, second.instance_id)
    _identify(master, NEW, KITE2)

    events = _pass(master, now=START + timedelta(minutes=2), connected={LOCAL, NEW})

    assert [type(event) for event in events] == [
        InstanceCreated,
        InstanceCreated,
        DepartedPlacementsChanged,
    ]
    assert len(planner.commands) == 2
    assert master.state.departed_placements == ()


def test_a_placement_that_does_not_fit_is_retried_briefly_then_reported_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)
    planner.error = PlacementError("not enough memory on the node")
    back = START + timedelta(minutes=2)

    assert _pass(master, now=back, connected={LOCAL, NEW}) == []
    assert (
        _pass(
            master,
            now=back + timedelta(seconds=RETURN_SETTLE_SECONDS - 1),
            connected={LOCAL, NEW},
        )
        == []
    )
    events = _pass(
        master,
        now=back + timedelta(seconds=RETURN_SETTLE_SECONDS),
        connected={LOCAL, NEW},
    )

    assert [type(event) for event in events] == [
        InstanceFailureRecorded,
        DepartedPlacementsChanged,
    ]
    failure = events[0]
    assert isinstance(failure, InstanceFailureRecorded)
    assert failure.failure.error_code == "placement_failed"
    assert failure.failure.error_message == (
        "Could not bring back org/video when its machine returned: "
        "not enough memory on the node"
    )
    assert master.state.departed_placements == ()
    attempts = len(planner.commands)
    assert _pass(master, now=back + timedelta(minutes=5), connected={LOCAL, NEW}) == []
    assert len(planner.commands) == attempts


def test_missing_node_information_is_waited_for_then_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)
    planner.error = PlacementInfoPendingError("node memory has not been reported yet")
    back = START + timedelta(minutes=2)

    assert _pass(master, now=back, connected={LOCAL, NEW}) == []
    assert (
        _pass(
            master,
            now=back + timedelta(seconds=RETURN_SETTLE_SECONDS + 5),
            connected={LOCAL, NEW},
        )
        == []
    )
    # Once the information is there, the model is placed.
    planner.error = None
    events = _pass(
        master,
        now=back + timedelta(seconds=RETURN_INFO_WAIT_SECONDS - 1),
        connected={LOCAL, NEW},
    )
    assert InstanceCreated in [type(event) for event in events]


def test_node_information_that_never_arrives_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)
    planner.error = PlacementInfoPendingError("node memory has not been reported yet")
    back = START + timedelta(minutes=2)
    _pass(master, now=back, connected={LOCAL, NEW})

    events = _pass(
        master,
        now=back + timedelta(seconds=RETURN_INFO_WAIT_SECONDS),
        connected={LOCAL, NEW},
    )

    assert isinstance(events[0], InstanceFailureRecorded)
    assert "node information did not arrive in time" in events[0].failure.error_message
    assert master.state.departed_placements == ()


def test_a_model_no_longer_in_the_catalog_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video_model()
    master, planner = _master(monkeypatch, video, catalog=set())
    _pass(master, connected={LOCAL}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)

    events = _pass(master, now=START + timedelta(minutes=2), connected={LOCAL, NEW})

    assert isinstance(events[0], InstanceFailureRecorded)
    assert events[0].failure.error_message == (
        "Could not bring back org/video when its machine returned: "
        "it is no longer in the model catalog."
    )
    assert planner.commands == []


def test_a_placement_across_machines_waits_for_all_of_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wide = _stamped(
        sample_instance("wide", "org/wide", (str(LOCAL), str(OLD))),
        {LOCAL: KITE1, OLD: KITE2},
    )
    master, planner = _master(monkeypatch, wide)
    _identify(master, THIRD, KITE3)
    _pass(master, connected={LOCAL, THIRD}, dying={wide.instance_id})
    _tear_down(master, wide.instance_id)

    assert _pass(master, now=START + timedelta(minutes=1), connected={LOCAL, THIRD}) == []
    _identify(master, NEW, KITE2)
    events = _pass(
        master, now=START + timedelta(minutes=2), connected={LOCAL, THIRD, NEW}
    )

    assert InstanceCreated in [type(event) for event in events]
    (command,) = planner.commands
    assert command.min_nodes == 2
    assert command.excluded_nodes == [THIRD]


def test_what_was_asked_for_is_asked_for_again(monkeypatch: pytest.MonkeyPatch) -> None:
    absent = UUID("44444444-4444-4444-8444-444444444444")
    video = _stamped(
        sample_instance(
            "video", "org/video", (str(OLD),), requested_context_tokens=32768
        ),
        {OLD: KITE2},
    ).model_copy(
        update={
            "engine_order": ["tensorfold-cuda"],
            "excluded_install_ids": [KITE3, absent],
        }
    )
    assignments = video.shard_assignments
    required = {
        runner: shard.model_copy(update={"require_sovereign_copy": True})
        for runner, shard in assignments.runner_to_shard.items()
    }
    video = video.model_copy(
        update={"shard_assignments": assignments.model_copy(update={"runner_to_shard": required})}
    )
    master, planner = _master(monkeypatch, video)
    _identify(master, THIRD, KITE3)
    _pass(master, connected={LOCAL, THIRD}, dying={video.instance_id})
    _tear_down(master, video.instance_id)
    _identify(master, NEW, KITE2)

    _pass(master, now=START + timedelta(minutes=2), connected={LOCAL, THIRD, NEW})

    (command,) = planner.commands
    assert command.requested_context_tokens == 32768
    assert command.require_sovereign_copy
    assert command.engine_order == ["tensorfold-cuda"]
    assert command.excluded_install_ids == sorted([KITE3, absent])
    assert command.excluded_nodes == sorted([LOCAL, THIRD])
    # Only the exclusion a person made is recorded on the new instance.
    assert planner.stamped == [{THIRD}]


def test_a_promoted_master_brings_the_model_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """The waiting list is replicated, so failover does not lose it."""
    video = _video_model()
    first, _ = _master(monkeypatch, video)
    _pass(first, connected={LOCAL}, dying={video.instance_id})
    _tear_down(first, video.instance_id)

    second, planner = _master(monkeypatch, prior=first.state)
    assert len(second.state.departed_placements) == 1
    _identify(second, NEW, KITE2)
    events = _pass(second, now=START + timedelta(minutes=2), connected={LOCAL, NEW})

    assert [type(event) for event in events] == [
        InstanceCreated,
        DepartedPlacementsChanged,
    ]
    assert len(planner.commands) == 1


def test_a_teardown_seen_twice_is_kept_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The instance stays in State until its removal is applied."""
    video = _video_model()
    master, _ = _master(monkeypatch, video)

    _pass(master, connected={LOCAL}, dying={video.instance_id})
    again = _pass(
        master,
        now=START + timedelta(seconds=10),
        connected={LOCAL},
        dying={video.instance_id},
    )

    assert again == []
    assert len(master.state.departed_placements) == 1
    assert master.state.departed_placements[0].departed_at == START


def test_the_waiting_list_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    instances = [
        _stamped(sample_instance(f"copy-{index}", f"org/model-{index}", (str(OLD),)), {OLD: KITE2})
        for index in range(DEPARTED_PLACEMENT_LIMIT + 3)
    ]
    master, _ = _master(monkeypatch, *instances)

    _pass(
        master,
        connected={LOCAL},
        dying={instance.instance_id for instance in instances},
    )

    kept = master.state.departed_placements
    assert len(kept) == DEPARTED_PLACEMENT_LIMIT
    assert kept[-1].instance_id == instances[-1].instance_id


def test_turned_off_it_keeps_and_places_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    video = _video_model()
    for master, planner in (
        _master(monkeypatch, video, enabled=False),
        _master(monkeypatch, video, restores_placements=False),
    ):
        assert _pass(master, connected={LOCAL}, dying={video.instance_id}) == []
        assert master.state.departed_placements == ()
        assert planner.commands == []


def test_turned_off_a_carried_list_is_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    video = _video_model()
    first, _ = _master(monkeypatch, video)
    _pass(first, connected={LOCAL}, dying={video.instance_id})
    _tear_down(first, video.instance_id)

    second, planner = _master(monkeypatch, prior=first.state, restores_placements=False)
    _identify(second, NEW, KITE2)
    events = _pass(second, connected={LOCAL, NEW})

    assert events == [DepartedPlacementsChanged(event_id=events[0].event_id, departed=())]
    assert planner.commands == []
    assert _pass(second, connected={LOCAL, NEW}) == []


def test_a_cold_start_restore_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """While restart recovery is restoring, it alone decides what comes back."""
    video = _video_model()
    master, planner = _master(monkeypatch, video)
    master.state = master.state.model_copy(update={"restart_recovery_pending": True})

    assert _pass(master, connected={LOCAL}, dying={video.instance_id}) == []
    assert master.state.departed_placements == ()
    assert planner.commands == []


def test_an_exact_placement_is_stamped_with_its_machines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller builds an exact instance; the master says which machines."""
    master, _ = _master(monkeypatch)
    _identify(master, NEW, KITE2)
    requested = sample_instance("exact", "org/video", (str(NEW), str(THIRD))).model_copy(
        update={"host_install_ids": {NEW: KITE3}}
    )
    command = CreateInstance(instance=requested)
    monkeypatch.setattr(master, "_require_ordered_create_instance_card", lambda command: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(
        master_main,
        "add_instance_to_placements",
        lambda command, *args, **kwargs: {command.instance.instance_id: command.instance},  # pyright: ignore[reportUnknownLambdaType, reportUnknownMemberType, reportUnknownArgumentType]
    )

    placement = master._create_requested_instance(command)  # pyright: ignore[reportPrivateUsage]

    # The master's own view decides, and a machine it cannot name is left out.
    assert placement[requested.instance_id].host_install_ids == {NEW: KITE2}
