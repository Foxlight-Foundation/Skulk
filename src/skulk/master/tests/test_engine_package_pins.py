"""Master ordering, failover/restart reconciliation, and placement enforcement for engine pins."""

import anyio
import pytest

from skulk.master.main import Master
from skulk.master.placement import PlacementError, place_instance
from skulk.master.tests.conftest import create_node_memory, create_node_network
from skulk.master.tests.test_placement import place_instance_command
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    PlacementCardConfig,
)
from skulk.shared.session_carryover import seed_state_for_new_session
from skulk.shared.topology import Topology
from skulk.shared.types.commands import (
    ChangeEnginePackage,
    ForwarderCommand,
    ForwarderDownloadCommand,
    SetEnginePackagePin,
    StartEnginePackageOperation,
)
from skulk.shared.types.common import CommandId, ModelId, NodeId, SessionId
from skulk.shared.types.engine_packages import (
    EnginePackageOperation,
    NodeEnginePackage,
)
from skulk.shared.types.engine_pins import (
    EnginePackagePin,
    EnginePackagePinMap,
    active_pinned_build,
    engine_package_pin,
)
from skulk.shared.types.events import (
    EnginePackageChangeCompleted,
    EnginePackageOperationCompleted,
    EnginePackageOperationRequested,
    EnginePackagePinRefused,
    EnginePackagePinSet,
    Event,
    GlobalForwarderEvent,
    IndexedEvent,
    LocalForwarderEvent,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state import State
from skulk.shared.types.state_sync import StateSyncMessage
from skulk.utils.channels import Receiver, channel

NODE = NodeId("node-a")
OWNER = NodeId("node-api")
ENGINE = "foxlight.tensorfold"
LANE = "rocm"
TAG = "tensorfold-rocm"
BUILD_1 = "1" * 64
BUILD_2 = "2" * 64


def _master(
    *,
    initial_state: State | None = None,
    initial_engine_package_pins: EnginePackagePinMap | None = None,
    with_live_node: bool = True,
) -> tuple[Master, Receiver[GlobalForwarderEvent]]:
    global_send, global_recv = channel[GlobalForwarderEvent]()
    master = Master(
        NodeId("master-node"),
        SessionId(master_node_id=NodeId("master-node"), election_clock=1),
        command_receiver=channel[ForwarderCommand]()[1],
        event_sender=channel[Event]()[0],
        local_event_receiver=channel[LocalForwarderEvent]()[1],
        global_event_sender=global_send,
        state_sync_receiver=channel[StateSyncMessage]()[1],
        state_sync_sender=channel[StateSyncMessage]()[0],
        download_command_sender=channel[ForwarderDownloadCommand]()[0],
        initial_state=initial_state,
        initial_engine_package_pins=initial_engine_package_pins,
    )
    if with_live_node:
        topology = Topology()
        topology.add_node(NODE)
        master.state = master.state.model_copy(update={"topology": topology})
    return master, global_recv


async def _index_seed(
    master: Master, global_recv: Receiver[GlobalForwarderEvent]
) -> None:
    async def consume() -> None:
        with global_recv as events:
            async for _ in events:
                return

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            tg.start_soon(consume)
            await master._index_seed_event()  # pyright: ignore[reportPrivateUsage]


def _card() -> ModelCard:
    return ModelCard(
        model_id=ModelId("test/text"),
        source_revision="a" * 40,
        storage_size=Memory.from_bytes(1024),
        n_layers=1,
        hidden_size=32,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        placement=PlacementCardConfig(compatible_backends=frozenset({TAG})),
    )


def test_optimistic_concurrency_and_explicit_unpin_tombstone() -> None:
    master, _ = _master()

    # Wrong initial expected_revision != 0 is refused without mutating pins.
    bad_init = master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=BUILD_1,
            expected_revision=1,
        )
    )
    assert isinstance(bad_init, EnginePackagePinRefused)
    assert bad_init.code == "pin_revision_conflict"
    assert bad_init.current_revision == 0

    # Revision 0 -> 1 sets pin BUILD_1.
    set_1 = master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=BUILD_1,
            expected_revision=0,
        )
    )
    assert isinstance(set_1, EnginePackagePinSet)
    assert set_1.pin.revision == 1
    assert set_1.pin.pinned_build == BUILD_1

    # Exact idempotent retry of the same target state returns rev 1 without inflating revision.
    retry_1 = master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=BUILD_1,
            expected_revision=0,
        )
    )
    assert isinstance(retry_1, EnginePackagePinSet)
    assert retry_1.pin.revision == 1

    # Stale expected_revision=0 attempting to change to BUILD_2 is refused!
    stale_set = master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=BUILD_2,
            expected_revision=0,
        )
    )
    assert isinstance(stale_set, EnginePackagePinRefused)
    assert stale_set.code == "pin_revision_conflict"
    assert stale_set.current_revision == 1
    assert stale_set.current_pinned_build == BUILD_1

    # Unpinning at expected_revision=1 writes an explicit tombstone (revision=2, pinned_build=None)!
    unpinned = master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=None,
            expected_revision=1,
        )
    )
    assert isinstance(unpinned, EnginePackagePinSet)
    assert unpinned.pin.revision == 2
    assert unpinned.pin.pinned_build is None

    # Re-pinning after tombstone requires expected_revision=2 (revision=0 is refused!).
    stale_after_unpin = master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=BUILD_2,
            expected_revision=0,
        )
    )
    assert isinstance(stale_after_unpin, EnginePackagePinRefused)
    assert stale_after_unpin.current_revision == 2


async def test_startup_and_failover_reconciliation_never_resurrects_cleared_pin() -> (
    None
):
    old_pin = EnginePackagePin(
        node_id=NODE,
        engine_id=ENGINE,
        lane=LANE,
        revision=1,
        pinned_build=BUILD_1,
    )
    tombstone = EnginePackagePin(
        node_id=NODE,
        engine_id=ENGINE,
        lane=LANE,
        revision=2,
        pinned_build=None,
    )

    # Case 1: Failover state has rev 2 tombstone while local disk still had rev 1 pin.
    carried = seed_state_for_new_session(
        State(engine_package_pins={NODE: {tombstone.slot: tombstone}})
    )
    master_1, recv_1 = _master(
        initial_state=carried,
        initial_engine_package_pins={NODE: {old_pin.slot: old_pin}},
        with_live_node=False,
    )
    await _index_seed(master_1, recv_1)
    assert (
        engine_package_pin(master_1.state.engine_package_pins, NODE, ENGINE, LANE)
        == tombstone
    )
    assert (
        active_pinned_build(master_1.state.engine_package_pins, NODE, ENGINE, LANE)
        is None
    )

    # Case 2: Saved disk file has rev 2 tombstone while carried view had rev 1 pin.
    older_carried = seed_state_for_new_session(
        State(engine_package_pins={NODE: {old_pin.slot: old_pin}})
    )
    master_2, recv_2 = _master(
        initial_state=older_carried,
        initial_engine_package_pins={NODE: {tombstone.slot: tombstone}},
        with_live_node=False,
    )
    await _index_seed(master_2, recv_2)
    assert (
        engine_package_pin(master_2.state.engine_package_pins, NODE, ENGINE, LANE)
        == tombstone
    )


def test_guarded_action_and_operation_pin_updates_in_master() -> None:
    master, _ = _master()
    master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=BUILD_1,
            expected_revision=0,
        )
    )

    # 1) Unguarded activate to BUILD_2 while pinned to BUILD_1 is refused with pin_conflict.
    refused = master._order_engine_package_change(  # pyright: ignore[reportPrivateUsage]
        ChangeEnginePackage(
            target_node=NODE,
            owner_node=OWNER,
            engine_id=ENGINE,
            lane=LANE,
            action="activate",
            build=BUILD_2,
        )
    )
    assert isinstance(refused, EnginePackageChangeCompleted)
    assert not refused.success and refused.code == "pin_conflict"

    # 2) Staging BUILD_2 while pinned to BUILD_1 is allowed (UP4)!
    stage_req = master._order_engine_package_operation(  # pyright: ignore[reportPrivateUsage]
        StartEnginePackageOperation(
            operation_id="op-stage-2",
            target_node=NODE,
            owner_node=OWNER,
            kind="stage",
            engine_id=ENGINE,
            lane=LANE,
            target_build=BUILD_2,
        )
    )
    assert isinstance(stage_req, EnginePackageOperationRequested)

    # 3) Guarded update to BUILD_2 with pin_action='pin_target' and wrong revision fails fast.
    bad_rev = master._order_engine_package_operation(  # pyright: ignore[reportPrivateUsage]
        StartEnginePackageOperation(
            operation_id="op-upd-stale",
            target_node=NODE,
            owner_node=OWNER,
            kind="update",
            engine_id=ENGINE,
            lane=LANE,
            target_build=BUILD_2,
            pin_action="pin_target",
            expected_pin_revision=0,
        )
    )
    assert isinstance(bad_rev, EnginePackageOperationCompleted)
    assert bad_rev.operation.error_code == "pin_revision_conflict"

    # 4) Guarded activate to BUILD_2 with pin_action='pin_target', expected_pin_revision=1:
    #    - reserves pin mutation while worker runs
    #    - if worker FAILS, releases reservation and leaves pin at BUILD_1 (rev 1)
    cmd_fail = StartEnginePackageOperation(
        command_id=CommandId("cmd-fail"),
        operation_id="op-act-fail",
        target_node=NODE,
        owner_node=OWNER,
        kind="activate",
        engine_id=ENGINE,
        lane=LANE,
        target_build=BUILD_2,
        pin_action="pin_target",
        expected_pin_revision=1,
    )
    req_fail = master._order_engine_package_operation(cmd_fail)  # pyright: ignore[reportPrivateUsage]
    assert isinstance(req_fail, EnginePackageOperationRequested)

    # Concurrent SetEnginePackagePin while in flight is refused with pin_operation_in_progress.
    concurrent = master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=None,
            expected_revision=1,
        )
    )
    assert (
        isinstance(concurrent, EnginePackagePinRefused)
        and concurrent.code == "pin_operation_in_progress"
    )

    master._apply_indexed_event(  # pyright: ignore[reportPrivateUsage]
        IndexedEvent(
            idx=0,
            event=EnginePackageOperationCompleted(
                request_id=cmd_fail.command_id,
                target_node=NODE,
                owner_node=OWNER,
                operation=EnginePackageOperation(
                    operation_id="op-act-fail",
                    node_id=str(NODE),
                    engine_id=ENGINE,
                    lane=LANE,
                    kind="activate",
                    target_build=BUILD_2,
                    phase="failed",
                    error_code="generation_missing",
                ),
                pin_action="pin_target",
                expected_pin_revision=1,
            ),
        )
    )
    assert (
        active_pinned_build(master._engine_package_pins, NODE, ENGINE, LANE)  # pyright: ignore[reportPrivateUsage]
        == BUILD_1
    )
    assert master._pending_pin_events == []  # pyright: ignore[reportPrivateUsage]

    # 5) Now worker SUCCEEDS -> pin atomically advances to BUILD_2 at revision 2!
    cmd_ok = StartEnginePackageOperation(
        command_id=CommandId("cmd-ok"),
        operation_id="op-act-ok",
        target_node=NODE,
        owner_node=OWNER,
        kind="activate",
        engine_id=ENGINE,
        lane=LANE,
        target_build=BUILD_2,
        pin_action="pin_target",
        expected_pin_revision=1,
    )
    req_ok = master._order_engine_package_operation(cmd_ok)  # pyright: ignore[reportPrivateUsage]
    assert isinstance(req_ok, EnginePackageOperationRequested)
    master._apply_indexed_event(  # pyright: ignore[reportPrivateUsage]
        IndexedEvent(
            idx=1,
            event=EnginePackageOperationCompleted(
                request_id=cmd_ok.command_id,
                target_node=NODE,
                owner_node=OWNER,
                operation=EnginePackageOperation(
                    operation_id="op-act-ok",
                    node_id=str(NODE),
                    engine_id=ENGINE,
                    lane=LANE,
                    kind="activate",
                    target_build=BUILD_2,
                    committed_active_build=BUILD_2,
                    phase="completed",
                ),
                resources=NodeResources(),
                pin_action="pin_target",
                expected_pin_revision=1,
            ),
        )
    )
    committed_pin = engine_package_pin(
        master._engine_package_pins,  # pyright: ignore[reportPrivateUsage]
        NODE,
        ENGINE,
        LANE,
    )
    assert committed_pin is not None
    assert committed_pin.revision == 2
    assert committed_pin.pinned_build == BUILD_2
    assert len(master._pending_pin_events) == 1  # pyright: ignore[reportPrivateUsage]


def test_placement_resolves_to_pinned_build_and_never_unpinned_newer_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Placement stamps pinned build P on both installed and first-use on-demand lanes."""
    topology = Topology()
    topology.add_node(NODE)
    memory = {NODE: create_node_memory(Memory.from_gb(16).in_bytes)}
    network = {NODE: create_node_network()}
    pin_b1 = EnginePackagePin(
        node_id=NODE,
        engine_id=ENGINE,
        lane=LANE,
        revision=1,
        pinned_build=BUILD_1,
    )
    pins = {NODE: {pin_b1.slot: pin_b1}}

    # 1) Node has BUILD_2 active and BUILD_1 installed on disk: pinned placement stamps BUILD_1!
    pkg_held = NodeEnginePackage(
        engine_id=ENGINE,
        lane=LANE,
        backend_tag=TAG,
        status="active",
        build=BUILD_2,
        installed_builds=(BUILD_1, BUILD_2),
    )
    held_resources = NodeResources(
        backends=frozenset({TAG}),
        engine_builds={TAG: BUILD_2},
        engine_packages=(pkg_held,),
    )
    with pytest.raises(PlacementError):
        place_instance(
            place_instance_command(_card()),
            topology,
            {},
            memory,
            network,
            node_resources={NODE: held_resources},
            engine_package_pins=pins,
        )
    # Only the worker holding the generation can supply complete pin metadata.
    held_resources = held_resources.model_copy(
        update={
            "engine_builds": {TAG: BUILD_1},
            "engine_packages": (
                pkg_held.model_copy(
                    update={
                        "build": BUILD_1,
                        "pinned_build": BUILD_1,
                        "pin_revision": 1,
                    }
                ),
            ),
        }
    )
    placed_held = place_instance(
        place_instance_command(_card()),
        topology,
        {},
        memory,
        network,
        node_resources={NODE: held_resources},
        engine_package_pins=pins,
    )
    shard_held = next(
        iter(
            next(iter(placed_held.values())).shard_assignments.runner_to_shard.values()
        )
    )
    assert shard_held.resolved_backend == TAG
    assert shard_held.resolved_engine_build == BUILD_1

    # 2) Node offers BUILD_2 on-demand, pinned to BUILD_1 (which is staged on disk or in index):
    #    placement stamps BUILD_1, never BUILD_2!
    pkg_staged = NodeEnginePackage(
        engine_id=ENGINE,
        lane=LANE,
        backend_tag=TAG,
        status="staged",
        installed_builds=(BUILD_1,),
        overhead_bytes=1024**3,
    )
    ondemand_resources = NodeResources(
        backends=frozenset({TAG}),
        on_demand_backends=frozenset({TAG}),
        installable_engine_builds={TAG: BUILD_2},
        engine_packages=(pkg_staged,),
    )
    with pytest.raises(PlacementError):
        place_instance(
            place_instance_command(_card()),
            topology,
            {},
            memory,
            network,
            node_resources={NODE: ondemand_resources},
            engine_package_pins=pins,
        )
    ondemand_resources = ondemand_resources.model_copy(
        update={
            "installable_engine_builds": {TAG: BUILD_1},
            "engine_packages": (
                pkg_staged.model_copy(
                    update={
                        "status": "offered",
                        "build": BUILD_1,
                        "pinned_build": BUILD_1,
                        "pin_revision": 1,
                    }
                ),
            ),
        }
    )
    placed_ondemand = place_instance(
        place_instance_command(_card()),
        topology,
        {},
        memory,
        network,
        node_resources={NODE: ondemand_resources},
        engine_package_pins=pins,
    )
    shard_ondemand = next(
        iter(
            next(
                iter(placed_ondemand.values())
            ).shard_assignments.runner_to_shard.values()
        )
    )
    assert shard_ondemand.resolved_engine_build == BUILD_1

    # 3) Node pinned to unavailable build (not on disk, not in index): refuses rather than using BUILD_2!
    def _none_published(_digest: str) -> None:
        return None

    monkeypatch.setattr(
        "skulk.engines.on_demand.published_engine_package", _none_published
    )
    unavailable_resources = NodeResources(
        backends=frozenset({TAG}),
        engine_builds={TAG: BUILD_2},
        engine_packages=(
            NodeEnginePackage(
                engine_id=ENGINE,
                lane=LANE,
                backend_tag=TAG,
                status="active",
                build=BUILD_2,
                installed_builds=(BUILD_2,),
            ),
        ),
    )
    with pytest.raises(PlacementError):
        place_instance(
            place_instance_command(_card()),
            topology,
            {},
            memory,
            network,
            node_resources={NODE: unavailable_resources},
            engine_package_pins=pins,
        )


def test_late_completion_cannot_claim_expired_or_replaced_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject stale ownership and apply a successful pin transaction only once."""
    import time

    master, _ = _master()
    clock = 1_800_000_000.0
    monkeypatch.setattr(time, "time", lambda: clock)

    def request(n: str) -> EnginePackageOperationRequested:
        ordered = master._order_engine_package_operation(  # pyright: ignore[reportPrivateUsage]
            StartEnginePackageOperation(
                command_id=CommandId(n),
                operation_id=n,
                target_node=NODE,
                owner_node=OWNER,
                kind="activate",
                engine_id=ENGINE,
                lane=LANE,
                target_build=BUILD_2,
                pin_action="pin_target",
                expected_pin_revision=0,
            )
        )
        assert isinstance(ordered, EnginePackageOperationRequested)
        return ordered

    def finish(n: str, owner: NodeId = OWNER) -> None:
        master._record_engine_package_operation(  # pyright: ignore[reportPrivateUsage]
            EnginePackageOperationCompleted(
                request_id=CommandId(n),
                owner_node=owner,
                target_node=NODE,
                operation=EnginePackageOperation(
                    operation_id=n,
                    node_id=str(NODE),
                    engine_id=ENGINE,
                    lane=LANE,
                    kind="activate",
                    target_build=BUILD_2,
                    committed_active_build=BUILD_2,
                    phase="completed",
                ),
                pin_action="pin_target",
                expected_pin_revision=0,
                resources=NodeResources(),
            )
        )

    first = request("expired")
    clock = first.expires_at
    finish("expired")
    assert not master._engine_package_pins  # pyright: ignore[reportPrivateUsage]
    second = request("superseded")
    clock = second.expires_at + 1
    request("current")
    finish("superseded")
    finish("current", NodeId("other-api"))
    assert not master._engine_package_pins  # pyright: ignore[reportPrivateUsage]
    assert not master._telemetry_view.node_resources  # pyright: ignore[reportPrivateUsage]
    finish("current")
    finish("current")
    assert len(master._pending_pin_events) == 1  # pyright: ignore[reportPrivateUsage]
    pin = engine_package_pin(master._engine_package_pins, NODE, ENGINE, LANE)  # pyright: ignore[reportPrivateUsage]
    assert pin and pin.pinned_build == BUILD_2 and pin.revision == 1


@pytest.mark.parametrize("build", [None, BUILD_1])
def test_restart_needs_explicit_operator_reconciliation(
    monkeypatch: pytest.MonkeyPatch, build: str | None
) -> None:
    """Require a fresh pin or tombstone for a replacement installation process."""
    from uuid import uuid4

    from skulk.engines.profile_authority import acknowledged_package
    from skulk.engines.tests.test_profile_dispatch import register_test_reader
    from skulk.shared.types.engine_pins import put_engine_package_pin
    from skulk.shared.types.telemetry import TelemetryView

    old = NodeId("prior")
    install = uuid4()
    pin = EnginePackagePin(
        node_id=old, engine_id=ENGINE, lane=LANE, revision=9, pinned_build=build
    )
    pins = {old: {pin.slot: pin}}
    master, _ = _master(initial_engine_package_pins=pins)
    view = master._telemetry_view  # pyright: ignore[reportPrivateUsage]
    register_test_reader(
        monkeypatch, OWNER, NodeResources(participation="management"), 10, view=view
    )
    package = NodeEnginePackage(
        engine_id=ENGINE,
        lane=LANE,
        backend_tag=TAG,
        status="active",
        build=BUILD_1,
        overhead_bytes=42,
    )
    row = NodeResources(
        engine_packages=(package,),
        engine_builds={TAG: BUILD_1},
        backends=frozenset({TAG}),
    )
    register_test_reader(monkeypatch, old, row, 10, view=view, installation=install)
    view.prune(old)
    register_test_reader(monkeypatch, NODE, row, 11, view=view, installation=install)
    assert view.profile_readers.needs_rebind(NODE, pin.slot, pins)
    assert not acknowledged_package(NODE, view.node_resources[NODE], TAG, BUILD_1, pins)
    result = master._order_engine_package_pin(  # pyright: ignore[reportPrivateUsage]
        SetEnginePackagePin(
            node_id=NODE,
            engine_id=ENGINE,
            lane=LANE,
            pinned_build=build,
            expected_revision=0,
        )
    )
    assert isinstance(result, EnginePackagePinSet) and result.pin.revision == 10
    rebound = put_engine_package_pin(pins, result.pin)
    assert not acknowledged_package(
        NODE, view.node_resources[NODE], TAG, BUILD_1, rebound
    )
    effective = view.node_resources[NODE].model_copy(
        update={
            "engine_packages": (
                package.model_copy(update={"pin_revision": 10, "pinned_build": build}),
            )
        }
    )
    assert acknowledged_package(NODE, effective, TAG, BUILD_1, rebound)
    unrelated = TelemetryView()
    register_test_reader(monkeypatch, NODE, row, 10, view=unrelated)
    assert unrelated.profile_readers.needs_rebind(NODE, pin.slot, pins)
    register_test_reader(
        monkeypatch, old, row, 10, view=unrelated, installation=install
    )
    unrelated.prune(old)
    assert not unrelated.profile_readers.needs_rebind(NODE, pin.slot, pins)
