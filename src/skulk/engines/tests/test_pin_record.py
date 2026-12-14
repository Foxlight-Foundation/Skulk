"""Durable per-node engine package pins, explicit unpin tombstones and reconciliation."""

import json
from pathlib import Path
from typing import cast

import pytest
from pydantic import TypeAdapter

from skulk.engines import pin_record
from skulk.engines.pin_record import (
    EnginePackagePinRecorder,
    pins_are_writable,
    read_engine_package_pins,
    write_engine_package_pins,
)
from skulk.shared.apply import apply
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_packages import NodeEnginePackage
from skulk.shared.types.engine_pins import (
    EnginePackagePin,
    active_pinned_build,
    engine_package_pin,
    put_engine_package_pin,
    reconcile_engine_package_pins,
    with_engine_pins,
)
from skulk.shared.types.events import (
    EnginePackagePinSet,
    Event,
    IndexedEvent,
    StateSnapshotHydrated,
)
from skulk.shared.types.state import State

NODE_A = NodeId("node-a")
NODE_B = NodeId("node-b")
ENGINE = "foxlight.tensorfold"
BUILD_1 = "1" * 64
BUILD_2 = "2" * 64


def _pin(
    node_id: NodeId = NODE_A,
    *,
    engine_id: str = ENGINE,
    lane: str = "rocm",
    revision: int = 1,
    pinned_build: str | None = BUILD_1,
) -> EnginePackagePin:
    return EnginePackagePin(
        node_id=node_id,
        engine_id=engine_id,
        lane=lane,  # type: ignore[arg-type]
        revision=revision,
        pinned_build=pinned_build,
    )


def _caught_up(pins: dict[NodeId, dict[str, EnginePackagePin]]) -> State:
    return State(engine_package_pins=pins, last_event_applied_idx=0)


def test_no_file_reads_as_nothing_saved(tmp_path: Path) -> None:
    assert read_engine_package_pins(tmp_path / "pins.json") is None


def test_saved_pins_and_unpin_tombstones_round_trip_exactly(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "pins.json"
    active = _pin(NODE_A, revision=1, pinned_build=BUILD_1)
    tombstone = _pin(NODE_B, lane="cuda", revision=2, pinned_build=None)
    expected = {
        NODE_A: {active.slot: active},
        NODE_B: {tombstone.slot: tombstone},
    }

    write_engine_package_pins(path, expected)

    assert read_engine_package_pins(path) == expected
    assert not list(path.parent.glob(".*.tmp"))


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"formatVersion": 2, "pins": {}}',
        '{"formatVersion": 1, "pins": {}, "extra": true}',
        (
            '{"formatVersion": 1, "pins": {"wrong-node": '
            '{"foxlight.tensorfold:rocm": {"nodeId": "node-a", '
            '"engineId": "foxlight.tensorfold", "lane": "rocm", '
            f'"revision": 1, "pinnedBuild": "{BUILD_1}"}}}}}}'
        ),
        (
            '{"formatVersion": 1, "pins": {"node-a": '
            '{"wrong:slot": {"nodeId": "node-a", '
            '"engineId": "foxlight.tensorfold", "lane": "rocm", '
            f'"revision": 1, "pinnedBuild": "{BUILD_1}"}}}}}}'
        ),
    ],
)
def test_a_damaged_or_inconsistent_file_is_ignored(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "pins.json"
    path.write_text(content, encoding="utf-8")

    assert read_engine_package_pins(path) is None


def test_unpin_tombstone_at_higher_revision_beats_older_pin() -> None:
    older_pin = _pin(NODE_A, revision=1, pinned_build=BUILD_1)
    unpin_tombstone = _pin(NODE_A, revision=2, pinned_build=None)
    newer_pin = _pin(NODE_A, revision=3, pinned_build=BUILD_2)

    old_map = {NODE_A: {older_pin.slot: older_pin}}
    tomb_map = {NODE_A: {unpin_tombstone.slot: unpin_tombstone}}
    new_map = {NODE_A: {newer_pin.slot: newer_pin}}

    # Order of sources never allows a lower revision to resurrect a cleared pin.
    assert reconcile_engine_package_pins(old_map, tomb_map) == tomb_map
    assert reconcile_engine_package_pins(tomb_map, old_map) == tomb_map
    assert active_pinned_build(tomb_map, NODE_A, ENGINE, "rocm") is None
    assert engine_package_pin(tomb_map, NODE_A, ENGINE, "rocm") == unpin_tombstone

    assert reconcile_engine_package_pins(tomb_map, new_map) == new_map
    assert active_pinned_build(new_map, NODE_A, ENGINE, "rocm") == BUILD_2


def test_apply_monotonic_pin_events_and_snapshot_disk_log_replay() -> None:
    state = State()
    p1 = _pin(NODE_A, revision=1, pinned_build=BUILD_1)
    p2_tomb = _pin(NODE_A, revision=2, pinned_build=None)

    state = apply(state, IndexedEvent(idx=0, event=EnginePackagePinSet(pin=p1)))
    assert (
        active_pinned_build(state.engine_package_pins, NODE_A, ENGINE, "rocm")
        == BUILD_1
    )

    state = apply(state, IndexedEvent(idx=1, event=EnginePackagePinSet(pin=p2_tomb)))
    assert (
        active_pinned_build(state.engine_package_pins, NODE_A, ENGINE, "rocm") is None
    )
    assert (
        engine_package_pin(state.engine_package_pins, NODE_A, ENGINE, "rocm") == p2_tomb
    )

    # Replaying an older revision cannot regress the higher-revision tombstone.
    state = apply(state, IndexedEvent(idx=2, event=EnginePackagePinSet(pin=p1)))
    assert (
        engine_package_pin(state.engine_package_pins, NODE_A, ENGINE, "rocm") == p2_tomb
    )

    # Verify disk event-log round-trip under State's strict=True + TaggedModel wrap.
    adapter: TypeAdapter[Event] = TypeAdapter(Event)
    hydrated: Event = StateSnapshotHydrated(state=state)
    encoded = adapter.dump_json(hydrated, by_alias=True)
    decoded = adapter.validate_python(cast(object, json.loads(encoded)))
    assert isinstance(decoded, StateSnapshotHydrated)
    assert decoded.state.engine_package_pins == state.engine_package_pins


def test_with_engine_pins_overlays_pin_and_revision_on_inventory_rows() -> None:
    row = NodeEnginePackage(
        engine_id=ENGINE,
        lane="rocm",
        backend_tag="tensorfold-rocm",
        status="active",
        build=BUILD_1,
        installed_builds=(BUILD_1,),
    )
    pinned = _pin(NODE_A, revision=4, pinned_build=BUILD_1)
    pins = put_engine_package_pin({}, pinned)

    (enriched,) = with_engine_pins((row,), pins[NODE_A])
    assert enriched.pinned_build == BUILD_1
    assert enriched.pin_revision == 4

    tomb = _pin(NODE_A, revision=5, pinned_build=None)
    pins_after = put_engine_package_pin(pins, tomb)
    (unpinned,) = with_engine_pins((enriched,), pins_after[NODE_A])
    assert unpinned.pinned_build is None
    assert unpinned.pin_revision == 5


async def test_recorder_waits_for_caught_up_view_and_persists_tombstones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "pins.json"
    p1 = _pin(NODE_A, revision=1, pinned_build=BUILD_1)
    tomb = _pin(NODE_A, revision=2, pinned_build=None)

    assert not pins_are_writable(None)
    assert not pins_are_writable(State())
    assert pins_are_writable(State(last_event_applied_idx=0))

    # Empty caught-up cluster writes no file.
    view = _caught_up({})
    recorder = EnginePackagePinRecorder(state_provider=lambda: view, path=path)
    assert await recorder.record_once() is False
    assert not path.exists()

    # Pin written once view updates.
    view = _caught_up({NODE_A: {p1.slot: p1}})
    assert await recorder.record_once() is True
    assert read_engine_package_pins(path) == {NODE_A: {p1.slot: p1}}
    assert await recorder.record_once() is False

    # Uncaught-up follower never erases saved pins.
    uncaught = EnginePackagePinRecorder(state_provider=lambda: State(), path=path)
    assert await uncaught.record_once() is False
    assert read_engine_package_pins(path) == {NODE_A: {p1.slot: p1}}

    # Tombstone persisted durably.
    view = _caught_up({NODE_A: {tomb.slot: tomb}})
    assert await recorder.record_once() is True
    assert read_engine_package_pins(path) == {NODE_A: {tomb.slot: tomb}}

    # Disk write failure logs and retries on next pass without crashing.
    p3 = _pin(NODE_A, revision=3, pinned_build=BUILD_2)
    view = _caught_up({NODE_A: {p3.slot: p3}})

    def _refuse(_path: Path, _pins: object) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr(pin_record, "write_engine_package_pins", _refuse)
    assert await recorder.record_once() is False
    monkeypatch.undo()
    assert await recorder.record_once() is True
    assert read_engine_package_pins(path) == {NODE_A: {p3.slot: p3}}
