"""The dispatch hint selects a validator without changing the event contract."""

import json
from typing import cast, get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from skulk.shared.types.common import NodeId, SessionId, SystemId
from skulk.shared.types.events import (
    BaseEvent,
    Event,
    GlobalForwarderEvent,
    IndexedEvent,
    LocalForwarderEvent,
    NodeTimedOut,
    StateSnapshotHydrated,
    TaskStatusUpdated,
    WireEvent,
)
from skulk.shared.types.state import State
from skulk.shared.types.tasks import TaskId, TaskStatus


def test_wire_schema_is_the_original_event_union() -> None:
    original = TypeAdapter[Event](Event)
    wire = TypeAdapter[Event](WireEvent)
    assert wire.json_schema() == original.json_schema()
    assert wire.json_schema(mode="serialization") == original.json_schema(
        mode="serialization"
    )
    variants = cast(tuple[type[BaseEvent], ...], get_args(Event))
    assert len({variant.__name__ for variant in variants}) == len(variants)


def test_tagged_json_keeps_strict_enum_decoding_and_envelope_shape() -> None:
    task = TaskStatusUpdated(task_id=TaskId("task"), task_status=TaskStatus.Running)
    node = NodeId("alpha")
    session = SessionId(master_node_id=node, election_clock=1)
    for envelope in (
        GlobalForwarderEvent(origin_idx=0, origin=node, session=session, event=task),
        LocalForwarderEvent(
            origin_idx=0, origin=SystemId("worker"), session=session, event=task
        ),
        IndexedEvent(idx=0, event=task),
    ):
        raw = envelope.model_dump_json(by_alias=True)
        assert json.loads(raw)["event"] == task.model_dump(mode="json", by_alias=True)
        assert type(envelope).model_validate_json(raw) == envelope


def test_untagged_legacy_and_local_snapshots_keep_union_decoding() -> None:
    adapter = TypeAdapter[Event](WireEvent)
    legacy = '{"node_id":"alpha","event_id":"known"}'
    assert adapter.validate_json(legacy) == TypeAdapter[Event](Event).validate_json(
        legacy
    )
    assert isinstance(adapter.validate_json(legacy), NodeTimedOut)
    snapshot = StateSnapshotHydrated(state=State(last_event_applied_idx=5))
    packed = IndexedEvent(idx=5, event=snapshot)
    restored = IndexedEvent.model_validate_json(packed.model_dump_json())
    assert isinstance(restored.event, StateSnapshotHydrated)
    assert restored.model_dump(mode="json") == packed.model_dump(mode="json")


@pytest.mark.parametrize(
    "raw",
    [
        '{"NodeTimedOut":{}}',
        '{"NodeTimedOut":{"node_id":"alpha","extra":true}}',
        '{"NodeTimedOut":{"node_id":123}}',
        '{"UnknownEvent":{"node_id":"alpha"}}',
        '{"NodeTimedOut":{"node_id":"alpha"},"TestEvent":{}}',
        '{"TaskStatusUpdated":{"task_id":"x","task_status":"bogus"}}',
    ],
)
def test_malformed_messages_stay_rejected(raw: str) -> None:
    for kind in (Event, WireEvent):
        with pytest.raises(ValidationError):
            _ = TypeAdapter[Event](kind).validate_json(raw)
