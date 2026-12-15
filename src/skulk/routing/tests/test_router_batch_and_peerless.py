"""Tests for Router batched recv_many consumption and peerless publish fast path."""

from dataclasses import dataclass
from typing import cast

import anyio
from skulk_pyo3_bindings import NetworkingHandle, PyFromSwarm, ZenohHandle

from skulk.routing.router import OutboundPacket, Router
from skulk.routing.topics import CONNECTION_MESSAGES, DATA, GLOBAL_EVENTS
from skulk.shared.types.chunks import DataChunk
from skulk.shared.types.common import CommandId, NodeId


class _PeerlessAwareNetwork:
    def __init__(self, *, connected: bool) -> None:
        self.connected = connected
        self.published: list[tuple[str, bytes]] = []

    def has_connected_peers(self) -> bool:
        return self.connected

    async def gossipsub_publish(self, topic: str, data: bytes) -> None:
        self.published.append((topic, data))


class _BatchingNetwork:
    def __init__(self, batches: list[list[PyFromSwarm]]) -> None:
        self._batches = list(batches)
        self.recv_many_calls = 0

    async def gossipsub_subscribe(self, topic: str) -> bool:
        return True

    async def recv_many(self, limit: int) -> list[PyFromSwarm]:
        self.recv_many_calls += 1
        assert limit >= 1
        if self._batches:
            return self._batches.pop(0)
        await anyio.sleep_forever()
        return []  # pragma: no cover

    async def recv(self) -> PyFromSwarm:
        raise AssertionError("recv() must not be called when recv_many() is present")


@dataclass
class _FakeZenohMessage:
    topic: str
    data: bytes


class _BatchingZenoh:
    def __init__(self, batches: list[list[_FakeZenohMessage]]) -> None:
        self._batches = list(batches)
        self.recv_many_calls = 0

    async def zenoh_subscribe(self, topic: str) -> None:
        return None

    async def recv_many(self, limit: int) -> list[_FakeZenohMessage]:
        self.recv_many_calls += 1
        assert limit >= 1
        if self._batches:
            return self._batches.pop(0)
        await anyio.sleep_forever()
        return []  # pragma: no cover

    async def recv(self) -> _FakeZenohMessage:
        raise AssertionError("recv() must not be called when recv_many() is present")


async def test_peerless_gossipsub_publish_skips_ffi_when_no_peers_connected() -> None:
    net = _PeerlessAwareNetwork(connected=False)
    router = Router(
        handle=cast(NetworkingHandle, cast(object, net)),
        node_id="test-node",
    )
    packet = OutboundPacket(
        topic=GLOBAL_EVENTS.topic,
        routing_key=None,
        stream_key=None,
        is_terminal=False,
        data=b"payload",
    )

    await router._publish_gossipsub_packet(packet)  # pyright: ignore[reportPrivateUsage]
    assert net.published == []

    net.connected = True
    await router._publish_gossipsub_packet(packet)  # pyright: ignore[reportPrivateUsage]
    assert net.published == [(GLOBAL_EVENTS.topic, b"payload")]


async def test_networking_recv_drains_batch_in_order() -> None:
    events: list[PyFromSwarm] = [
        PyFromSwarm.Connection("peer-1", True, "127.0.0.1", 4001),
        PyFromSwarm.Connection("peer-2", True, "127.0.0.1", 4002),
    ]
    net = _BatchingNetwork([events])
    router = Router(
        handle=cast(NetworkingHandle, cast(object, net)),
        node_id="test-node",
    )
    await router.register_topic(CONNECTION_MESSAGES)
    receiver = router.receiver(CONNECTION_MESSAGES)

    received: list[str] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(router._networking_recv)  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(1.0):
            received.append(str((await receiver.receive()).node_id))
            received.append(str((await receiver.receive()).node_id))
        tg.cancel_scope.cancel()

    assert received == ["peer-1", "peer-2"]
    assert net.recv_many_calls >= 1


async def test_zenoh_recv_drains_batch_in_order() -> None:
    c1 = DataChunk(
        command_id=CommandId("cmd-1"),
        kind="started",
        sequence=0,
        owner_node=NodeId("test-node"),
    )
    c2 = DataChunk(
        command_id=CommandId("cmd-2"),
        kind="started",
        sequence=0,
        owner_node=NodeId("test-node"),
    )
    zenoh = _BatchingZenoh(
        [
            [
                _FakeZenohMessage(
                    topic=f"{DATA.topic}/test-node", data=DATA.serialize(c1)
                ),
                _FakeZenohMessage(
                    topic=f"{DATA.topic}/test-node", data=DATA.serialize(c2)
                ),
            ]
        ]
    )
    router = Router(
        handle=cast(
            NetworkingHandle, cast(object, _PeerlessAwareNetwork(connected=False))
        ),
        zenoh=cast(ZenohHandle, cast(object, zenoh)),
        node_id="test-node",
    )
    await router.register_topic(DATA)
    receiver = router.receiver(DATA)

    received: list[CommandId] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(router._zenoh_recv)  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(1.0):
            received.append((await receiver.receive()).command_id)
            received.append((await receiver.receive()).command_id)
        tg.cancel_scope.cancel()

    assert received == [CommandId("cmd-1"), CommandId("cmd-2")]
    assert zenoh.recv_many_calls >= 1
