"""State snapshots may share frozen connection data, but never graph writes."""

import copy
from datetime import datetime

from skulk.shared.apply import apply
from skulk.shared.topology import Topology
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import (
    IndexedEvent,
    NodeGatheredInfo,
    NodeTimedOut,
    TopologyEdgeCreated,
    TopologyEdgeDeleted,
)
from skulk.shared.types.multiaddr import Multiaddr
from skulk.shared.types.profiling import NetworkInterfaceInfo
from skulk.shared.types.state import State
from skulk.shared.types.topology import Connection, RDMAConnection, SocketConnection
from skulk.utils.info_gatherer.info_gatherer import (
    MacThunderboltConnections,
    NodeNetworkInterfaces,
)

A, B = NodeId("alpha"), NodeId("beta")
SOCKET = Connection(
    source=A,
    sink=B,
    edge=SocketConnection(sink_multiaddr=Multiaddr(address="/ip4/192.0.2.2/tcp/42")),
)
RDMA = Connection(
    source=A,
    sink=B,
    edge=RDMAConnection(source_rdma_iface="rdma0", sink_rdma_iface="rdma1"),
)


def test_interface_change_reuses_graph_and_updates_membership() -> None:
    initial = State()
    first = NodeGatheredInfo(
        node_id=A, when="2026-01-01T00:00:00", info=NodeNetworkInterfaces(ifaces=[])
    )
    iface = NetworkInterfaceInfo(name="en0", ip_address="192.0.2.1")
    change = NodeGatheredInfo(
        node_id=A,
        when="2026-01-01T00:00:10",
        info=NodeNetworkInterfaces(ifaces=[iface]),
    )
    joined = apply(initial, IndexedEvent(idx=0, event=first))
    updated = apply(joined, IndexedEvent(idx=1, event=change))

    assert not initial.topology.contains_node(A)
    assert joined.topology.contains_node(A)
    assert updated.topology is joined.topology
    assert updated.last_event_applied_idx == 1
    assert joined.last_seen[A] == datetime.fromisoformat(first.when)
    assert updated.last_seen[A] == datetime.fromisoformat(change.when)
    assert not joined.node_network[A].interfaces
    assert list(updated.node_network[A].interfaces) == [iface]


def test_empty_rdma_report_preserves_parallel_socket_and_earlier_states() -> None:
    initial = State()
    socket = apply(initial, IndexedEvent(idx=0, event=TopologyEdgeCreated(conn=SOCKET)))
    both = apply(socket, IndexedEvent(idx=1, event=TopologyEdgeCreated(conn=RDMA)))
    cleared = apply(
        both,
        IndexedEvent(
            idx=2,
            event=NodeGatheredInfo(
                node_id=A,
                when="2026-01-01T00:00:00",
                info=MacThunderboltConnections(conns=[]),
            ),
        ),
    )
    deleted = apply(
        cleared, IndexedEvent(idx=3, event=TopologyEdgeDeleted(conn=SOCKET))
    )
    expired = apply(deleted, IndexedEvent(idx=4, event=NodeTimedOut(node_id=A)))

    assert not initial.topology.contains_node(A)
    assert list(socket.topology.list_connections()) == [SOCKET]
    assert list(both.topology.list_connections()) == [SOCKET, RDMA]
    assert list(cleared.topology.list_connections()) == [SOCKET]
    assert not deleted.topology.contains_node(B)
    assert deleted.topology.contains_node(A)
    assert not expired.topology.contains_node(A)


def test_copy_keeps_indices_after_removal_and_shares_frozen_edges() -> None:
    graph = Topology()
    removed = NodeId("removed")
    graph.add_node(removed)
    graph.add_connection(SOCKET)
    graph.remove_node(removed)
    other = graph.copy()
    other.add_node(removed)
    assert next(iter(other.get_all_connections_between(A, B))) is SOCKET.edge
    other.remove_node(A)
    assert not list(other.list_connections())
    assert other.contains_node(removed)
    assert not graph.contains_node(removed)
    assert list(graph.list_connections()) == [SOCKET]


def test_rejoining_nodes_keep_the_previous_snapshot_order() -> None:
    graph = Topology()
    for node in (A, B, NodeId("c"), NodeId("d"), NodeId("e")):
        graph.add_node(node)
    graph.remove_node(NodeId("d"))
    graph.remove_node(B)
    previous = copy.deepcopy(graph)
    current = graph.copy()
    for node in (B, NodeId("d")):
        previous.add_node(node)
        current.add_node(node)
        assert current.to_snapshot() == previous.to_snapshot()
