"""Tests for failover state carry-over (#273).

Pins what a promoted master inherits from the node's prior replicated state
(instances, downloads, node info, tracing) and what it must NOT inherit
(in-flight tasks, dead runner statuses, stale topology/liveness, the old
session's event index).
"""

from datetime import datetime, timedelta, timezone
from uuid import UUID

from skulk.shared.session_carryover import seed_state_for_new_session
from skulk.shared.topology import Topology
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.profiling import NodeNetworkInfo
from skulk.shared.types.restart_recovery import DepartedPlacement, PlacementIntent
from skulk.shared.types.state import State
from skulk.shared.types.steward_actions import (
    StewardActionProposal,
    StewardCancelDownloadAction,
)
from skulk.shared.types.worker.downloads import (
    DownloadAttemptId,
    DownloadCompleted,
    DownloadOngoing,
)
from skulk.shared.types.worker.instances import (
    InstanceFailure,
    InstanceId,
    InstanceMeta,
)
from skulk.shared.types.worker.shards import Sharding


def _prior_state() -> tuple[State, NodeId]:
    node = NodeId()
    topology = Topology()
    topology.add_node(node)
    return State(
        # A stand-in mapping is enough: the seed must carry the field
        # through untouched, not interpret it.
        instances={},
        runners={},
        tasks={},
        downloads={node: []},
        # Deterministically stale so the "re-stamped to now, not copied from
        # prior" assertion can never collide with the test's stamp.
        last_seen={node: datetime(2020, 1, 1, tzinfo=timezone.utc)},
        topology=topology,
        tracing_enabled=True,
        model_trust_approved_remote_code_identities=(f"card_{'a' * 52}",),
        last_event_applied_idx=4242,
        # A connectivity field stays on the control plane and is carried; the
        # telemetry-plane readings (identities/disk/etc.) are not.
        node_network={node: NodeNetworkInfo(interfaces=[])},
    ), node


def test_carries_durable_facts():
    prior, node = _prior_state()
    seed = seed_state_for_new_session(prior)
    assert seed.instances == prior.instances
    assert seed.downloads == prior.downloads
    assert seed.tracing_enabled is True
    assert (
        seed.model_trust_approved_remote_code_identities
        == prior.model_trust_approved_remote_code_identities
    )
    assert node in seed.node_network
    # The telemetry-plane readings (node_memory/system since slice 2;
    # node_identities/disk/rdma-ctl since slice 3) are no longer carried — they
    # live in the Node-owned TelemetryView, which survives election separately.


def test_carries_bounded_instance_failure_truth() -> None:
    """Routine master promotion must not erase why a placement disappeared."""
    failure = InstanceFailure(
        instance_id=InstanceId("failed-instance"),
        model_id=ModelId("org/model"),
        error_code="runner_crashed",
        error_message="Runner crashed repeatedly while loading the model.",
        affected_node_ids=(NodeId("node-a"),),
        recorded_at=datetime(2026, 8, 15, 16, 0, tzinfo=timezone.utc),
    )
    prior = State(instance_failures=(failure,))

    seed = seed_state_for_new_session(prior)

    assert seed.instance_failures == (failure,)


def test_carries_steward_action_recovery_truth() -> None:
    """Master promotion preserves actionable steward proposal state."""
    now = datetime(2026, 9, 3, 8, 0, tzinfo=timezone.utc)
    proposal = StewardActionProposal(
        action=StewardCancelDownloadAction(
            node_id=NodeId("worker"),
            node_name="Worker",
            model_id=ModelId("org/model"),
            attempt_id=DownloadAttemptId("attempt"),
        ),
        rationale="The instance is no longer required.",
        evidence=("No active workload requires the instance.",),
        expected_effect="Stop the ordinary model instance.",
        created_at=now,
        expires_at=now + timedelta(minutes=10),
        status="dispatched",
        decided_at=now + timedelta(seconds=1),
        dispatched_at=now + timedelta(seconds=2),
    )
    prior = State(steward_action_proposals={proposal.proposal_id: proposal})

    seed = seed_state_for_new_session(prior)

    assert seed.steward_action_proposals == prior.steward_action_proposals


def test_carries_only_completed_downloads():
    # Ongoing/pending/failed downloads belong to the old session's restarted
    # coordinator — carrying DownloadOngoing would make the new planner
    # treat the download as in-hand and never re-issue it, stranding a
    # mid-download placement forever.
    from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
    from skulk.shared.types.memory import Memory
    from skulk.shared.types.worker.downloads import DownloadProgressData
    from skulk.shared.types.worker.shards import PipelineShardMetadata

    node = NodeId()
    shard = PipelineShardMetadata(
        model_card=ModelCard(
            model_id=ModelId("test-org/test-model"),
            storage_size=Memory.from_bytes(1_000_000),
            n_layers=2,
            hidden_size=64,
            supports_tensor=False,
            tasks=[ModelTask.TextGeneration],
        ),
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=2,
        n_layers=2,
    )
    completed = DownloadCompleted(node_id=node, shard_metadata=shard, total=Memory())
    ongoing = DownloadOngoing(
        node_id=node,
        shard_metadata=shard,
        download_progress=DownloadProgressData(
            total=Memory(),
            downloaded=Memory(),
            downloaded_this_session=Memory(),
            completed_files=0,
            total_files=1,
            speed=0.0,
            eta_ms=0,
            files={},
        ),
    )
    prior = State(downloads={node: [completed, ongoing]})
    seed = seed_state_for_new_session(prior)
    assert list(seed.downloads[node]) == [completed]


def test_drops_session_scoped_state():
    prior, _node = _prior_state()
    seed = seed_state_for_new_session(prior)
    # In-flight tasks died with the old session's plumbing.
    assert seed.tasks == {}
    # Runner statuses describe processes the transition tears down.
    assert seed.runners == {}
    # Liveness must come from live gossip — a carried topology would keep a
    # dead master's out-edges forever (only their source node deletes them).
    assert seed.topology.list_nodes() == []
    # The new session's event log starts at the beginning.
    assert seed.last_event_applied_idx == -1


def test_seeds_last_seen_for_carried_identities():
    # last_seen is re-stamped (not dropped) for every carried node so the
    # master's 30s prune clock is armed: a carried identity that never
    # re-gossips is reaped instead of leaking as a phantom node (#218 family).
    # Pre-fix this was dropped entirely, leaving carried identities with no
    # liveness anchor — and the prune loop only reaps via last_seen.
    prior, node = _prior_state()
    stamp = datetime(2026, 6, 13, 12, 0, 0, tzinfo=timezone.utc)
    seed = seed_state_for_new_session(prior, now=stamp)
    # Every carried node identity gets a fresh last_seen anchor...
    assert seed.last_seen == {node: stamp}
    # ...re-stamped to `now`, NOT copied from the prior (possibly stale) view,
    # so a long-dead node is not admitted to the live clock as already-fresh.
    assert seed.last_seen[node] != prior.last_seen[node]


def test_seeds_last_seen_for_node_in_only_thunderbolt_map():
    # A node carried ONLY in a TB/RDMA map (not identities/memory) must still
    # get a last_seen anchor — otherwise it evades the prune loop and leaks as
    # a phantom after a session transition (review catch on #291). The carried
    # set must cover every node_* map copied into the seed, not just the common
    # identity/memory ones.
    from skulk.shared.types.profiling import NodeThunderboltInfo

    tb_only = NodeId()
    prior = State(node_thunderbolt={tb_only: NodeThunderboltInfo(interfaces=[])})
    stamp = datetime(2026, 6, 13, 12, 0, 0, tzinfo=timezone.utc)
    seed = seed_state_for_new_session(prior, now=stamp)
    assert seed.node_thunderbolt[tb_only].interfaces == []
    # The TB-only node is armed for the prune loop.
    assert seed.last_seen.get(tb_only) == stamp


def test_carries_an_unfinished_restart_recovery():
    # A master that fails over in the middle of a cold-start restore must hand
    # the restore on, or every node's record would stay frozen forever (the
    # flag would be lost) or be overwritten before restore finished.
    assert seed_state_for_new_session(State(restart_recovery_pending=True)).restart_recovery_pending
    assert not seed_state_for_new_session(State()).restart_recovery_pending


def test_placements_waiting_for_their_machine_cross_failover() -> None:
    waiting = (
        DepartedPlacement(
            instance_id=InstanceId("torn-down"),
            intent=PlacementIntent(
                model_id=ModelId("org/model"),
                sharding=Sharding.Pipeline,
                instance_meta=InstanceMeta.MlxRing,
                min_nodes=1,
                host_install_ids=(UUID("11111111-1111-4111-8111-111111111111"),),
            ),
            departed_at=datetime(2026, 12, 1, 4, 5, 38, tzinfo=timezone.utc),
            other_copies=0,
        ),
    )

    seeded = seed_state_for_new_session(State(departed_placements=waiting))

    assert seeded.departed_placements == waiting
    assert seed_state_for_new_session(State()).departed_placements == ()


def test_an_unfinished_restore_keeps_its_plan_across_failover() -> None:
    plan = (
        PlacementIntent(
            model_id=ModelId("org/model"),
            sharding=Sharding.Pipeline,
            instance_meta=InstanceMeta.MlxRing,
            min_nodes=1,
            host_install_ids=(UUID("11111111-1111-4111-8111-111111111111"),),
        ),
    )
    prior = State(
        restart_recovery_pending=True,
        restart_recovery_placements=1,
        restart_recovery_intents=plan,
    )

    seeded = seed_state_for_new_session(prior)

    assert seeded.restart_recovery_pending is True
    assert seeded.restart_recovery_placements == 1
    assert seeded.restart_recovery_intents == plan
    # The plan survives the wire too, as replicated state does.
    assert State.model_validate_json(seeded.model_dump_json(by_alias=True)).restart_recovery_intents == plan
