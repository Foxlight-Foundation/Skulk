"""Seeding a new master session from the prior session's replicated state.

Until #273, a newly-promoted master always started from an empty ``State()``:
the empty state propagated to every follower via snapshot bootstrap, each
worker's plan loop saw no instances and shut down its healthy runners, and
every placement silently became a 404 until an operator re-placed it — a full
serving outage from a single master restart.

The promoted node is not amnesiac: as a follower it held the entire
replicated state. ``seed_state_for_new_session`` turns that last view into a
safe starting state for the new session.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from skulk.shared.types.common import NodeId
from skulk.shared.types.state import State
from skulk.shared.types.worker.downloads import DownloadCompleted, DownloadProgress


def _completed_downloads_only(
    downloads: Mapping[NodeId, Sequence[DownloadProgress]],
) -> dict[NodeId, list[DownloadProgress]]:
    """Keep only completed download knowledge across the session boundary.

    Failed entries describe an outcome owned by the old session's download
    coordinator, which the promotion path restarts. Pending and ongoing
    progress no longer enters ``State``; legacy snapshots may still contain
    those variants, so this filter deliberately excludes them too. Completed
    entries are durable facts about bytes on disk and carry; everything else
    is re-planned fresh.
    """
    return {
        node_id: [p for p in progress if isinstance(p, DownloadCompleted)]
        for node_id, progress in downloads.items()
    }


def seed_state_for_new_session(prior: State, now: datetime | None = None) -> State:
    """Build the new session's initial state from the prior replicated view.

    Carried (the durable facts the new session should preserve):
    - ``instances`` — the point of the exercise: placements survive failover.
      Workers re-create runners for them through the ordinary plan loop
      (``_create_runner`` keys on instances + local supervisors only), so
      models reload and serving resumes without operator action. Instances
      whose ranks lived on the dead master are pruned by the master plan
      loop's existing dead-node cleanup once live topology shows the node
      gone.
    - ``downloads`` — COMPLETED entries only (durable bytes-on-disk facts;
      avoids re-downloading). Failed outcomes are session-scoped, while
      pending/ongoing entries can appear only in legacy snapshots; all three
      are dropped so the restarted coordinator can re-plan them.
    - ``instance_failures`` — bounded terminal operator truth recorded before
      teardown. A master election must not make a failed placement appear to
      have never happened.
    - ``node_*`` info maps — memory/identity/network facts; carrying them
      avoids an artificial ``PlacementInfoPendingError`` window after
      failover. Gossip refreshes them within seconds either way.
    - ``thunderbolt_bridge_cycles`` and ``tracing_enabled`` — cluster
      configuration facts that have no session affinity.
    - ``model_trust_approved_remote_code_identities`` — security decisions are
      master-ordered durable facts and must survive election without falling
      back to independently written node snapshots.
    - ``steward_action_proposals`` — bounded pending, approved, dispatched, and
      terminal audit truth. Actionable records drive the promoted master's
      exact-command recovery paths.
    - ``model_engine_orders`` — each person-set engine order is a standing
      choice for a model, not a fact about one session.
    - ``model_engine_options`` — per-model engine package options are standing
      configuration, independent of signed model cards.
    - ``engine_package_needs`` — what an engine package said a carried
      placement's load takes. The placements carry with the same runners, so
      the memory reserved for them carries too; a reload states it again.
    - ``restart_recovery_pending``, ``restart_recovery_placements``, and
      ``restart_recovery_intents`` — an unfinished cold-start restore passes to
      the promoted master rather than being dropped, with its settled plan, so
      the successor finishes it even when the chosen record left with the
      node that held it.
    - ``departed_placements`` — placements waiting for their machine to come
      back. The promoted master places each again when its machine returns.

    - ``last_seen`` — carried, but re-stamped to ``now`` for every node the
      seed still knows about (the union of the carried ``node_*`` maps) rather
      than copied from the prior snapshot. This arms the master's 30s
      liveness clock for each carried identity: a node that re-gossips (under
      the same id) keeps refreshing normally, while a carried identity that
      never returns is reaped by the ordinary ``NodeTimedOut`` prune after the
      settle grace. Dropping ``last_seen`` entirely (the pre-fix behavior)
      left carried identities with NO liveness anchor, and the prune loop only
      reaps via ``last_seen`` — so a node that restarted under a new id around
      a session transition leaked its prior identity into ``node_identities``/
      ``node_memory`` permanently, surfacing as a phantom node in ``/state``
      (#218 family). Re-stamping to ``now`` (not the stale prior timestamp)
      avoids admitting a long-dead node onto the live clock as already-fresh.

    Deliberately dropped (session-scoped or liveness-derived):
    - ``tasks`` — in-flight commands/streams died with the old session's
      router plumbing; carrying them would spawn cancel loops against
      runners that no longer exist.
    - ``runners`` — statuses describe processes that the session transition
      tears down (each node's worker is re-created and shuts its supervisors
      down); stale ``RunnerReady`` entries would confuse the ConnectToGroup
      readiness gates. Fresh CreateRunner cycles repopulate them.
    - ``topology`` — liveness must come from the live router's connection
      gossip, not a snapshot that still shows the dead master as connected; a
      stale edge here would delay dead-node instance cleanup or admit
      placements onto a corpse. (Placement eligibility and instance cleanup
      both key off ``topology``, not ``last_seen``, so re-stamping the latter
      above does neither.)
    - ``last_event_applied_idx`` — the master indexes this seed as the FIRST
      EVENT of the new session (a logged ``StateSnapshotHydrated``), setting
      the index at that point; followers receive it inside the snapshot if
      they bootstrap later, or as live event 0 if they bootstrapped against
      the momentarily-empty pre-seed state (the promotion race).
    """
    stamp = now if now is not None else datetime.now(tz=timezone.utc)
    # Arm the liveness clock for every node the seed still carries info about.
    # The prune loop only reaps via last_seen, so a carried identity with no
    # last_seen entry is immortal (the phantom-node leak, #218 family). This
    # MUST cover every node_* map copied into the seed below — a node present
    # only in node_thunderbolt/node_thunderbolt_bridge (not in node_network)
    # would otherwise still leak (review catch on #291). The telemetry-plane
    # readings are no longer carried — memory/system (#279 slice 2) and
    # identities/disk/rdma-ctl (#279 slice 3) live in the node-owned
    # TelemetryView, which already survives election.
    carried_node_ids = (
        prior.node_network.keys()
        | prior.node_thunderbolt.keys()
        | prior.node_thunderbolt_bridge.keys()
    )
    last_seen = {node_id: stamp for node_id in carried_node_ids}
    return State(
        instances=prior.instances,
        instance_failures=prior.instance_failures,
        downloads=_completed_downloads_only(prior.downloads),
        tracing_enabled=prior.tracing_enabled,
        model_trust_approved_remote_code_identities=(
            prior.model_trust_approved_remote_code_identities
        ),
        steward_action_proposals=prior.steward_action_proposals,
        model_engine_orders=prior.model_engine_orders,
        model_engine_options=prior.model_engine_options,
        engine_package_pins=prior.engine_package_pins,
        engine_package_needs=prior.engine_package_needs,
        # A failover in the middle of a cold-start restore hands the unfinished
        # restore to the new master instead of declaring it done.
        restart_recovery_pending=prior.restart_recovery_pending,
        restart_recovery_placements=prior.restart_recovery_placements,
        restart_recovery_intents=prior.restart_recovery_intents,
        departed_placements=prior.departed_placements,
        last_seen=last_seen,
        node_network=prior.node_network,
        node_thunderbolt=prior.node_thunderbolt,
        node_thunderbolt_bridge=prior.node_thunderbolt_bridge,
        thunderbolt_bridge_cycles=prior.thunderbolt_bridge_cycles,
    )
