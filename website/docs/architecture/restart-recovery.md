---
id: restart-recovery
title: Restart recovery
---

<!-- Copyright 2025 Foxlight Foundation -->

Restart recovery brings a cluster's models back after it restarts, without
anyone placing them again by hand. It covers two cases that ordinary failover
cannot. When a whole cluster restarts, or its only node reboots, no surviving
node carries the cluster state, so each node keeps a small record of what was
running on its own disk and the next master restores from it. When one
machine of a running cluster restarts, the cluster keeps its state but the
machine comes back under a new identity, so the master remembers the
placements it tore down and puts them back when that machine returns.

## How it works

### Why this needs its own machinery

Cluster state (`State`) lives in memory and is rebuilt from events. When the
master fails, another node is elected and seeds the new session from its own
copy of that state (see [State and events](./state-and-events.md)), so placed
models survive. That only works while some node survives. A single-node reboot
or a whole-cluster restart leaves nobody holding the state, and the next
master starts empty.

A second problem is identity. A node's `NodeId` is a libp2p peer ID generated
fresh on every process start (see [Cluster membership](./cluster.md)). A
stored placement that names node IDs names nodes that will never exist again.
Restart recovery therefore names machines by their **install ID**
(`node_install_id`): a stable UUID per installation, published on node
telemetry (see [Operator identity](./operator-identity.md)).

### The record each node keeps

Every node runs a `ClusterIntentRecorder` (`recovery/recorder.py`) for its
whole life. Every 5 seconds it derives a record from its replicated view of
`State` and writes it to `SKULK_DATA_HOME/recovery/cluster-intent.json` when
the content changed, or when 5 minutes have passed since it was last written.
The record (`ClusterIntentRecord` in `recovery/record.py`) holds:

- **Placement intents**: one `PlacementIntent` per ordinary placement, in the
  order they were made. An intent is what the operator asked for (model,
  sharding, serving topology, width in machines, requested context), plus the
  install IDs of the machines it ran on, in rank order, and the machines the
  operator excluded. It holds no live IDs.
- **The steward proposal history**: the bounded audit of steward action
  proposals (see [Steward](./steward.md)).
- **A freshness stamp** (`RecoveryStamp`): the session's master and election
  clock, the last event index applied, and `written_at`, the UTC time the
  content was last confirmed current.

`derive_cluster_intent` leaves the steward's own placement out, because the
steward's placement rule brings it back by itself. That rule places and
upgrades nothing while `restart_recovery_pending` is set, so the recorded
models get their machines' memory first and the steward fits around them. It also leaves out, with a
warning, a placement that cannot be expressed as an intent (one with no shards
or on no node), so one malformed instance never stops the record. A machine
whose install ID is unknown cannot be named across a restart; it is left out
of the hosts and exclusions, the placement still restores, and the planner
chooses in its place. The master stamps each instance with its machines'
install IDs when it places it (`host_install_ids`, see below), and the
recorder reads that stamp first, so a node that has just started can name a
machine it has not yet heard on telemetry.

The re-stamp every 5 minutes matters: election clocks and event indices
restart with the cluster, so the only way to compare records across a cold
restart is wall-clock time, and "most recently confirmed current" is what the
comparison needs, not "most recently changed".

Two rules decide when the record may be overwritten (`record_is_writable`):

- **Not before the node has applied an event.** An empty view would erase the
  record.
- **Not while `State.restart_recovery_pending` is set.** A cluster coming back
  from cold holds a nearly empty view until its master has restored, and
  writing that view would destroy the very record the restore needs.

The write is durable and atomic (`write_record`): new content goes to an
owner-only staging file, is flushed to disk, replaces the old record in one
rename, and the directory entry is flushed too. The record exists for abrupt
restarts such as power loss, where a rename without a flush can leave the new
name with no contents. The write runs on a worker thread so a slow disk cannot
stall routing or the API. A failed write (full or read-only disk) logs a
warning and the node carries on. An unreadable or invalid record is reported
and ignored, which leaves the node exactly where it would be with no record.

### Machines that leave one at a time

Machines in a shutdown rarely stop at the same moment. Without care, the last
machine standing would record a layout that no longer includes the models of
the machines that went first, because the master has already torn those down.
`carry_departed_placements` therefore keeps a placement that vanished from the
view for up to 10 minutes (`DEPARTURE_GRACE`) when at least one machine it ran
on is no longer connected. It drops the placement at once when all its
machines are still connected (an operator stop or a move), when the model is
running again as many times as before (a repair re-placed it), or when the
grace has passed. Kept placements stay in their original position in the
record.

### Advertising the record

Each recorder publishes a `RestartRecoveryAdvert` on the `TELEMETRY` topic: at
start (describing the record left by the previous run, which a cold-started
master needs before this node writes anything new), after every write, and
once a minute. The advert carries `written_at`, the placement count, the
node's API port, and up to 16 of the node's own IP addresses (`own_addresses`,
loopback and link-local IPv6 left out). The record itself, which can be
large, never rides telemetry; it is fetched once over the API. Every node
holds the latest adverts in `TelemetryView.node_restart_recovery`.

### A cold start

A master is **cold-started** when it is created with no prior replicated
state (`initial_state is None` in `Master.__init__`) and recovery is enabled.
It then:

1. **Seeds the session from its own record.** Every restored steward
   proposal is made terminal (`restored_steward_proposals`): a pending
   proposal becomes `expired`, an approved or dispatched one becomes `failed`.
   A restart can never re-arm an action nobody approved after it, even from a
   stale record.
2. **Sets `restart_recovery_pending`** in the seed, and
   `restart_recovery_placements` to the number of placements its own record
   holds (0 when the Settings toggle is off). The seed is indexed as the
   first event of the session (`StateSnapshotHydrated`), so every follower
   receives it through the ordinary event path and stops overwriting its own
   record.
3. **Waits for the settling window.** Like all liveness decisions, restore
   waits until the session is 60 seconds old (`TOPOLOGY_SETTLE_GRACE_SECONDS`
   in `master/main.py`), so the planner sees node information and returning
   machines.

```mermaid
flowchart TB
  Cold["Master starts cold"] --> Seed["Seed event 0: terminal proposals,<br/>restart_recovery_pending, count"]
  Seed --> Settle["Wait 60 s settle grace"]
  Settle --> Multi{"Seen more<br/>than one node?"}
  Multi -->|no| Own["Use own record"]
  Multi -->|yes| Choose["Wait up to 120 s for adverts,<br/>pick freshest, fetch it,<br/>wait for its machines"]
  Choose --> Plan["RestartRecoveryStarted<br/>(plan replicated)"]
  Own --> Recon["Drop intents already running"]
  Plan --> Recon
  Recon --> Place["Place each intent:<br/>old machines, else planner"]
  Place --> Done["RestartRecoveryCompleted<br/>clears the flag"]
```

### Choosing the freshest record across nodes

After a whole-cluster restart every node has a record, and they may differ. A
node that was offline for days holds an old layout and must not win. A
recovering session that has seen more than one node, at any point including
inside the settling window, latches as multi-node
(`_latch_restart_recovery_span`), and from then on
`_choose_restart_recovery_record` decides which record to use, even if the
cluster later shrinks to one node. A master promoted during a recovery is
latched from the start, because a failover needs a second node.

After the settling window the master waits, for at most 120 seconds
(`HOST_WAIT_AFTER_SETTLE_SECONDS`), for every peer whose record could still
beat the best one it can reach now (`awaited_peers` in `recovery/restore.py`):

- every connected peer whose advert has not arrived yet;
- a peer seen earlier in this recovery that has since left, unless it is back
  under a new node ID (matched by install ID), holds no record, or advertised
  a record no fresher than the best reachable one.

It then lists candidate records newest first (`record_sources`): its own, and
each connected peer that advertises a record, runs an API, and has not already
failed to serve it. On a tie its own record wins, since it needs no fetch.

To use a peer's record, the master fetches it from
`GET /v1/internal/restart-recovery/record` on the peer's advertised API port
(`fetch_peer_record` in `recovery/fetch.py`). It tries the peer's interfaces
from replicated state first, then the addresses in the advert, which is how a
node without a worker (which publishes no interface list) stays reachable.
Link-local IPv6 is skipped, since reaching it needs a zone naming a local
interface. Each response names the node that answered, and a response from
any other node is ignored, so two nodes sharing an address, or another service
on the port, can never supply the wrong record. A peer whose fetch fails is
marked unfetchable and the next freshest is tried; losing a source can make a
departed peer's record the best one left, so the master may resume waiting.

The endpoint authorizes through `_require_cluster_peer_read` in `api/main.py`:
everything the operator mutation policy allows (loopback, the trusted fabric,
the authenticated operator gateway), plus a direct, Origin-less, unforwarded
request from a link-local IPv4 or IPv6 peer or an IPv6 unique-local peer. That
second rule lets a Thunderbolt-only cluster, whose links use self-assigned
169.254/16 addresses, fetch records, while no browser page gains access,
because browsers always send `Origin` on cross-origin requests.

Once a record is chosen, the master also waits, within the same 120 seconds,
until every machine that record names is connected again. When the chosen
record is a peer's, its proposal history is carried into the session as well,
again made terminal, as `StewardActionProposalChanged` events
(`_carry_restored_proposals`).

### The plan is replicated

When the master settles what it is bringing back, at record choice and again
after reconciling with what is running, it orders `RestartRecoveryStarted`
carrying the count and the intents themselves (`_announce_restart_recovery_plan`).
These set `State.restart_recovery_placements` and
`State.restart_recovery_intents`. The event is ordered only when the plan
differs from the one last announced.

Failover carries `restart_recovery_pending`, the count and the plan
(`shared/session_carryover.py`). A master promoted mid-restore skips choosing
and finishes the replicated plan, even if the node whose record was chosen is
gone. An empty settled plan stops a successor from choosing a stale record.

### Restoring the placements

Before placing anything, the master drops intents that are already satisfied
(`unrestored_intents`): each existing ordinary instance of the same model and
width accounts for one intent, so a master promoted mid-restore never places
a model twice. It counts instances in replicated state plus its own pending
reservations, and credits each instance at most once across passes
(`_reconcile_restart_recovery_instances`), so intentional duplicate copies
stay duplicate. An instance that the same planning pass's dead-node cleanup
is about to delete does not count: a master promoted after its predecessor
died must not treat the predecessor's dying placements as restored.

`_restore_recorded_placements` then requests each remaining intent in order,
as a `PlaceInstance` against the master's own command-ordered model card,
through the same placement path steward approvals use. One instance map is
threaded through the loop, so each placement sees the capacity the previous
ones claimed before their events are applied. For each intent
(`_place_restored_intent`):

1. **The old machines first.** When the machines it ran on are back, it is
   placed with every other connected node excluded. That narrowing steers
   the search only; the instance records just the operator's own exclusions,
   so later repairs are not confined to those machines.
2. **Otherwise wherever it fits.** If the old machines cannot take it now,
   the planner chooses, honoring only the operator's exclusions.

Every original exclusion is kept by install ID (`excluded_install_ids`), even
for machines that are connected, so the exclusion survives a recorder that
never knew the machine's old node ID.

An intent that cannot come back is reported once and skipped, never retried:
a model that has left the catalog, or a `PlacementError` (it no longer fits).
The failure is an `InstanceFailureRecorded` with code `placement_failed` and
the message "Could not bring back *model* after the restart: *reason*", which
lands in the ordinary placement failure history. The one wait is for missing
node information (`PlacementInfoPendingError`): each intent may wait up to 300
seconds (`INFO_WAIT_AFTER_SETTLE_SECONDS`) for the planner to learn a node's
memory and resources before it is reported. Restore never stops anything to
make room.

When every intent has been requested or reported, the master orders
`RestartRecoveryCompleted`. Applying it clears the flag, the count and the
plan, and every node resumes keeping its record current.

### The Settings toggle and the switch

**Bring models back after a restart** in Settings is
`restart_recovery.enabled` in `skulk.yaml` (`RestartRecoveryConfig`, on by
default, synced across the cluster). It is read when a master is created
(`_restart_recovery_restores_placements` in `main.py`), so a change applies
from the next restart. Turned off, a cold start still restores the terminal
proposal history but requests no placements, the seeded count is 0, and nodes
keep recording what runs, so turning it on again works at the next restart. A
`skulk.yaml` that cannot be read keeps the default, on.

`SKULK_NO_RESTART_RECOVERY=1` turns the whole feature off at launch: the node
keeps no record, publishes no advert, and its master starts with the empty
cold start of a bare `Master`.

### The dashboard banner

While `restart_recovery_pending` is set, `GET /state` carries
`restartRecoveryPlacements`, and the dashboard's `RestartRecoveryBanner`
shows "Bringing back N models after the restart", or "Restarting: waiting for
the machines to rejoin before bringing models back" while the count is still
unknown. It shows nothing when the count is 0. The banner exists so an
operator who opens the dashboard right after a restart does not start placing
models by hand. Models that cannot come back appear in the failure history,
not in the banner.

### A model returns with its own machine

Restart recovery only runs on a cold start. The other case is one machine of a
running cluster restarting: the master survives, removes that machine's
placements once it has been silent for the liveness timeout (30 seconds, see
[Cluster membership](./cluster.md)), and the machine comes back under a new
`NodeId` that nothing ties to the old one. The models it ran would stay gone.

**Stamping machines on placements.** When the master places an instance it
records each machine's install ID in `BaseInstance.host_install_ids`
(`place_instance` in `master/placement.py`). For an exact instance a caller
built, `_create_requested_instance` overwrites whatever the caller sent with
the master's own view. The stamp is what lets a later master, which may never
have seen the old node's identity on telemetry, recognize the same machine.
Telemetry identity is published only once a minute, so a master that started
seconds before a node died may never have heard it; the stamp is required,
and telemetry is only a fallback for instances without one.

**Keeping departed placements.** In each planning pass, before anything awaits,
`_departed_placement_events` reads the ordinary instances that the pass's
dead-node cleanup is tearing down for node loss and keeps each as a
`DepartedPlacement` (`recovery/departures.py`): the intent, the engine order
the launch named, `departed_at`, and `other_copies`, the number of ordinary
copies of the same model and width that kept running. The list lives in
`State.departed_placements`, set whole by `DepartedPlacementsChanged`, oldest
first and at most 32 entries. Failover carries it. The steward's placement
and any placement with a machine that cannot be named by install ID are not
kept.

**Placing it again.** Once the teardown has been applied and every machine of
the placement is connected again (a node being timed out in the same pass does
not count as back), the master places the model on exactly those machines,
with every other node excluded, through the same placement path restore uses.

**The once-only rule.** Each entry ends after at most one outcome:

- placed again on its machines;
- dropped when its machines do not return within 10 minutes (`DEPARTURE_GRACE`);
- dropped as soon as more copies of that model and width run than
  `other_copies`, because someone placed it again; this is checked while the
  machine is still away too, so a copy someone placed and then stopped does
  not bring the model back later;
- reported once as `placement_failed` ("Could not bring back *model* when its
  machine returned: *reason*") when it is no longer in the catalog, when a
  `PlacementError` persists for 60 seconds after the machine was seen back
  (`RETURN_SETTLE_SECONDS`, because a just-started machine may still be
  freeing memory or reporting only part of what it can do), or when node
  information is still missing after 300 seconds.

The model is never moved to another machine, and nothing is stopped to make
room. Nothing is kept or placed while `restart_recovery_pending` is set, since
a cold restore does its own accounting; with the Settings toggle off or
`SKULK_NO_RESTART_RECOVERY=1`, a carried list is cleared and nothing is kept.

## Where the code is

| Module | What it does |
|---|---|
| `recovery/record.py` | `ClusterIntentRecord` and `RecoveryStamp`; `placement_intent_of` and `derive_cluster_intent` (view to record); `carry_departed_placements`; `restored_steward_proposals`; durable `write_record` and tolerant `read_record`; `RestartRecoveryRecordResponse`. |
| `recovery/recorder.py` | `ClusterIntentRecorder`: the 5-second check, 5-minute re-stamp, writability rule, advert publishing; `own_addresses`. |
| `recovery/fetch.py` | `fetch_peer_record` and `candidate_addresses`: fetching a peer's record and checking who answered. |
| `recovery/restore.py` | Pure helpers for a cold restore: `record_sources`, `awaited_peers`, `unrestored_intents`, `intent_nodes`, `restore_failure_event`, the 120 s and 300 s waits. |
| `recovery/departures.py` | Pure helpers for a machine's return: `departures_of`, `add_departures`, `hosts_back`, `running_copies`, `return_failure_event`, the 32-entry limit and 60 s settle. |
| `shared/types/restart_recovery.py` | `PlacementIntent`, `DepartedPlacement`, `RestartRecoveryAdvert` (shared with `State` and telemetry). |
| `master/main.py` | `Master.__init__` (cold-start seed), `_choose_restart_recovery_record`, `_restart_recovery_events`, `_restore_recorded_placements`, `_place_restored_intent`, `_departed_placement_events`, and their place in `_plan`. |
| `master/placement.py` | `place_instance` stamps `host_install_ids`. |
| `main.py` | Starts the recorder, reads the record and the Settings toggle, publishes adverts. |
| `api/main.py` | `GET /v1/internal/restart-recovery/record` and `_require_cluster_peer_read`. |
| `shared/session_carryover.py` | Carries the restore flag, count, plan and departed placements across failover. |
| `store/config.py` | `RestartRecoveryConfig`. |
| `dashboard-react/src/components/status/RestartRecoveryBanner.tsx` | The banner. |

## What it stores

| What | Where | Owner |
|---|---|---|
| The record: placement intents, proposal history, freshness stamp | `SKULK_DATA_HOME/recovery/cluster-intent.json`, owner-only, per node | `ClusterIntentRecorder` on every node; never an input to `apply()` |
| Latest advert per node | `TelemetryView.node_restart_recovery`, memory | Every node, from `TELEMETRY` |
| `restart_recovery_pending` | Replicated `State` | The master: set in the cold-start seed, cleared by `RestartRecoveryCompleted` |
| `restart_recovery_placements`, `restart_recovery_intents` | Replicated `State` | The master, through the seed and `RestartRecoveryStarted` |
| `departed_placements` | Replicated `State` | The master, through `DepartedPlacementsChanged` |
| `BaseInstance.host_install_ids`, `excluded_install_ids` | Replicated `State`, on each instance | The master, at placement |
| Remaining intents, observed peers, unfetchable peers, accounted instances, deadlines | Memory, in the master | `Master`; a promoted master rebuilds from the replicated plan |
| Install IDs seen, departure times | Memory, in each recorder | `ClusterIntentRecorder` |

## How it connects

- **Topics**: `TELEMETRY` carries the adverts and the node identities that map
  install IDs to node IDs. `GLOBAL_EVENTS` carries the seed and the events
  below. See [Networking and routing](./networking.md).
- **Events**: `StateSnapshotHydrated` (the seed), `RestartRecoveryStarted`,
  `RestartRecoveryCompleted`, `DepartedPlacementsChanged`,
  `StewardActionProposalChanged`, `InstanceFailureRecorded`, and the ordinary
  instance creation events. See [State and events](./state-and-events.md).
- **Commands**: restore and returns build `PlaceInstance` internally; nothing
  is sent on `COMMANDS`.
- **Endpoints**: `GET /v1/internal/restart-recovery/record` (peer fetch);
  `GET /state` (`restartRecoveryPending`, `restartRecoveryPlacements`,
  failure history); `PUT /config` (the Settings toggle). See the
  [API guide](../api-guide.md).
- **Placement**: `place_instance` and the steward placement path; exclusions by
  install ID. See [Placement and memory](./placement-and-memory.md).
- **Cluster membership**: the settle grace, liveness timeout and dead-node
  cleanup that decide when placements are torn down. See
  [Cluster membership and election](./cluster.md).
- **Stable identity**: `node_install_id`. See
  [Operator identity](./operator-identity.md).
- **Steward**: the proposal history it restores, and the steward placement it
  leaves to the steward's own rule. See [Steward](./steward.md).
- **Dashboard**: the banner and the Settings toggle. See
  [Dashboard](./dashboard.md).

## Rules it keeps

- **A restart never re-arms an action.** Every restored steward proposal is
  terminal, so a stale record cannot cause anything nobody approved since.
- **No node overwrites its record while a restore is owed.** The cluster's
  nearly empty view during a cold start would otherwise erase what the
  restore needs.
- **The freshest confirmed record wins.** Comparing `written_at`, re-stamped
  every 5 minutes, keeps a node that was offline for days from bringing back
  an old layout.
- **The answering node must be the node asked.** A fetched record is used
  only if the response names the expected node, so a shared address cannot
  supply another node's record.
- **Nothing is placed twice.** Existing instances, pending reservations and a
  replicated plan account for intents before anything is requested, so a
  master change mid-restore does not duplicate models.
- **Dying instances never satisfy an intent.** Otherwise a master promoted
  after its predecessor died would count placements about to vanish.
- **Restore and returns never stop anything to make room.** They add models
  only where capacity exists; reshaping a running cluster is the operator's
  decision.
- **A returning model goes back to its own machines, once.** It is never moved
  elsewhere, and it is not brought back after someone placed it again.
- **Machines are named by install ID, never by node ID.** Node IDs last one
  process.
- **Failures are reported once, where operators already look.** Every model
  that cannot come back gets one `placement_failed` record in the failure
  history.

## Limits

- **Placements only, not running work.** In-flight requests, tasks and runner
  states are not restored. Models reload from disk or the store after a
  restore.
- **The steward is outside both mechanisms.** Its own placement rule brings it
  back.
- **A model that does not fit is not retried.** A cold restore reports a
  `PlacementError` at once; a machine's return retries it for only 60
  seconds.
- **The waits are bounded.** A cold multi-node restore waits at most 120
  seconds after the settle grace for adverts and machines, then restores from
  the best record it has. A machine away longer than 10 minutes does not get
  its models back.
- **At most 32 departed placements** are kept; the oldest leaves first.
- **A machine that was never identified cannot be recognized.** A placement
  whose machine had no known install ID restores where the planner chooses,
  and is not kept for a return.
- **Records are local and unencrypted beyond file permissions.** On POSIX the
  file is owner-only; on Windows it is as private as the account's Skulk home.
- **Knobs**: Settings **Bring models back after a restart**
  (`restart_recovery.enabled`), `SKULK_NO_RESTART_RECOVERY=1`. The timings
  (5 s check, 5 min re-stamp, 60 s settle, 120 s advert wait, 300 s
  information wait, 10 min departure grace, 60 s return settle) are code
  constants. More detail is in the
  [reference](../architecture-reference.md).
