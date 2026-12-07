---
id: state-and-events
title: State and events
---

<!-- Copyright 2025 Foxlight Foundation -->

Every node in a Skulk cluster needs the same answer to "what has the cluster
agreed has happened": which models are placed where, which runners are up,
which requests are in flight. Skulk keeps that answer as one shared `State`,
built by applying an ordered list of **events** (records of decisions, in the
past tense) with a pure function. The elected master is the only node that puts
events in order; every other node receives the same ordered list and applies
it, so all nodes hold the same view without a separate replication protocol.

## How it works

### Commands in, events out

Two kinds of message change the cluster, and the difference matters:

- A **command** is a request, named in the imperative (`PlaceInstance`,
  `DeleteInstance`, `TaskFinished`, `SetTracingEnabled`). Any node can send
  one on the `COMMANDS` topic. Only the master acts on it. Commands are never
  stored: they are questions, not history.
- An **event** is a decision or fact, named in the past tense
  (`InstanceCreated`, `TaskStatusUpdated`, `RunnerStatusUpdated`,
  `TaskDeleted`). Once the master has given it an index it is immutable
  history.

The master's command processor (`Master._command_processor` in
`master/main.py`) handles commands one at a time. For each command it works out
the events that follow (a placement, a task, a deletion) and hands them to the
same local event path every other producer uses. Download, staging,
configuration and node-restart commands, which need no shared decision, go on
`DOWNLOAD_COMMANDS` instead and are handled directly by the nodes that receive
them.

### The path of one event

```mermaid
flowchart LR
  P["Producer<br/><sub>worker, API, or the<br/>master's own planner</sub>"] --> ER1["EventRouter<br/><sub>sequence, retain,<br/>retry</sub>"]
  ER1 -- "LOCAL_EVENTS" --> M["Master<br/><sub>filter, order, index,<br/>apply, log</sub>"]
  M --> Log[("Event log<br/>on disk")]
  M -- "GLOBAL_EVENTS" --> ER2["EventRouter<br/><sub>on every node</sub>"]
  ER2 --> W["Worker apply()"]
  ER2 --> A["API apply()"]
```

1. **A producer sends an event.** Workers, the API and the master itself each
   get an event sender from the node's `EventRouter` (`routing/event_router.py`).
   Each sender is its own **source** with its own sequence counter, so events
   from one source keep their order. The router refuses, before it gives out a
   sequence number, any event that is not a durable control event (see the
   allowlist below) and any event whose encoded frame is over the transport's
   8 MiB budget less 4 KiB of headroom; the producer gets a `ValueError` for an
   oversized one.
2. **The router keeps it until the master confirms it.** The event goes out on
   `LOCAL_EVENTS` and stays in the router's outbox. Losing an event here would
   leave a permanent hole in that source's sequence at the master, blocking
   every later event from the same source, so the router never drops one. It
   retries unconfirmed events with backoff and bounds how much it holds (see
   [Local delivery and receipts](#local-delivery-and-receipts)).
3. **The master orders it.** `Master._event_processor` accepts only events from
   its own session. It puts each source's events back in sequence
   (`MultiSourceBuffer` in `utils/event_buffer.py`) and releases them in order.
   An event that is not on the allowlist is refused before ordering: its
   sequence number is marked as skipped so later events from that source are
   not held up, and a warning names it (at most once a minute per source and
   type). A task status, delete or failure event for a task that is no longer
   in `State` is dropped as a no-op rather than indexed.
4. **The master indexes, applies, logs and broadcasts.** Each released event
   gets the next index (the event log's length), is applied to the master's own
   `State`, appended to the disk event log, and published on `GLOBAL_EVENTS`.
   Every so often the master also writes a snapshot and compacts the log.
5. **Every node applies it.** Each node's `EventRouter` accepts events on
   `GLOBAL_EVENTS` only from its session's master, puts them in index order
   (`OrderedBuffer`), and hands each one to the node's consumers: the worker and
   the API each call `apply()` on their own copy of `State`. Seeing its own
   event come back is also how the router knows the master has it, so the echo
   releases the event from the producer's outbox.

The master does not see its own decisions until they come back through this
path. Commands are processed serially, but their events reach `self.state` on a
separate task. So the master keeps a few local views that run ahead of `State`
for decisions that must not be made twice from the same stale view: pending
instance reservations (so two placements cannot spend the same memory), pending
native audio task reservations, its ordered copies of engine orders, trust
decisions and custom model cards, and sets that make repair re-placement happen
at most once per instance. These are master-local and are not carried across an
election.

### State and the pure `apply()`

`State` (`shared/types/state.py`) is one Pydantic model holding everything
every node needs: placed instances, runner statuses, tasks, durable download
outcomes, the topology graph, connectivity maps, tracing, engine orders, steward
proposals and a few bounded histories. It is strict and refuses unknown fields
(`extra="forbid"`), so a node cannot quietly accept a state written by a
different build. It is treated as immutable: nothing mutates it in place, and
`apply()` returns a new `State` built with `model_copy`. The model is not
declared `frozen`, so this is a convention every call site keeps, not something
Pydantic enforces.

`apply(state, indexed_event)` in `shared/apply.py` is a pure function. It
checks that the event's index is exactly one past `last_event_applied_idx` and
asserts if it is not, then dispatches on the event type and stamps the new
index. Some event types change nothing in `State` and pass straight through:
preparation requests and results, engine package change requests and results,
custom model card events, trace events and a few others. Those still go through
the log because other parts react to them in order (a worker starts preparing
an engine when it sees the request; the master's custom card view updates from
the card event).

A few apply rules are worth knowing because they keep `State` bounded:

- `InstanceDeleted` also removes that instance's runner records and engine
  package memory figures. A late `RunnerStatusUpdated` for a runner that no
  longer belongs to any instance is ignored, so teardown cannot leave runner
  records behind.
- `NodeTimedOut` removes the node from the topology and removes every instance
  with a rank on it, with their runners and tasks, plus the node's downloads,
  `last_seen` and connectivity maps. It carries the signal ages the master
  used to decide (see [Cluster](./cluster.md) for how liveness is judged).
- `TopologyEdgeDeleted` removes a node that was only ever an edge endpoint
  (never published its own information) once nothing points at it any more,
  so a peer that died before joining does not linger.
- `StateSnapshotHydrated` replaces the whole state with the snapshot it
  carries, keeping only completed and failed downloads from it.

### What goes in the log and what does not

Not everything a node knows is cluster state. Skulk splits it in two:

- **Durable control events** are decisions or facts that must be ordered and
  replayed: placements, tasks, runner status, topology edges, timeouts,
  tracing, trust and engine order changes, steward proposals, restart recovery
  progress, custom card changes and similar.
- **Observations** are each node's latest readings: memory, GPUs, disk,
  heartbeats, downloads in progress, installed models. They travel on the
  `TELEMETRY` topic, latest value wins, into each node's in-memory
  `TelemetryView`. They are never logged or replayed.

`is_persistable_control_event()` in `shared/types/events.py` is the allowlist
that draws the line. It names the durable event types, and for the two envelope
events it looks inside:

- `NodeGatheredInfo` is durable only when it carries a **connectivity**
  reading: network interfaces, Thunderbolt identifiers, Thunderbolt connections
  or Thunderbolt bridge status. These stay ordered because `apply()` builds the
  topology graph from them (RDMA edges, bridge cycles) and placement reads them.
  Every other reading belongs on telemetry.
- `NodeDownloadProgress` is durable only for `DownloadPending` (a rare reset or
  start decision that clears an older outcome), `DownloadCompleted` and
  `DownloadFailed`. `DownloadOngoing` is still decodable so old logs replay, but
  apply ignores it and producers send progress as telemetry.

Output payloads (`ChunkGenerated`, `InputChunkReceived`, `TracesCollected`,
`TracesMerged`) are event types too, but they are not on the allowlist. They
stay decodable for runner IPC, and both the router and the master refuse them.
Tokens, media and traces travel on the data plane instead.

The log is meant to record history, not heartbeats. A worker forwards a
connectivity reading only when it differs from the last value the master
confirmed (or the value already in flight); the event router owns retries, so
an unchanged reading never occupies the outbox twice. Periodic identical events
would fill the replay tail that joining nodes must consume. As a backstop, the
master warns when the log keeps growing while the cluster is idle: more than 60
events a minute over a 60-second window with no tasks and no active downloads,
at most once every five minutes (`EventLogGrowthMonitor`).

Downloads show how the split works in practice. `State.downloads` keeps only
each node's terminal outcome per model. Live progress lives in the telemetry
view, and readers (the master's planner, the worker, `GET /state`, node health)
use one overlay of the two (`TelemetryView.effective_downloads`). Every download
attempt has an opaque identity shared by its telemetry and its terminal event,
so a late telemetry sample cannot override an outcome that is already logged.
The download coordinator itself is described in
[Model store and downloads](./model-store.md).

### Local delivery and receipts

The router's outbox is bounded, and a producer blocks rather than letting
storage grow without limit:

- Each producer's sender queues at most one event, and the `LOCAL_EVENTS`
  topic hands frames off without buffering.
- The outbox holds at most 256 events or 16 MiB, whichever comes first. A
  single event larger than the byte limit is admitted alone. A producer that
  reaches the limit waits until an echo frees room.
- Unconfirmed events are re-sent with backoff starting at 5 seconds and capped
  at 30, at most 16 per pass, oldest first so sequence gaps are repaired first.
  After six attempts the router logs a warning but keeps the event.
- An event re-submitted while it is still in flight does not get a second
  sequence number.

Some events never come back as an echo: a stale task update the master
deliberately skipped, or a refused event. Without another signal the router
would retry them for ever. So after each retry pass it sends one
`LocalEventReceipt` request per retried source on `LOCAL_EVENT_RECEIPTS`. The
master answers (`Master._local_receipt_processor`) with how far it has consumed
that source (`through_idx`, counting skipped events) and its current log length
(`next_global_idx`). It answers only requests from the peer that authenticated
the message, for its own session, and the router accepts a response only from
its session's master. A response releases every retained event at or below
`through_idx`.

The master reports a source's consumed prefix only after the whole released
batch has been applied, logged and broadcast. When the master is on the same
node as the producer, it does not wait for a network round trip: it calls the
local router directly (`EventRouter.acknowledge_master_consumption`), and the
router's own `LOCAL_EVENTS` and `LOCAL_EVENT_RECEIPTS` traffic to a local master
skips peer egress entirely. That keeps a node's own no-op events retiring even
while its outbound network queue is blocked.

A receipt also says how long the master's log is. That is a second, separate
repair: if this node's applied index is behind `next_global_idx` (it missed
some broadcasts), the router asks for a replay with `RequestEventLog` from its
current position. It keeps asking, with backoff from 0.5 seconds up to 10,
until it reaches that target, even after every local event has been released
and even if a request or the final replay frame is lost.

Receipts are disposable metadata and must never stall the node's shared network
receive loop. Each receipt subscription holds at most 256 frames of at most
4 KiB each and coalesces frames for the same origin, kind, requester, source and
session, keeping the larger counters, so an older response arriving late cannot
erase a newer replay target. A full queue evicts its oldest frame, and ordinary
retry repairs the loss. Receipts never enter `State` or the event log.

### The event log, snapshots and compaction

The master's log is a `DiskEventLog` (`utils/disk_event_log.py`) under the
event log directory (`event_log/master` in the Skulk data home): an append-only
file of length-prefixed msgpack records with absolute indices, so the index of
an event never changes when older events are discarded. Each new log rotates
any leftover file from an earlier session into a zstd archive; at most five
archives and 1 GiB of them are kept.

Every 10,000 events, and once more when the master stops, the master writes a
zstd-compressed snapshot of `State` (`utils/state_snapshot_store.py`, the
newest three kept) and then compacts the log down to the last 10,000 events
before that snapshot. The overlap is deliberate: a follower that bootstrapped
from a recently served snapshot can still fetch the events after it even if
another snapshot was written before its replay request arrived. If the retained
tail cannot be read back completely, compaction refuses and leaves the log as
it was, because writing a partial tail would put the log's length behind the
master's state index.

Disk trouble never stops the master. If a write fails (a full disk being the
usual case), or free space on the log's volume drops below 2 GiB (checked every
1,024 appends), the log drops into a counting-only mode with one critical log
line: indices keep advancing so followers stay coherent, but nothing more is
written and replay from disk is no longer available until the node is restarted
with free space.

Every API node also keeps its own `DiskEventLog` of the events it applies, under
`event_log/api`. It backs `GET /events`, a debugging view of what this node has
seen. It is compacted to its newest 20,000 events once the active file passes
256 MiB, and starts fresh when the session changes.

### A node joining: snapshot plus retained tail

```mermaid
sequenceDiagram
  participant F as Joining node (EventRouter)
  participant M as Master
  F->>M: StateSyncMessage request (STATE_SYNC_MESSAGES)
  M-->>F: StateSnapshot (state, index N) + config
  F->>F: hydrate: StateSnapshotHydrated at index N
  F->>M: RequestEventLog(since N+1) (COMMANDS)
  M-->>F: retained events from N+1, paced (GLOBAL_EVENTS)
```

A node's `EventRouter` starts by asking for the current state on
`STATE_SYNC_MESSAGES` (`EventRouter._bootstrap`). It tries three times, one
second each. The master (`Master._state_sync_processor`) answers from its
in-memory `State`, not from a disk snapshot, and attaches its sanitized
configuration so the joining node can adopt the cluster's settings (the store
address and a non-blank Hugging Face token ride along; see
[Model store and downloads](./model-store.md)). The router accepts a response
only if it is addressed to it, belongs to its session, and comes from the
session's master. It then delivers the snapshot to its consumers as a
`StateSnapshotHydrated` event at the snapshot's index, and asks for the rest
with `RequestEventLog` from the next index.

A snapshot at index -1 means "nothing has happened yet" and is not delivered;
the node simply replays from 0. If no response arrives, the node also replays
from 0.

The master serves replays on one background worker (`_serve_event_log_replay`)
so a replay never holds up command processing. Overlapping requests are merged
into one pass from the lowest requested index; a request already covered by the
pass in progress is not repeated. Each pass sends at most 10,000 events, in
chunks of 32 a quarter of a second apart, so a large replay cannot flood a
slower node's queues. Replay goes out on `GLOBAL_EVENTS`, so every node sees it
and drops the indices it already has.

If a node receives an event whose index skips ahead, its router waits for the
gap and, if nothing fills it, asks for a replay from the first missing index
(backoff from 0.5 seconds up to 10). If two different events arrive claiming
the same index, it discards its buffered tail from that index and asks for an
authoritative replay.

### A new master takes over the state

The master's place in the order is the **session**: a `SessionId` is the master
node's ID plus the election clock. Every event and receipt carries one, and
every node ignores events from any session but its own. When an election
produces a new master, each node replaces its event router, worker and API with
fresh ones bound to the new session; the new master starts a fresh event log at
index 0. (The election itself is described in [Cluster](./cluster.md).)

Starting the new session empty would lose every placement: the replacement
workers would see no instances and bring no models back up. (Their runners are
restarted either way, because a change of master replaces every worker; see
[Workers and runners](./workers-and-runners.md).) So the promoted node seeds the new
session from its own last replicated view, which it already held as a follower
(the worker's `State`, or the API's on a node with no worker).
`seed_state_for_new_session()` in `shared/session_carryover.py` decides what
carries across:

| Carried | Why |
|---|---|
| `instances` | Placements survive failover. Workers create fresh runners for them through their ordinary plan loop, so serving resumes after a model reload. |
| `downloads`, completed only | Bytes on disk are durable facts. Failed outcomes belonged to the old session's download coordinator, which restarts. |
| `instance_failures` | An election must not make a failed placement look as if it never happened. |
| `node_network`, `node_thunderbolt`, `node_thunderbolt_bridge`, `thunderbolt_bridge_cycles` | Avoids a window where placement has no connectivity information. Gossip refreshes them within seconds. |
| `last_seen`, re-stamped to now | Every carried node gets a fresh liveness clock. One that never comes back is timed out normally instead of lingering as a phantom; one that is still there keeps refreshing. |
| `tracing_enabled`, trust approvals, `model_engine_orders` | Cluster settings and security decisions with no tie to one session. |
| `steward_action_proposals` | Bounded audit history; the new master resumes actionable approved or dispatched proposals (see [Steward](./steward.md)). |
| `engine_package_needs` | Memory an engine package said a carried placement takes; the placement carries with the same runners. |
| `restart_recovery_*`, `departed_placements` | An unfinished restore or a model waiting for its machine passes to the new master (see [Restart recovery](./restart-recovery.md)). |

| Dropped | Why |
|---|---|
| `tasks` | In-flight requests died with the old session's plumbing. Carrying them would start cancel loops against runners that no longer exist. |
| `runners` | They describe processes the session change tears down. Stale "ready" entries would confuse runner readiness gates. |
| `topology` | Liveness must come from live connections, not a picture that still shows the dead master connected. |
| `last_event_applied_idx` | Set fresh when the seed is indexed. |

The node's `TelemetryView` (memory, GPUs, identities) is owned by the node, not
the master, so it survives the election untouched and the new master is not
blind about resources.

The seed is not simply assigned as the master's starting state. The master
indexes it as the **first event of the new session**, a logged
`StateSnapshotHydrated` at index 0 (`Master._index_seed_event`), before it
serves any state sync. A seed held only as a starting state at index -1 would
look exactly like "nothing has happened yet", which routers deliberately do not
hydrate, and a node that bootstrapped in that instant would lose it. As an
event, every node gets it through exactly one path: inside the snapshot if it
bootstraps later, or as live event 0 if it bootstrapped against the empty
pre-seed state (including the promoted node's own worker). A cold start is
seeded the same way whenever its starting state holds anything: trust
approvals, engine orders this node saved, or (whenever restart recovery is
enabled) the pending-recovery flag and restored steward history.

A node that wins an election without ever having applied an event (it rebooted
and won before it hydrated) has nothing to carry. With restart recovery enabled
it restores from its on-disk record instead
([Restart recovery](./restart-recovery.md)); otherwise it starts empty. A node
with no view cannot resurrect a cluster it never saw.

Instances with a rank on the dead master are carried like the rest and removed
once live topology confirms the node is gone. For the first 60 seconds of a
session the master does not act on topology absence at all
(`TOPOLOGY_SETTLE_GRACE_SECONDS`), because the topology starts empty and is
rebuilt from connection gossip; acting sooner would delete the placements the
seed just preserved.

Open requests cannot survive a session change. Each API node, on reset, fails
every still-open command stream directly before discarding its queues, so a
caller gets an error rather than waiting for its own timeout (see
[Text inference](./text-inference.md)).

### When a placement fails: the retained failure record

A model that disappears needs an explanation after its instance and task
records are gone. `State.instance_failures` keeps one.

- A worker that gives up on an instance sends `FailInstance` instead of an
  ordinary delete: after repeated runner crashes, a wedge, an unresponsive
  spawn, a model identity rejection, a failed engine install, a terminal
  download failure or a placement it cannot carry out.
- The master handles `FailInstance` by emitting `InstanceFailureRecorded` while
  the placement still exists, then the ordinary teardown (`InstanceDeleted`).
  Because both come from the master's single event source, the failure is
  always indexed before the delete.
- Node loss does the same: the plan loop emits a `node_unavailable` failure
  (`dead_node_instance_failure_events`) before `InstanceDeleted` or
  `NodeTimedOut` removes the placement. Repair paths that end in teardown (a
  memory or engine refusal chain that runs out, a download failure recovery)
  record a failure too, and so does a placement the master refuses after the
  API already acknowledged its instance ID, so a caller holding that ID can see
  why nothing appeared.
- A clean operator stop (`DeleteInstance`) records nothing. Failure history is
  for failures.

Each record (`InstanceFailure` in `shared/types/worker/instances.py`) holds a
stable category, a bounded operator-safe message (at most 2,048 characters,
never prompts or generated content), the instance and model identities, an
optional system role, up to 64 assigned nodes in canonical order, and the
master's UTC time of acceptance. Any instance, model or node identifier over
256 UTF-8 bytes is stored as a `sha256:` reference instead, and a non-string
node identity is refused on replay rather than rewritten. `apply()` puts the
newest record first, replaces an older record for the same instance, and keeps
at most 64. These bounds mean repeated failures can never grow `State` or block
a teardown or a state sync. `GET /state` exposes the history, and the steward
reads it to explain why a model vanished.

Stranded requests use the same ordering trick. Each planning pass emits
`TaskFailed` for any in-flight API task whose instance is gone or being torn
down, before the `InstanceDeleted` or `NodeTimedOut` that would remove the task
from `State`. `TaskFailed` marks the task failed, so it is emitted at most once.
The API turns it into a terminal error on that request's stream.

## Where the code is

| Module (under `src/skulk/`) | What it does |
|---|---|
| `shared/types/state.py` | The `State` model and its field rules. |
| `shared/apply.py` | `apply()` and `event_apply()`: the pure event-to-state function. |
| `shared/types/events.py` | Every event type, the `Event` union, `IndexedEvent`, the forwarder envelopes and the durable allowlist `is_persistable_control_event()`. |
| `shared/types/commands.py` | Every command, the `Command` and `DownloadCommand` unions, `ForwarderCommand`. |
| `shared/types/state_sync.py` | `StateSnapshot`, `StateSyncMessage` and `LocalEventReceipt`. |
| `master/main.py` | `Master`: command processing, event ordering and indexing, receipts, state sync, replay, snapshots and compaction, failure records, the log growth monitor. |
| `routing/event_router.py` | `EventRouter`: per-source sequencing, the bounded retained outbox, retries, receipt handling, bootstrap, ordered release and replay requests. |
| `routing/router.py` | Topic routing: the self-master shortcut for local events and receipts, rendezvous admission on `LOCAL_EVENTS`, coalescing receipt subscriptions. |
| `routing/topics.py` | The topic definitions for `COMMANDS`, `LOCAL_EVENTS`, `GLOBAL_EVENTS`, `LOCAL_EVENT_RECEIPTS` and `STATE_SYNC_MESSAGES`. |
| `utils/event_buffer.py` | `OrderedBuffer` and `MultiSourceBuffer`: resequencing, skips and conflicting-duplicate detection. |
| `utils/disk_event_log.py` | `DiskEventLog`: append-only log with absolute indices, compaction, archives and degraded mode. |
| `utils/state_snapshot_store.py` | `StateSnapshotStore`: compressed state snapshots on disk. |
| `shared/session_carryover.py` | `seed_state_for_new_session()`: what a promoted master keeps. |
| `main.py` | `Node._elect_loop`: replaces the event router, worker and API on a new session and builds the promoted master's seed. |
| `shared/types/worker/instances.py` | `InstanceFailure` and its bounds. |

## What it stores

| What | Where | Owner |
|---|---|---|
| `State` | In memory, one copy in each worker and API, plus the master's own | Changed only by `apply()` |
| The master's event log | `event_log/master/events.bin` in the Skulk data home, with up to five zstd archives (1 GiB total) from earlier sessions | Master |
| State snapshots | `event_log/master/snapshots/`, newest three, zstd JSON | Master |
| The API's diagnostic event log | `event_log/api/`, compacted at 256 MiB to 20,000 events | Each API node |
| Retained local events | In memory, in each `EventRouter`'s outbox, at most 256 events or 16 MiB | Each node's event router |
| Consumed prefixes per source | In memory, in the master | Master |
| Pending reservations and ordered views | In memory, in the master; not carried across an election | Master |

The `State` fields this page owns are `last_event_applied_idx` (the index of the
last applied event), `tasks`, `runners`, `instances` (placement itself is in
[Placement and memory](./placement-and-memory.md)), `downloads` (terminal
outcomes only), `last_seen` (the time of each node's last indexed event: not a
heartbeat, and stale by design for a healthy node that has nothing new to log),
`instance_failures`, `topology` and the connectivity maps. The full field list
is in the [reference](../architecture-reference.md#state).

The on-disk log and snapshots are for replay to followers and for inspection.
No node reloads its own `State` from them when it restarts: a restarting node
rejoins the live session and bootstraps from the master like any other.

## How it connects

| Topic | Direction | Carries |
|---|---|---|
| `COMMANDS` | Any node to the master | `ForwarderCommand`, including `RequestEventLog` replay requests |
| `LOCAL_EVENTS` | Each node to the master | `LocalForwarderEvent`: an event, its source and sequence number, and session |
| `GLOBAL_EVENTS` | Master to every node | `GlobalForwarderEvent`: an event, its index, and session |
| `LOCAL_EVENT_RECEIPTS` | Both ways | `LocalEventReceipt` requests and master responses |
| `STATE_SYNC_MESSAGES` | Both ways | Snapshot requests and responses with configuration |
| `DOWNLOAD_COMMANDS` | Master, API or node to nodes | Download, staging, configuration and restart commands that are not ordered through the log |

The full lists of events and commands are in the reference
([Events](../architecture-reference.md#events),
[Commands](../architecture-reference.md#commands)).

Other parts and how they meet this one:

- [Cluster](./cluster.md): the election that creates a session, and the
  liveness rules behind `NodeTimedOut`.
- [Networking](./networking.md): the libp2p topics these messages ride.
- [Placement and memory](./placement-and-memory.md): the decisions the master
  turns into `InstanceCreated`, `InstanceDeleted` and repair events.
- [Workers and runners](./workers-and-runners.md): the worker applies events,
  plans from `State`, and sends `RunnerStatusUpdated`, `FailInstance` and
  `RefuseInstancePlacement`.
- [Model store and downloads](./model-store.md): download outcomes and
  `StagedModelEvicted`.
- [Restart recovery](./restart-recovery.md): the cold-start seed, restore
  progress, and departed placements.
- [Steward](./steward.md): proposals stored in `State` and carried across
  failover.
- [Diagnostics](./diagnostics.md): `GET /state`, `GET /events`, and the node
  health summary built from `State` and telemetry.
- [Operator identity](./operator-identity.md): keeps its own signed log and
  encrypted store; none of it is ever in `State` or the event log.

Endpoints: `GET /state` returns this API node's `State` with live telemetry
overlaid. `GET /events` streams this API node's diagnostic event log. Both are
in the [API guide](../api-guide.md).

## Rules it keeps

- **Only the master indexes events.** One writer makes one order, and one order
  is what lets every node arrive at the same `State`.
- **`State` changes only through `apply()`.** If something is not in an event,
  it is not cluster state, and a node that applies the same events in the same
  order gets the same result.
- **Events apply strictly in index order.** `apply()` asserts that each event
  is the next one, so a gap is a loud failure, never a silently skipped
  decision.
- **Only durable control events enter the log.** Telemetry, output and trace
  payloads are refused before they get a sequence number or an index, so the
  log stays a record of decisions and replay stays small.
- **A producer's event is never silently dropped.** A lost event would leave a
  permanent hole in that source's order at the master, so the router keeps it,
  retries, and applies backpressure instead.
- **Retention is bounded, and backpressure goes to the producer.** The outbox,
  the receipt queues and the failure history all have fixed limits, so a
  partition or a failure storm cannot grow memory without limit.
- **Receipts are progress hints, not state.** They release retained events and
  start replays; they never enter `State` or the log, and stale ones cannot
  move progress backward.
- **Nodes accept events, snapshots and receipt responses only from their
  session's master.** An old master or another node cannot write into a
  session's history.
- **A promoted master carries durable facts and drops session-scoped ones.**
  Placements, completed downloads, failure history and settings survive an
  election; tasks, runners and topology do not, because they describe things
  that did not survive it.
- **The seed is an indexed event, not a starting value.** That gives every node
  exactly one way to receive it, whatever moment it bootstrapped.
- **A failure is recorded before the teardown it explains.** The record is
  emitted while the instance still exists, so its model and nodes can be
  captured.
- **Disk trouble never stops ordering.** The log degrades to counting-only and
  says so, rather than failing the master.
- **Same build everywhere.** `State`, events and commands are strict and refuse
  unknown fields. There is no compatibility shim between builds, so every node
  must run the same build before it serves work.

## Limits

- **No snapshot for a running follower that falls too far behind.** A node
  receives a snapshot only when it bootstraps. If a running node later asks for
  events older than the master's retained tail (more than about 10,000 events
  behind the last snapshot), the master serves from the oldest event it still
  has and logs a warning; the missing range is not repaired, and the node keeps
  asking. Re-bootstrapping (a restart, or a new session) fixes it.
- **A failed bootstrap replays from 0.** If the master does not answer the three
  one-second snapshot requests, the node asks for the log from index 0, which
  has the same limit once the log has been compacted.
- **Disk snapshots are not read back.** The master writes them and compacts
  against them, but state sync is served from memory and nothing loads a disk
  snapshot at startup.
- **Commands are not durable.** A command is handled once by whichever master
  receives it. A command lost in a master change is not retried by this layer;
  commands carry no session and are not logged.
- **Master-local views are lost in an election.** Pending reservations, the
  once-only repair sets and repair lineages start fresh on a new master. Each is
  still bounded.
- **`last_seen` on the master can differ from the followers' copy.** The master
  applies a `NodeGatheredInfo` with the sender's timestamp, then replaces the
  timestamp with its own before logging and broadcasting it, so followers
  record the master's time. The master's copy is one of the three liveness
  ages, so a sender's clock skew can affect a timeout when that node's
  heartbeat and telemetry are stale or missing (see [Cluster](./cluster.md)).
- **Mixed builds are not supported.** A snapshot or event from another build
  with different fields is refused.

Numbers worth knowing, all constants in `master/main.py` or
`routing/event_router.py` rather than settings: snapshot every 10,000 events,
10,000 events of overlap after compaction, replay passes of up to 10,000 events
in chunks of 32 every 0.25 seconds, an outbox of 256 events or 16 MiB, and 64
retained instance failures. The log lives under the Skulk data home, so moving
the data home moves the log with it.
