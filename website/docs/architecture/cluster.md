---
id: cluster
title: Cluster membership and election
---

<!-- Copyright 2025 Foxlight Foundation -->

A Skulk cluster is a set of nodes that found each other on the network and
agreed on one of them as **master**: the node that puts every change to the
shared cluster state in order. This page explains how nodes join, how they
choose and replace the master, how the cluster decides a node is gone, which
roles a node can take, and how the cluster's settings file converges. How the
bytes actually move is on [Networking and routing](./networking.md).

## How it works

### A node and its identity

A **node** is one running Skulk process. At start it generates a fresh libp2p
keypair (`get_node_id_keypair` in `routing/router.py`), and the peer ID derived
from that key is the node's `NodeId`. The `NodeId` therefore changes on every
restart: nothing in the cluster can tie a restarted process to its previous
self by `NodeId`. Anything that must survive a restart (restart recovery, a
model returning with its machine, paired devices) uses the separate, stable
`node_install_id` described on [Operator identity](./operator-identity.md) and
[Restart recovery](./restart-recovery.md).

Every node runs the election and starts life as the master of its own
one-node cluster: `Node.create` in `main.py` builds a `Master` for every node,
and the first campaign has a timeout of zero, so a node alone elects itself at
once. Joining a cluster is then a matter of losing an election to a better
candidate.

### Electing a master

Skulk uses a bully election (`shared/election.py`). Every node publishes an
`ElectionMessage` on `ELECTION_MESSAGES`, and every node independently picks
the best message it saw in a round. Messages compare on four fields, in order:

1. **`clock`**: the round number. A higher clock always wins, so a newer round
   overrides an older one.
2. **`seniority`**: how established the candidate is (see below).
3. **`commands_seen`**: how many `COMMANDS` messages the node has seen since it
   started.
4. **The proposed master's `NodeId`**, as a final tie-break.

```mermaid
flowchart TB
  Change["A peer's first connection opens<br/>or its last one closes"] --> Settle["Wait 0.2 s,<br/>fold the burst"]
  Settle -->|membership changed| Round["clock + 1,<br/>new campaign"]
  Higher["Message with a<br/>higher clock arrives"] --> Join["Adopt that clock,<br/>join the campaign"]
  Round --> Campaign["Publish own status,<br/>wait 3 s, publish again"]
  Join --> Campaign
  Campaign --> Pick["Pick the best candidate"]
  Pick --> Result["ElectionResult"]
  Result -->|session changed| Rebuild["Rebuild event router,<br/>worker, downloads, API view"]
```

**What starts a round.** Two things only. A connection change that changes
membership (a peer's first connection opening, or its last one closing)
increments the local clock and starts a campaign. The election counts
connections per peer, because a peer reachable on several interfaces holds
several connections and the transport reports each one; opening a second
connection or closing one of several is not a membership change. Updates are
gathered for 0.2 seconds (`CONNECTION_SETTLE_DELAY`) first, so a burst of
related socket events produces one decision, and a new connection-driven round
waits for any campaign already running to finish. Without both rules, ordinary
connection churn restarted the campaign faster than it could finish and no
master was ever elected. The other trigger is receiving a message with a higher
clock than the local one: the node adopts that clock and joins the round.

**A campaign.** The node publishes its own status, waits
`DEFAULT_ELECTION_TIMEOUT` (3 seconds), publishes it again in case a peer
missed it, and elects the best of the candidates it collected. A copy of a
candidate it already holds is dropped, so a vote that arrives twice counts
once.

**Seniority makes the master sticky.** When a node wins, its seniority becomes
at least the number of candidates in that round (counted up from its band's
floor). A node that just joined starts at zero, so it loses to a master that
has already won a round with other nodes in it. The current master also
proposes its existing session rather than a new one, so when it wins again the
session does not change and nothing is rebuilt. Joining a node to a healthy
cluster therefore costs one short election, not a change of master.

**Late votes and lost votes.** Two repairs keep nodes from settling on
different masters:

- **A better vote that arrives late still counts.** If a vote for the same
  round arrives after the campaign ended and beats the completed winner, the
  node elects it. It compares against the vote that won, not against its own
  seniority after winning, so a node cannot use the seniority it just gained
  to refuse a better result.
- **The winning vote is repeated.** While a node has at least one peer and no
  campaign is running, it republishes the exact vote that won the last round
  every five seconds (`COMPLETED_ELECTION_REPUBLISH_INTERVAL_SECONDS`). A
  connection can settle before gossip subscriptions are exchanged, losing both
  startup broadcasts; repeating the vote lets peers correct themselves without
  waiting for another connection change. The repeat starts no round and changes
  no clock or seniority. The timer runs on a fixed receive deadline, so steady
  incoming traffic cannot starve it.

**Last-resort candidates.** A node with management participation (started with
`--no-worker`, or with `SKULK_NODE_PARTICIPATION=management`) is a
**last-resort candidate** (`is_master_candidate` in `main.py`). Its seniority
band starts at `LAST_RESORT_SENIORITY_FLOOR` (minus one million), so it loses to
every ordinary candidate and becomes master only when no ordinary candidate is
present. Inside its band it gains seniority exactly as an ordinary node does,
so a management master that has won a round is not displaced by another
management node joining. The reason is configuration, not load: a newly
elected master's `skulk.yaml` replaces every follower's (see
[Settings convergence](#settings-convergence)), so a management machine that
joins with a default configuration must not take over the cluster it joined.

**`--force-master`** (`-m`) makes any node an ordinary candidate with a
starting seniority of one million, for a dedicated always-on coordinator.

**While an election runs, the API holds requests.** The API watches
`ELECTION_MESSAGES` and pauses as soon as it sees a round newer than the last
one it completed; it resumes when the node's election result arrives
(`_pause_on_new_election` and `unpause` in `api/main.py`).

### When the master changes

`Node._elect_loop` in `main.py` reacts to each `ElectionResult`. If the session
is unchanged it only unpauses the API. If the session changed:

- The node shuts its `EventRouter` down and builds a new one bound to the new
  session. Every component that consumes events gets its receiver from the new
  router before the router starts, so the first snapshot cannot arrive before
  its consumers exist.
- **A node that won and has no master** creates one, seeded from its own
  freshest replicated view (the worker's `State`, or the API's on a node
  without a worker). Placed instances and the bounded steward proposal history
  therefore survive a master change; how the seed works is on
  [State and events](./state-and-events.md). A node whose view never applied an
  event is a cold start and restores from its restart record instead (see
  [Restart recovery](./restart-recovery.md)).
- **A node that lost and still runs a master** shuts it down.
- **A follower of a new master** fetches the master's settings (below) and
  rebuilds its model-store client and server to match.
- The download coordinator and worker are shut down and recreated, the API's
  view is reset to the new session, and the node broadcasts its settings if it
  is the model-store host.

Workers then rebuild their runners against the new session, so serving resumes
after a model-reload-sized gap. Instances with a rank on a master that died
are removed by the new master once live topology confirms the node is gone,
after the settle grace described under [Liveness](#liveness-and-timeouts).

### Joining: state and settings

A follower of a new session asks the master for a **state snapshot** on
`STATE_SYNC_MESSAGES`, applies it, then asks for the retained tail of the event
log with a `RequestEventLog` command. The master serves replay on one
background worker in paced bursts of 32 events every 250 ms
(`EVENT_LOG_REPLAY_CHUNK_SIZE`, `EVENT_LOG_REPLAY_CHUNK_INTERVAL_SECONDS` in
`master/main.py`), so a joining node with a long tail neither monopolizes the
master nor floods slower peers. After that the node applies live events like
any other member. The snapshot and replay mechanics are on
[State and events](./state-and-events.md).

#### Settings convergence

`skulk.yaml` is one cluster-wide file, and three paths keep the copies on each
node in step:

1. **A new master's file wins.** After every election that installs a new
   master, each follower sends a state-sync request and waits for a response
   that comes from the master itself, retrying up to 30 times with a one-second
   wait (`_request_cluster_config`). The master answers with its own file
   (`_load_state_sync_config_yaml`), minus the deprecated `model_trust`
   section, minus a blank `hf_token`, and with `store_http_host` replaced by
   the store host's routable address when the master is the store host. The
   follower merges it into its own file (`merge_cluster_config_bootstrap`):
   the master's content replaces the local file, except that a blank or
   missing incoming `hf_token` never erases a local one and the local
   `model_trust` section is kept. The follower then rebuilds its model-store
   client and server, stopping a local store server the new config no longer
   names. If no answer arrives, the node keeps its local file and logs a
   warning.
2. **The store host broadcasts its file.** After every change of master, the
   node that hosts the model store sends its config to every node as a
   `SyncConfig` command on `DOWNLOAD_COMMANDS`
   (`_broadcast_config_if_store_host`). It first replaces `store_http_host`
   with a routable IPv4 address of its own, because a bare hostname can resolve
   over mDNS to a Thunderbolt link-local address that peers without a direct
   Thunderbolt link cannot reach. It leaves out sections that were never set
   and staging paths nobody wrote, so one node's defaults never become every
   node's settings.
3. **Settings saved in the dashboard spread the same way.** `PUT /config`
   writes the local file and broadcasts the result as `SyncConfig`.

Every node applies a `SyncConfig` in its download coordinator with the same
merge rules as the bootstrap: a blank incoming `hf_token` never erases a real
one, and `model_trust` stays local. `GET /config` never returns the token. The
fabric that carries it is encrypted with the cluster key (see
[Networking and routing](./networking.md#the-cluster-key-and-the-namespace)).

### Membership and topology

Two views of "who is in the cluster" exist, and they serve different purposes.

**Replicated membership** is `State.last_seen` and `State.topology`, built only
from ordered events:

- A worker reports its **connectivity readings** (network interfaces,
  Thunderbolt identifiers and connections, Thunderbolt bridge status) as
  `NodeGatheredInfo` events. Applying one stamps `last_seen` for the node and
  adds it to the topology graph (`apply_node_gathered_info` in
  `shared/apply.py`). These readings stay on the ordered control plane, not on
  telemetry, because they define the graph: they produce RDMA edges between
  Thunderbolt-connected Macs and the Thunderbolt bridge cycles placement must
  avoid. A worker sends a reading only when it changes.
- **Edges** between nodes are `TopologyEdgeCreated` and `TopologyEdgeDeleted`
  events from workers. They come from two sources.

**Probe edges.** Every ten seconds each worker probes the advertised addresses
of every node in the topology with `GET http://<ip>:52415/node_id`
(`check_reachable` in `utils/info_gatherer/net_profile.py`) and records an edge
for every address that answers with the expected `NodeId`. Probes run
independently of libp2p, so a working direct path (for example over
Thunderbolt) still becomes a placement and ring-transport candidate. An address
that fails three sweeps in a row is then probed only every sixth sweep (about
once a minute), so a remote member does not flood logs probing addresses that
can never work. An address the peer stops advertising has its edge deleted at
once.

**Session edges.** Every node also records each live, authenticated libp2p
connection as an edge with `session=True` (`_session_edge_ingress_loop` in
`worker/main.py`), annotated with the connection's observed remote address. A
member behind NAT or a proxy may have no advertised address its peers can
reach, while the connection carrying its traffic works perfectly; without the
session edge it would draw as a floating node and could never be placed on.
Session edges are counted per peer and removed when the last connection
closes. Placement may use them to prove connectivity but never picks their
address as a host to dial, because it is the far end of a NAT, not a listener
(`placement_utils.py` skips `session` edges). The router keeps the live
connection counts for the node's whole life (`current_session_connections`),
so a worker recreated after an election seeds its edges from that snapshot
instead of missing connections that opened before it existed. Each probe sweep
also re-emits a live session edge that the state lost and deletes one the
worker no longer backs.

**Phantom nodes are reaped.** An edge can be the first event that mentions a
peer, which mints a graph node for it before the peer has published anything.
If that peer disconnects without ever becoming a member, deleting the last edge
that points at it also removes the node and any edges it emitted
(`apply_topology_edge_deleted`). Without this, a crash-looping machine would
litter the graph with entries the timeout could never remove, since the timeout
only tracks nodes in `last_seen`. To keep this safe, a worker emits a session
edge only when both ends are already in `last_seen`.

**The live view** is the `TelemetryView`: the latest readings from every node,
including heartbeats, resources and identity. It is not ordered and not
replicated; see [Networking and routing](./networking.md) for the telemetry
plane.

### Liveness and timeouts

Each worker publishes a payload-free `NodeHeartbeat` on telemetry every two
seconds (`_monitor_heartbeat` in `utils/info_gatherer/info_gatherer.py`). The
master's planning loop runs every ten seconds (`Master._plan`) and, for every
node in `last_seen`, computes three ages:

- the age of the node's last indexed control event (`last_seen`),
- the age of its last heartbeat receipt,
- the age of its last other telemetry receipt.

The **effective age** is the youngest of the three. A node whose effective age
exceeds `NODE_LIVENESS_TIMEOUT` (30 seconds, in `shared/types/telemetry.py`) is
timed out. The heartbeat and telemetry ages use the time the reading was
received locally. The last-event age does not: the master's `last_seen` keeps
the timestamp the node put on its own `NodeGatheredInfo`, so a node whose clock
runs ahead can look fresher than it is while its heartbeat and telemetry are
missing. Any one signal keeps a node alive, so a defect in the heartbeat
collector cannot remove a node that is still publishing other telemetry. A
heartbeat late by ten seconds (`NODE_HEARTBEAT_GAP_WARNING`) logs one warning,
and one recovery line when it returns.

When a node times out, the master emits, in this order within one pass:

1. `TaskFailed` for every in-flight API task on an instance that touches the
   node, so open HTTP requests end with an error instead of hanging.
2. `InstanceFailureRecorded` for each affected placement (`node_unavailable`),
   so the failure history survives the teardown.
3. `InstanceDeleted` for instances whose node has already left the topology.
4. `NodeTimedOut` carrying `NodeTimeoutEvidence`: all three ages, the
   effective age and the timeout used. Applying it removes the node, its
   instances, runners and tasks, its downloads and its connectivity readings
   from `State`, and every node prunes its telemetry from the `TelemetryView`
   (`record_membership_from_event`).

**A new master waits 60 seconds before acting on absence**
(`TOPOLOGY_SETTLE_GRACE_SECONDS`). A master seeded by failover carries the
previous session's instances but rebuilds topology and `last_seen` from live
gossip, so for its first probe cycles every carried node looks disconnected.
All liveness-driven action is suppressed during the grace, including
`NodeTimedOut`, because acting early would delete exactly the placements the
seed preserved.

Liveness and election are separate mechanisms. The election reacts to libp2p
connections opening and closing, which the transport decides with its own
ping budget (three failed five-second pings on a connection close it). The
master's timeout decides when a node's work is torn down. A master that
disappears is therefore replaced as soon as its connections close, and its
placements are cleaned up by the new master after the settle grace.

### Participation

A node's **participation** says how much inference work it takes
(`NodeParticipation` in `shared/types/profiling.py`):

| Value | Meaning | How to get it |
|---|---|---|
| `full` | An ordinary inference node. The default on every platform. | Nothing. |
| `management` | Control plane only: it sees the cluster, can serve the API and dashboard, and is never given a model shard. A last-resort election candidate. | `--no-worker`, or `SKULK_NODE_PARTICIPATION=management`. |
| `ffn_only` | Reserved for future split placement; the planner does not honor it yet. | `SKULK_NODE_PARTICIPATION=ffn_only`. |

Related flags:

- **`--no-worker`** runs no worker, so the node never runs a model. It still
  runs the router, the election, a possible master, the download coordinator
  (which applies `SyncConfig`; `--no-downloads` turns it off), and the API
  unless `--no-api` is also given. It advertises `NodeResources` with no
  backends and `participation="management"` every two seconds
  (`_publish_management_node_resources`), because it still owns data-plane
  receivers and must take part in transport consistency checks.
- **`--no-api`** runs no HTTP API on the node. The node advertises
  `api_available=false`; the steward canary uses this to choose which node
  probes the steward.
- **`SKULK_NODE_PARTICIPATION=management`** keeps the worker process but
  declares the node ineligible for shards. Startup also skips engine
  provisioning for it.

Placement filters on participation: only a `full` node can receive an
inference shard (`master/placement.py`).

A management node that runs no worker sends no `NodeGatheredInfo`, so it never
enters `State.last_seen` or the topology graph. It is known to the cluster
through telemetry alone. The API treats such a node as live while its latest
telemetry is younger than the 30-second timeout (`_live_node_timestamps` in
`api/main.py`).

**Windows** nodes default to `full` like every other platform and serve GGUF
models through managed `llama-server` builds;
`apply_platform_participation` changes nothing per platform. A Windows node
becomes a management node only through the same flags. See
[Windows nodes](../windows-nodes.md).

### Deployment and versioning

**Every node in a cluster must run the same Skulk version and source build.
A mixed-build cluster is a deployment window to finish, not a supported mode.**
Correctness-bearing wire types (events, commands, state snapshots, telemetry
envelopes, data-plane types) are strict Pydantic models with
`extra="forbid"`, so an older node rejects a message that carries a newer
node's field. Serving or changing cluster state while builds differ can cause
state divergence, dropped placements and election churn. There is no
cross-version snapshot concession either: a node never reloads its own `State`
across a restart (its `NodeId` is new and its state comes from the event log
and state sync), so a snapshot carrying fields a version removed is simply
rejected.

Two layers enforce or expose this:

- **The wire refuses incompatible network protocols.** The libp2p cluster key
  is derived from `NETWORK_VERSION` (in `rust/networking/src/swarm.rs`), so two
  builds whose network protocols differ cannot connect at all, and fail
  loudly. Any change to wire behavior in the networking crate bumps that
  constant in the same commit, and CI enforces the pairing against
  `rust/networking/WIRE_COMPAT.md`. The alternative is the worst failure this
  system has seen: a node that connects, syncs the event log, takes part in
  the election, and never appears in membership because one protocol silently
  reaches nobody. The service startup script
  (`deployment/install/skulk-startup.sh`) also rebuilds the Rust bindings
  whenever the last commit touching the Rust tree moves, so a node cannot run
  stale wire code while its source tree looks current. Details are on
  [Networking and routing](./networking.md#the-cluster-key-and-the-namespace).
- **Diagnostics name the mismatch.** Operational diagnostics are the one
  tolerant boundary, so a staggered deployment can be watched and finished
  safely. Peer diagnostics responses ignore unknown fields
  (`parse_peer_node_diagnostics` in `api/diagnostics_compatibility.py`), and
  the collector compares each peer's package version and source commit.
  `GET /v1/diagnostics/cluster` returns an aggregate and per-node
  `versionStatus`. `GET /state` adds a warning-level `version_mismatch` health
  reason to every node while known live builds disagree
  (`live_skulk_build_mismatch` in `api/node_health.py`). Unknown versions are
  ignored, so a node still starting up does not raise a false warning. This
  tolerance never extends to events, commands, snapshots or model traffic.

## Where the code is

| Module | What it does |
|---|---|
| `shared/election.py` | The bully election: message ordering, campaigns, connection counting, late-vote correction, vote republishing, last-resort seniority band. |
| `main.py` | `Node.create` (builds every component, decides `is_master_candidate` and `--force-master` seniority), `Node._elect_loop` (reacts to results), settings bootstrap and store-host broadcast, management-node resource advertisement, CLI flags. |
| `shared/topology.py` | The topology graph (rustworkx): nodes, socket and RDMA edges, cycles, Thunderbolt bridge cycles, in-edge checks for phantom reaping. |
| `shared/types/topology.py` | `SocketConnection` (with the `session` flag), `RDMAConnection`, `Connection`. |
| `shared/apply.py` | `apply_node_gathered_info`, `apply_topology_edge_created`/`deleted` (with phantom reaping), `apply_node_timed_out`. |
| `worker/main.py` | Address probing every ten seconds with backoff, session-edge ingress and self-heal, connectivity readings as `NodeGatheredInfo`. |
| `utils/info_gatherer/net_profile.py` | `check_reachable`: the `/node_id` identity probe. |
| `utils/info_gatherer/info_gatherer.py` | The two-second `NodeHeartbeat`. |
| `master/main.py` | `Master._plan`: liveness evidence, timeouts, the settle grace, teardown ordering; state-sync responses with the master's config. |
| `shared/types/telemetry.py` | `TelemetryView` (heartbeat and telemetry receipt times, pruning), `NODE_LIVENESS_TIMEOUT`. |
| `shared/types/profiling.py` | `NodeParticipation`, `NodeResources` (participation, `api_available`, data transport). |
| `download/coordinator.py` | Applies `SyncConfig` on every node. |
| `api/node_health.py`, `api/diagnostics_compatibility.py` | `version_mismatch` and other health reasons; tolerant peer diagnostics and `versionStatus`. |

## What it stores

| What | Where | Owner |
|---|---|---|
| Election state: clock, seniority, commands seen, current session, connection counts per peer | Memory, per process | `Election` |
| `State.last_seen`, `State.topology`, `State.node_network`, `node_thunderbolt`, `node_thunderbolt_bridge`, `thunderbolt_bridge_cycles` | Replicated `State`, from ordered events | The master orders them; every node applies them |
| Heartbeat and telemetry receipt times, identity (version and commit), resources | `TelemetryView`, memory, per node | The node; pruned on `NodeTimedOut` |
| Live libp2p connection counts and one remote address per peer | Memory, in the router, for the node's life | `Router` |
| Session-edge bookkeeping | Memory, per worker | `Worker` |
| `skulk.yaml` | Disk, per node, written atomically | Merged from the master and the store host |

Nothing about membership is persisted across a restart: a restarted node is a
new `NodeId` and rebuilds everything from the cluster.

## How it connects

- **Topics**: `ELECTION_MESSAGES` (votes), `CONNECTION_MESSAGES` (local only:
  connection updates from the router to the election and the worker),
  `STATE_SYNC_MESSAGES` (snapshots and the settings bootstrap),
  `DOWNLOAD_COMMANDS` (`SyncConfig`), `LOCAL_EVENTS`/`GLOBAL_EVENTS`
  (`NodeGatheredInfo`, topology edges, `NodeTimedOut`), `TELEMETRY`
  (heartbeats, resources, identity). Transport details:
  [Networking and routing](./networking.md).
- **Events**: `NodeGatheredInfo`, `TopologyEdgeCreated`, `TopologyEdgeDeleted`,
  `NodeTimedOut`, `InstanceFailureRecorded`, `InstanceDeleted`, `TaskFailed`.
  The event model and how a new master seeds its session:
  [State and events](./state-and-events.md).
- **Endpoints**: `GET /node_id` (the identity probe), `GET /state` (topology
  and health reasons), `GET /v1/diagnostics/cluster` (`versionStatus`),
  `PUT /config` and `GET /config`. See the [API guide](../api-guide.md).
- **Placement** reads participation, topology cycles and session edges:
  [Placement and memory](./placement-and-memory.md).
- **Restart recovery** and the return of a machine's models build on node
  loss and the stable install ID: [Restart recovery](./restart-recovery.md).
- **Health reasons** and cluster diagnostics: [Diagnostics](./diagnostics.md).

## Rules it keeps

- **Only a real membership change starts a round.** A second connection, one
  of several closing, or a flap that nets to nothing is ignored, because
  restarting campaigns on every socket event once kept a cluster from ever
  electing a master.
- **A re-elected master keeps its session.** The incumbent proposes its
  current session, so a join costs one short election and no rebuild.
- **A better vote always wins, even late.** Correction compares against the
  winning vote, never against post-win seniority, so no node can lock in a
  worse result.
- **Vote repair never creates a vote.** Republishing repeats the exact winning
  message; it never bumps a clock or seniority, which would strengthen an old
  vote on every repeat.
- **A management node never outranks an inference node.** Its whole seniority
  band sits below every ordinary candidate, because the master's settings
  replace everyone's.
- **Absence is not acted on during the first 60 seconds of a session.** A
  seeded master's empty topology is not evidence that nodes are gone.
- **A node is gone only when every liveness signal is stale.** One working
  signal is enough to keep it, and the decision records all three ages.
- **Failures are recorded before teardown.** `TaskFailed` and
  `InstanceFailureRecorded` index before the events that remove the task and
  instance, so no request hangs and no failure is lost.
- **A session edge is emitted only between members.** This keeps a timed-out
  node, or a timed-out self, from being re-minted by a lingering socket.
- **A blank token never erases a real one.** Every settings merge keeps a
  local `hf_token` when the incoming one is absent or blank.
- **Same build everywhere before serving work.** Strict wire types stay
  strict; only diagnostics tolerate difference.

## Limits

- **`NodeId` is not stable.** It is new on every start. Use `node_install_id`
  for anything that must survive a restart.
- **A management node without a worker has no topology vertex** and is never
  timed out by the master; it is visible through telemetry only, and the API
  stops counting it as live 30 seconds after its last reading.
- **Probe edges assume the API listens on port 52415.** The probe URL is fixed,
  so a node on another API port or with `--no-api` gets only session edges.
- **The election has no notion of load or hardware.** Beyond the last-resort
  band, the winner is decided by round, seniority, commands seen and node ID.
  Use `--force-master` to choose a coordinator.
- **`ffn_only` participation is declared but not honored** by the planner.
- **Settings from a new master replace the local file** apart from
  `hf_token` and `model_trust`. Per-node choices belong in the environment
  (for example `SKULK_ZENOH_LISTEN`), not in `skulk.yaml`.
- **Knobs**: `--force-master`, `--no-worker`, `--no-api`,
  `--bootstrap-peers`, `--libp2p-port`, `SKULK_NODE_PARTICIPATION`. Timing
  constants (3-second campaign, 5-second vote repeat, 2-second heartbeat,
  30-second timeout, 60-second settle grace) are code constants, not settings.
  The full list of flags and variables is in the
  [reference](../architecture-reference.md#configuration-knobs).
