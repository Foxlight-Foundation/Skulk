---
id: architecture
title: Skulk Architecture
sidebar_position: 5
---

<!-- Copyright 2025 Foxlight Foundation -->

This is the long-form mental model for how Skulk is put together end to end. Read it once if you're picking the codebase up cold; come back to specific sections when you need to debug or extend a particular subsystem. For dense per-symbol lookups, see [Architecture Reference](architecture-reference).

## What Skulk is

The [model/engine compatibility contract](engine-compatibility.md) separates
intrinsic model/artifact facts, actual engine requirements and representative
qualification evidence. Compatible untested hardware remains eligible. Memory
fit belongs to a concrete serving configuration: the placer and worker must use
the same actual engine and effective weight/cache quantization settings, workload
and live capacity. Stored weight size is not the whole resident/peak footprint.
Effective engine/cache controls are advertised, stamped on shards and shared
by admission, reservations, context sizing and worker checks. Known compressed
layouts use their actual storage; unknown layouts retain an explicit fallback.

Skulk is an interconnect fabric for multi-node AI compute: it connects Apple Silicon and Linux GPU or CPU nodes into one cluster and moves work across them. Its headline use is distributed inference, where models are sharded across nodes, any node's API can serve cluster-wide requests, and the cluster keeps running through node arrivals, departures, and master failures. One Python binary (`uv run skulk`) is everything you need on each node: the same process is router, worker, master-eligible coordinator, election participant, API server, and, when its built assets are present, dashboard host. A headless node (for example a Linux worker with no built dashboard) runs as a full node and serves the API without the UI.

The design choices that shape almost everything else:

- **Event-sourced decisions.** Correctness-critical cluster facts (instances, runners, terminal download outcomes, tracing toggles) flow through an ordered event log. Observational latest-value readings stay outside it. State is the result of `apply()`-ing events to a Pydantic model that is treated as immutable by convention (replaced wholesale by `apply()` rather than mutated in place).
- **One master at a time.** A bully election picks the master; only the master indexes events. Failover is automatic, and the promoted node seeds the new session from its replicated state, so placed instances and bounded steward-action recovery truth survive a master restart: workers rebuild their runners and serving resumes after a model-reload-sized gap, while the new master resumes actionable approved or dispatched proposals. Instances with a rank on the dead master are cleaned up once live topology confirms the node is gone.
- **Restart recovery.** Failover needs a surviving node; a single-node reboot or a whole-cluster restart has none. Each node therefore keeps a small record on its own disk of what the cluster was running (placements by stable machine install ID, not by the per-process node IDs) and the steward proposal history. A master that starts with no prior view seeds its first event from that record, with every restored proposal made terminal so a restart can never re-arm an action nobody approved after it, and holds a replicated `restart_recovery_pending` flag so no node overwrites its record with the nearly empty view of a cluster that is still coming back. Once the post-election settling window has passed, the master requests each recorded placement again through the ordinary planner, on the same machines when they are back and otherwise wherever it fits; a model that no longer fits or has left the catalog is reported once in the placement failure history, and restore never stops anything to make room. After a whole-cluster restart, every node advertises how fresh its record is on telemetry; the master waits for the returning nodes, restores from the record most recently confirmed current (fetching it over that node's API if it is not its own, over any link the nodes share, Thunderbolt's self-assigned addresses included, and from a node without a worker through the addresses its advert lists), so a node that was offline for days cannot bring back an old layout, and skips any placement that is already running so a master change mid-restore never places twice; once the master has settled what it is bringing back, that plan is in the replicated state too, so a master that takes over mid-restore finishes the same plan even if the machine whose record was chosen is gone (a placement on the master that just died does not count, since it is about to be removed). A machine that joined during the restart and dropped out again is still waited for, within the same two minutes, when its record might be the freshest. Machines in a shutdown rarely go down at the same moment, so a placement that disappears because its machine left stays in the surviving nodes' records for ten minutes; the last machine standing therefore still records what the departed ones were running, while a model the operator stopped leaves the record at once. While a restore runs, the replicated state carries how many models are coming back (`restart_recovery_placements`, seeded from the master's record and updated by a `RestartRecoveryStarted` event when another record is chosen), and the dashboard shows it. Settings has a **Bring models back after a restart** toggle (`restart_recovery.enabled`, on by default); turning it off still restores steward history but brings no models back, and nodes keep recording what runs. `SKULK_NO_RESTART_RECOVERY=1` turns the whole feature off at launch.
- **A model returns with its own machine.** Restart recovery covers a cluster that starts cold. When one machine of a running cluster restarts, the cluster keeps its state, the master removes that machine's placements once it has been gone for the liveness timeout, and the machine comes back under a new node ID that nothing ties to the old one. So the master stamps every instance it places with the stable install ID of each machine it runs on (`host_install_ids`), and when it tears an ordinary instance down because a machine went away it keeps what was placed in replicated state (`departed_placements`, carried by failover). When every machine of that placement is connected again within ten minutes, the master places the model on those machines again, once. It does not move the model elsewhere, does not stop anything to make room, and skips a model that someone placed again in the meantime; one that cannot be placed is reported once in the placement failure history. The steward keeps its own rule, and the restart recovery setting turns this off as well.
- **libp2p pub/sub for transport.** Topics carry commands, events, telemetry, and connection updates between nodes. Election and telemetry each use dedicated Python egress plus their own gossipsub behavior, protocol, and per-peer handler queues on the same libp2p swarm, so telemetry pressure cannot consume control or election capacity. Election alone retains its temporary legacy-protocol compatibility copy. The pinned gossipsub backport repeats local topic subscriptions on additional authenticated connections and after a connection closes while another remains. This repairs announcements prefetched by a dying connection handler without restarting the peer, resetting topic membership, or changing the wire protocol.
- **Capability-aware inference engines.** MLX supports Apple Silicon text, vision, embeddings and image workloads, with pipeline and tensor parallelism on `mlx.distributed` ring or jaccl/RDMA. GGUF text uses in-process llama.cpp or managed llama-server, and GGUF embedding cards serve through a dedicated llama-server on every node type, Apple Silicon included; GPU text can use vLLM. Dedicated MLX Audio, ComfyUI, and separately installed audio.cpp engines serve speech, video, and music. Model cards, exact engine support, live node evidence and runner limitations jointly determine admission. See [Inference and media](inference.md).
- **Subprocess isolation for runners.** Each model instance runs in its own `mp.Process` with its own engine context, so a crash or hang in one runner can't bring down the rest of the node. The shipped systemd unit sets `OOMPolicy=continue` for the same boundary: if Linux OOM-kills a runner child, systemd leaves the Skulk parent, API, and co-hosted model store alive while the supervisor and crash breaker handle the failed runner.

## The shape of a node

Each worker owns its event and media receiver subscriptions for its complete
lifetime. Election replacement closes those receivers even when cancellation
arrives during startup, before the ingress tasks enter their receive loops.
Otherwise an abandoned rendezvous subscriber can block the live API or its
replacement worker, including the handshake requesting an original audio file.
Receiver retirement precedes joined native cleanup; cleanup still finishes
before the replacement takes over.

A single Skulk process hosts seven cooperating subsystems sharing one event loop and one set of typed channels:

```mermaid
flowchart TB
  subgraph Node["Skulk Node (one process)"]
    Router["Router<br/><sub>libp2p pub/sub<br/>via Rust bindings</sub>"]
    Election["Election<br/><sub>bully algorithm</sub>"]
    Master["Master<br/><sub>indexes events,<br/>plans placements</sub>"]
    Worker["Worker<br/><sub>downloads,<br/>spawns runners</sub>"]
    API["API<br/><sub>FastAPI:<br/>OpenAI / Ollama /<br/>Claude / Skulk</sub>"]
    Dashboard["Dashboard<br/><sub>React; served by API</sub>"]
    Storage["Storage<br/><sub>model store,<br/>event log,<br/>custom cards</sub>"]

    Router <--> Election
    Router <--> Master
    Router <--> Worker
    API <--> Master
    API <--> Worker
    API --> Dashboard
    Worker --> Storage
    Master --> Storage
  end

  Worker -.spawn.-> Runner1["Runner subprocess<br/><sub>mp.Process daemon<br/>MLX model</sub>"]
  Worker -.spawn.-> Runner2["Runner subprocess<br/><sub>mp.Process daemon<br/>MLX model</sub>"]
```

Each subsystem has its own concern:

Local control delivery preserves every admitted producer sequence until its
authenticated master echo or consumed-prefix receipt. `EventRouter` bounds retained work to 256 events and
16 MiB, allowing one larger transport-valid message only while otherwise empty;
each producer has one queued event. Admission backpressures instead of forgetting
an event that later ordered events depend on. Retries use capped exponential
backoff (30 seconds) and at most 16 sends per wakeup. Non-control payloads are
rejected before taking a local sequence. Unchanged connectivity readings coalesce
while pending, and become publishable again after snapshot replacement or a
self-timeout. `LOCAL_EVENTS` has rendezvous producer admission, a one-packet
serialized egress queue and a separate publish loop. A master's own local events
short-circuit to its indexer without waiting for peer egress. These bounds do not
change the separate telemetry, election or authority lanes.

- **Router** wraps libp2p (via PyO3 Rust bindings) and exposes typed pub/sub topics: `GLOBAL_EVENTS`, `LOCAL_EVENTS`, `LOCAL_EVENT_RECEIPTS`, `COMMANDS`, `DOWNLOAD_COMMANDS`, `STATE_SYNC_MESSAGES`, `ELECTION_MESSAGES`, `AUTHORITY_MESSAGES`, `CONNECTION_MESSAGES`, `TELEMETRY`, `DATA`, `PROVIDER_DATA`, `REALTIME_AUDIO`, `SPEECH_MEDIA`, `TRACE_DATA`, `VISION_MEDIA`, and `OUTPUT_MEDIA`. Components subscribe by topic; every topic has a machine-checked control, authority, telemetry, or data plane assignment and payloads are validated Pydantic types.
- **Telemetry plane** (`TELEMETRY` topic) carries last-write-wins readings that are *not* decisions: each node's `participation` role and `backends`, memory and system profile, observational identity/disk/rdma-ctl status, heartbeat, non-terminal model-download progress, and compact node-local artifact availability. A node-owned inventory service runs independently of the HTTP API (including under `--no-api`), publishes at startup and after storage/runtime transitions, and repairs every 60 seconds; a fixed entry ceiling and truncation flag keep it bounded. Detached records for read-only model roots receive one full hash verification per stable file-stat fingerprint, so periodic repair scans reuse process-local trust while any path, device, inode, size, modification-time, or change-time transition forces re-verification. Canonical card bodies, manifests, and the store catalog never ride telemetry: the store host advertises only its role, and API nodes synthesize canonical `store_local` locations while projecting additional `node_cache` copies from `TelemetryView`. Local receipt time establishes freshness; readings become partial after two publication intervals and are pruned with node membership. Local producers never wait for network capacity: a fixed 256-key admission map replaces older values for the same node/reading (download progress additionally keys by model), evicts the oldest distinct key only at the bound, and drains through a one-packet network queue. Telemetry then uses a dedicated gossipsub behavior and protocol with independent per-peer handler queues: transport isolation is structural, so a saturated control or election path cannot delay telemetry and telemetry fan-out cannot consume control or election capacity. Aggregate pressure is available at `GET /v1/diagnostics/telemetry`. Readings land in an in-memory `TelemetryView`, not event-sourced `State`; only download completion and failure remain durable. Attempt identities stop delayed progress on the independent protocol from overriding terminal/reset decisions, while `GET /state` overlays the live view to preserve the dashboard's wire shape. `GET /store/registry` exposes inventory coverage as `syncing`, `current`, `degraded`, or `unavailable`; this is operator/read truth only. Store reconciliation continues to query each node's `/store/storage` directly and verify identities and manifests before transferring bytes. The system profile includes a collector-agnostic accelerator block (GPU utilization, VRAM used and total, power, temperature, clock) normalized at each platform collector. Because the context-admission ceiling must be identical across ranks but telemetry is unordered, the master computes it once at placement time and stamps it onto the instance (`context_token_limit`). **Connectivity readings stay on the control plane**: `node_network`, the thunderbolt maps, and derived `thunderbolt_bridge_cycles` define the topology graph and therefore require ordered event-sourced state.
  When telemetry repeatedly has no remote subscribers despite authenticated
  connections for 30 seconds, the Rust transport also emits a counts-only warning
  at most once per minute: connected peers, known telemetry peers, negotiated
  protocol counts, topic subscribers, mesh peers and the local subscription flag.
  This uses the normal warning log path without raw packet dumps; standalone
  nodes with no remote connections stay quiet.
  Canonical locality does not depend on card resolution:
  `cache_inventory.store_nodes` identifies the live store hosts even when a
  legacy entry has not yet established exact installed-generation provenance.
- **Data plane** has seven typed families. `DATA` carries generated token, image, video-progress, embedding, transcription, and audio output; `PROVIDER_DATA` carries extension-provider stream frames without adding arbitrary provider payloads to `DataChunk`; `REALTIME_AUDIO` carries built-in realtime STT PCM from an owning API to the selected speech worker; `SPEECH_MEDIA` carries bounded request-scoped TTS reference audio and batch STT uploads; `TRACE_DATA` carries terminal per-rank diagnostic traces to the owning API; and `VISION_MEDIA` carries VLM and image-edit input from the owning API directly to every MLX worker rank selected by the master's authoritative `TaskCreated` decision, or only to the driver of a llama.cpp RPC instance, and carries video reference attachments as raw slot-keyed bytes with their own larger bounds; and `OUTPUT_MEDIA` carries a finished video container from the producing worker back to the owning API, which assembles and verifies it in its video store and acknowledges before the worker releases its copy. A video job is complete only when both the terminal progress frame on `DATA` and the verified container on `OUTPUT_MEDIA` have arrived. Streaming families use explicit per-stream lifecycles and every family uses node-addressed same-node short circuit/remote delivery on Zenoh. Vision uses `opened -> chunk* -> completed -> accepted`, with a source-side deadline requiring acceptance from every selected target. Batch STT waits for `TaskCreated`, then sends raw frames to the selected worker and gates runner dispatch on exact sequence, task owner, count, and SHA-256 verification. Trace assembly is best-effort and bounded by task count and age. Vision ingress has its own bounded network-receive lanes and remote dispatcher, stream/owner admission limits, five-minute lease, and `NodeDiagnostics.visionMediaEgress` counters so a large upload cannot delay control receive or consume generated-output capacity. Workers retain incomplete input only within fixed frame, per-command byte, process byte, stream-count, and age bounds; they expose it to planning only after the completion frame, sequence set, metadata, authoritative task owner, and SHA-256 digest verify and the acknowledgement is admitted to transport. `NodeDiagnostics.visionMediaIngress` reports API-staged commands/bytes, pending worker acknowledgements, retained worker streams/frames/bytes, verified streams, completions, rejections, and expirations. A generated-output command queue has a separate 30-minute no-frame resource lease, renewed by every producer frame observed by egress. The master never indexes, persists, or application-relays payloads from these families. OpenAI response models retain their required base64/JSON shapes, while provider, realtime audio, speech media, and vision media cluster framing uses bounded headers plus raw bytes. See [how the cluster communicates](cluster-communication) for transport and trust details.

  Vision admission is hard-bounded: an API accepts at most 64 staged plus active commands, 32 MiB per command, and 512 MiB across staged plus active transfers. The isolated remote dispatcher admits 16 streams total and per destination owner, with a 66-frame queue holding one open frame, at most 64 half-megabyte payload frames, and one completion frame per stream (512 MiB maximum queued media), 64 bounded rejection tasks, and a five-minute idle lease. Network receive has a separate 66-frame payload lane and 1024-frame metadata-only terminal lane. A worker admits 64 streams, 64 media chunks and 32 MiB per command, 512 MiB process-wide, and retains at most 64 pre-task failure reports; both worker retention and source acknowledgement expire after five minutes. Same-process delivery uses rendezvous channels rather than hidden packet queues.
- **Election** runs the bully algorithm and broadcasts `ELECTION_MESSAGES`. The winner takes the master role. The topic has its own bounded Python egress queue and is negotiated on a dedicated gossipsub protocol with its own per-peer handler queue, so saturation from control or telemetry fan-out cannot consume election capacity. A compatibility copy on the legacy protocol lets old and new nodes elect during staggered upgrades; identical candidates received on both paths count once. If a better same-round proposal arrives after the local campaign timeout, the node corrects its completed result using the original vote ordering. Connected nodes also republish the unchanged completed winning vote every five seconds, so losing both startup broadcasts does not require another connection change to repair conflicting masters. The receive deadline keeps repair active under continuous incoming traffic. Republication starts no campaign, changes no clock or seniority, and pauses while a newer round is running. A management node (one started with `--no-worker`, or declaring management participation, as every Windows node does) is a last-resort candidate: it loses the election to any inference node and becomes master only when the cluster has none, because a new master's configuration, including the model-store host, replaces every follower's. `--force-master` overrides this for a dedicated coordinator.
- **Operator authority consensus** is a separate crash-fault protocol over signed, stable-installation-addressed `AUTHORITY_MESSAGES`. Ballot promises, accepted values, votes, certificates, and bounded catch-up suffixes contain public consensus metadata only; credentials, prompts, relay keys, and decrypted authority records never enter the topic. The topic has its own bounded Python egress queue so ordinary Python control backlog cannot queue ahead of a ballot or certificate, while the current Rust transport carries it on the default authenticated libp2p gossipsub behavior. The consensus service lifecycle is not started yet, so registering the topic alone grants no operator capability.
- **Master** admits only an explicit allowlist of durable control decisions and ordered connectivity facts, indexes those events into the event log (writing them to disk via `DiskEventLog`), publishes indexed events on `GLOBAL_EVENTS` for followers, and decides instance placements when a model is launched. Decodable payload events, observational telemetry, and transient download progress are skipped at their source sequence before ordering, persistence, replay, state application, or global broadcast. Snapshot-tail replay runs on one coalescing background worker and emits 32-event bursts at a bounded cadence, so a joining node cannot make a retained 10k-event tail monopolize command processing or overflow slower peers. The master also warns when the log grows above 60 events/min for a full minute while no task or download is active, identifying periodic control-plane amplification before it becomes replay pressure.
- **Worker** receives indexed events, applies them to its local view of `State`, downloads model weights to disk when assigned a placement, and spawns / supervises runner subprocesses. Before spawning, it refuses a shard that won't fit local memory (a last-resort guard below the master's admission check, using the same shared estimator), and a crash circuit breaker gives up on a runner that keeps failing rather than relaunching it into another GPU-memory leak. When the give-up is driven by that *memory* guard (not a crash) the worker asks the master to re-place the model one node wider via `RefuseInstancePlacement` instead of letting the placement silently disappear (see "Placement memory admission" below).
- **Runner** is *not* in the same process; it's a `mp.Process` daemon spawned by the worker. It owns one model and serves inference tasks for it. Multiple runners (one per pipeline rank) coordinate via `mlx.distributed` collectives.
- **API** is a FastAPI app that exposes inference endpoints in four wire formats (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Ollama) and Skulk-native control endpoints (placements, diagnostics, traces, config). Scoped chat at `/v1/instances/{instance_id}/chat/completions` binds generation to one existing instance and an explicit persistent installation allowlist, using the existing targeted command path with no replica fallback. It also serves the dashboard build at `/` when those assets are present; a headless node built without the UI skips that mount and serves the API alone.
- **Storage** is a collection of on-disk responsibilities: the event log (msgpack + zstd), the model cache directory, custom model cards (per-user TOML files), and the optional shared model store.

Because those four wire formats are the ones external tools already speak,
connecting a coding agent or a chat application to a cluster is a configuration
change rather than an integration. The dashboard's Integrations page writes that
configuration for the operator, and it writes it from live cluster state rather
than from a template: the models it names are the ones that currently have a
ready instance, the context windows are those models' real windows, and the
per-model flags follow the same resolved capability profile the runtime uses, so
a vision model is declared as accepting images and a model that marks its
reasoning is set up to send that reasoning back on later turns. The address it
embeds is the node's routable address, not `localhost`, because the tool being
configured usually runs on a different machine.

Signed registry-v2 model cards can describe one exact `artifact_bundle`: a
content-derived required-file manifest plus an optional repository-relative
loader root. The direct and central-store paths fetch only those files, verify
their immutable sizes/object identities, preserve layout, and include bundle
identity in installed-generation matching. This allows multiple independent
quants in one repository/revision without store collisions. Legacy cards remain
on their established repository-wide tensor or pinned-GGUF path.

Canonical-store downloads can share files between signed bundles at the same
immutable repository revision. Reuse requires the selected member's exact path,
size and SHA-256 to match a currently registered file after hashing its bytes.
The store hardlinks verified members before calculating additional disk space;
failed links receive no capacity credit and use the ordinary download path.
Each bundle retains its own installed record. Deleting one alias only removes
its links, while another bundle's shared bytes remain available. This does not
change the 10 GiB reserve or permit automatic eviction from the canonical store.

Worker info ingress forwards heartbeats and resource telemetry independently of
ordered-control admission. A separate owned publisher drains one latest queued
value per typed connectivity/info kind; a full reliable outbox cannot stall that
telemetry consumer or create an unbounded FIFO of changed connectivity readings.
Snapshot replacement and self-timeout invalidate queued, pending and confirmed
control readings. Normal input closure drains offered values; worker shutdown
cancels its blocked publisher.


Self-master control admission bypasses the serialized topic loop before queueing,
including after promotion while an earlier follower publication is blocked. The
master also reports newly consumed prefixes directly to its local EventRouter
after the whole ordered batch has applied/persisted. That in-process retirement
performs no peer send, so blocked remote receipt replies cannot strand local
skipped events. Remote receipts retain their authenticated retry path.
Local producers reject encoded frames above the conservative 8-MiB transport
budget (4 KiB reserved for framing and envelope growth) before enqueueing or
allocating a source sequence. The producer receives an explicit size error;
cloned handles retain the guard. Retention never waits for an untransmittable
frame to obtain an acknowledgement.

`LOCAL_EVENT_RECEIPTS` is an ephemeral control topic for retry-time cumulative
consumption probes. Only authenticated session-master responses can release the
requesting node's retained source prefix. The master advances that prefix after
applying/persisting the whole ordered batch, including skipped stale task events;
receipts themselves never enter State or the event log. Each authenticated reply
also retains a monotonic global replay target, even after its local source was
retired. An independent bounded-backoff task retries from the current global
cursor until that target is reached, surviving lost requests and missing final
replay frames without depending on local outbox activity, while those events
remain in the master's retained log. Local self-master probes short-circuit peer
egress. Origin-aware receipt subscriptions coalesce by transport origin,
requester, source, session and request/response kind. Responses preserve the
highest acknowledged prefix and highest global head independently, so a delayed
older reply cannot erase replay work after outbox retirement. Requests retain
latest metadata. Each subscription holds at most 256 frames of 4 KiB each (at most 1 MiB encoded); oversized metadata is not admitted.
Admission never blocks the shared network receive loop. A full queue evicts its
oldest disposable metadata, which ordinary idempotent retry repairs.

A same-session cursor older than the compacted master tail is a separate recovery
limit: existing replay clamps to the retained range and does not acquire another
snapshot for a running follower. This bounded local-delivery path does not add
live snapshot recovery. Complete the documented same-build fleet deployment
before resuming workloads.

## The shape of a cluster

```mermaid
flowchart LR
  subgraph C["Cluster"]
    direction LR
    N1["Node A<br/>(master)"]
    N2["Node B<br/>(worker)"]
    N3["Node C<br/>(worker)"]
    N1 <-->|libp2p<br/>gossipsub| N2
    N2 <-->|libp2p<br/>gossipsub| N3
    N1 <-->|libp2p<br/>gossipsub| N3
  end

  Client["HTTP client<br/><sub>OpenAI SDK,<br/>browser, curl</sub>"]
  Client -->|"any node's<br/>:52415"| N2
```

Clusters form via libp2p mDNS or via explicit `--bootstrap-peers` multiaddrs. New nodes broadcast their identity, observe the current master, and snapshot-bootstrap from the master's published `State` snapshot before applying the retained event tail. Replay requests are coalesced and served asynchronously in paced 32-event bursts (a 250 ms interval between bursts), preserving live command/event scheduling and bounding the burst presented to slower followers. Once bootstrapped, nodes become first-class members. Discovery initially tries every advertised address so a direct Thunderbolt path can be established, but a link-local address that failed while the peer connected elsewhere is retried only once per minute instead of every five seconds. Connection health uses a five-second ping budget and requires three consecutive failures on the same socket before closing it. API reachability discovery continues probing advertised addresses independently so a working direct path can still become a placement and ring-transport candidate.

Any node's API can serve any request: the API forwards work to the placed runners through the master/worker plumbing. Operators usually pick one node as the public entry point (commonly the most stable / best-connected one) but the cluster doesn't require a specific entry point.

### Deployment & versioning

**All nodes in a cluster must run the same Skulk version and source build. Mixed-build clusters are unsupported for workloads: this is a degraded deployment window, not an interoperability mode.** Skulk's correctness-bearing wire types remain strict (`extra="forbid"`), so an older node can reject events, commands, or snapshots that carry a newer node's fields; serving or mutating cluster state while builds differ can produce state divergence, dropped placements, and election churn. Complete deployment across the fleet before starting new inference work. There is no cross-version snapshot-hydration concession: a node never reloads its own State across restart (node identity is ephemeral and State is rebuilt from the event log / state-sync, not persisted-and-rehydrated), so a snapshot carrying a previous version's removed fields is rejected by `extra="forbid"`. (An earlier before-validator that stripped removed keys was removed: it forced the whole model into strict Python-mode validation, where ISO datetime strings such as `lastSeen` were rejected, silently breaking state-sync.) Cross-version *interoperation* remains deliberately out of scope.

Operational diagnostics are the narrow exception required to observe and finish a staggered deployment safely. Peer diagnostic responses ignore unknown additive fields recursively, additive counters use compatibility defaults, and the collector compares each peer's reported package version and source commit. `GET /v1/diagnostics/cluster` returns aggregate and per-node `versionStatus`; `GET /state` adds a warning-level `version_mismatch` health reason while known live builds disagree. This tolerance does not extend to events, commands, state snapshots, model traffic, or inference compatibility.

The wire itself enforces build compatibility one level deeper. The
networking layer derives its private-network key from a wire version
constant (`NETWORK_VERSION`), so two builds whose network protocols differ
refuse to connect at all (loudly) rather than half-working. Any change to
wire behavior in the networking crate bumps that constant in the same
commit (CI enforces the pairing against a wire-compatibility log), because
the half-working alternative is the worst failure this system knows: a
node that connects, syncs the event log, participates in election, and yet
never appears in membership because one protocol silently reaches nobody.
The service startup script complements this by rebuilding the Rust
bindings whenever a pulled commit touches the Rust tree, so a fleet cannot
silently run stale wire code while its source tree reports current.

One more note on the graph the dashboard draws and placement searches: it
is built from two sources. Workers probe each other's advertised addresses
and record the paths that verify, and every node also records its live,
authenticated fabric connections as edges in their own right. The second
source is what keeps a member behind NAT or a proxy visible and placeable:
such a node's advertised addresses may all be unreachable from its peers
while the connection that carries its traffic works perfectly, and before
the session edge existed it rendered as a floating, edgeless node in
exactly that healthy state. Addresses that repeatedly fail their probes
are retried on a slower cadence rather than every sweep, so a remote
membership does not flood logs probing paths that can never work. An edge
can also be the first the cluster hears of a peer, minting its graph node
before the peer has published any node information; if that peer
disconnects without ever becoming a member, deleting its last edge also
removes the node, so a crash-looping box cannot litter the graph with
phantom entries that the membership timeout, which only tracks nodes it
has heard from, could never reap.

## Lifecycle of a request

Worker replacement during an election joins the retiring worker's entire run,
including startup before its task group exists. A pending retirement prevents a
queued worker from starting; an in-flight startup read drains before cancellation
finishes. Native owners and child tasks are cleaned up before the replacement
can take over, so a fast cached startup cannot crash the node by cancelling an
unstarted task group.

This is the path a chat completion takes from HTTP through to SSE response:

```mermaid
sequenceDiagram
    participant C as HTTP Client
    participant API as API (any node)
    participant M as Master
    participant W as Worker (rank 0)
    participant R as Runner (rank 0)
    participant Rn as Runners (ranks 1..N)
    participant Cb as Owning API node

    C->>API: POST /v1/chat/completions
    API->>API: normalize → internal Task
    API->>API: resolve ModelCard + capability profile
    API->>M: command: place / find runner
    M->>W: GLOBAL_EVENTS: command-derived events (placement / task setup)
    W->>R: send Task on mp channel
    R->>M: LOCAL_EVENTS: TaskAcknowledged
    M->>W: GLOBAL_EVENTS: TaskAcknowledged (indexed)
    Note over R,Rn: distributed prefill via<br/>mlx.distributed (ring)
    R->>Rn: pipeline_parallel_prefill collectives
    Rn-->>R: returns through pipeline
    Note over R: decode loop<br/>(per-token sampling)
    R->>Cb: DataChunk on DATA topic<br/>(token / finish_reason)
    Cb-->>API: chunk arrives in queue
    API-->>C: SSE: data: {...}\n\n
    Note over R,API: ...repeat per token...
    R->>Cb: DataChunk(finish_reason="stop")
    Cb-->>API: terminal chunk
    API-->>C: data: [DONE]\n\n
```

The eleven steps in detail:

1. **HTTP arrival.** Request hits FastAPI on any node's port (default 52415). The adapter for the wire format (OpenAI / Ollama / Claude / Responses) lives in `src/skulk/api/adapters/`.
2. **Normalization.** The adapter transforms the wire-format payload into an internal `Task` (`src/skulk/shared/types/tasks.py`).
3. **Capability resolution.** The API resolves the request against the bound `ModelCard` and computes a `ResolvedCapabilityProfile` (`src/skulk/shared/models/capabilities.py`). This decides prompt rendering, output parsing, tool-call format, reasoning format, vision handling, speech metadata, and a few MLX runtime knobs. Output parsing for channel-delimited reasoning formats (notably gpt-oss "harmony") is applied in the runner per engine: the MLX runner parses harmony at the token level (`parse_gpt_oss`), and the llama.cpp runner reparses it from llama.cpp's detokenized text (`HarmonyTextParser`), both splitting the `analysis` channel into reasoning and the `final` channel into content so control markers never reach the client.
4. **Runner discovery.** The API resolves the request against running instances via `_resolve_and_validate_text_model`. If no instance is currently placed for the model, the API returns HTTP 404: placement is **not** automatic on chat requests; operators must call `/instance` or `/place_instance` first to spin up the model. Once an instance exists, the API issues a command on the `COMMANDS` topic that the master indexes.
5. **Worker dispatch and runner acknowledgement.** Each rank's worker forwards the `Task` over an `mp.Queue` to its runner subprocess. The runner emits `TaskAcknowledged` on its outgoing event channel (see `src/skulk/worker/runner/llm_inference/runner.py:236`); the worker forwards that to `LOCAL_EVENTS`, the master indexes it, and it is republished on `GLOBAL_EVENTS` so every node observes the same acknowledged-state transition.
6. **Prompt rendering.** The runner renders the chat history into tokens. Family-specific renderers (e.g., Gemma 4's `<|turn>` template, DeepSeek's DSML) handle the format. For a single-node MLX vision placement, Skulk loads the model and processor through that model family's native `mlx-vlm` implementation; this preserves family-specific image grids and multimodal positional encoding without routing supported native processors through PyTorch or `torchvision`. The macOS runtime nevertheless installs a pinned `torchvision` because Transformers 5 gates its `AutoImageProcessor` fallback behind that package, and supported families still exercise that fallback. Converted Qwen3.5/3.6 MLX bundles are protected from the `mlx-vlm` 0.6.4 norm sanitizer while the project remains on MLX 0.31.2. Vision requests fail explicitly when processor loading or image preprocessing fails—the runner must never silently continue as text-only and invite a hallucinated description. MLX vision-capable instances use a request-aware dual-mode scheduler: consecutive text-only requests enter the normal batch generator, while an image-bearing request enters the native reference generator alone. The engines never overlap, FIFO modality boundaries prevent starvation, and terminal generation statistics report the actual path and admission width per request.
7. **Distributed prefill.** Pipeline-parallel models split the layer stack across ranks. Each rank computes its slice's prefill, sends activations to the next rank via `mx.distributed.send`, and barriers synchronize phase transitions. Tensor-parallel models do per-layer collectives within a rank.
8. **Decode loop.** Per token, the runner runs forward through its layer slice, exchanges activations with peers, samples (or accepts an injected token from speculative decoding), and emits the resulting chunk. Speculative decoding runs on single-node, tensor-parallel, and pipeline placements via one loop; on multi-node *pipeline* placements exactly one rank, the decider (the last rank), drafts and makes every accept/reject decision, broadcasting draft tokens and the per-round accept outcome through fixed-shape collectives so the committed stream is identical on every rank by construction rather than by numerical luck (heterogeneous chips produce divergent per-rank logits, and relying on every rank recomputing the same decision is exactly what desynchronizes and crashes mixed-chip clusters). Multi-node *tensor* placements instead load the drafter on every rank and draft rank-symmetrically: a lone TP decider cannot draft "locally" because draft logits go through the TP-sharded lm_head, an all-rank collective that idle receivers would never join; rank-symmetric drafting relies on bit-identical per-rank logits, which TP placements already require in practice. Assistant-style drafters that cross-attend the target's KV occupy the same decider seat, since the last pipeline rank is the only rank holding the KV layers they attend; such drafters declare `reads_target_cache` so the loop keeps the target cache fully committed before every draft. It is mechanism-agnostic: the loop owns verification, accept/reject, and cache reconciliation, and talks to a `Drafter` protocol (`src/skulk/worker/engines/mlx/drafters/`) behind which family-specific draft mechanisms live: Qwen3.5 sidecar MTP heads (fc projection plus the sidecar's transformer block with a private KV cache, quantized on load to match the target), DeepSeek projection-only heads, and the Gemma 4 assistant model (a chain-trained companion that cross-attends the target's KV cache). Family facts (sidecar norm conventions, fc concat orders, hidden-state convention) are declarative data resolved from layout-keyed defaults plus model-card overrides, never constants in drafter code. The loop guarantees drafters a gapless, exactly-once stream of committed `(hidden, next-token)` pairs so stateful drafters keep positional history aligned with the target sequence. Rounds are *bonus-driven*: the loop carries an emitted-but-unforwarded bonus token, drafts up to the card's `mtp_max_depth` candidates from the bonus position, verifies `[bonus, drafts]` in a single K+1-token forward (the round's only target forward), commits the longest matching prefix, and samples the next bonus from the first non-matching row (the correction on a partial reject, the free next token on a full accept); the next round drafts from that position, so post-correction drafts, statistically the easiest, are never skipped. Cache reconciliation on a reject prefers the model's native `rollback_speculative_cache` (gemma4), else restores an SSM snapshot and *defers* the committed prefix to ride at the front of the next verify forward (extra verify width is effectively free on memory-bound decode), else plainly trims pure-KV caches. Depth is a per-model tuning knob set by measurement on the carded artifact. At temperature > 0, acceptance switches to Leviathan-Chen probability-ratio rejection sampling over the effective sampler distributions (with residual resampling on reject), preserving the output distribution exactly while keeping the speedup; depth is forced to 1 under sampling.
9. **Output streaming.** One model-family output runner publishes `started`, ordered payload frames, and one terminal frame on `DATA`: rank 0 for text, embedding, and speech families, or the primary terminal pipeline stage for image generation. The owning API validates that lifecycle before draining payloads into the request queue. On Zenoh each remote command has an independent bounded egress worker with a renewed-on-frame 30-minute idle lease, while same-node output short-circuits network egress. An omitted terminal therefore ends in typed failure and queue reclamation instead of retaining admission forever. The master does not index or relay output (see the Data plane note above).
10. **SSE serialization.** The API's adapter for the wire format converts each chunk to its on-the-wire shape (`data: {...}\n\n`) and yields it on the SSE stream.
11. **Termination.** A chunk with `finish_reason != None` sends `data: [DONE]\n\n` and closes the stream. (Stream termination is hardened against cancel races and silent worker failures.)

For non-streaming responses the same flow happens but the API accumulates chunks before responding once. For embeddings and image generation the runner type and Task type differ but the master/worker/runner shape stays the same.

## State and events

Skulk is event-sourced because distributed clusters need a clear notion of "what has the cluster agreed has happened." The mechanics:

- **State** (`src/skulk/shared/types/state.py`) is a Pydantic model treated as immutable by convention: `apply()` returns a new `State` rather than mutating in place, even though the model is not declared `frozen=True`. It carries everything every node needs: topology, instances, runners, downloads, tracing flags, network stats, and so on.
- **`apply()`** (`src/skulk/shared/apply.py`) is a pure function: `(State, IndexedEvent) -> State`. Given the same events in the same order, every node lands on byte-identical state.
- **The master indexes events.** Every event arrives at the master via `LOCAL_EVENTS`, gets a monotonically increasing index, gets persisted to the disk event log, and gets republished on `GLOBAL_EVENTS`.
- **Followers replay.** A new node bootstraps by requesting the current state snapshot, applying it, then replaying retained events at indices after the snapshot's high-water mark.

Download lifecycle is split by semantics. `DownloadPending` is a rare ordered start/reset decision that clears an older durable outcome; `DownloadCompleted` and `DownloadFailed` are terminal `NodeDownloadProgress` events retained in `State`. `DownloadOngoing` remains decodable for replay compatibility but new producers publish it only as telemetry. Repository callbacks are serialized through one bounded per-download coalescer, use the canonical registered byte total, and pass a monotonic fraction gate before latest-value telemetry admission. Every attempt has an opaque identity shared by transient and terminal status. This preserves terminal ordering even when the dedicated telemetry protocol delivers an older sample after its control event, prevents progress traffic from growing replay state, and keeps placement, workers, `/state`, and node health reading one effective overlay.

Why event sourcing here:

- **Observable history.** Every state change is replayable. Debugging a "how did we get into this state?" question reduces to inspecting the event log.
- **Deterministic recovery.** A node restart replays from the last snapshot + tail. No partial state.
- **Cheap state distribution.** Followers don't need a separate state-replication channel; events are the channel.

Operationally, the rule of thumb:

- **Events are past tense** ("`TaskStatusUpdated`", "`InstanceCreated`", "`RunnerStatusUpdated`", "`TaskDeleted`"). Once published, they're immutable history.
- **Commands are imperative** ("`PlaceInstance`", "`DeleteInstance`", "`TaskFinished`", "`SetTracingEnabled`"). They request the system change state.

`PlaceInstance` carries an optional `excluded_nodes` list. The master's placement planner treats those nodes as absent when scoring candidate cycles for that single placement only: it's a per-launch hint, not a cluster-wide flag. Already-running instances on the listed nodes are unaffected. Operators set the list from the dashboard's placement modal before pressing Launch. The effective exclusions are also stamped onto the placed instance itself, so automatic repair re-placements (a memory-refused shard, a failed download) keep honoring the operator's exclusions rather than searching the full topology; before the stamp existed, a repaired instance could land on exactly the nodes the caller excluded. A stable machine exclusion (`excluded_install_ids`, on the command and instance) is retained even while that machine is connected. Restart recovery carries every original stable exclusion onto the restored instance and resolves live node IDs for placement. A later rejoin can therefore change a peer ID without losing the machine exclusion when a fresh node writes the next recovery record. Repairs retain those stable exclusions as well.

The placement minted from `PlaceInstance` uses the command ID as its instance
ID. `POST /place_instance` returns both names for that value, giving clients an
exact acknowledgement-to-runtime correlation even when several operators
place the same model concurrently. A repair placement receives a fresh command
and therefore a fresh identity.

Discrete-GPU admission also accounts for committed concrete shards before their
allocations appear in telemetry. The usable pool is the smaller of observed free
VRAM and the physical working-set ceiling minus existing weights, overhead, and
stamped context-window estimates. Loaded allocations are not subtracted twice.
The master reserves locally created instances before queuing their events, then
hands those reservations to indexed state. Deletion removes the commitment only
when indexed; stale observed usage can still constrain the next load. API
previews, ordinary placement, repair, and steward placement share this accounting.
Exact GPU placements must also fit the remaining pool; omitted non-RPC backends
are resolved and stamped from advertised compatible engines before admission.
Legacy unstamped GPU-host shards reserve capacity conservatively.
An asynchronous exact or quick-launch refusal retains `placement_failed` history
for the acknowledged instance identity, including when API preflight succeeded. UMA pools retain
their existing host-memory rules. RPC instances retain observed-memory accounting
because llama.cpp selects their per-device partitions at runtime.

The planner's memory admission is per node, not summed across the candidate cycle: Tensor sharding splits the weights evenly across ranks while Pipeline allocates layers proportionally to each node's available memory, and every node must fit its weight share times a runtime-overhead factor (KV cache, activations, MLX buffers, the runner process) plus a flat floor, and an exact weights-equal-free-memory fit is rejected because it thrashes rather than runs. "Available memory" here is the GPU-wireable figure, `total − wired − anonymous − compressor` from a `vm_stat` snapshot taken alongside each telemetry sample, not the naive free-plus-inactive figure, which counts reclaimable file cache as used (after downloading a model, the weights sitting in file cache would deflate availability by the model's full size and refuse a placement that runs comfortably; macOS evicts that cache the moment Metal wires pages). It deliberately does not credit compression of idle anonymous memory. Because that availability rides the telemetry plane (last-write-wins gossip), it lags a teardown by a few rounds: right after an instance is deleted the freed memory is not yet reflected, so a placement issued immediately afterward (a test harness or a rapid model swap) would read deflated availability and be refused until the gossip settles. The recently-freed credit mechanism is disabled by default because deletion can precede actual memory release; admission waits for observed availability, with the worker's pre-load fit guard as the final check. Placement failures are typed: a topology gap, an exclusion that removed every candidate, a per-node memory shortfall (with the arithmetic), and the not-an-error startup cases where cluster info simply has not finished gossiping (`PlacementInfoPendingError`, which covers both phases: connection edges lagging node identities, and memory info lagging the edges) are all distinct, and `POST /place_instance` dry-runs the placement against replicated state so callers get the real reason as a 400/503 instead of an acknowledged command that silently fails on the master.

The master admits on the gossiped (telemetry-plane, last-write-wins) `ram_available`, while the worker's pre-spawn guard reads a fresh live `vm_stat` figure at load time. On a borderline multi-node split the live reading can sit just below the admitted estimate, so the master admits a cycle the worker then refuses. The worker guard therefore allows a small fit tolerance (10% of usable): a shard's footprint already bakes in the engine overhead factor, a full KV reservation, and a flat floor, so a sub-GB miss is within that pad and within live-versus-gossip jitter, and refusing on it would flip a placement the master admitted into a needless failure (a 0.2GB / 2% miss was observed refusing a 24B model at the load re-check across a 3-node ring). Only a shortfall beyond the tolerance, the signature of a node that genuinely lost memory since admission, trips the guard. When it does, rather than letting that instance vanish, the worker emits `RefuseInstancePlacement` and the master re-places the same model one node wider (`min_nodes` = refused width + 1) so each node holds a smaller share. On a heterogeneous cluster "wider" is not always possible even when a working placement exists: engines differ per node, so a GGUF model refused by one GPU node may fit alone on another GPU node while a Mac can never join its cycle. When no wider cycle exists, the master therefore falls back once to a single-node placement that excludes the refusing node. A refusal against that fallback is terminal: the master tears the placement down, cancels the model downloads it started, and gives up, which bounds the refusal chain at two hops so it can never oscillate between two refusing nodes. This self-corrects tight splits instead of requiring an operator to notice and re-launch.

A separate failure mode is a rank whose model **download** fails terminally (disk full, a transient Hugging Face or network error). The ring still forms and every rank waits for all ranks to become load-ready, but the failed rank never will, so the instance would otherwise sit "loading" forever with nothing to recover it. The master's plan loop detects this from replicated state (a not-yet-ready instance whose any rank node carries a terminal download failure for the model), fails any in-flight request bound to it with the download error surfaced, tears the instance down, and re-places the model at the same width while excluding the failed node(s). If no healthy node set can host the width (for example the failure was cluster-wide), the re-placement raises `PlacementError` and the master stops at the teardown, which bounds recovery to the available nodes rather than looping. Each replacement in a chain also avoids every node that already failed earlier in that chain, not just the latest one, so a failure that follows the model to every node (offline, an access error, a missing revision) ends after one attempt per node instead of cycling back to nodes that already failed. That memory survives a memory refusal in the middle of the chain, and it ends once a replacement is serving, so a later, unrelated failure starts with a clean slate. A transient or single-node failure therefore self-heals onto healthy nodes; a genuine shortfall fails cleanly with the reason instead of hanging. Recovery also clears the failed download record itself (resetting that node's download status to pending), because a stale terminal failure left in session state would otherwise condemn every future placement of the same model touching that node long after the cause, such as a freed disk, is gone.

This recovery is made visible so it is not mysterious. `GET /state` attaches a derived per-node health summary (a level of ok, warn, or error plus reasons, each with a message and a remediation), computed read-only from state already in the response: a terminal download failure on a node, a low or full models-volume disk (a pre-emptive warning before a download fails), and a node whose heartbeats are late enough to be at risk of pruning. The dashboard renders an amber or red badge on the affected topology node whose hover names the problem and how to fix it, so an operator sees why a node is being routed around rather than watching placements quietly avoid a normal-looking node.

Liveness itself is judged across both planes, and the distinction matters when reading state directly. Ordered events bump a node's `last_seen` in replicated state, but a healthy node may legitimately log nothing for long stretches: readings that rarely change (connectivity among them) are forwarded only when their payload differs from the last value the master confirmed into the log (the worker keeps re-sending an unconfirmed change each poll until it sees it echoed back, then goes quiet), precisely so the event log records history rather than heartbeats. (Periodic identical events are actively harmful here: they fill the bounded replay tail that joining nodes must consume, and replaying that accumulated burst can saturate a slower node's send queues and flap it out of the cluster.) The primary live signal is a payload-free `NodeHeartbeat` reading published on the telemetry plane every two seconds. Each peer stamps its local receipt time, so liveness never trusts a sender's wall clock. Ordinary non-heartbeat telemetry receipt remains an independent fallback, and the last indexed control event remains a final fallback for a node that has just joined. The master emits a one-shot warning when the dedicated heartbeat gap reaches ten seconds, logs recovery when it resumes, and prunes only when the freshest of all three signals exceeds the 30-second timeout. `NodeTimedOut` persists the deciding last-event, heartbeat, fallback-telemetry, effective, and timeout ages so the event log explains the prune after the ephemeral receipts are gone. A prune has one more cleanup obligation: because a killed node returns with a brand-new identity, lifecycle tasks (a mid-flight `Shutdown`, for example) belonging to an already-deleted instance can never be completed by anyone; the master reaps such tasks with a terminal failure after a short grace, so cluster task state converges instead of accumulating zombies. The API health summary uses the same three-signal freshness model. The consequence worth remembering: `last_seen` means "last logged event", not "last observed alive"; freshness lives primarily on the telemetry plane.

Task failure is part of the same event flow. The master's plan loop (the
same reconciliation pass that deletes instances on dead nodes) emits
`TaskFailed` for any in-flight API task (text generation, image generation,
image edits, embeddings) whose instance is gone or being torn down, computed before
`InstanceDeleted`/`NodeTimedOut` so the failure indexes ahead of the applies
that remove the task from state. The API reacts by delivering a terminal
error chunk into that command's stream: streaming responses close with an
error event, non-streaming requests fail instead of hanging. Two failure
shapes bypass this flow and are handled at their own boundaries: operator
instance deletion cancels in-flight tasks via `TaskStatusUpdated(Cancelled)`
(the API terminates those streams too), and a master failover starts a new
session that cannot carry the old session's tasks at all, so the API's
session reset fails every still-open command stream directly before
discarding its queue maps. Together these guarantee an open request is
terminated within seconds of any node death rather than dangling until the
client's own timeout.

Instance failure is retained separately from the request that happened to
expose it. A worker that gives up after repeated runner crashes, a wedge, an
unresponsive spawn, or an immutable model-identity rejection sends `FailInstance` instead of
an ordinary delete. The master emits `InstanceFailureRecorded` while the
placement still exists and only then emits `InstanceDeleted`. Node-loss and
terminal placement-recovery paths do the same. `State.instance_failures` keeps
the newest 64 records, replacing duplicate reports for one instance, so
`GET /state` API consumers and Skulk's own fabric cognition can explain why a
model vanished after its live instance and short-lived task records are gone.
Clean operator stops use `DeleteInstance` and intentionally
do not create failure history. The record contains stable categories, bounded
operator-safe runner detail, model and instance identities, assigned nodes, and
the master's UTC acceptance time; it never contains prompts or generated
content. Assigned-node history is limited to 64 entries; every retained
instance, model, and node identifier is limited to 256 UTF-8 bytes, with larger
values represented only by stable SHA-256 references. Replay rejects non-string
node identities rather than rewriting corrupted state. These constraints keep
repeated failures and replicated snapshots strictly bounded.

A snapshot-bootstrap rollout has one operational rule: once a master starts compacting old replay history after writing snapshots, older nodes that only know how to "replay from event 0" should be considered temporary guests during the rollout window. Upgrade all nodes before relying on bounded retention as the steady state.

### Heterogeneous nodes and capability-aware placement

GGUF memory admission separates artifact geometry from node serving settings.
The selected header supplies attention and recurrent dimensions through
`GgufCacheGeometry`; generated cards use those artifact dimensions even when a
repository config describes a different base-layer count. For the supported
Qwen3.5 scalar layout, admission charges FP32 recurrent state across configured
slots and rollback rows, plus the target and embedded-MTP attention caches.
The Qwen 4 layout (`qwen4exp`) has its own mapping: its sparse-attention layers
cache keys, values and one indexer key row per token, its linear-attention
layers keep the same fixed state as Qwen3.5, and its n-gram embedding module
keeps one more history row. That layout is described by a per-layer vector and
indexer fields the signed header evidence cannot carry, so a signed Qwen 4 card
declares the geometry and Skulk's own header reader resolves it for a card
added from Hugging Face.

Weights are admitted at file size, with one exception. A card may name weights
the served llama.cpp engine reads from disk on demand
(`runtime.served_lazy_weight_bytes`, Qwen 4's n-gram table). The `llama_server`
runner starts the server with `--lazy-mode on` for such a card, and admission
leaves those bytes out of resident weights for a shard resolved to a
`llama_server` lane and nowhere else, so the reservation follows the launch
flag.
`NodeResources.llama_server_settings` advertises the existing environment
controls, and placement stamps them into shard metadata. The runner rejects a
changed stamp before launch. For registry models, the TUF client reads the separate
`v1/gguf-metadata.json` target from the same verified metadata refresh. Its target
version, catalog snapshot, card ID and exact artifact must match before header
facts become runtime geometry. The canonical catalog and card bytes are unchanged,
so older readers can ignore the auxiliary target. Runtime cards retain the exact
header evidence in `registry_gguf_metadata`; supported header dimensions correct
base-config counts that omit NextN blocks. This projection participates in the
full-card authorization digest, so changed geometry cannot reuse a different
approved memory contract. Bounded hash- and snapshot-bound cached evidence survives
temporary registry outages; mismatched or corrupted cache pairs are rejected.

A cluster can mix node types: Apple Silicon nodes serving MLX models and
non-Mac (for example AMD/Linux) nodes serving GGUF models through llama.cpp.
Placement is capability-aware so each model runs only where it can.

Every node advertises the compute **backends** it can serve as
`<engine>-<compute>` tags. The tag folds two axes into one self-describing
string: the engine selects the worker runner class (`mlx` or `llama_cpp`), and
the compute names the accelerator (`metal`, `vulkan`, `rocm`, `cuda`, `cpu`). A
macOS node advertises `{mlx, mlx-metal}`; a Linux node with an importable
`llama_cpp` built for its GPU adds `{llama_cpp, llama_cpp-vulkan}`. Backend
tags are derived per node from observed hardware and configuration (see
"A node that just works" below) and
gossiped on the telemetry plane as part of `NodeResources`.

The same reading carries exact `engineBuilds` and open `hardwareClasses`.
Python engines identify their installed distribution version; the configured
vLLM CLI reports the version of its separate managed environment, and native
served binaries use a SHA-256 content identity. Operators can supply a
canonical upstream identity with `SKULK_ENGINE_BUILDS`, a JSON object keyed by
engine or backend tag. These values are evidence inputs, not capability
declarations: they can satisfy an exact signed support claim only for a backend
the node already advertises.

`NodeResources` also carries the DATA transport that startup actually resolved
(`gossipsub` or `zenoh`). This is a fleet invariant, not a placement preference:
Skulk does not bridge the transports. `GET /state` merges the live resource map
back under `nodeResources` and derives an error-level
`data_transport_mismatch` health reason when live nodes disagree. The topology
health badge and per-node diagnostics therefore fail loudly instead of leaving a
cross-transport output timeout unexplained. A missing first resource reading is
treated as unknown during startup; a mismatch requires positive advertisements
of both transports.

Uniform transport advertisement is not the same as a formed mesh, so
`NodeResources` also carries `zenohConnectedPeers`: the number of cluster
members the node holds an authenticated Zenoh transport to, sampled from the
session that owns the data plane at each advertisement. Only peers whose links
present the cluster's member certificate count, so a transport that access
control quarantines can never mask isolation. A startup grace window advertises unknown (`null`) while
mesh formation is still in flight; after it, a count of exactly 0 on a node
whose fleet has other live Zenoh members raises the error-level
`zenoh_isolated` health reason, and the node itself logs a recurring warning
naming the fix. This closes the silent-failure shape where a member that
multicast scouting cannot reach (for example one joined over a routed or
overlay network) looks healthy on the control plane while every remote stream
through it dies with transport errors. The placement planner consumes the same
positive-evidence predicate: it removes every candidate cycle touching a known
isolated node and returns a specific placement error if none remain. Unknown
peer counts stay eligible during startup, so missing telemetry does not create a
false hard failure.

Existing text placements are protected at the owning API as well. While
awaiting output, the API polls fresh resource evidence once per second for
only the actual task's rank-zero producer and its own return endpoint. A
positively isolated endpoint yields `data_plane_unavailable`, cancels active
work and releases the request queue. An already terminal task gets
`TaskFinished` instead, preserving command-map cleanup. Same-node delivery
bypasses this remote-path check. Missing, startup-unknown or stale resources
cannot establish failure, and an unrelated isolated node cannot veto a
request. Health polling neither creates a first-token deadline nor resets the
existing inter-output idle budget; caller backpressure is excluded from that
budget. Buffered output is consumed before deriving a new health failure.

Zenoh is the shipping default, including for a zero-config installation. Startup
binds a specific private-LAN or CGNAT fabric IPv4, falling back to loopback on
offline or public-only hosts, and enables local multicast scouting when no
explicit peer list is configured. A public listener requires an explicit
`SKULK_ZENOH_LISTEN`. Routed and Tailscale deployments can set
`SKULK_ZENOH_CONNECT`, which keeps multicast off and uses those fixed
endpoints; `SKULK_ZENOH_LISTEN` overrides the selected listener.
`SKULK_ZENOH_DATA_PLANE=0` is the explicit legacy-gossipsub escape hatch. This
keeps a fresh install on the same data-plane implementation as the regular E2E
qualification fleet instead of silently testing and shipping different paths.

The Zenoh session is a cluster boundary keyed by the same secret as the
control plane. The libp2p private-network pre-shared key derives from
`NETWORK_VERSION` plus `SKULK_LIBP2P_NAMESPACE`, and the Rust networking crate
derives three data-plane values from it one way (`data_plane_trust.rs`). First,
a multicast scouting port on the shared `224.0.0.224` group, so clusters with
different namespaces normally scout apart (a rare shared port only exchanges
scout packets, which the TLS handshake then refuses); the port is logged at startup
for host firewalls. Second, an Ed25519 certificate authority that every node
derives identically; each process issues itself an ephemeral member
certificate, and every link is TLS 1.3 with mutual authentication (`tls/` is
the only link protocol, and operator `tcp/` endpoints are rewritten to `tls/`).
Third, a member name under the reserved `.invalid` domain carried by every
member certificate. Zenoh's TLS dialer also trusts the public Web PKI roots, so
a default-deny access-control policy admits traffic only on links whose peer
presents that name. A device without the key therefore cannot join, read, or
inject, and a passive observer sees only ciphertext. The guarantee is only as
strong as the namespace: with the default namespace, or a blank one, the key
is public, as it is for libp2p, so links are encrypted but any Skulk node can
join. Neither the
namespace nor anything derived from it is logged or served; logs and
`GET /v1/diagnostics/node` report only a domain-separated fingerprint.

The llama.cpp runner loads GGUF models with Flash Attention on by default (the
modern llama.cpp default; it fixes the slow padded-V-cache and full-size
sliding-window-cache path that gemma-style interleaved attention otherwise hits).
Set `SKULK_LLAMA_CPP_FLASH_ATTN=0` to disable it on a node whose compiled build
lacks Flash Attention kernels.

Alongside the two in-process engines (MLX and llama.cpp) there is a third,
**served-backend** engine (`llama_server`). Instead of loading the model in the
worker process, it launches an external `llama-server` subprocess and proxies its
OpenAI HTTP API. This is what unlocks llama.cpp's **native multi-token-prediction
speculative decoding** for models that ship MTP heads (Qwen3.6, DeepSeek, GLM,
Kimi, Nemotron): that machinery lives in the llama-server application, not in the
library the in-process runner links, so the only way to use it is to run and proxy
the server. A node offers this engine when `SKULK_LLAMA_SERVER_BIN` points at a
`llama-server` binary (built recent enough to expose `--spec-type`), and a model
opts in through its card's `compatible_backends` (`llama_server-…`) plus the
`served_spec_type` / `served_spec_n_max` runtime fields (for example
`served_spec_type = "draft_mtp"`). Most MTP families ship the heads inside the base
GGUF, but some speculative modes need a separate small draft model: a card names it
with `served_spec_draft_repo` / `served_spec_draft_file` and the worker downloads it
as a companion and passes it to the server as `--model-draft` (this is how Gemma 4
runs MTP, via its assistant as the draft model; `draft_dflash` engages a separate
block-parallel DFlash speculator the same way, for the drafter families
upstream's dflash architecture implements). The engine coexists with the
in-process llama.cpp runner; the same managed-server-plus-proxy shape carries the
`vllm` engine described next. See the setup notes for a non-Mac node in
[AMD / Strix Halo nodes](amd-strix-halo-nodes) and the env vars
`SKULK_LLAMA_SERVER_BIN` / `SKULK_LLAMA_SERVER_BACKENDS`. A node-local
`SKULK_LLAMA_SERVER_FORCE_NO_SPEC=1` forces speculative decoding off even for a
card that asks for it, so the same GGUF can be served in plain decode as an
apples-to-apples MTP-off baseline (a benchmarking and diagnostics knob, not for
normal operation).

The served engine also owns GGUF vision when the card pins one exact
`vision.projector_file` and `vision.projector_size` at the base artifact's
immutable `source_revision`. The worker authenticates that file against the
installed manifest, launches `llama-server --mmproj`, and disables projector
GPU offload only for an explicitly CPU-resolved placement. Vision and native
MTP may be enabled together; that combination runs with one server slot until
concurrent multimodal serving is qualified. Text-only and non-MTP vision
instances retain the configured slot count.

The served engine also serves GGUF embedding cards, which is how embeddings
reach Linux GPU and CPU nodes and not only Apple Silicon. A TextEmbedding card
on a `llama_server` lane gets a dedicated server started in llama.cpp's
embeddings mode (`--embeddings`) with one slot and batch sizes that cover its
window: the card's `context_length`, or the smaller window placement stamps
when the node's memory admits less (CPU and unified-memory placements can).
An encoder takes its whole input in one pass, and the server's 512-token
default would refuse anything longer. The model's pooling
comes from its own GGUF metadata and vectors are L2-normalized, as llama.cpp
does by default, so the server reproduces the artifact's recipe without Skulk
passing either. llama.cpp never truncates an input past its window, so the
runner truncates first, at that same effective window, through the server's
own tokenizer (`/tokenize` and `/detokenize`), matching the safetensors
runner's contract, and returns
vectors in input order. Dispatch is serial to match the single slot, and an
embedding card never spans a multi-node RPC cycle. A GGUF card and the
safetensors card of the same model are different vector spaces: vectors are
comparable only within one card.

A second served-backend engine, `vllm`, reuses that same shape with a `vllm serve`
process instead of `llama-server`. vLLM is the **GPU-serving fast path**: its
continuous batching and paged attention keep latency low and grow aggregate
throughput as concurrent requests pile up, exactly where the single-stream engines
fall over. A head-to-head on a rented A100 (same gpt-oss-120B weights on both
engines) made the trade-off concrete: under 64 simultaneous requests llama.cpp's
time-to-first-token blew out to about 31 seconds while vLLM stayed near half a
second, and vLLM's total throughput kept climbing where llama.cpp flattened; but
for a *single* request llama.cpp was faster, because that particular A100 has no
native FP4 hardware and vLLM had to emulate the model's 4-bit format (a gap that
closes on newer Blackwell GPUs). So vLLM does not replace the in-process engines,
it **coexists** with them, and the planner chooses per model by the node's hardware
and how much concurrent load it expects. A node offers vLLM through a usable explicit `SKULK_VLLM_BIN` or an installed
or installable managed GPU runtime (`vllm-cuda` / `vllm-rocm`), and a
card opts in through `compatible_backends`. Because the right engine now depends on
the GPU *generation* (FP4 support and all), each node also reports its GPU compute
capability in telemetry, so placement can eventually route a model to the metal
that serves it best. Unlike the in-process MLX batch loop, the vLLM runner creates
concurrency by keeping several proxied generations in flight at once (one streaming
HTTP request per worker thread, bounded by `SKULK_VLLM_MAX_CONCURRENT_REQUESTS`) so
the server actually *sees* concurrent requests and its continuous batching engages;
without that the batching benefit never appears. The runner reports itself
running while any generation is in flight and returns to ready only when the last
one drains. Context windows for vLLM placements are deliberately capped (32,768 tokens,
applied at the placement stamp): vLLM commits and optimizes its entire
declared window at engine start, so a 262k-context card would otherwise turn
a minutes-long bring-up into more than an hour. Applying the cap where the
window is stamped keeps request admission and the serving engine in
agreement; it retires when vLLM-aware admission arrives. Checkpoints that
ship native multi-token-prediction heads (Qwen3.6 among them) can declare
vLLM speculative decoding on their card, engaging the model's own prediction
heads with no separate draft model; measured on an A100, this roughly
doubles single-stream decode on the dense Qwen3.6. This slice is
single-node text generation with tool calling: when a card pins vLLM's
native tool-call parser (the explicit runtime field
`vllm_tool_call_parser`; there is no family fallback, because one model
family can span tool-call generations with different wire formats), the
runner launches the server with it and a tool-enabled request runs
unstreamed so the caller receives the assembled call, the same shape as
the llama.cpp engines; a card with no resolvable parser rejects tool
requests loudly instead of silently dropping them. The server's share of
GPU memory is sized to the instance's placement: the runner passes the
fraction of the device that holds the memory Skulk reserved for the model,
so vLLM can share a GPU with other models and stays within its reservation
instead of claiming a fixed 90% of the device. An operator can pin a fixed
share for a GPU dedicated to vLLM. Logprobs, vLLM's own multi-GPU
parallelism, and vLLM-aware memory admission are follow-ups.

The vLLM server's lifecycle is guarded against GPU-memory leaks in both
directions. On teardown, the runner signals the server's entire process
group (the server starts in its own session), because vLLM runs its actual
engine in a grandchild process: terminating only the direct child could
leave that engine core alive holding the full GPU allocation. And at worker
startup, before the node advertises any capacity, a one-shot sweep reaps
engine-core processes orphaned by an earlier abrupt shutdown (recognized by
their process title and the fact that their parent is gone); without it, a
crashed node could come back up with tens of gigabytes of GPU memory
invisibly held, refusing placements for space nothing appears to own. Each
reap is logged, so a node that recovered says why.

The `llama_server` engine is also how a GGUF model larger than any single GPU node gets
served: **multi-node memory pooling over llama.cpp's RPC backend**. When a model
fits no single node but fits the combined GPU memory of several `llama_server`
nodes, the planner places an asymmetric pair of roles instead of a ring: one
**driver** node runs `llama-server --rpc donor:port,...` and holds the model
file, and each **donor** node runs a small `ggml-rpc-server` that lends its GPU
memory. llama.cpp itself splits the weights and KV across the pooled devices in
proportion to their free memory, so Skulk assigns no layer ranges; the placement
just picks the driver (the largest usable capacity after any fixed projector
reservation, with model locality as a tie-break), chooses each donor's endpoint
address from the observed connectivity between the pair (preferring the fastest
interconnect, such as a USB4/Thunderbolt link between two Linux boxes), and
stamps both onto the instance. Pooling trades some decode speed for capacity
(the point is the model class that otherwise cannot run at all, not a speedup),
and prefill is unaffected. A single-node placement is always preferred whenever
the model fits one node, so this shape only appears for genuinely pooled-only
models. If a donor dies mid-generation the driver exits immediately and the
normal crash recovery tears the instance down and re-places it.

Vision RPC is deliberately narrower than text-only RPC: every rank must share
one exact `llama_server-cuda`, `llama_server-rocm`, or `llama_server-vulkan`
tag. The complete projector footprint is reserved on the driver before pooled
model/KV admission, and image bytes are delivered only to that driver because
donors never execute inference. Distributed MLX vision continues to deliver
the image to every selected rank.

A model card's legacy runtime projection declares two placement axes that are
deliberately separate from the memory/topology axes above:

- `compatible_backends` is a **hard filter**: the planner excludes any node whose
  advertised backends do not intersect it. A GGUF card lists the llama.cpp
  backends, so it can only land on a llama.cpp node; an MLX card lists MLX, so it
  stays on the Macs; a speech card lists `mlx_audio`, so it can only land on a
  node whose probed `mlx_audio` package can serve it. This is what keeps an MLX
  model off an AMD node, a GGUF model off a Mac without an MLX llama.cpp shim,
  and a TTS/STT model off a text-only MLX runner.
- `backend_preference` is a **soft score**: when several compatible nodes
  qualify, the planner prefers the node whose backend ranks earliest in the
  card's preference list (for example preferring a GPU backend over CPU). The
  list is fallback order, not a client selection: if an earlier backend or host
  is not currently admissible, placement continues with the next candidate.
- `max_pipeline_split_layer` is a **hard sharding constraint** for architectures
  whose tail layers reuse KV from earlier concrete layers. Proportional layer
  allocation may move boundaries left, but never beyond this limit; the usual
  per-node memory check then validates the adjusted shards before launch.

The signed registry adds upstream architecture/engine compatibility mappings
without rewriting cards. Placement expands declared engines to the node's actual
compute lanes and may add independently signed upstream mappings. Implemented
runner operations, real package ABI/compiled targets and live resource availability
are checked locally. Load/feature qualification records preserve their exact
artifact, build, hardware and workload provenance for reporting; missing, stale,
differently scoped or failed qualifications do not restrict otherwise compatible
hardware. Artifact completeness remains a dependency of the affected operation,
not a requirement to physically qualify every capability before model loading.

The engine axis (which runtime) remains orthogonal to the node axis (which
machine). The master resolves and stamps the concrete backend selected for each
node. The worker trusts that stamped choice and repeats the exact signed-matrix
check when it must use its node-local fallback. See the
[AMD Strix Halo nodes](./amd-strix-halo-nodes.md) guide for bringing up a
non-Mac node.

Model authorization is resolved before that admission pass without a second
approval ceremony. Publishing a revision-pinned signed registry card authorizes
the exact repository content selected by that card regardless of whether its
evidence provenance is Foxlight, agent, or community. Explicit model addition
is the corresponding operator decision for a custom card; when the caller omits
a revision, Skulk resolves `main` once and persists the immutable Hub commit.
The add response waits for its exact ordered mutation to appear in the local
catalog before acknowledging success. Historical executable custom cards with
no immutable revision are not grandfathered into this authorization model;
they fail closed until an operator re-adds them and thereby pins current truth.
An installed card without a registry identity (recorded from a card an earlier
Skulk release shipped) stays authorized, as that release authorized it. The
planner therefore applies backend preference, locality, and capacity normally without a
trust-based node or model filter. Historical `model_trust` configuration and
approval endpoints remain inert compatibility surfaces for rolling upgrades.
Card lookup is deliberately non-mutating: read and launch paths may refresh the
signed registry but never synthesize or persist an unknown Hugging Face card.
Only the authenticated add endpoints cross that boundary. A caller-specified
exact placement must also reproduce the effective local catalog card byte for
byte across its shard assignments; matching an alias alone cannot substitute
caller-selected executable content. The elected master repeats that exact-card
comparison against its command-ordered card view immediately before accepting
either a quick or caller-specified exact placement, so a concurrent card
replacement or deletion wins before stale repository code can launch.
Installed cards without a registry identity that execute repository code
require an immutable source revision. Installed custom-card sidecars remain
artifact-integrity records, but only the durable custom-card definition keeps an unsigned model selectable; a
deleted custom card therefore cannot be recreated from retained model bytes.
Separately hosted processor, vision-weight, assistant, MTP, and speculative
draft repositories require their own immutable companion revisions for signed,
custom, and installed cards alike.
A card that depends on engine or runner behavior added in a particular release
names that release in `min_skulk_version`. A node below the floor treats the
card as absent wherever it would load it (the signed registry, an installed
record, a custom file) and logs why once, and the exact-card add endpoint
refuses it. Releases that predate the field already skip a signed card
carrying vocabulary they do not know, without refusing the rest of the
catalog, so the registry can publish such a card as soon as a release can
serve it, while older releases keep their working catalog. The floor never
caps newer releases.
The low-level explicit-download route is operator-authenticated and compares
its embedded shard card with the same authorized catalog before admitting bytes
to a node. Exact comparison ignores only the TUF snapshot publication stamp;
all executable, source, artifact, runtime, and capability truth still matches.
Custom-card creation accepts only a direct loopback request or an authenticated
operator-gateway request with write scope; successful gateway validation is
carried to the canonical route in the ASGI scope rather than through a
caller-spoofable header. Config convergence carries the Hugging Face token
across the PSK-encrypted fabric, so a token entered in any node's Settings
reaches the nodes that download; an absent-or-blank incoming token never
erases a recipient's local one, each write atomically replaces the owner-only
config file, and the HTTP config surface never returns the token. `POST /place_instance` re-evaluates current facts at launch.

For GGUF text models the curated registry cards use that preference order deliberately:
they list both llama.cpp engines as compatible but rank the served
`llama_server` tags ahead of the in-process `llama_cpp` tags. The in-process
runner serves one request at a time, so under concurrent load its aggregate
throughput stays flat as clients are added; the served engine keeps several
generations in flight against `llama-server`'s parallel slots, and aggregate
tokens per second then scale with concurrency instead. Serial does not mean
unmanaged: the in-process runner admits requests through the same dispatch
loop the served engines use, at a width of one, so admitted work is bounded,
cancellation is race-safe, and every generation reports its serving node and
concurrency to the performance-envelope diagnostics rather than queueing
invisibly. On a node that
advertises a llama-server binary the model serves through the served proxy; on
a node without one, the preference is a soft order intersected with the node's
advertised backends, so the same card falls through to the in-process runner
unchanged. The per-node `SKULK_LLAMA_SERVER_PARALLEL` setting (default 16) names
how many generations that node serves at once, and the runner honors it exactly.

Above one slot the runner launches the server with a unified KV cache, which is
what makes that count honest. llama.cpp gives a slot the whole `-c` window when
the cache is unified and only an equal share of it (`n_ctx / N`) when it is not,
so without the unified cache asking for more slots would silently shrink every
request's real window below the limit placement stamped and the API admits
against. The unified cache costs no extra memory: the same total number of cells
is shared across slots rather than partitioned between them.

The slots still contend for one pool rather than private shares, so Skulk gates
generation by aggregate token reservations. It asks llama-server's
chat-completion token-count endpoint for the exact rendered prompt length,
adds the request's maximum output, and queues the request FIFO until that
reservation fits. FIFO ordering prevents a large reservation from starving
behind a sustained stream of later small ones. An omitted `max_tokens` receives
Skulk's normal 4096-token default; if token counting is unavailable, the request
reserves the whole pool and runs alone instead of risking an underestimate.
Thus the shipped 16-slot ceiling supports concurrent bounded traffic without
allowing a burst of long requests to exhaust and terminate the server.
`SKULK_LLAMA_SERVER_PARALLEL=1` remains an explicit serial-isolation option.

Context sizing for the GGUF engines is dynamic rather than a fixed constant.
Placement reserves KV cache for an 8192-token admission floor, but the window a
runner actually serves comes from a memory-fit ceiling the master computes once
at placement time and stamps onto the instance: for each hosting node, the
tokens whose KV cache fits that node's GPU working set after its weight share
and overhead, taken as the minimum across nodes and capped at the card's
advertised maximum context. Every rank reads the stamped value rather than
recomputing it, which is what keeps multi-rank admission verdicts identical
(divergent verdicts deadlock the collectives)
(`instance_context_token_limit` in `src/skulk/shared/models/memory_estimate.py`).
The engines that commit their whole context window at load (in-process
llama.cpp, llama-server, vLLM) take that static fit where the window lands in
discrete GPU VRAM, the same pool placement admitted the model against.
Everywhere the window is committed in system RAM (Apple unified memory, a
unified-memory AMD APU whose load-time amdgpu allocation also consumes host
pages, a CPU-resolved shard) the master sizes it instead from the live
available memory it has just admitted the placement against. The master
hands every placement path node memory already net of the footprints of
placements it has committed but telemetry may not show yet, pending ones
included, so two back-to-back placements neither admit nor size a window
against the same untouched figure; the charge is taken against the node's
working-set ceiling, at the stamped window for a fixed-window engine and at
the admission floor for a lazily growing MLX cache; a placement whose load
telemetry cannot have shown yet (awaiting its indexed echo, still
loading, or loaded for less than a short settle period, since memory
telemetry is sampled on its own cadence) is also taken off the observed
figure, and the GPU pool of a
unified-memory APU is derived from the reserved figure. On a unified-memory
AMD APU a Vulkan shard is charged only until its load has shown: once
loaded it sits in the BIOS VRAM carve, which the observed carve usage
already takes off the pool, so charging host RAM as well would count it
twice (a ROCm video engine was refused beside a loaded Vulkan steward that
way). That live figure is
reduced by the worker guard's fit tolerance as headroom, then capped at the
node's GPU working-set ceiling and at the static fit, and never below the
floor; a node without a live reading keeps the floor. The worker's own
pre-spawn guard checks that stamped window against its current free memory
before loading, so a reading that has gone stale by load time is refused
rather than committed. On a unified-memory AMD APU a Vulkan engine's window
is checked against the combined pool only, because it fills the carve before
it takes host pages; a HIP engine there, which allocates from host RAM, is
also checked against host RAM. An uncomputable fit (a card without KV-head metadata,
or a pooled RPC placement) also clamps back to the floor rather than
committing a fictitious window that would fail at load. MLX is unaffected
either way: it grows its KV cache lazily per request and keeps the full
memory/card fit. The practical effect is that a node can serve a model at the
largest context that actually fits it, on unified memory as well as on a
discrete GPU, instead of a fixed clamp that makes served models unusable for
real-context work.

That largest window is a ceiling, not the default. Because llama-server,
in-process llama.cpp and vLLM reserve the whole window's memory when the model
loads, a placement that names no window gets the fleet's served context
default instead (`inference.served_context_tokens`, 32768 unless changed in
Settings), bounded by the memory fit and the card maximum. A placement may ask
for any window up to the ceiling (`context_tokens` on `POST /place_instance`,
or the context field under the dashboard's placement options); the placer
honors the request exactly or refuses it naming the ceiling, and repair
re-placements carry the request forward. Placement previews report the
ceiling, the default, whether the engine reserves at load, and the per-token KV
cost, so the memory a window reserves is visible before launch. MLX keeps the
full fit by default, since it reserves nothing ahead of use. The
[Architecture Reference](architecture-reference) carries the exact admission
arithmetic.

The compatibility decision has four independent layers: intrinsic model
capability, selected-artifact completeness, exact engine/build support, and
Skulk runner support. Signed capability claims preserve the first two even when
Skulk cannot use them yet. The support matrix supplies the third. Platform
limitations remain code-level gates applied last (for example, served vision
requires an exact projector pin, and only `mlx_audio` owns TTS/STT), so catalog
truth never shrinks to today's platform and no model card
needs editing when Skulk catches up.
Speech serving is the largest current example of that gating and has its own
section below.

Model families do not agree on how a tool call is written, so the in-process
engines read the call out of the generated text with a shared set of dialects.
The llama.cpp runner uses that set for every call its own chat handlers did not
already parse; the MLX engine reaches it through four of the parsers it wires
onto a tokenizer (the generic marker dialect, the unmarked dialect, the
Gemma 4 dialect, whose family parser now delegates to the shared
implementation, and the Mistral dialect, which deliberately replaces the
tokenizer-supplied family parser and falls back to it for the upstream call
form), while any other family parser the tokenizer supplies is used directly
and gpt-oss and DeepSeek keep their own token-level parsers. Muse Glimmer
keeps a channel parser of its own on the MLX engine: its reasoning, answer,
and tool calls are all channels of one grammar (`to=self`, `to=user`, and
`to=<tool>` carrying Meta's ATEM markup), so one streaming parser owns the
whole split and hands tool channels to the shared ATEM dialect reader.
Some families wrap the call in markers: a `<tool_call>` block carrying Hermes
JSON, Qwen3 XML, or GLM `<arg_key>`/`<arg_value>` pairs, a harmony
`to=functions.NAME` channel, an ATEM `<atem:function_calls>` block, or a
Mistral `[TOOL_CALLS]` array. Llama uses no
opening marker at all: it writes the call object directly, sometimes prefixed
with `<|python_tag|>`, and ends the message with `<|eom_id|>` rather than a
closing marker. Skulk adds `<|eom_id|>` to the stop tokens for any model whose
vocabulary has it, because Llama declares only its end-of-turn token and
without that the model runs past the end of its own call and starts writing the
next turn.

Two rules keep the unmarked case honest. A block that opens on `{` may just be
a model answering in JSON, so a block that does not parse as a call is
delivered as content rather than reported as a failure. And a call is only a
call if it names a tool the request offered: models reach for their own
built-ins (Llama answers some plain questions with a call to `print`, gpt-oss
has `python` and `browser`), and a caller has no implementation for those, so
those blocks come back as content too.

A request that offered no tools gets the same protection on every engine. The
MLX parser scans anyway and delivers recognized blocks as marker-stripped
content, and the engines whose parsers never run without tools (the served
`llama_server` and `vllm` runners, whose servers only parse when tools are in
the request, and the llama.cpp runner's recovery branch) stream their content
through a shared scaffolding scrub instead: the cross-dialect marker
vocabulary is removed, with partial markers held across chunk boundaries, so
a model that writes a call nobody asked for cannot leak control markup to the
caller as answer text.

The llama.cpp runner serves GGUF models single-node and matches the MLX runner
on the capabilities llama.cpp supports natively: per-token logprobs (with the
top alternatives) and tool calling. A tool-enabled request runs unstreamed so
the caller receives an assembled tool call rather than fragile token-by-token
deltas; if the model answers in prose instead, that prose streams back normally.
Logprobs requires the model to be loaded so it retains per-token logits, which
pre-allocates a buffer proportional to context length times vocabulary. At a
model's full trained context that buffer is large enough to exhaust a node's
memory on load, so logprobs is off by default and opt-in per node; enabling it
also caps the served context so the buffer stays bounded. The default path
serves at full context without it. Whether a given GGUF emits a structured tool
call (versus describing one in prose) depends on the model and its embedded chat
template, which the runner uses as-is.

## Video generation cards

Audio-video generation models are ordinary model cards with a `[video]`
section. The section states model truth and names no engine: the generation
modes (`t2va` text only, `fl2va` first and/or last frame, `ref2va` reference
images, clips, and audio), the trained duration range and frame grid (a frame
count is valid when `count % frame_grid_multiple == frame_grid_offset`, and
Skulk snaps requests up to that grid), canvas rules, whether output carries a
synchronized audio track and at what rate, sampling defaults, reference
bounds, and pinned companion artifacts (turbo LoRAs with their trained step
counts and sigma shifts, model patches such as a ControlNet union, prompt
embeddings, and engine graph templates). Every mode implies exactly one task
family (`TextToVideo`, `ImageToVideo`, `ReferenceToVideo`) and the card's
`tasks` list must agree, so placement, dispatch, and the catalog read one
story. An external companion repository must carry its own immutable
revision, the same rule as MTP sidecars and vision weights. A card may also
carry a `[license]` section with operator-facing facts, including a
`display_name` that user interfaces must show prominently when the license
requires attribution; Skulk surfaces it and never enforces it. Video cards
are listed by default, as image cards are, because the packaged apps have no
launch environment to opt in through; `SKULK_ENABLE_VIDEO_MODELS=false` hides
them on a node. A cluster with no machine that can run the video engine is
told so in plain words when it places one. The registry's MiniMax H3 cards pin every file of the ComfyUI
repack by size and content identity. The test engine's card ships beside the
engine in `worker/runner/test_video/`: it names no artifact, so the registry can
never supply it.

### Video jobs

The ComfyUI graph builder dispatches by model family. LTX-2.5 distilled
generation uses its own Gemma 4 encoder, joint audio/video latents, fixed
eight-step base and three-step refinement schedules, and a pinned
`latent_upscaler` companion. Image anchors are reapplied after upscaling;
appended guide tokens are cropped before upscaling and final decoding.
Both stages contribute to progress and timing. A silent container still
samples the joint audio branch and omits audio only at muxing. Its two-stage
renderer requires a 64-pixel output grid with edges of at least 128 pixels,
while the model's intrinsic grid remains 32 pixels. The card declares the
selected transformer's `distilled` variant; a dev or undeclared checkpoint
cannot silently use distilled sampling. Unsupported H3 controls are refused
before dispatch.

LTX request contracts also carry explicit pipeline/decoder selection, guided
negative conditioning and base-stage CFG/STG/modality scales, internal
keyframe spacing, and bounded automatic duration. Dev two-stage graphs bind
an exact distilled-refinement LoRA and freeze base audio during refinement.
Companion mode limits are enforced in request validation and file selection,
and projected as pipeline/decoder mode maps and duration-head mode lists.
Alternative decoders and duration heads are separately pinned `video_decoder`
and `duration_head` companions; primary component resolution excludes these
auxiliary files. Generated keyframe tokens are stripped before upscaling.
For an exact bundle, local upscaler/duration-head/alternative-decoder paths,
declared sizes and explicit revisions must agree with the primary manifest and
revision; external pinned packs remain separate. Source-audio conditioning and
editing cannot declare an aggregate reference-file limit of zero. These checks
preserve valid card identities and do not depend on hardware qualification.
Duration prediction feeds the same bounded frame count into video and audio
allocation; `video_probe.py` verifies actual dynamic container facts before
publishing a manifest. Comfy HQ requires a placed instance stamped with an issued
Res2s extension build; the ordinary Comfy core remains insufficient. Its base
stage uses 15 intervals by default, a 0.25 distilled LoRA, per-modality guidance
and rescaling, followed by three joint AV refinement intervals with LoRA 0.5.
The output keeps base-stage audio. Standard HQ decoding removes internal
keyframe slots before upscaling; DFR carries its detailing slots through
refinement. DFR spatial and
optional temporal refinement retain their exact companions and fixed Euler
sampling. Model metadata exposes workflow-specific defaults and issued
source/payload feature identities; consumers match the instance stamp rather
than inferring an old instance's capabilities from newer node inventory. Native HQ job records report its published profile separately: no base-stage LoRA and the selected refinement strength, with video/audio rescaling 0.45/1.0.

Backend compatibility and retained hardware qualification are separate.
A declared compatible backend does not require a benchmark for the exact
GPU; live engine availability, actual runner restrictions, complete artifacts
and resource admission still apply. Support claims attest tested tuples and
can extend compatibility without making missing benchmark evidence a denial.

Renders take minutes, so the API exposes them as jobs rather than a held
request: `POST /v1/videos` validates the request against the card (mode,
duration range, canvas grid, reference limits), stages any attachments for
the vision media path, records a `VideoJob`, opens the command's stream
queue, and sends `VideoGeneration` to the master. The master places it on a
single-host instance whose card serves the resolved mode. Progress frames on
`DATA` update the job; the terminal frame carries the output manifest; the
container itself arrives on `OUTPUT_MEDIA` and is assembled and verified in
the API node's `VideoStore`. The job completes only when both halves agree.
`GET /v1/videos/{id}` polls it, `GET /v1/videos/{id}/content` downloads the
MP4 or thumbnail, and cancel and delete stop whichever phase the job is in:
a running render is cancelled through the master, a container still in
flight is stopped at the producing worker. Every failure path, whichever
half fails first, funnels through one cleanup that deletes partial files,
releases held frames and deadlines, fails the job, and closes its queue.
Completed content expires after 24 hours, and the store evicts the oldest
completed jobs when a new artifact would exceed its byte ceiling or the
filesystem's reserve. Job records are mirrored to a JSON index so a
restarted API still lists recent jobs, with anything in flight marked
failed and completed artifacts re-verified before they are served.

### ComfyUI engine provisioning

The served video engine runs a pinned ComfyUI checkout headless from its own
managed environment, because ComfyUI ships as a repository rather than a
wheel and needs a torch build matched to the node's GPU stack. Provisioning
follows the store pattern the llama-server engine established: a pinned
commit and a hash-pinned torch wheel set recorded in the manifest, fetched
on demand, verified before use, and installed under the engines directory
keyed by pin, variant, and the wheel set's digest (a wheel change without
a pin change reprovisions rather than reusing an environment built on
other torch builds), built in a staging directory and renamed into place so
a half-finished install is never adopted.

Unlike llama-server, the video engine is never fetched at startup: its wheel
set is about 7 GB and most nodes never render video. Startup only wires an
install already on disk. A node that could install it (full participation,
video models enabled, online, no `SKULK_COMFY_BIN`/`SKULK_COMFY_ROOT` override
or autoprovision opt-out, git and uv available, and a wheel set recorded for
its machine and GPU; on AMD, only the Strix Halo GPU the ROCm wheels are built
for) advertises the `comfy` tags before installing anything:
`NodeResources.backends` includes them and `NodeResources.on_demand_backends`
names them. Placement treats such a node as capable, preferring a node whose
engine is already installed when nothing more important separates two
candidates, and the placement preview carries an `engine_install` notice so the
dashboard tells the operator, before the first placement, that the engine will
be installed with the model and placement will take longer; `POST
/place_instance` returns the same notice from its dry run, so a launch without a
preview is told too. When the instance
lands, the worker plans an `InstallEngine` task beside the model download,
holds `LoadModel` until it finishes, then re-derives its facts and publishes
fresh resources. Instances waiting for the same engine share one install. A
worker that shuts down mid-install, including the replacement that follows a
master change, ends the installer's commands and returns at once instead of
waiting out the download; the next worker plans the install again. The
install checks free disk space, provisions each eligible variant, and must see
the GPU from the new environment; an install that fails that check is removed,
because startup wires any complete install without checking it again. A failure
gives every waiting instance up with the `engine_install_failed` code and a
message naming the step that failed, and the next placement tries again. The
runner process starts before the install finishes, so it looks the managed
install up on disk rather than trusting its inherited environment; a runner that
finds no engine fails with the `engine-not-installed` marker and is not
relaunched. `skulk doctor --fix` installs the engine ahead of time through the
same path. Two lanes are
recorded: cu130 wheels from the PyTorch index for NVIDIA nodes (aarch64
and x86_64), and for x86_64 AMD nodes AMD's own stable ROCm 10.0.0 channel,
where torch is a host wheel plus a gfx1151 device package on top of the
`rocm` runtime packages, all bundling the HIP runtime so the host needs
only the amdgpu kernel driver; the ROCm lane
launches ComfyUI with `--bf16-vae`, validated for MiniMax H3 on Strix Halo
(the fp32 VAE decode does not fit beside the transformer), plus
`--disable-mmap` only when a weight file exceeds 64 GB, since memory-mapping
one that large through unified memory is pathologically slow. Models stay
resident between renders under ComfyUI's RAM-pressure cache with 40% of
host RAM kept free (`--cache-ram`, sized from the host at launch; HIP
allocations on the APU come out of host RAM, and the default 10% headroom
made the text encoder and transformer evict each other on each new prompt),
which cuts a warm render with a new prompt on gfx1151 from about 210 s to
about 105 s. The CUDA lane launches ComfyUI
with `--disable-cuda-malloc`: on the async allocator backend ComfyUI would
otherwise choose, a render that applies the Fun ControlNet patch aborts the
server on its first sampling step on the GB10, while PyTorch's own allocator
renders it and costs a plain render nothing. LTX-2.5 CUDA servers also use
`--fast-disk`, the pinned engine's disk-backed dynamic weight-loading policy.
This limits RAM offload residency competing with GPU allocations on
unified-memory systems while preserving GPU execution and ordinary memory
admission. It applies to compatible CUDA hardware without a tested-device
allowlist; other model families retain their existing loading policy.
LTX-2.5 ROCm servers add `--use-split-cross-attention` to preserve prompt
subject adherence: matched GPU renders with the pinned engine's default
attention path produced unrelated subjects, while split attention recovered
the requested subjects with the same weights, graph and seed. This family
policy retains GPU execution, ordinary memory admission and eligibility for
compatible untested hardware. H3 retains its existing attention path.
The AMD channel is the one whose
gfx1151 BLAS libraries are complete for H3: the rocm7.2 torch wheel from the
PyTorch index, the lane's first wheel set, shipped a gfx1151 rocBLAS without
the single-precision batched GEMM the Qwen3-VL text encoder's vision tower
issues for image-conditioned prompts and a hipBLASLt without the bf16
bias-fused GEMM a second prompt in one process reaches, and each missing
kernel is a segfault in the HIP runtime. The ROCm 10 set renders every
prompt shape in one warm server, so the hipBLASLt routing and the
server-per-render policy that bridged the gap are gone. An
operator with a hand-built ComfyUI points `SKULK_COMFY_BIN` at its
interpreter and `SKULK_COMFY_ROOT` at the checkout; both must be valid or
the engine stays off with a loud conflict. The engine's build identity in
node telemetry is the checkout's commit and the torch build its interpreter
runs, `comfy@<commit>/torch@<version>`, so the same checkout on another
torch is another build to a signed engine-support claim; a checkout whose
torch cannot be read keeps the commit-only form.

### ComfyUI runner

The runner keeps ComfyUI at arm's length: it is a subprocess on a loopback
port, started with custom and API nodes disabled so an operator's node
packs can never change what a card renders, with Skulk's own input,
output, temp, and user directories, and with the staged artifact exposed
through an `extra_model_paths.yaml` rather than copied into the checkout.
Model loading resolves the card's components and artifact bundle to the
file names ComfyUI lists (the two VAEs share a directory and are told apart
by component name), verifies they exist, and starts the server; ComfyUI
loads weights on the first prompt and keeps them resident, so warm-up is
the health check.

External video companions keep their immutable repository-relative paths.
The runner maps each staged companion to its declared Comfy loader folder in
`extra_model_paths.yaml`. Standard `loras/`-style layouts use that subdirectory;
flat or otherwise nested external repositories use their staged root. Graph
file names and search roots are resolved together, so a root-level adapter can
load without copying weights or changing its signed path. Primary-bundle
companions still require the standard model-folder layout. Missing or
wrong-revision external files fail before the Comfy server starts.

A render is one graph. The request is resolved against the card exactly as
the test engine resolves it (canvas from the trained short edge and aspect
ratio, stepped down to the card's pixel budget; frame count on the trained
grid; steps from the request, the named adapter, or the card default), then
bound onto the node graph ComfyUI's own MiniMax H3 workflow templates use:
the loaders, `MiniMaxH3ImageToVideo` for text and keyframe modes or
`MiniMaxH3ReferenceToVideo` for numbered image, video, and audio references,
an optional turbo adapter with its sigma shifts, the `res_multistep` sampler
on a `simple` schedule, both decoders, and the muxer. Those template values
are defaults: a request may name the sampler (any the pinned ComfyUI offers
except the ones that cannot serve distilled H3), the schedule, either sigma
shift, `ref2va` reference fidelity, the card's style embeddings (bound as
`embedding:` tokens ahead of the prompt) and the output codec, and the
finished job reports every setting it resolved in `stats.engine`, so a take
records what produced it. The card's Fun ControlNet union (its `model_patch`
companion) steers a render when the request attaches a `control` clip, a
`mask`, or a `source` clip behind that mask. These structural roles never
decide the mode, never count against the card's reference limits, and never
reach the conditioning node; the patch is loaded with `ModelPatchLoader` and
applied after the sigma shift, so its start and end fractions land on the
schedule the sampler walks. The control clip is ordinary footage: the render
derives the guide the ControlNet follows from it, pose (an RT-DETR person
detector, then SDPose whole-body keypoints drawn as skeletons), depth (Depth
Anything 3) or Canny edges, using ComfyUI's own preprocessor chains and the
card's preprocessor companions. A card derives a guide only when it carries
the ControlNet for the mode and every preprocessor weight that guide needs;
`/v1/models` lists what each card derives. References are the
files the worker already verified, named by their path below the input
directory. The prompt carries a Skulk-minted id and client id so the
WebSocket delivers only this render's `executing`, `progress_state`, and
terminal events; a queue entry from someone using the ComfyUI frontend on
the same server just shows as `queued` until Skulk's prompt runs. Cancel
goes through the jobs API and is checked on every event, not only when the
socket is quiet.

Renders are dispatched through the same loop the served text engines use,
at width one: the server renders one prompt at a time, but every render is
acknowledged the moment the loop reads it, and the ones behind the running
render wait in a queue the loop itself holds, oldest first and without a
bound of its own (the API already bounds the jobs a node may hold). The
worker therefore keeps planning while a render waits or runs, so a cancel
reaches the runner at once: a render cancelled while it waits is reported
cancelled without ever reaching the server, and one cancelled while it
runs is interrupted at its next sampling step. Before a queued render is
sent the loop checks that the server is still alive, the same check it
makes for a newly received task and on its idle poll; a server that died
under the last render ends the runner there, with the renders still queued
failed by the runner itself, so the supervisor restarts it rather than the
queue draining into errors. A rejected graph or a failed execution fails
that task and leaves the server up. Output is the container ComfyUI saved under the command's
directory, renamed onto the worker's expected name, plus a first frame
converted to a JPEG thumbnail. Teardown signals the whole process group,
and worker startup reaps any init-parented server that was launched with
Skulk's user directory.

### Test video engine

For testing without a production video engine, `SKULK_TEST_VIDEO_ENGINE=1` advertises the deterministic test engine
(`test_video`, `test_video-cpu`). It serves only the bundled
`foxlight/test-video` card; the worker writes a stand-in model directory at
startup so the card places without a download. A render walks every real
stage: the request is resolved against the card's duration grid, canvas
rules, and step default, progress frames report encoding, sampling,
decoding, and muxing, the runner writes a seeded synthetic clip (MJPEG
frames and a stereo PCM tone in a minimal MP4, plus a JPEG thumbnail), and
the terminal frame carries the manifest the worker streams from. The same
seed always produces the same bytes, cancellation between sampling steps
leaves nothing behind, and `SKULK_TEST_VIDEO_STEP_SECONDS` stretches a
render so cancel and progress paths can be exercised at human speed. It is
a test instrument, not a product engine. The card is registered as a
custom card on the node advertising the engine; a multi-node fleet needs it
on any node that may be elected master too.

### Advisory model requirements

`GET /models/requirements` reads the same effective catalog and installed-card
precedence as `/models`. It binds complete card contents with
`authorized_model_card_digest` (all JSON-mode fields except the publication
snapshot) and uses `estimate_shard_footprint` for whole-model text memory at the
requested context. Unknown KV geometry produces a null estimate. The response
also exposes declared storage, backend evidence and core working-set fractions;
it performs no placement, download, reservation or external-provider action.
External controllers must revalidate identity and live admission before execution.
See [API contract](./api-guide.md#read-model-capacity-requirements).


The requirements response exports `required_capabilities` from the same pure
`get_model_required_capabilities` resolver used by signed engine admission.
External planners must cover its entire nonempty set, exact engine build and
hardware restrictions. Launchable placement previews expose the same complete
`card_digest` for binding approved requirements to the submitted instance;
the API/master card checks and resource-derived context ceiling still apply.
Exact-instance creation does not atomically revalidate topology or backend/build
support, so controllers must check live node support before and after submission.

## Music engine admission

GGUF text-to-music cards use `TextToMusic` as their sole task and a typed `[music]`
section, separate from speech's `[audio]` section. The initial MiniMax Music 3 Q4 and ACE-Step
1.5 Turbo BF16 cards pin every required artifact at an immutable upstream
revision. They declare no legacy compatible backend: each architecture,
hardware class, and exact audio.cpp build needs a signed `supported` claim
after a model load and generation qualification. An installable engine package
alone never satisfies placement. The node advertises `audio_cpp` and only
the compute lanes that its prepared executables report through version and
device probes; each lane's SHA-256 is its live build identity. Music WAV bytes are
bounded and belong on the node-addressed output media plane, outside State
and the event log.
AMD PCI vendor/device IDs from sysfs provide a stable chip-class identifier,
such as `amd:pci-1002-1586` for Strix Halo, so a Vulkan claim can apply to a
hardware class without naming an individual node.
The bare `audio_cpp` tag reports engine availability; model placement and
memory admission use only a concrete probed compute lane.
Before initial facts are gathered at startup, verified cached CPU, Vulkan, and
CUDA packages may restore their separate executable paths without contacting
the package channel. Preparing a GPU package leaves existing CPU and other GPU
mounts' executables and build identities intact. The CUDA wheel targets the
NVIDIA compute architecture compiled into that package; installing it does
not qualify a model for every NVIDIA GPU. The build workflow emits separate
Linux amd64 (SM 8.9) and arm64 (SM 12.1) CUDA artifacts. Each platform requires
its own native qualification, immutable reader pin, and signed model claim;
promotion selects one exact qualified GPU filename and digest.
Managed CUDA preparation requires the platform's exact build and compiled class
in the signed claim, plus one observed NVIDIA device with that known class.
Mixed GPU vendors, unknown classes, and multiple NVIDIA devices are rejected until the runner can
select the physical device used by both execution and memory admission. The
inventory retains unknown compute classes and marks multiple NVIDIA devices,
so another matching device cannot hide insufficient evidence. These are compute
architecture restrictions, independent of node identity. Qualified primary
CUDA overrides can use their own exact build claims. With an existing dedicated
CUDA cache, the operator must also configure `SKULK_AUDIO_CPP_CUDA_BIN`:
startup rehydration otherwise prefers the managed CUDA executable over a
primary-only override. CUDA 12 runtime, cuBLAS, NCCL, and the NVIDIA driver
must be on the host loader path; the binary probe exposes missing libraries.
Signed support resolution applies the same exact class rule to a restored
wheel, so a generic claim cannot reuse it through the CPU preparation path.
The cache retains the SHA-256-pinned wheel and compares every extracted runtime
file with its archive member; an editable cache record cannot establish integrity.
Upstream's short revision output is accepted only for this verified wheel;
standalone binaries must report the full pinned source revision.
The facts probe checks both pinned model specs; a standalone binary may name
its specs through `SKULK_AUDIO_CPP_SPECS_DIR`. Only then can the node publish
ready audio.cpp lanes for restored instances.
Runner diagnostics and shutdown load Metal/MLX memory APIs only on macOS.
Linux music runners stop their server without initializing an unused native
MLX extension during cleanup.
Qualified music admission includes measured transient workspace beyond
weight/runtime overhead: ACE-Step reserves 10 GiB on CPU/CUDA/Vulkan; MiniMax
reserves 2 GiB on CUDA/Vulkan or 5 GiB on Metal. The shared estimator covers
API preflight, placement, committed capacity and the worker load guard against
the backend's GPU-memory pool or Metal system-RAM ceiling.
On NVIDIA GB10, NVML can report device memory as unsupported even while CUDA
can allocate from its shared CPU/GPU pool. Skulk reads CUDA's free and total
device bytes in that case. CUDA leaves page cache out of its free figure even
though the kernel reclaims that cache for any allocation, so Skulk counts the
host's available memory as free when it is larger; otherwise the cached files
of a just-downloaded model would read as used GPU memory. Placement also checks live host RAM, reserves 16 GB
for the OS, and applies the 75% unified-memory working-set ceiling. A failed
CUDA query leaves capacity unmeasured and prevents GPU admission.

An AMD APU such as Strix Halo is recognized from what the kernel reports,
not from comparing memory sizes, because those depend on optional tuning
(`amdgpu.gttsize`, `ttm.pages_limit`, the BIOS carve). The collector matches
the GPU to its KFD topology node by render minor. The kernel sizes a
discrete card's memory bank at its VRAM and, for an APU that maps host RAM
(its prefer-GTT mode), at the TTM page limit, the figure `amd-ttm` reports.
A bank equal to the TTM limit but not the VRAM therefore marks a
unified-memory GPU, and that limit, capped by its GTT aperture, is the host
memory it can address; on an untuned kernel the limit defaults to half of RAM.
A KFD bank matching neither stays unknown. Placement, the worker's
load guard and vLLM's memory share all use the same classifier
(`amd_unified_memory_limit`). A node whose collector cannot tell keeps the
older rule (GTT above the carve and covering all of RAM), which misses an
APU at AMD's recommended 512 MB carve whose GTT sits just below RAM.

Music mounting ranks package variants with signed support claims for the
observed hardware, preferring CUDA or Vulkan when a qualified package is
available. If accelerator preparation fails, a separately claimed CPU variant
on that node remains eligible. An operator-provided primary audio.cpp binary
can also qualify as CUDA or ROCm when its device probe and signed claim match.
A standalone primary Vulkan override remains usable when its pinned revision,
model specs, and device probe pass. Exact instance creation prepares the
shard's requested compute lane. The API sends a targeted `PrepareAudioCpp`
command carrying
that variant to an eligible worker,
including when the API already sees a ready package. `AudioCppPreparationRequested`
and `AudioCppPreparationCompleted` report the lifecycle; the worker verifies
the package, publishes fresh `NodeResources`, and includes that verified snapshot
in the ordered completion. The master applies the snapshot to its live resource
view before broadcasting success. The API also binds that verified snapshot to
its `PlaceInstance` or `CreateInstance` command. During that command's placement,
the master overlays the prepared node's resources, even if older telemetry
arrives after the preparation event. The API uses the same snapshot for its
signed claim check and request-local placement dry-run. Both the API dry-run
and master constrain ordinary placement to the prepared node. Exact placements reject
RPC shaped music instances and require a matching ready build and signed support
claim.
CPU music inference uses at most eight usable CPU threads and reserves one
usable core for the node control plane when available. This is inference
parallelism: each model instance still runs one generation at a time.
Accelerator lanes retain their fixed one-thread setting.

Placement stamps the selected audio.cpp build on the music shard. At each
sidecar launch, the runner selects the executable for that lane and checks its
digest and selected device
against that stamp. Linux ties the sidecar to its runner with a parent-death
signal; on macOS, a small watchdog terminates the server process group if
its runner exits unexpectedly. CUDA, ROCm, and Vulkan music lanes consume the reported
GPU memory budget in API preflight and placement; Metal uses Apple unified
memory and CPU uses system RAM. Preparation and exact placement check the
complete estimated music footprint against the applicable pool, including the system-memory
working-set ceiling, before creating one runner shard on one node. Exact music
mounts use that backend-specific check without the generic RAM-only precheck.
ACE-Step CPU inference reserves an additional 10 GiB for native working buffers:
its measured generation peak exceeds the weight-only GGUF estimate. The shared
estimator applies this reserve to API admission, ordinary and exact placement,
committed instances and the worker's local load guard.
Ordinary signed placement selects only ready backends. A `MusicGeneration` command creates a distinct
task; its runner owns one loopback audio.cpp server per mounted model and emits
only a terminal `MusicChunk` manifest through the control path. Bounded WAV
bytes use `OUTPUT_MEDIA` with purpose `music`, and the accepting API node
settles the job after both manifest and verified media arrive. The node-local
music store retains completed content for up to 24 hours. Late task events
cannot restore output-source state for terminal jobs. The runner restores
its sidecar after a request transport failure before admitting queued work.
If ordered task termination arrives without a terminal `MusicChunk`, a short
grace deadline fails the job and releases its admission slot. A session reset
closes in-flight music streams, and a create request waiting on that session
fails instead of dispatching a command into the replacement session.

## Source-separation native boundary (initiative)

The native bootstrap command runner in `provisioning/native_install_process.py`
owns a private session for each command. Its standard-library-only guardian
retains the session leader and optional build lock after command completion,
until the controller drains every descendant. Parent loss kills the complete
group. Cancellation, per-command deadlines and bounded private output are part
of this same boundary; an installer's successful exit cannot leave a writer
behind. A frozen Core supplies its verified standalone Python for the guardian,
and freezer hooks retain the guardian's exact source outside PYZ; an app launcher
is never implicitly used as Python. This helper does not register preparation,
cache recovery or readiness.
If descendant drain fails, the runner retains its unreaped process handle and
refuses another command. The owner can retry `drain()`; `quiescent` becomes true
only after complete cleanup, allowing removal of new incomplete installation
files without racing a writer or signalling a reused PID.
The guardian catches TERM during group shutdown, keeping its watcher and lock
until KILL; controller loss in that interval still stops resistant descendants.
Its caught handler resets to default when the native command executes.

The provisioning package resolves its established public exports lazily. Importing
the dependency-light integrity and installer helpers does not initialize unrelated
resident engines or require their dependency sets. Explicit legacy exports retain
their original backing objects and signatures. Native CI checks cold helper
imports in its small controller environment before exercising real processes.

`provisioning/demucs_runtime.py` now supplies the owned `DemucsRuntimeCache`
controller for the CPU package on all three targets and its optional Apple MPS
probe. It checks the host ABI and independently pinned package/payload identities
before execution, uses global disk and exact-build file fences, and installs at
stable UUID paths. Offline reuse and recovery of complete unpublished generations
repeat full source/interpreter/venv/import verification and a closed FP32 device
probe. Atomic fsynced selection records are hints, never integrity authorities.
Prior generations survive repair. Cancellation removes newly owned incomplete
files only after confirmed process drain; failed drains retain the exact owner
for retry or close. Free-disk reserve, download size/hash, generation count,
command output and preparation/probe deadlines are bounded. Cleanup retry drains its original owner before
reacquiring the cache fence, then preserves every generation with publication
history. A private `published/<uuid>` marker is synced before selection changes;
it protects against deletion, never authorizes cached code. This history remains
when selection moves or disappears. Close waits at most five seconds for another
preparation owner, retaining cleanup for explicit retry. Raw downloads check
cancellation/deadlines on each transport read, without a MiB buffering delay.
The controller is not yet connected to worker preparation, placement, a published inventory or
loaded-model readiness. CUDA/ROCm package profiles and admission remain separate
integration gates.

`provisioning/demucs_manager.py` adds the persistent worker-lifetime preparation
owner. It accepts only its fixed package inventory and actual host platform tags,
serializes verification within the request's whole finite budget, and withdraws
observations during revalidation or shutdown. An exact private runtime lookup
does not install anything. Only successful byte/device verification publishes a
library build; an actual model still needs a separate loaded-ready receipt.
`worker/demucs_preparation.py` supplies bounded asynchronous ownership of up to
four explicit requests. Cancellation joins the installation thread; shutdown
joins all work before closing its cache. Failed cleanup retains the original
manager and fence for retry. Shared-executor waiting consumes the original
absolute request deadline; expired queued work cannot begin native effects.
These components register no worker event handlers
or resource provider yet. Published runtime generations remain retained when
selection changes, so cache repair cannot delete a mounted interpreter.

`worker/runner/demucs/model.py` binds an authoritative complete rank-zero
placement to the prepared package, exact execution policy and staged loader
root. It starts the real `ResidentSeparator` only on explicit load and observes
current native liveness. Before inference it independently measures the bounded
private original again and compares every source fact with the task. Native
results use deterministic private command directories; paths never enter State.
`worker/separation_sources.py` owns up to four private encoded input copies over
the existing raw media assembler, including verified waiting/running sources.
It accepts an authoritative nonterminal task, preserves identical opens, checks
size/hash and decoded WAV facts before acknowledgement, and refuses unknown frames.
Failed deletion retains capacity and ownership for retry. Shutdown requires
resident readers to drain first; interrupted copies are not restartable jobs or
user originals. Prior or unknown root entries continue to consume slots after a
restart, without following symlinks or deleting foreign content. An already
overfull root refuses with a bounded scan. Startup must prove ownership and prior
reader drain before reconciling those entries and reopening the owner.
Receiver-level State/owner/placement correlation remains required.
Neither module registers bootstrap dispatch, addressed transport or HTTP routes.

Protected runtime file/lock helpers live in `utils/runtime_files.py`; the old
`extensions/runtime_files.py` path reexports the same functions and class. Engine
preparation can use them without loading the plugin subsystem. There is no new
engine plugin ABI or activation framework.

Native separator load waits for the normal download gate and resolves the exact
card against staged data or an installed-card-matched canonical Store location.
With staging disabled, the Store index supplies a contained path hint for the
bundle-qualified generation; a duplicate conventional alias is unnecessary.
An index cannot admit a deleted alias, a different installed card or a path
outside its Store root.
Canonical Store paths remain read-only in download discovery and completion.
Cache deletion independently permits only the default model directory and its descendants or a
descendant of the actual downloader's node cache, even for an older writable
status. Local Store ownership always overrides cache classification. Shared
Store and other external search roots remain protected on non-Store workers
too. Canonical removal uses the indexed Store lifecycle; ordinary default and
staged caches remain deletable.
The Worker's Store-direct separator preflight uses the same card-aware lookup
before dispatching LoadModel. Default/staging fallbacks repeat the expected
signed-card check, so they cannot undo a refused search result. Staged loading
retains its existing current-catalog metadata-adoption transaction.
Index access is an explicit loader opt-in. Both coordinator completion probes
and the Worker's already-installed shortcut allow it only for separators whose
actual downloader/Worker staging policy is disabled. This retains offline
canonical reuse for that loader while staged and other cardless consumers must
first enter the configured staging transaction. The coordinator reads the
downloader's staging policy directly rather than retaining a separate flag.
An explicit startup-completion candidate must also be discoverable in the
loader's existing layout or use that Store-direct policy; byte completeness
alone cannot bypass staging.

`shared/models/separation.py` defines immutable native separator card metadata.
`AudioSeparation` and `[separation]` must agree, selecting one exact safetensors
object and real transformer geometry, with speech and music sections excluded.
The registry derives `audio.separate` explicitly and `/v1/models` projects the
same typed information. Reader vocabulary alone does not advertise a loaded runner.

The separation execution foundation adds distinct frozen `AudioSeparation`
command/task variants and a complete-manifest `SeparationChunk`. No source or
result WAV enters replicated State or the event log. The master admits only a
complete single-host rank-zero native model in `RunnerReady`, with an explicit build and
bound execution policy. Master-local reservations span consecutive commands
until indexed task creation applies; the applied task then holds that capacity.
One model runs one separation at a time.

For native editing and separation failures, the runner supervisor retains the
public error from its ordered local runner pipe until the final failed status.
It forwards one existing `TaskFailed` event with the diagnostic bounded to 1,024
characters. The owning API can therefore settle the same failure even when
indexed control arrives before DATA; delayed DATA cannot replace that terminal
receipt. Cancellation, timeout and diagnostic-free failures retain their existing
terminal handling.

`shared/models/separation_runtime.py` resolves the implemented exact tensor and
constructor by artifact identity, not repository name or tested hardware. A
mirror with identical weights is still compatible. `demucs-{cpu,metal,cuda,rocm}`
names native engine lanes; the separate `provisioning/demucs_inventory.py`
inventory currently pins CPU packages for all three supported OS/CPU targets,
with explicit MPS probing available in the Mac package. CUDA and ROCm need their
own real dependency and admission profiles before they can be prepared.

An installable package is not a ready backend. Both placement entry points
require live verified backend/build resources, reject partial shards and stamp
`separation_policy` alongside the build. The implemented workload uses FP32,
two threads, the trained 7.8-second window and bounded sources up to 120 seconds.
Its shared peak estimate accounts for decoded/canonical sources, native workspace,
four result buffers and verification, rounded with a 3 GiB conservative reference
floor. This is an engine/workload estimate, not a card-level universal memory
requirement or hardware qualification. Ordinary and exact placement use the
complete estimate; the worker repeats it and refuses absent or changed policy
before loading. An explicit CPU lane uses host RAM even beside a discrete GPU.
Its complete native assignment bypasses proportional text-layer allocation, so
assignment construction cannot switch that decision to unrelated exhausted VRAM.
No native backend is advertised and no mounted runner or preparation operation
is registered by this foundation alone.

These new replicated variants require every participant in the isolated
validation segment to be upgraded before execution is enabled. Do not send them
to older ordered-event readers; private native protocol compatibility does not
establish replicated command/task compatibility. Production promotion needs its
own recorded reader transition and installed acceptance.

`worker/separation_input.py` defines the isolated original-input handshake over
`VISION_MEDIA`, with explicit `payload="separation_source"`. A new `requested`
frame is valid only for this role. After observing the authoritative local task,
the selected worker asks its owning API for one raw WAV. This avoids assuming
that source bytes and indexed task creation arrive in the same cross-plane
order. Unknown/terminal/nonlocal/partial or ambiguous task assignments cannot
admit source storage, and packet fields cannot select a new owner/model/path.
Opened/chunk/completed frames may reorder; acknowledgement follows independent
full WAV verification and a fresh live-task check. Planning must use the
receiver's acknowledged-ready observation, not file existence alone.

The receiver owns at most four input copies, a 180-second transfer budget,
two-second request retries until open and bounded transport calls. Coroutine
cancellation joins owned file threads; a late verification cannot acknowledge a
cancelled task or overrun the deadline. Accepted-input duplicate/cancel frames
cannot delete bytes a resident may already be reading. Normal task cancellation
and actual resident drain precede explicit source release. Failed deletion keeps
the original owner for retry. Neither bytes nor paths enter State or event logs.
On the initiative, the Worker now constructs the source owner lazily after
an authoritative local task, routes this role to its receiver and gates ordinary
planning on acknowledged inputs. Existing image/reference handling remains
separate. A recovered snapshot fails unowned interrupted native jobs instead of
silently replaying an uncertain edit. Terminal State alone cannot release a
source: the Worker waits for actual ready/drained runner observations or the
inherited kernel reader fence. Shutdown detaches source custody without deleting
potentially live originals. Upgrade all participating media readers before
isolated validation; normal installed acceptance remains a release gate.

The isolated native `worker/runner/demucs/runner.py` adapter accepts one
worker-validated resident model and uses the existing bounded dispatcher. It
admits one active separation and four queued tasks, explicitly loads and warms
the model before publishing Ready, and emits only complete four-stem metadata.
Cancellation drains native work before serial reload; a failed reload or dead
process cannot become Ready through either completion or final-waiter
cancellation. A complete verified render remains successful if preparing the
next lifetime fails. Shutdown also cancels an in-progress reload. This adapter
is selected by the private prepared bootstrap context. First-mount weight
resolution waits for LoadModel; background package/device revalidation does not
block planning for unrelated instances.

`worker/separation_output.py` owns four bounded result sets. The Worker binds
each complete manifest to its admitted source/owner and private reader root.
Each fixed WAV receives independent facts/digest checks before bounded binary
frames enter OUTPUT_MEDIA; the native result record stays private. A finite
five-minute total delivery/ACK budget and five-second sends apply. Only exact
owner/model/role/terminal acknowledgements release a role, and deletion waits
for every owned sender/file effect to drain.
Each role's ACK admits the next role. Separation API subscriptions accept forward output
and failures; Worker subscriptions accept reverse control.
The API sends ACKs and cancellation terminals in independent bounded tasks,
so a second command's forward frame cannot block the first command's ACK.
Each of four admitted jobs owns at most four role ACKs and one cancellation
drain; its admission slot remains held until those senders join. Completion
requires every role ACK to be admitted. The production separation sender
propagates unavailable or broken channels and caller deadlines to this owner;
a dropped final ACK fails the job even after all four files verify. Replayed
completion terminals share DATA-manifest verification before acknowledgement;
recording receipts retries settlement after earlier control tasks drain. These pure predicates
run before their zero-buffer queues, preventing an ignored same-node echo or
the next role from blocking the receiver that is still sending its ACK.
Legacy video and generated-music subscriber admission is unchanged.
Failed or foreign-content cleanup
retains admission for retry. Source slots remain held through result settlement.
The accepting API owner described below receives these roles. Native result
directories get private inode receipts before any inference request. After a
crash, source recovery first acquires the inherited reader fence and reclaims
only that exact result inode and known WAV/metadata files. Unknown content,
changed inodes and symlinks retain the source's admission slot; an empty
pre-receipt mkdir gap can be recovered without deleting foreign content.

The isolated `api/separation_jobs.py` lifecycle component owns a private,
exclusively locked metadata index. Four jobs may be active and 64 retained,
within a 1 MiB serialized bound. Source and result bytes remain outside it.
The authoritative placed worker and original identity bind a complete manifest;
render termination and four independently verified local stems are separate
completion conditions. Its output receipt stays absent until all conditions
hold, and content handlers must also require completed status. Partial results
never become an individually downloadable completed job.

The dependency-free `stem_from_wav` validator shares input container validation
and measures encoded PCM24 stereo samples, geometry and complete-file digest.
The native process supervisor compares the measured peak as well as byte and
timebase identity with each declared stem. Large scans must run outside the API
event loop. A valid silent estimated stem remains valid; content verification
does not infer musical quality or the presence of a vocal performance.

Transitions become visible only after a synced atomic write. If persistence is
uncertain, the registry refuses further reads/writes until its owner reopens it.
Restart fails interrupted jobs without exposing partial results; complete
receipts remain subject to independent file adoption. Failure/cancellation is
terminal, and unexpired complete results cannot be evicted merely to admit work.
`api/separation_media.py` supplies separate private four-role output storage over
the existing WAV assemblers. It reserves at most four active transfers per job
set, four active jobs and 64 retained sets, with 64 MiB per file and 256 MiB per
set. Filesystem admission deducts outstanding unwritten promises across all four
roles from the shared free-space safety headroom; already written bytes are not
charged again. Reordered chunks remain promised until they are written.
Failed first-time initialization removes only its new empty directories under
the ownership fence; retry repeats the required ancestor syncs.
Committed-but-incomplete sets retain their active-job slot until all roles
commit or the set is deleted. Identical repeated opens preserve progress. A late invalid file removes
only that job's API result copies; originals and native output remain outside
this owner's authority. Closed files receive independent digest, PCM24 stereo
44.1 kHz, geometry and peak checks. File bytes, job/role directories and newly
created storage-root links are synced before internal receipts.
Restart adopts all four exact files or exposes none. Content access additionally
requires the durable completed job and matching unexpired complete manifest.
Partial results stay private even if every transfer has finished. Four new
`OUTPUT_MEDIA` purposes identify drums, bass, other and vocals; existing
video/music handlers ignore those purposes. The initiative's `api/separation_api.py` now connects this storage to six REST
operations under `/v1/audio/separations`: create/list/retrieve/content/cancel/delete.
It uses the existing host authentication boundary, normal command/DATA routing,
addressed original requests and four-role output delivery. A lazy lifetime owner
joins disk work and source senders before releasing its fences. Uploads have
strict multipart fields, byte and concurrency bounds, a three-minute deadline,
and explicit spool cleanup on disconnect. Results retain the original source
identity; only the existing strict public projector exposes complete manifests.
Download descriptors are acquired under the API owner lock before response
headers, so deletion cannot truncate an opened download. The accepting node
retains 64 metadata records and up to 2 GiB of content, expires content after
24 hours, and fails interrupted jobs on restart without replay. Complete sets
are independently adopted or invalidated on reopen. Native/public installed
acceptance and normal publication remain release gates.

The dependency-light `provisioning/demucs_package.py` is the shared package
contract and integrity boundary. Standalone build tools use an explicit repository
link rather than a duplicate validator; resident Core imports no build-tool code.
Its fresh offline bootstrap receives an injected supervised command runner. Cache
verification checks the sealed object, extracted source, complete standalone
Python and links, venv configuration and all installed import bytes before
execution. A mutable completion receipt cannot authorize reuse. These helpers do
not register production cache orchestration, host/device readiness or placement.

Native bootstrap commands and resident Demucs/ACE processes pair isolated
Python's `-B` with inherited `PYTHONDONTWRITEBYTECODE=1`. A dependency's console
helper can start another interpreter without the parent's command-line flags;
it must not rewrite or inject bytecode into the verified interpreter/import
tree. Cache verification still rejects changed files and never trusts generated
bytecode as an alternative authority.

The `shared/types/audio_separation.py` contract and
`worker/runner/demucs/process.py` supervisor define an isolated HTDemucs job
boundary. This component is not registered in model mounting, placement or REST;
it does not advertise ready separation capacity. Existing music and speech
requests retain their current contracts.

`worker/runner/demucs/resident.py` owns the corresponding loaded-model lifetime.
The isolated `--serve` process verifies exact weights and places the complete
model on its explicit FP32 device before a ready frame reports actual installed
payload/weight identities and fixed device/thread policy. Core compares those
facts with its admitted pins. Serial correlated requests reuse that model;
bounded newline records and replaceable progress keep terminal delivery separate.
Absolute deadlines include control writes and independent four-WAV verification.
Cancellation or a protocol, model or output failure withdraws readiness and drains
the complete native group before incomplete-job deletion or inherited-fence
release. Earlier completed files and original audio survive. Failed drain retains
ownership/files for close retry. Idle liveness checks withdraw a stale ready
receipt; worker polling/publication and resource admission remain separate work.
The three-platform candidate workflow proves actual installed model reuse,
in-flight cancellation/reload and controller-death fencing. Its short synthetic
signals do not establish musical usefulness or full-workload admission limits.

The candidate wrapper in `packaging/skulk-demucs/` verifies one pinned local
safetensors artifact and bounded original WAV before normalized FP32 inference.
It returns drums, bass, other and vocals as a complete aligned PCM24 stereo set
at 44.1 kHz, with one common clipping-protection gain. The supervisor checks all
four file identities and geometries; cancellation, deadline and resource refusal
drain its owned process group before partial-file removal. JSON carries metadata,
never audio samples. The native package README documents the separate runtime
and its current packaging/admission boundary.

Candidate packages contain the exact pinned standalone Python 3.12.13 archive,
the closed adapter/library source, licenses and a complete target-specific hash
lock of dependency wheels. The producer requires clean source revisions and
emits deterministic package bytes plus complete object and payload identities.
The three-platform CI installs these candidates into a fresh private environment
with no package indexes or development import paths, checks expanded import code
and native libraries against the original sealed wheels, and exercises actual
CPU model loading/resampling/export. This validation tool does not implement the
production engine cache or advertise readiness. Accelerator and full-workload
qualification, engine admission and signed distribution remain separate gates.

## Speech serving

Speech models are ordinary model cards with an `[audio]` section, served by a
dedicated `mlx_audio` engine. A macOS node advertises the `mlx_audio` /
`mlx_audio-metal` backend tags whenever the upstream `mlx_audio` package
imports, and the platform capability table keeps TTS and STT cards off the
text engines, so a speech card lands only on a node whose probed package can
actually serve it. Speech runners are single-node. The card's `audio` section
declares what the model truthfully supports (streaming, realtime, reference
audio, translation, fixed voices), and every serving surface below gates on
those declarations rather than assuming them per family.

### Text to speech

`POST /v1/audio/speech` serves mounted TTS models. The API validates the
mounted card, sends a `SpeechSynthesis` command through the master, the worker
dispatches it to the speech runner, and the runner emits `AudioChunk` output on
the data plane. Non-streaming requests collect the chunks into one raw audio
response. Cards that declare `audio.supports_streaming = true` also stream: the
runner emits independently encoded MP3 segments or headerless mono
signed-16-bit PCM, and the API describes the PCM framing through response
headers before it commits the body. (The registry's Qwen3 TTS card declares MP3
and PCM streaming after live validation; the remaining curated speech cards
stay batch-only.) Cards can declare `audio.voices`, a validated default voice,
and ordered `audio.voice_catalog` display/language metadata. Entries may be
model-native speakers or bundled reference profiles. The Skulk
`GET /v1/audio/voices` extension exposes that model truth;
the dashboard can choose the first preferred-language match and pins it across
all sentence-sized requests in one response. The API applies the card default
only when callers omit `voice`. For a bundled profile, the API sends only its
stable identifier and the selected worker resolves a checksummed local MP3 plus
exact transcript before calling the upstream model. The bytes and private file
path never enter commands, State, or the event log, and no cluster media
transfer is needed.

Cards declaring reference-audio support also accept a bounded multipart upload on
the same route. The API pins the command to one ready instance and sends the
raw file to that worker over the node-addressed `SPEECH_MEDIA` data plane; only
metadata rides the command path, and the audio bytes never enter `State` or the
event log. The worker verifies ordered chunks and a terminal digest in bounded
process-local memory, the runner materializes a request-scoped temporary file
for the upstream library and deletes it in a `finally` block, and cancellation,
transport failure, malformed input, and expiry all clear pending media.
The dashboard exposes this upload only for a selected TTS card declaring the
capability, keeps the clip browser-local until synthesis, and reuses the same
request-scoped `File` for all sentence segments in one response. Selecting a
different TTS model clears the clip; persistent custom voices remain a separate
resource and lifecycle. An upload overrides catalog selection for that request,
so the API rejects requests that combine `voice` and `reference_audio`.

The same core path also backs the first-party `tts@1.0.0` capability provider
(see [Extensions](#extensions-plugins)): a generic provider call becomes the
existing `SpeechSynthesis` command and returns raw MP3 frames over
`PROVIDER_DATA`. The descriptor is always discoverable, but the capability tag
is advertised only while an eligible mounted model and its routable runners are
ready; admission rechecks the specific model before the stream starts, and
provider cancellation reaches the core command.

### Speech to text

`POST /v1/audio/transcriptions` serves mounted STT models. The API accepts a
multipart audio upload, retains it until the master's authoritative task
placement, then sends raw `SPEECH_MEDIA` frames directly to the selected
worker, which verifies the task owner, frame count, and SHA-256 digest before
dispatching the runner. Transcripts return as `TranscriptionChunk` output on
the data plane; audio bytes never enter `State` or the ordered event log. Batch
requests collect terminal output in the requested response format, and cards
declaring streaming support can instead return the model's own deltas as typed
SSE or progressive NDJSON, with a client disconnect cancelling the underlying
command. The batch path is also exposed as the first-party `stt@1.0.0`
provider: callers send bounded encoded audio as binary frames, half-close input
to start inference, and receive one final transcript. Translation-capable cards
additionally serve `POST /v1/audio/translations` as a standard capability,
gated only by the mounted card declaring `audio.supports_translation = true`.

### Realtime transcription

Cards backed by a genuinely incremental upstream session can declare realtime
support, which enables the stable `stt.realtime@1.0.0` bidirectional provider.
Admission pins a `RealtimeAudioTranscription` task to one ready single-host
instance; the caller then streams mono PCM16 frames from the owning API node to
that worker over the bounded `REALTIME_AUDIO` data plane, using a same-node
short circuit when the capacity is local and node-addressed Zenoh delivery when
it is remote. Remote capacity is not advertised when Zenoh is unavailable,
because private audio is never broadcast on the gossipsub fallback. PCM is
never event-sourced; partial and final transcripts return through the normal
`DATA` lifecycle. The provider is advertised only while a card declaring both
streaming and realtime support has ready, reachable mounted capacity.

### The realtime WebSocket

`WS /v1/realtime` is the multi-turn, OpenAI-compatible edge over that provider:
it exists so that standard realtime clients (a browser, an SDK speaking the
OpenAI realtime dialect) can hold a spoken conversation with mounted models
without knowing anything about providers or the data plane. Same-origin
browsers and origin-less SDK clients send bounded base64 24 kHz mono PCM16
append/commit events; the edge decodes them into raw provider frames and
returns transcript delta and final events. One socket carries a whole session:
each committed utterance becomes a distinct provider call with linked item IDs,
VAD state resets per turn, and a new turn is rejected while a committed one is
still draining, so STT provider ownership never overlaps.

Optional server VAD moves turn-taking to the server: the edge incrementally
resamples appended audio into classifier-sized WebRTC frames, emits
speech-start and speech-stop events, forwards audio only up to the detected
boundary, and commits the utterance automatically on silence or maximum
duration.

An optional response configuration turns the socket into a full voice loop:
each final transcript is routed through a selected mounted chat model under a
strict 1-4096 output-token ceiling (256 by default, with hidden reasoning
disabled by default so the output stays speech-ready), and then optionally
through a mounted `tts@1.0.0` provider, emitting assistant text events and MP3
audio events. Explicit cancellation and VAD barge-in (the caller speaking over
the response) cancel the active model and TTS work, and disconnecting the
socket cancels the underlying provider.

`WS /v1/fabric/chains/speech` exposes the same hardened bridge as an explicit
composition surface: its typed session update names the STT model and selects
optional mounted chat, TTS, and voice participants, inheriting the realtime
admission, data-plane routing, bounded conversation text, cancellation, and
barge-in guarantees rather than re-implementing them. The normative wire
contracts for both sockets are in
[Speech Providers and Realtime Transcription](speech-fabric-realtime).

### Voice activity detection

Every production API node also advertises `vad@1.0.0`, a stable bidirectional
voice-activity provider with no mounted-model dependency, so it is always
available even on a cluster serving no speech models. It accepts bounded mono
PCM16 at the WebRTC-supported 8, 16, 32, and 48 kHz rates, re-frames arbitrary
input chunks into exact classifier windows, and emits typed
`speech_started` / `speech_stopped` turn boundaries governed by bounded
minimum-speech, silence-hangover, preroll, and maximum-utterance state. Media
is processed per call and never retained.

## Intelligent fabric (internal steward role)

Model selection and Steward can assess an exact model artifact against a requested
text workload using `GET /models/assessment`. The assessment reuses the production
placer, usable-memory budgets, current reservations and shared runtime/cache
estimator. It reports local fit, external need, a known blocker or missing evidence
with the reasons and assumptions. Estimates support planning without benchmarking
every model; actual load readiness remains a separate observation. Hypothetical
external configurations host the whole workload on isolated full-model hosts;
they do not sum local and remote memory or assume unsupported sharding. This
recommendation-only surface performs no provisioning or placement.

Skulk can maintain a resident model, the steward, to
answer operator questions about the cluster. For setup, examples and the approval workflow, see [Talk to Skulk](steward.md). The mode is configured by the
`intelligent_fabric` section of the cluster configuration and is off by
default.

The steward is an ordinary model instance with one extra property: its
placement record carries a system-role marker, and the master treats "exactly
one steward placement exists" as an invariant of its planning loop. The
master places the first servable model from the configured preference list,
including the parser-pinned Qwen3.6 35B FP8 vLLM brain in the 35B tier. A
better brain must remain placeable for five minutes before Skulk prestages its
target shards. The current brain keeps serving until staging completes and it
has been idle for 30 seconds; Skulk then performs a short exactly-one restart,
falling back through the same preference invariant if promotion fails. The
master re-places the steward after node loss through the same repair machinery every
instance gets, and, because the invariant is re-evaluated on every planning
tick, a newly elected master re-establishes the steward automatically after
failover. Duplicate stewards (possible across a failover window) are detected
and reduced to one. The steward placement is hidden from user-facing instance
surfaces and refuses ordinary deletion while the mode is enabled.

Conversation happens through the standard OpenAI-compatible chat-completions
endpoint using the reserved virtual model id `skulk/steward`, streaming
included, so any OpenAI-compatible client can talk to the cluster with no
steward-specific integration. Every Steward turn obtains a fresh, bounded
`get_cluster_state` tool result before any model generation, after client history and
middleware context. The harness supplies the tool exchange itself; model tool selection
cannot skip it. An unavailable or invalid baseline ends the turn with the normal chat
error and no generated answer. This also applies to follow-ups, greetings, and both
streaming and non-streaming clients. Additional investigation remains model-directed;
the baseline guarantees evidence availability, not perfect interpretation.

Steward omits resident-model/service details from routine cluster summaries; explicit
questions about the steward or internal services may include them. Its version tool
returns actual per-node Skulk versions and commits, not just comparison status.
Standalone version questions receive verified build listings with unknown/partial
coverage preserved; matching builds do not establish release currency. The read-only
`get_capability_nodes` tool projects current `/state.capabilityNodes` advertisements,
owner status and bundle versions separately from hardware and inference backends.
Standalone capability-inventory questions use these observations directly; no current
advertisements does not prove nothing is installed, and discovery grants no execution
authority. These Steward views leave capability lifecycle and authorization unchanged.

Steward also projects immutable inventory observations before compaction, with
API read time, explicit scope, and null counts for missing or malformed source
sections. Read time is not telemetry freshness. A bounded set of standalone
node-count and download-status questions (for example, “How many nodes do you
currently have?” and “Are there any downloads in flight?”) receives a deterministic
answer from those observations without model generation. Compound, per-model,
action and other diagnostic requests continue through the model investigation.
Counts describe topology transport peers and node-staging records, not physical
hosts, capability nodes, Pods or model-store fetches. Queued, transferring and
retained terminal downloads remain distinct; unavailable per-transfer timestamps
prevent a claim that bytes are moving now. Exact counts survive detail compaction,
which prioritizes active downloads over terminal history. Backend support is
inferred only from advertised backend tags, never hardware vendor. This protects
the supported inventory answers; it is not a general semantic validator for
model-generated diagnostic prose.

The reserved id selects the model plus the
server-side harness: a bounded tool surface whose observation tools are
strictly read-only (cluster
state normalized into an exact node count, heterogeneous identity, RAM,
accelerator, backend, and capability facts plus mutually exclusive operator
active-placement, ready/running, and stopping/failed lifecycle buckets;
internal system-role services in a separate bucket; retained terminal failures
explicitly marked as historical and non-current;
health reasons and capability conflicts;
telemetry and data-plane diagnostics, per-node version status, performance
envelopes, complete diagnostics and doctor results for any named node, the
model catalog, and a
search over Skulk's own bundled documentation so what-is and how-to
questions are answered from the shipped docs rather than model priors), plus
four inert proposal tools for place, stop, restart, and cancel-download when
the originating HTTP request has operator mutation authority,
and an investigation loop of up to eight tool calls per turn. Tool steps stream to
the client as reasoning content while the investigation runs, followed by
the answer; client-supplied tool definitions are rejected, and client system
prompts are ignored in favor of the steward's own. Generation itself rides
the normal text-generation dispatch path, pinned to the steward instance,
and the underlying model card id remains addressable as an ordinary model
without tools or cluster access. The command ID a steward response advertises
cancels the whole turn through the ordinary cancel endpoint: the generating
step stops and no further step or tool call runs. Only tool-calling text
models are placed as the steward; any other card in the preference list is
skipped with a warning. Steward turns always run with the brain's
thinking disabled: the model candidates were compared with and without it,
and thinking made the finalists measurably less trustworthy on this
workload while gaining nothing, so the harness pins it off rather than
leaving the choice to whichever model is placed.

A small status endpoint reports presence and readiness so clients know
whether to offer the surface, along with desired-brain, transition, and
prestaging-progress fields and a single lifecycle word covering
the whole progression from disabled through downloading, starting, and
ready to degraded. Because a steward that has not finished being placed
cannot answer, the reserved model id refuses those requests up front with a
service-unavailable response carrying that same status, so a client can tell
"the fabric is still setting up" from "the answer failed halfway". The
API-advertising node with the lowest stable identity also runs a slow
deterministic canary: a minimal
pinned generation whose answer is shape-checked by code and must finish
within its deadline, so a steward that is alive in state but wedged in
generation, including one that starts answering and then stalls, is torn
down and re-placed by the same invariant that handles node loss. The first failed
probe already shows up in the status as a degraded steward, well before the
third one triggers the replacement. API presence is explicit telemetry
(`NodeResources.api_available`), so a worker launched with `--no-api` can still
host the steward without being elected to run its canary.

Basic actions use an approval boundary, not model-held authority. A proposal
captures the exact typed target, rationale, bounded evidence, expected effect,
and a short expiry in replicated event-sourced state. The dashboard lists a
safe projection with internal identities removed. A separately authorized
operator approves or rejects the proposal through the API; only the elected
master can consume the single-use approval, and it revalidates current catalog,
placement, instance-role, and download truth before translating the action into
the existing typed command machinery. System placements remain outside the
action surface. Back-to-back place approvals reserve their computed instances
before replicated State echoes them, preventing duplicate capacity claims.
Stop and restart proposals capture the complete reviewed instance state, and
approval refuses a replacement under the same identity or another approved
stop/restart action that already owns the target.
Download cancellation carries the observed attempt identity through the
download command; the worker rejects it if a newer attempt is active. It is
forwarded only after both its approval and armed dispatch audit are durable.
Stop teardown and restart teardown both wait for the replicated decision.
Restart also revalidates the captured model-card identity before removing the
live instance. Restart is a
two-phase transition: `approved` durably arms the exact teardown, and the
planning loop re-places the captured intent only after
replicated deletion and live capacity converge, with a five-minute bound.
Back-to-back restart replacements reserve capacity before their State echo.
`dispatched` records command acceptance, not asynchronous completion. A
32-pending admission bound, 128-record audit target (with actionable recovery
records retained past it), ten-minute
harness expiry, and `SKULK_FABRIC_CAPABILITIES_DISABLE=1` master kill switch
bound the feature, including fail-closed handling of carried dispatch recovery.
The master publishes terminal expiry when a deadline passes. Each planning pass
also rechecks every pending proposal with the approval checks
(`master/steward_staleness.py`, pure functions shared with the approval path)
and orders a terminal `stale` status as soon as the reviewed target changes,
with an outcome naming the change. A download cancellation is marked only on
evidence (a newer attempt, or the reviewed attempt's own outcome), because a
change of master clears live download telemetry until nodes report again;
approval alone refuses an attempt it cannot see. Approval refusals carry the same wording,
and the dashboard keeps a settled proposal on screen for ten minutes with its
status and reason instead of dropping it.
For five minutes from the separate dispatch timestamp, a promoted master reconciles the proposal's
exact command identity against replicated state and reissues a missing effect
once, closing the failover window between proposal and action events.
This release has no autonomous approval or per-action grant policy.

The normalized operator record is deliberately deterministic: the resident
copies counts and measurements rather than reconstructing them from prose, and
"placing" never includes an already-ready or running instance. Current
operator instances, internal fabric services, and retained failure history are
separate top-level records, so a vanished failed placement cannot be reported
as active and the resident brain is never counted as an operator-placed model.

The role name remains internal plumbing (`system_role: "steward"`,
`skulk/steward`, and `GET /v1/steward`). Product surfaces instead let an
operator talk to Skulk itself. The system prompt makes that identity explicit:
the cognition answers as Skulk in the first person and describes itself as an
intelligent distributed AI fabric, never as a separate assistant layered on
top of the cluster. When a ready streaming speech model advertises the bundled
`skulk` voice, the dashboard can speak these answers sentence-by-sentence with
that voice pinned on every synthesis request; it never substitutes a different
speaker for fabric chat.

## The dashboard voice loop

The dashboard composes these surfaces in chat: mounted TTS models can speak
draft text, replay assistant messages, or auto-speak final assistant responses
(the dashboard requests PCM, segments visible assistant output into ordered
sentences, serially starts the next synthesis as soon as the preceding HTTP
response is ingested, and appends every response to one bounded continuous
playback timeline; playback begins with the first PCM instead of waiting for
lookahead, so an underrun remains a natural pause; HTTPS and localhost use an
`AudioWorklet`, while ordinary LAN HTTP uses scheduled 100 ms
`AudioBufferSourceNode` frames; stop aborts queued and active synthesis), and
mounted STT models transcribe a
browser recording into the draft box. Realtime cards get the live microphone
path only when the card's declaration and the local API's live `stt.realtime`
advertisement agree; an AudioWorklet then captures microphone audio and
continuously resamples it to the edge's 24 kHz PCM16 contract, while
batch-only cards keep `MediaRecorder` upload. Microphone controls require a
secure browser context such as HTTPS or localhost. The dense per-symbol
contracts behind all of these surfaces live in the
[Architecture Reference](architecture-reference).

## A node that just works

Getting a machine to serve should not require the operator to describe the
machine. Skulk's environment handling runs on one principle: **detection
creates capability, configuration overrides it, and disagreement between the
two is always loud.** An operator may still declare what a node can do (set
`SKULK_LLAMA_CPP_BACKENDS`, point env vars at engine binaries), and a
declaration always wins, but a GPU never goes unused just because nobody
declared it, and nothing silently serves on CPU at a fraction of hardware
speed. Four pieces build on the same facts in sequence: detection derives what
the node advertises, the doctor makes the resulting contract executable on
demand, managed provisioning supplies the engine binaries detection expects,
and the installer composes all of it into one command.

### Detection and derivation

One probe pass per process (`src/skulk/facts/`) gathers a typed `NodeFacts`
record (`src/skulk/shared/types/node_facts.py`): every GPU the node can see
across vendors, with how each was detected (full NVML, a bare NVIDIA device
node, AMD sysfs, or the Apple platform); which dependencies import; the state
of every configured engine binary (usable, missing, not executable); what a
configured `llama-server` binary itself reports via `--list-devices`; and the
raw serving-relevant `SKULK_*` declarations, verbatim. A pure function,
`derive_node_backends()`, turns that record into the advertised backend tags
with a fixed precedence per engine: an operator declaration wins over the
engine binary's own device list, which wins over hardware vendor inference,
with a CPU floor only when nothing above yields a GPU backend. Purity is the
point: the whole capability pipeline is exercised in tests with synthetic
facts, no hardware required.

Disagreements never resolve silently. Every place where observation and
declaration conflict, or where the derived result leaves visible hardware
unused, produces a `CapabilityConflict` with a stable code, a message carrying
the concrete observed and declared values, and a remediation. Four codes exist
today: `gpu_serving_disabled` (a GPU is visible but everything would serve on
CPU: an error), `gpu_detection_degraded` (an NVIDIA GPU is present but the
node cannot fully read it, so VRAM-derived behavior like served-context sizing
degrades: a warning), `invalid_engine_binary` (an engine binary override
points at an unusable path: a warning), and `backend_override_conflict` (a
declaration claims hardware the node cannot observe; the declaration is still
honored, but the disagreement is loud: a warning). Conflicts ride
`NodeResources.capability_conflicts` over the existing telemetry plane into
the `nodeHealth` map on `GET /state` and the dashboard's topology badges, so a
misconfigured node is visible from any node in the cluster rather than only in
its own logs.

### The node doctor

`skulk doctor` makes the same environment contract executable on demand. It
runs a check registry (engine availability, capability conflicts, model
storage headroom and writability, dashboard assets) against the same facts
snapshot the capability pipeline uses, and every non-OK verdict states its
consequence for serving plus the exact remediation. `skulk doctor --fix`
applies the safe idempotent remediations (provisioning the pinned engine build
on Linux, installing `nvidia-ml-py`, creating the models directory), and
`skulk doctor --json` emits machine-readable results. The user-facing check
list in [Node doctor](node-doctor) is generated from the registry itself, so
the docs and the checks cannot drift apart.

### Managed engine provisioning

Skulk manages engine binaries the way it manages models: a pinned known-good
upstream llama.cpp release with per-artifact SHA-256 checksums recorded in the
repo, downloaded on demand and verified before use, so a new user never builds
llama.cpp. At node startup on Linux, when no `SKULK_LLAMA_SERVER_BIN` override
is set, Skulk installs the pinned build under `~/.local/share/skulk/engines`
(`SKULK_ENGINES_DIR`) and exports the binary path for the process. On GPU
nodes the preferred managed source is a pip-installable engine wheel,
built from the pinned upstream source in Skulk's own CI, published on
Foxlight's own package index at `wheels.foxlight.ai`, and installed
through the same standard tooling as every other dependency:
`skulk-llama-server-cuda` on NVIDIA (Linux x86_64 and aarch64 wheels; CUDA
runtime resolved from NVIDIA's official PyPI packages) and
`skulk-llama-server-vulkan` on AMD (Khronos
Vulkan loader bundled; the driver's ICD remains the one OS prerequisite).
The aarch64 CUDA wheel is built natively with CUDA 12.9 for compute capability
12.1, covering Grace Blackwell systems such as GB10; Python wheel tags keep it
distinct from the x86_64 payload while both share the pinned engine version.
Provisioning also checks that exact compute capability before adopting the
ARM64 wheel, so another ARM64 NVIDIA system without an included kernel retains
the verified Vulkan fallback instead of failing later during model load.
CUDA wheel selection also enforces the manifest's minimum packaging revision,
so a known-broken revision is upgraded even when its engine build matches.
An installed wheel is wired automatically, including its bundled
`ggml-rpc-server` donor binary for multi-node GGUF. Because these platform
wheels live outside the project's locked dependency set, supervised startup
detects an installed engine wheel before syncing and uses `uv sync --inexact`
to preserve it across service restarts. On an NVIDIA node with
no usable CUDA wheel installed (a bare checkout or a GPU-cloud container
that skipped the installer's engine step), provisioning first installs the
Foxlight CUDA wheel on demand from the wheel index, so the CUDA lane
completes itself instead of degrading. A runtime that cannot take the wheel
into its own environment, such as the read-only operating-system packages,
which ship pip but no uv, installs it for the running user instead: the
pinned wheel is taken from the index by exact URL, checked against the
SHA-256 the index publishes, and installed with the runtime's pip into a
per-pin directory under the engines directory, with NVIDIA's runtime wheels
resolved from PyPI alone. Shell launchers in that directory put those
libraries on the loader path, as the wheel's own shim does in an
environment. Startup and `skulk doctor` prefer an environment CUDA wheel,
then that user install, then any other engine wheel. Only if the install
fails does the node fall back to the Vulkan lane, where an already-installed Vulkan wheel still
outranks tarball provisioning and otherwise the
checksum-verified tarball fallback applies: a visible
NVIDIA GPU tries tarball variants in order: first a CUDA build (upstream publishes no
Linux CUDA prebuilt, so this slot is reserved for a Foxlight-built artifact
and is skipped until one is pinned in the manifest), then the Vulkan build
(NVIDIA's bare-metal driver ships a working Vulkan ICD; container GPU clouds
inject compute-only driver stacks where Vulkan cannot initialize; there the
on-demand CUDA wheel is what keeps GGUF serving alive, with vLLM as the
concurrent-serving complement). A visible AMD GPU selects
the Vulkan variant, and no GPU selects the CPU variant. An explicit override
always wins, and an invalid override is never masked by a managed binary: it
stays a loud `invalid_engine_binary` conflict, because silently substituting a
different binary would hide the configuration error.
`SKULK_NO_ENGINE_AUTOPROVISION=1` opts a node out; provisioning failure (for
example, no network) degrades to a warning rather than blocking node startup.

Apple Silicon Macs provision the pinned upstream macOS build of the same
release (`llama-<pin>-bin-macos-arm64.tar.gz`), checksum-verified like the
Linux tarballs. It embeds its Metal shaders and loads its bundled libraries
from beside the binary, so it runs on a stock Mac and inside the packaged
app's bundled interpreter. A Mac advertises exactly one lane,
`llama_server-metal`, and only when the binary's own device probe reports a
Metal device; a binary that fails the probe is an `invalid_engine_binary`
conflict in node health. The lane serves embedding cards only: MLX keeps
owning chat on the Apple GPU, and a bare `llama_server` tag on a chat card
never expands to it, so GGUF chat placements cannot move onto Macs. It is
admitted against unified memory, and because macOS has no parent-death
signal the server runs under the same small parent watchdog the audio.cpp
engine uses. Intel Macs provision nothing.

Windows nodes (`win32`) default to `full` participation and provision the
pinned upstream Windows `.zip` builds (`WINDOWS_LLAMA_SERVER_ARTIFACTS` in
`provisioning/manifest.py`): CUDA paired with its `cudart` runtime archive on
NVIDIA GPUs, Vulkan on AMD and Intel GPUs (including unified-memory Intel and
AMD integrated GPUs), and CPU otherwise, verifying GPU builds with
`--list-devices` and falling down the chain (`cuda` -> `vulkan` -> `cpu`) when
a driver or runtime cannot initialize a device. Hardware discovery and live telemetry combine `nvidia-ml-py` (`nvml.dll`) with
passive Win32 DXGI (`dxgi.dll` `IDXGIFactory1` +
`IDXGIAdapter3::QueryVideoMemoryInfo`), WDDM / EMI Performance Counters
(`pdh.dll` `\GPU Adapter Memory(*)\Dedicated Usage`,
`\GPU Engine(*)\Utilization Percentage`, and `\Energy Meter(*)\Power` for
unified-memory RAPL watts), Intel Level Zero Sysman (`ze_loader.dll` for Intel
GPU temperature and discrete card power), and AMD Display Library
(`atiadlxx.dll` for Radeon / Ryzen GPU temperature and discrete board/ASIC
power) in
`utils/info_gatherer/windows_gpu.py`, distinguishing discrete PCIe VRAM
(nonzero WDDM `NON_LOCAL` budget) from unified host-RAM iGPUs (`NON_LOCAL`
budget zero, admitted against live system RAM). Because Windows has neither
`PR_SET_PDEATHSIG` nor `os.getppid()` reparenting, runner processes watch a
`SYNCHRONIZE` handle on the worker supervisor and bind `llama-server.exe` (and
`ggml-rpc-server.exe`) to a `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` Win32 Job
Object (`worker/runner/_windows_job.py`).

### Engine packages (add-on engines)

The engines above are built into Skulk or pinned by it. An **engine package**
adds an engine Skulk does not name anywhere in its own code: one build of one
inference engine for one platform and one accelerator class, with a small
adapter program, described by a manifest that an engine publisher signs. The
dashboard and the doctor call these **add-on engines**. An engine reaches a
node only through a manifest, so a new engine, or a new build of one, needs no
Skulk release.

**What a package is.** The manifest (`provisioning/engine_packages.py`) names
the engine archive, the adapter (a standard-library Python program or a native
one) and any pinned requirement files, each with its exact size and digest. A
requirement is either kept whole or, for a wheel or zip from a third party,
unpacked to only the members the manifest lists. The manifest also states what
the build needs from a host: platform, accelerator class (`metal`, `cuda`,
`rocm`, `vulkan` or `cpu`), device targets, the range of Skulk versions, the
range of control-protocol versions, the adapter's Python range, and the memory
the build takes beyond a model's weights. The SHA-256 of the signed claims is
the **build identity**. It names the build on disk, in a node's telemetry and
on every placement stamped with it.

**Who may sign one.** The capability store's targets role signs a second
document, `v1/engine-trust.json`, that lists the engine publishers
(`provisioning/engine_trust.py`). It is a different signed target from the
capability publisher trust, read by its own client into its own folder, so a
key that may sign a capability release cannot sign an engine. An engine
signature also covers a domain prefix, so a capability signature is never
accepted as an engine manifest. Engine trust is consulted when a package is
installed and at no other time: a package that is already installed starts
without it, and an expired trust document or an unreachable store stops only
a new installation.

**How a node learns what exists.** Engine files are served from the engine
store, `https://engines.foxlight.ai/`, an address of its own. It is kept apart
from the capability store on purpose: the capability store keeps a single
writer and vouches only for which key may sign an engine, while the engine
store holds files that are each covered by that key's signature or by a digest
in a signed manifest, so it is trusted for nothing. It publishes one signed
list of every published build, the package index
(`provisioning/engine_index.py`, `index-v1.json`). A node keeps the last
index it verified; that copy is the revision floor and is all a node reads to
decide what it offers, so offering needs no network. A worker fetches a newer
index about a minute after it starts and then hourly. The index decides only
what a node offers. At install the build's own manifest is fetched and
verified, and its identity must be the one the index named.

**On disk.** A verified manifest and its files become a **generation**: a
directory named by the build identity, under the node's engines directory in
`packages/<engine id>/<accelerator>/`, holding the unpacked engine, the
adapter, the requirements, the manifest and an inventory of every file
(`provisioning/engine_install.py`). Generations sit side by side. A small
record names the one new launches use and the one kept for rollback; changing
it touches no generation and needs no restart, and a model that is already
running keeps the generation it started on. A generation appears under its
final name only when it is complete, and is later checked against its
inventory, so it keeps working offline and after its manifest expires.

**What a node reports.** A package's backend tag is `<engine name>-<accelerator>`,
for example `tensorfold-rocm`. A node that holds a usable build advertises
the tag in its backends and the build identity beside it; a node that holds
none but could install one from its kept index advertises the tag as
installable on demand, the way the built-in on-demand engines are. Each node
also reports one entry per package it holds or is offered, with the builds on
its disk, how the last model load on each ended and the models a build could
not load, for `GET /v1/engines`. A
build whose files are damaged, or that the running Skulk can no longer run, is
reported as unusable with a short reason and is not offered. A tag that two
installed engines claim is offered by neither, and a package can never take a
built-in engine's tag.

**Which engine runs a model.** Several engines can often run one model. The
first of three levels that has an answer for a node decides: a person's own
order for that model (`State.model_engine_orders`, set only by an explicit
request and saved on every node), the model card's default order, then the
built-in fallback, in which installed engine packages come after the built-in
engines. A launch may also carry an order for that launch only, which is
stamped on the instance so a repair ranks engines the way the launch did. An
order only ranks: entries a node does not have are skipped, so an order can
never make a model impossible to launch.

**Which models a package may run.** An order ranks only engines that are
eligible for the model, and a package becomes eligible in one of two ways. The
card names it in `placement.compatible_backends`, which is how a person lists
it for a card they add. Or the registry's signed engine-support list carries a
supported upstream-compatibility entry for the card's architecture and artifact
format that names the engine (or one of its backend tags), which is how it is
listed for a signed card nobody on the cluster can edit. A signed card with no
curated architecture has an architecture that is its own identity, so an entry
for it covers that card and no other. A system placement, which today is the
steward, is never put on a package whichever way the package became eligible:
the steward runs every turn with tools, and the chat dialect of a package
carries none. A chat model that also understands images stays eligible: the
package serves its text, and a request that carries an image is refused when
it arrives. A request with tools, an image or per-token log probabilities for
a model that nothing but engine packages serves is refused by the API with a
400 before it is dispatched; the package runner makes the same check as the
final guard. A card for another operation (music, image, video, speech,
embeddings, source separation) is never offered a package.

**A launch on a package.** Admission counts the model's weights plus the memory
the build declares. If the chosen node only offers the build, the worker's
`InstallEngine` task installs and activates exactly that build beside the model
download, and the load waits for it. Just before it dispatches the load, the
worker asks the package's adapter what this exact load needs
(`engines/estimate.py`). The worker's own memory check uses the larger figure,
and the master records it (`EnginePackageNeedStated`,
`State.engine_package_needs`) so a later placement on that node is not
admitted against memory the engine is about to take. An engine that does not
know changes nothing.

A load states its settings outright: the stamped window, one stream, the
engine's default cache precision, and whether to draft. Because the engine is
loaded for one stream, further requests wait in the runner's own queue and are
answered oldest first; a request whose caller cancels or disconnects while it
waits is dropped before it reaches the engine, and at most 256 wait. Drafting is on only
when the installed build's signed manifest carries `drafting: true`. Whether
drafting helps is a property of an engine build (measured: a gain on one
accelerator's build, a small loss on another's), so the build's publisher
states it and no setting in Skulk does. With it on, the engine drafts with
what the model's own files bring and checks each drafted token.

**The runner.** One generic runner serves every package
(`worker/runner/engine_package/`). It starts the adapter in its own process
group with an environment built from nothing (`engines/launch.py`): the
package's own locations and identity, a private state directory, and a minimal
`PATH`. Nothing is inherited from the host. Host and adapter speak a strict
framed control protocol over the adapter's standard input and output
(`engines/protocol.py`): hello, describe, probe, estimate, load, health,
cancel, unload and stop. Unknown fields and unknown message types are refused.
Tokens never travel that channel: a successful load returns a loopback port
that serves one pinned chat dialect, and the runner proxies generation to it.
Any failure of the channel ends the session and its whole process group.
The generation worker owns asynchronous HTTP reads and an independent
cancellation observer. Cancellation uses the serialized control channel, then
interrupts a silent read without imposing a generation timeout. An absent
response ID or unconfirmed cancellation retires the adapter before its permit
can be reused; the normal failed health check then replaces the runner.
Successful streaming requires both a finish event and `[DONE]`; early EOF is
an incomplete response and also settles the engine request before permit
reuse. Declared HTTP/stream refusals remain terminal protocol outcomes. The
observer and control thread drain with the request; settlement is never replayed
after an uncertain outcome. Incomplete generation cannot report successful task
completion, while normal cancellation and runner replacement keep their usual
terminal states. Retirement withdraws the loopback endpoint before queued
work can reuse the permit, preventing requests to a listener that takes the
former port.

Unloading cannot skip owned adapter cleanup: the adapter context closes in
`finally`, including a signal interrupting unload. The supervisor allows a
packaged engine 45 seconds for an in-progress control exchange, unload and
process-group drain, then 10 seconds after SIGTERM before escalating to KILL.
Built-in runners retain their existing shutdown grace.

**When an engine refuses a model.** An engine's typed refusal of a load is not
a crash, and loading again on the same build would repeat it. The worker
reports the refusal to the master (`RefuseInstancePlacement` with the engine's
code), and the master places the model again without the build that refused,
so the next engine in the model's order serves it. The machine the model was
on is tried first, because the model's files are already there; the rest of
the cluster is searched only when that machine has no other engine for the
model. The instance that was refused leaves with a failure record that says
what happened, and when no other engine can take the model the record says
that instead. The node stays eligible for other models.

One refusal is also remembered: `unsupported_model`, the engine saying it
cannot load this model at all. That answer depends on the build and the model
only, so the node keeps it and reports it with its engines, and placement
stops offering that build for that model on every node, for launches, repairs
and previews alike. A different build of the same engine (an update, or the
build for another accelerator) has not answered and is still tried. The node
forgets the answer when it restarts or when the build leaves it. A model whose
only engine is such a build is refused at launch, before anything is
downloaded.

**Changing what a node holds.** A person can make another build on a node's
disk the one new launches use, return to the earlier build, or remove a build
or the whole package, from the dashboard (Settings, Add-on engines), from
`skulk engines`, or through the routes under `/v1/engines`. Only the node that
holds the package can change it, so the request is a command
(`ChangeEnginePackage`) that the master orders and the target node's worker
carries out and answers with its fresh facts. A build a model is running on is
never removed. `skulk doctor` reports an engine a node cannot use and, with
`--fix`, switches new launches to another intact build on disk; it deletes
nothing.

**Turning them off.** Two cluster settings in the `engines` section of
`skulk.yaml` govern packages, because a packaged Skulk has no launch
environment a person can change. `packages_enabled` (on by default) decides
whether nodes use packages at all: turned off, every node offers none,
installs none and loads no model on one, while packages on disk stay there and
a model already running keeps running. `package_channel` decides whether nodes
also install builds still being tested. A worker re-reads both about once a
minute. `SKULK_ENGINE_PACKAGES_DISABLE=1` turns packages off on one node at
launch, whatever the setting says.

A node with no engine package and none offered behaves exactly as it did
before packages existed, down to the bytes of its telemetry.

### Packaged apps and the source installer

The recommended desktop distribution freezes one reviewed Skulk commit with
its dashboard, dependencies, and native components. The signed and notarized
Apple Silicon app owns that embedded runtime behind one macOS application
identity. On Ubuntu and Debian, the `skulk` meta-package exact-depends on the
same release of `skulk-desktop` and `skulk-runtime`; the latter also supplies
the user systemd unit and can be installed alone on a headless node. This keeps
the UI, controller, and runtime on one version boundary.

Package managers are the current update path: Homebrew upgrades the macOS cask,
and APT upgrades the Linux packages. See [Install Skulk](install).

`install.sh` remains the source-based path from a fresh macOS or Linux machine
to a working node:

```bash
curl -fsSL https://raw.githubusercontent.com/Foxlight-Foundation/Skulk/main/install.sh | bash
```

The installer targets the stable branch (`main`) regardless of which docs
channel you are reading. To install the development branch instead (matching
the `/next/` docs), pass a ref:

```bash
curl -fsSL https://raw.githubusercontent.com/Foxlight-Foundation/Skulk/main/install.sh | bash -s -- --ref dev
```

It is deliberately thin: it fetches prerequisites (git, a C toolchain, rustup,
uv), clones the repo, syncs the environment, builds the dashboard with the
cross-platform Node runtime pinned in Skulk's uv environment (with a compatible
system toolchain as fallback), and hands off to `skulk doctor --fix`, which owns all of the
environment intelligence described above. On an NVIDIA Linux node,
`--with-vllm` additionally creates a dedicated vLLM virtual environment with
Skulk's validated dependency matrix and records `SKULK_VLLM_BIN` (vLLM lives
in its own venv because Skulk pins a newer transformers than vLLM can use).
Re-running the installer is safe; every step is idempotent. `--headless` is
the explicit opt-out for an intentionally API-only node. The supervised
launchd/systemd entrypoint uses that same bundled Node.js runtime for dashboard
rebuilds after updates, so Linux nodes do not require a separate host npm
installation to keep their UI current. That entrypoint syncs the uv
environment exactly on every service start, which would silently prune any
separately installed `skulk.extensions` plugin (they live outside the locked
resolution, like the source-built GPU llama.cpp wheel the wrapper already
preserves); setting `SKULK_PRESERVE_VENV_EXTRAS=1` in the node's environment
switches that sync to `uv sync --inexact` so such plugins survive restarts.
On a GPU Linux node the wrapper also checks that the llama.cpp Python binding
still offloads to the GPU and rebuilds it from source once if it does not. It
skips that check on macOS, where the CUDA or Vulkan rebuild cannot succeed.

## The inference engine

Inference happens entirely inside the runner subprocess. Skulk wraps MLX (and the upstream mlx-lm model implementations) in a layer that handles distributed coordination, family-specific behavior, and operator-controlled knobs.

### Pipeline parallelism

For models too large for a single device, Skulk splits the layer stack across ranks. Each rank holds a contiguous range of layers (`start_layer` to `end_layer`). Layers communicate via `mlx.distributed.send` / `recv_like` over the `ring` backend (sockets) or `jaccl` (RDMA, when available).

The ring's per-rank addresses are chosen at placement time from the libp2p connections the cluster has *observed* between each neighbor pair, ranked by transport: Thunderbolt first, then ethernet/Wi-Fi, with VPN/overlay addresses (Tailscale's CGNAT range, detected by address) strictly last; the overlay exists for reaching nodes from outside the local network and may be relayed through a distant server, so it is only used when a pair genuinely has no local path. Group formation itself runs under a hard deadline (`SKULK_GROUP_CONNECT_DEADLINE_SECONDS`, default 120s): ring init blocks forever if a neighbor socket fails its post-TCP rank handshake, so on expiry the runner exits via the wedge path, the worker gives the instance up on the first failure, and a fresh placement (with a fresh ring port) is the recovery, instead of an instance that sits broken behind request timeouts indefinitely. An even earlier gap is covered by a first-status-report deadline (120s): a runner frozen between spawn and its very first status report (a stuck process the crash breaker cannot see, since it is still alive) would otherwise stall group formation forever because the gate waits for every rank to report. The worker gives the instance up when a runner stays silent past that deadline.

The pipeline forward pass per rank:

1. **Receive** activations from the previous rank (or read input embeddings if rank 0).
2. **Compute** the rank's layer slice.
3. **Materialize** the output via `mx.eval(output)`, which forces the lazy MLX graph to commit before the send, so the send doesn't race the compute.
4. **Send** to the next rank (or `all_gather` the final logits if rank N).

The `mx.eval` + `mx.distributed.send` discipline is load-bearing: it's where Skulk's eval-timeout watchdog lives (`eval_with_timeout` in `auto_parallel.py`) so a stuck collective is detected within bounded time rather than wedging the cluster forever.

### Tensor parallelism

Within a rank, individual operations (attention, MLP) can be sharded across devices/contexts via per-family `*ShardingStrategy` classes (Llama, DeepSeek, Qwen, GLM, MiniMax, GPT-OSS, Step3.5, NemotronH; see `src/skulk/worker/engines/mlx/auto_parallel.py`). The strategy picks shard dimensions for `q_proj`, `k_proj`, `v_proj`, `o_proj`, MLP gates, and so on. Today the strategies are dispatched via an `isinstance` chain; ongoing modular-engine work is moving these to per-family adapters.

### Family-specific behavior

About 37% of the inference engine's code is family-specific (prompt rendering, output parsing, vision preprocessing, sharding strategy, occasional patches like Gemma 3n's blank-line image framing). The current mechanism is a mix of capability-profile enum dispatch (`profile.prompt_renderer == Gemma4`) and direct `isinstance` checks. Consolidation into a `FamilyAdapter` per family is ongoing.

For the practical effect today: the model card declares a family (or family hints via `vision`, `tooling`, `runtime` sections), the resolver computes a profile, and the engine dispatches against the profile.

### KV cache backends

Skulk supports multiple KV cache backends, selectable per-cluster via config:

- `default`: standard MLX cache, fp16
- `mlx_quantized`: upstream MLX quantized cache
- `turboquant` / `turboquant_adaptive`: random-orthogonal-rotation + scalar quant
- `optiq`: rotated-space attention trick, decode-time perf benefit

See [KV cache backends](kv-cache-backends.md) for the supported choices and their model constraints.

The choice affects memory footprint and decode throughput. See [KV Cache Backends](kv-cache-backends) for the operator-facing trade-offs.

### Runner memory on a Mac

After loading a model, an MLX runner raises the Metal wired limit to the device's recommended working set and caps MLX's freed-buffer cache. MLX keeps freed buffers for reuse and, left alone, lets that cache grow to its memory limit, about one and a half times the recommended working set. Generation allocates buffers of many sizes, so on a 24 GB Mac a 12B model with 7.7 GB active was measured holding 9.5 GB of cache after one 400-token response: memory every other app on the machine had to do without. The cap keeps a tenth of the recommended working set (at least 512 MiB, about 1.8 GiB on that Mac), which measured the same decode speed and time to first token while returning about 7 GiB. `SKULK_MLX_CACHE_LIMIT_MIB` overrides it per node; 0 disables the cache.

Most of that cache came from speculative decoding on sliding-window models such as Gemma 4. Each speculative round writes several positions into every sliding-window cache at once, and the plain sliding-window cache appends such a write by building a new, slightly larger buffer, so every round left behind a buffer too small to reuse. During speculation the runner now uses mlx-vlm's buffered sliding-window cache, which writes into preallocated room instead, and turns it back into a plain cache when the response ends. The same response now leaves about half a gigabyte behind instead of 9.5 GB, and decodes slightly faster. The cap stays as a backstop for every other allocation pattern.

### Per-model runtime knobs

The model card's `runtime` section carries Skulk-specific behavior overrides, the most operationally significant being `metal_fast_synch`. Gemma 4 cards explicitly disable Metal FAST_SYNCH because it deadlocks the GPU command queue under multimodal pipeline-parallel load. Cards that declare any speculative-decoding mechanism (`mtp_heads`, `mtp_sidecar_repo`, or `assistant_model_repo`) also default FAST_SYNCH off: the flag collapses the speculative loop's per-round small-eval pattern by ~46x while leaving vanilla decode unaffected. All other models use the cluster default. Operator overrides (`--fast-synch` / `--no-fast-synch`) and explicit card pins beat both defaults.

The `runtime` section also carries `speculative_multi_node` (default unset, meaning no restriction, since only an explicit `false` gates): set `false` on cards where multi-node speculation measures slower than plain sharded decode. Fast-decoding MoE models are the known case (gemma-4-26B-A4B measured −7% on a 2-node pipeline while keeping ~2.2× single-node). The gate is evaluated rank-symmetrically from the card and world size, so every rank makes the identical speculate-or-not choice and the distributed collective schedule stays aligned. See [Model Cards](model-cards) for the full set of runtime knobs.

## Diagnostics and observability

Skulk has three layers of diagnostic data, ordered from "always on" to "deliberately enabled":

### Always-on flight recorder

Each runner supervisor retains the last 128 phase updates in memory, outside the event log. The flight recorder captures: phase enter/exit events, MLX memory snapshots at significant transitions, distributed-collective state, eval-timeout signals. This data is local-only (it's not gossiped) but exposed via `/v1/diagnostics/node` and `/v1/diagnostics/cluster/{node_id}` so operators can pull it from any node.

The API also retains bounded process-local provider metrics through `ProviderObserver`. The node diagnostics `provider` block exposes unary and streaming concurrency, admission pressure, caller-input queue depth, frame and inline-media byte volume, first-output and lifetime timing, terminal outcomes, and cancellation requests. Metrics are aggregated and grouped only by the stable qualified capability ID; call IDs and speech payloads are not retained. Router egress diagnostics remain the source of per-owner queue and publish pressure.

The API additionally builds observe-only **performance envelopes**: for each combination of hardware class, model, engine, and quantization it serves, it measures how throughput and latency change as the number of concurrent requests rises, and estimates the concurrency "knee" past which aggregate throughput stops improving. One observation is recorded per completed generation from a guarded stream tap that covers every text-generation surface (chat completions, the Claude and Responses adapters, the Ollama endpoints, and realtime turns), not just chat completions. The concurrency each observation is filed under is the serving instance's own in-flight load, reported by the runner: the served engines (llama.cpp server, vLLM) and the in-process MLX runner all report their true in-flight count and whether they batch concurrent requests (MLX batches on its batch generator, so it is not a single-stream engine), which keeps the curve accurate across replicas and when several front-ends drive one instance. Only a runner that reports nothing (a stats-less terminal, or the brief window before its backend is known) falls back to the API node's outstanding-request count. The explicit benchmark API retains the non-identifying batching flag and admission width for black-box qualification; ordinary generation streams redact all runner-attribution fields, and serving node ids plus backend tags are always redacted. The data lives in bounded memory on the API node and is exposed through `GET /v1/diagnostics/performance-envelopes` (and a cluster fan-out) and the dashboard's Performance tab. It changes no serving behavior. It is the observe-only foundation for later adaptive concurrency: the same curves an admission controller would eventually target, collected now so the fabric can start learning its own performance envelope. See the architecture reference for the record schema and bounds.

The cross-rank stitched view at `/v1/diagnostics/cluster/timeline` merges every reachable node's flight recorder into one wall-clock-ordered timeline. This is the single most useful debugging tool for distributed deadlocks: it makes rank disagreement visible at a glance.

### On-demand capture bundles

`POST /v1/diagnostics/node/capture` (or the cluster proxy) collects: live diagnostics, the runner's flight recorder, current process tree, and best-effort macOS `sample`, `vmmap -summary`, and `footprint -p` output for the runner process. The capture is opportunistic (sampling failures are returned as partial results) and is scoped to one runner / task so it's safe to invoke during an active hang.

### Task-scoped traces

Tracing is off by default. The dashboard's tracing toggle (or `PUT /v1/tracing`) flips a cluster-wide flag for *new* requests. Each traced task accumulates `TraceEvent`s on the runner; on completion the runner supervisor sends one terminal `TRACE_DATA` packet per rank directly to the API node that owns the task. That API waits for the expected rank set, merges the payloads, persists the trace to disk, and exposes it via `/v1/traces/{task_id}`. Trace payloads never pass through the master or enter the ordered event log.

Saved trace files accumulate under `SKULK_CACHE_HOME/traces/`. An hourly janitor task in the API (`prune_old_trace_files` in `src/skulk/api/main.py`) drops files older than `tracing.retention_days` from `skulk.yaml` (default 3 days). Setting `retention_days: 0` disables pruning entirely. The first sweep runs 60 seconds after API startup; janitor failures are logged but never crash the API loop.

Traces are intended for targeted debugging: turn on, reproduce, inspect, turn off. Permanent always-on tracing isn't the right tool; centralized logging (Vector → VictoriaLogs → Grafana) is the always-on observability surface.

### Centralized logging

Skulk disables Loguru variable-value annotations in exception tracebacks before
its modules import the logger. Node sinks also set `diagnose=False` explicitly.
This applies to command-line tools, plugin services and spawned interpreters as
well as node logging; exception text and stack locations remain available.

Each node can emit structured JSON on stdout alongside the human-readable stderr output. A local Vector agent reads stdout and ships logs to VictoriaLogs. Grafana queries VictoriaLogs for cluster-wide log search. Configuration:

- `src/skulk/shared/logging.py`: loguru setup with the JSON stdout sink
- `deployment/logging/vector.yaml`: Vector config (stdin → VictoriaLogs)
- `deployment/logging/docker-compose.yml`: VictoriaLogs + Grafana stack
- `skulk.yaml` `logging.enabled` + `logging.ingest_url`: opt-in; configurable via dashboard Settings; synced cluster-wide

Without the logging config, Skulk behaves identically to before. The logging stack is purely additive.

### Debugging MLX hangs

When a model appears stalled during warmup, prefill, or distributed generation, the flight recorder is the first thing to consult. For deeper instrumentation:

- Set `SKULK_MLX_HANG_DEBUG=1` and `SKULK_MLX_HANG_DEBUG_INTERVAL_SECONDS=10` to emit periodic Python stack traces from the stuck phase
- Set `SKULK_PIPELINE_EVAL_TIMEOUT_SECONDS=120` to raise the per-eval timeout if you're seeing false positives on cold-start
- The repro harness at `bench/repro_gemma4_hang.py` exercises the deterministic pipeline-parallel hang pattern; see the file for the operator workflow

The wider observability story (cluster timeline, hang-rate SLO, per-node panel) is being consolidated. The user-facing operator workflow is documented in [Tracing and debugging](tracing) and the [API guide](api-guide).

Four on-disk responsibilities:

## Operator identity and authority foundation

Remote operator identity is deliberately separate from runtime libp2p identity
and from the event-sourced inference state. `src/skulk/operator/identity.py`
creates one persistent random `node_install_id` per host and generates the
cluster's Ed25519 public identity. A libp2p peer ID may change after a process
restart; a mobile history reference, device membership record, or future deep
link must therefore never use it as a durable subject.

The non-secret `node_install_id` is included in the node's existing
`StaticNodeInformation` telemetry reading and appears under
`GET /state` → `nodeIdentities`. This is an identity projection, not authority
state: keys, credentials, membership records, and encrypted journal contents
never enter telemetry or event-sourced `State`. `POST /admin/restart` can resolve
that stable identity to the currently live libp2p node immediately before it
dispatches the existing `RestartNode` command.

`src/skulk/operator/authority.py` is the encrypted local projection for
replicated operator authority. Secret-bearing JSON records use
AES-256-GCM with authenticated metadata binding the cluster ID, authority term,
commit index, record type, record ID, schema version, and external key version.
The database stores ciphertext and public journal metadata only. The active
data key comes from an injected `AuthorityKeyProvider`; the database never
persists it. Cluster bootstrap commits the Ed25519 private key as the first
encrypted record. Every open repairs POSIX directory and database modes,
identity replacement fsyncs both file and parent directory, and public cluster
metadata is rebound to the decrypted private key before use.

`src/skulk/operator/replication.py` is the deterministic cryptographic apply
boundary in front of that projection. Each authority transition names the
cluster, monotonic term and contiguous index, previous-commit digest, payload
digest, and one active membership digest or two joint-membership digests.
The first shared log position is derived from stable cluster public-key
material and deliberately excludes the editable display name.
Ed25519 votes bind the complete descriptor and the stable
`node_install_id`. A strict majority is required for every named membership;
learners never count, duplicate nodes/keys/votes fail closed, and joint changes
require consecutive generations plus a majority in both the old and new
configurations. Only an exact certified payload can pass the final local
compare-and-set append.

`src/skulk/operator/consensus.py` adds a transport- and storage-injected,
two-phase crash-fault protocol. A totally ordered ballot combines a monotonic
counter with the stable proposer installation ID. Voters durably promise before
replying and durably accept before signing; a replacement proposer must recover
the highest accepted value returned by its prepare quorum. Learners do not vote,
joint membership changes require both old and new majorities, removed voters
are fenced by the committed membership, and replicas recover gaps from bounded
contiguous certificate suffixes. Every wire envelope binds its message ID,
source, target, and typed payload with Ed25519.

`src/skulk/operator/consensus_store.py` persists the public consensus safety
state in a separate SQLite WAL database. Promise and accepted state, immutable
bootstrap anchors, and an append-only certificate log commit atomically through
compare-and-set revisions. On every load the repository re-verifies the full
signature, quorum, digest, index, and membership chain from bootstrap; it never
stores secret-bearing payloads or encryption keys. Every open also repairs the
database, WAL, and shared-memory sidecar modes on POSIX.
`src/skulk/operator/transport.py` filters the broadcast authority topic by
stable target identity before a participant sees it.

`src/skulk/operator/service.py` provides a still-dormant asynchronous lifecycle
around that deterministic participant. It admits one local proposal at a time,
uses bounded outbound and response queues, applies explicit phase deadlines and
bounded retries, recovers a prior proposer's accepted value before advancing the
caller's intent, persists the local certificate before reporting success, and
broadcasts commits to voters and learners for bounded catch-up. Its diagnostics
contain queue depths and counters only. Authority producer admission is bounded
both before serialization and in the dedicated network egress queue.

Authority leader selection, encrypted authority-payload replication,
OS-protected key wrapping, gateway fencing leases, and Node startup integration
remain later slices. The registered `AUTHORITY_MESSAGES` topic, participant, and
dormant service do not authorize any API route by themselves.
Operator identity and authorization records never enter `State`, telemetry,
diagnostics, or the public event log.

The first usable remote-operator slice deliberately chooses a simpler
availability contract. One API-capable host is designated by running
`skulk operator pair`. `LocalFileAuthorityKeyProvider` creates a random
32-byte key in the protected Skulk configuration directory and
`OperatorPairingService` persists pairing transitions in the encrypted local
journal. POSIX mode `0600` protects the local key; hardware-backed wrapping and
automatic gateway failover are later hardening, not prerequisites for pairing.
If this gateway is down, remote operator access is down while local cluster and
dashboard operation continue.

The default local command creates a legacy five-minute QR capability. After relay provisioning,
the version-two package includes only the app-role outer carrier admission and
pinned inner-TLS material needed to reach the same challenge/exchange routes;
the gateway-role carrier credential and canonical access/refresh credentials
never enter the QR. `--exchange-url` remains the direct-development fallback.
The relay package uses bounded compact JSON compressed with zlib so the
terminal QR remains camera-scannable; oversized packages are rejected before
their session is persisted.
An explicit `--valid-for` or `--max-pairings` creates a version-three reusable
invitation instead, bounded to 90 days and twenty successful pairings. The
encrypted journal separates the invitation from its independent five-minute
attempt records. Global compare-and-set fencing and bounded retries prevent
concurrent exchanges from exceeding the success limit; ten live and one
hundred total attempts bound abuse and journal growth. Host-only list and
revoke commands expose no bearer material. Invitation revocation blocks new and
unfinished attempts without changing credentials already issued to devices.
A cluster allows at most five active paired devices (not revoked, refresh
credential unexpired). Both exchange paths read one journal snapshot, count
active devices from it, and fence their credential append on that snapshot's
head, so a pairing committed concurrently forces a retry and a recount; the
cap cannot be exceeded under any number of invitations. Session and invitation
creation refuse when no slot is free, invitation limits are reduced to the
free slots, and scans are refused early. The dashboard reads
`GET /v1/auth/pairing-capacity`, and `skulk operator devices list|revoke`
frees a slot on a headless host.
The ordinary dashboard listener also exposes create/list/revoke invitation
management under Settings. These routes reuse the same pairing service and
encrypted journal as the CLI. They require a loopback socket peer or a
Tailscale socket peer verified by the local Tailscale authority,
an exact same-origin browser request from a loopback, MagicDNS, `*.ts.net`, or
literal Tailscale host, and an explicit dashboard marker. Forwarding headers
ordinary LAN and unverified CGNAT peers are rejected. The routes return a created bearer code
once with no-store headers and keep later list responses secret-free.
`OperatorGatewayAuthorization` returns `404` for the entire management prefix
before bearer evaluation, so invitation authority never crosses the public
relay even for a fully scoped paired device. The dashboard retains the
one-time code only in mounted component memory and resets its QR view after
five minutes; server invitation validity remains independently bounded by the
chosen lifetime. Rejections tell operators to open the configured gateway over
Tailscale or localhost rather than presenting a generic availability error.
The API exposes only challenge and exchange before authentication: a phone
proposes an Ed25519 key, signs a domain-separated random challenge, and receives
opaque access and refresh credentials once. Version three binds its proof to
the cluster, invitation, nonce, attempt, and challenge. Raw nonces and tokens are never stored in plaintext;
the authority journal contains encrypted state and one-way token digests.
Refresh rotates and invalidates the prior access/refresh pair atomically. The
same service validates short-lived bearer access, exposes credential-free
paired-device projections, and makes revocation immediate. The relay-only
listener applies these scopes to the existing canonical routes; Skulk does not
create parallel model, inference, or command APIs.

**Self-service relay registration.** `skulk operator pair` on a gateway
without a route calls `OperatorPairingService.register_relay`
(`src/skulk/operator/relay_registration.py`). The gateway generates the P-256
connector key, the 16-byte authority epoch, and both 32-byte carrier
credentials; `POST /v1/registrations` sends only the key identifier and the two
credential digests, and the relay answers with a locator, region, and the three
WebSocket URLs. The result is stored through the existing on-demand
provisioning shape, so the connector, QR, and exchange are unchanged. The relay
origin comes from `connectivity.relay` in `skulk.yaml` or the build default;
offline nodes and `enabled: false` never register. `forget-relay` appends a
tombstone to the relay record and removes the inner-TLS files; a later
configure fences on that tombstone and clears identity files a crash left
behind. `OperatorRemoteAccessSupervisor` (`src/skulk/api/operator_remote_access.py`)
replaces the startup-only ingress: it polls the stored route every five seconds
(and on explicit requests), starts the relay listener and connector when a
route appears, stops them when it is forgotten, restarts them when the route's
identity changes (generation advances do not count), retries unexpected
failures with capped backoff, and leaves a route the relay permanently refused
stopped. The connector reports a permanent refusal for an explicit revocation
or for 401s that persist for ten minutes.

**Dashboard phone pairing.** `RemotePairingController`
(`src/skulk/api/remote_pairing.py`) backs the dashboard-only
`/v1/auth/remote-pairing` status, turn-on, and turn-off routes. Status combines
the stored route, the supervisor state, and the running connector's liveness
(`OperatorGatewayConnector.relay_connected` counts the accepted control socket
or live warm lanes): `connecting` for up to 20 seconds without a live session,
then `relay_unreachable`; `revoked` once the supervisor holds a permanently
refused route. Turning on is serialized per process, checks the five-device
limit and another node's gateway role before contacting the relay, and asks the
supervisor to start immediately. Turning off forgets the route and revokes the
invitations bound to its server name. The node holding a route advertises a
`NodePairingGateway` telemetry reading (set from the supervisor's state changes
on the shared `TelemetryView`, published by the worker gatherer or the
management-node publisher every poll while active, then the withdrawal at once
and about once a minute, because telemetry has no replay), so other nodes
report `managed_elsewhere` instead of creating a second gateway. The CLI has no
telemetry view, so `skulk operator pair` asks the node on its machine through
the same loopback dashboard route and refuses in the same case.

`skulk operator configure-relay` installs one generated paired-WebSocket route
before normal public operation. The app and gateway use distinct 256-bit outer
carrier credentials and one opaque locator; all are encrypted in the local
authority journal, while the generated inner-TLS private key is an owner-only
file. Pairing returns only the unchanged app role plus the pinned self-signed
gateway certificate. Version-one provisioning keeps the bounded warm outbound
WebSocket pool. Explicit version-two provisioning instead stores a delegated
P-256 connector key, relay region, and authority epoch in that same encrypted
journal. Before each control connection, Skulk durably advances its connector
generation, sends a five-minute signed fencing lease, maintains canonical
relay-negotiated heartbeats (currently five seconds), and renews the lease.
Data sockets remain bound to the initial hello proof throughout that control
session; lease renewal extends authority without changing the data binding.
An app still opens the same
`/v1/carrier/app` URL and may begin inner TLS immediately; each relay
`OpenConnection` causes Skulk to claim one independent data WebSocket, send the
required connection acknowledgement, and bridge it to the same loopback TLS
listener. The gateway admits at most 64 concurrent version-two data lanes before
creating a task or opening either socket; excess requests remain unclaimed and
expire at the relay. There are no warm data lanes in version two. The relay
never receives the delegated private key and never terminates the inner TLS
connection.

The loopback TLS listener wraps the canonical application with operator bearer
validation: reads, model views, inference/WebSockets, mutations, and device
management map onto the existing scopes. Pairing challenge/exchange and refresh
remain reachable before access-token validation. The ordinary port-52415 local
listener remains unchanged for the dashboard and existing direct clients; it is
never the relay connector's destination. If the designated gateway or relay is
unavailable, remote access fails while local cluster operation continues. Relay
configuration loading, the loopback TLS listener, and the outbound connector
are supervised as an optional ingress unit: corrupt authority/TLS material,
bind failures, and connector failures are reported with sanitized messages and
cannot cancel or prevent startup of the ordinary local API.
Version two is source-integrated but remains opt-in and is not a production
capacity claim: mixed-version upgrade/rollback, released-app regression, relay
authority persistence/revocation, and measured 1,000–10,000-device qualification
must pass before a production route is migrated.

## Storage

### Event log

`src/skulk/utils/disk_event_log.py` is an append-only log: the live file (`events.bin`) is uncompressed length-prefixed msgpack records (4-byte big-endian length + msgpack payload). When the log rotates or the master shuts down, the live file is zstd-compressed into a rotated archive (`events.*.bin.zst`); only the rotated archives are compressed, not the active write target. Every indexed event passes through here. Followers replay from this log on bootstrap. Snapshots can be written periodically; events older than a snapshot can be compacted (with a guarded rollout window, see "State and events" above).

The log degrades rather than crashes when the disk fights back: any persistence failure (ENOSPC at init, append, or compaction) drops it into a counting-only mode where indices keep advancing (so follower replay coherence and event ordering survive) while nothing further is written. A proactive free-space floor (2 GiB, checked every 1024 appends) triggers the same degradation *before* the disk hits zero, and archive rotation is capped by total bytes (1 GiB) in addition to count, so the log can never be the thing that fills a node's disk.

### Model cache

Models live under `SKULK_MODELS_DIR`: by default that resolves to `SKULK_DATA_HOME/models`, which is XDG-based on Linux (`~/.local/share/skulk/models`) and `~/.skulk/models` on macOS/Windows. `SKULK_HOME` overrides the base; `SKULK_MODELS_DIR` overrides the models path directly. See `SKULK_MODELS_DIR` / `SKULK_DATA_HOME` in `src/skulk/shared/constants.py`. The cache stores tokenizers, weights, processor configs, and metadata. Multiple nodes on the same physical machine share a cache; nodes on different machines each maintain their own.

### Model store (optional)

For multi-node deployments, a model store hosts canonical model artifacts on one machine. Other nodes stage from the store (rsync-like) rather than each downloading from Hugging Face independently. A fresh node initially configures itself as a bootstrap store so one-node operation works immediately: `install.sh` writes that `skulk.yaml` for source installs, and a node that starts without one (every packaged install) writes the same file itself. Turning the store on in Settings fills its blank host and path with the same defaults, and with no store configured the store download endpoint downloads onto the answering node instead. When independently installed nodes form a cluster, the elected master's state-sync response carries its routable store address; followers retry through the startup window, persist that authoritative config, stop superseded local store servers, and atomically repoint their API and worker store clients. This turns several bootstrap stores into one source of truth without installer-time inventory. An explicit shared `store_host` on every node overrides which machine election starts from.

Every complete canonical and staged artifact is self-describing through a
versioned `.skulk/installed-card.json` sidecar containing the full card and a
SHA-256 manifest. Startup resolves installed generations before registry
access, so air-gapped nodes keep serving complete local artifacts indefinitely.
Registry changes are update information: the active installed generation does
not switch until the replacement generation has transferred, verified, and
published atomically. In a cluster with a model store, that commit happens at
the store, which is the cluster's installed truth. Each node reads the store's
registry on every inventory pass, and whenever its API lists models, and
remembers the card of the generation the store holds per alias. That card is
the card every node places the alias with. A node's own staged copy of another
generation, left from before an update or fetched ahead of one, is a cache and
does not keep its card active. A node with no copy at all uses the store's card
too, not the registry's newest one. Without this, nodes disagree about one
model's card: the master compares the card in a placement with its own and
refuses the launch, and a node that must fetch asks the store for a card the
store does not hold. A newer signed card stays what it was, an update the store
has not taken yet. A custom card keeps its precedence. A store that cannot be
read leaves the last answer in place.

A node reads the store up to a minute late. A launch made in that minute after
an update can still name the card the store held before, and the store adopts
the card a request names for bytes it already holds. So the store refuses a
request that names another signed card while it holds the current one; the
launch succeeds once the node has read the store again.

Legacy association requires an existing complete artifact, not merely a trusted
card with a matching directory name. Every successful artifact-removal path
also unregisters that installed generation from process-local model truth; the
next catalog read rescans remaining sidecars before reporting installed state.

The store host runs a background reconciler that polls bounded per-node cache
inventories outside event-sourced State. Missing canonical artifacts are pulled
from healthy node caches with target-bound, expiring capability tokens and
range-capable per-file HTTP. Imports share the normal store publication lock,
verify the complete manifest in a temporary directory, and preserve both the
source cache and old canonical generation until commit. Signed registry
advisories ride as `v1/advisories.json`; they are operator warnings only and
never participate in download, placement, or runner enforcement.
The reconciler reports its first scheduled pass as scanning during the startup
convergence delay, so operator clients continue polling until inventory has
actually completed.
The store's internal import mutation accepts only direct loopback sockets and
rejects proxy-forwarding headers. Registry-verified peer records are compared
with the store host's independently TUF-verified immutable card and exact
artifact/companion identity before transfer. During upgrades, reconciliation
first adopts a complete sidecar beside an already-canonical legacy entry under
the publication lock, avoiding a copy of the store's own model back into
itself. Store download requests that omit an immutable card ID select the
current card for backward compatibility; explicit IDs continue to bind the
exact requested generation.

Store deletion shares that publication lock and first persists an alias
tombstone under the canonical store's `.skulk` metadata. A stale node cache is
still visible to operators but cannot be reconciled back into the store; owned
companions inherit the base alias suppression. Only a successful explicit
upstream download clears the tombstone.

Native model preservation uses `skulk-preservation plan/preserve/inspect/recover` (also
`skulk preservation`). It independently verifies owner-signed public bundles,
actual bytes, current runtime card semantics and retained registry proof against
the packaged root. Preserve selects installed records and all supported declared
companions, snapshots and verifies their bytes, and publishes a private signed
copy. The preservation reader retains additive descriptive properties and string
vocabularies without changing old card identities. Artifact/envelope and signed
file contracts remain strict, and runtime admission validates supported semantics.
Recovery creates a fresh home for the complete selected closure;
one final rename publishes normal store files, schema-3 installed evidence,
custom admission when required, and offline configuration together. It never
mutates a live store. Unsupported offline companion paths fail closed. Only a
single self-contained model with fresh publication and complete original SHA-256
binding retains registry verification. Multi-member closures and other valid captures need explicit custom
admission; repository-code permission is a separate decision. See
[Offline model recovery](model-preservation).
The package's `pyinstaller40` hook retains the public core's JSON resources and
version metadata in frozen builds; this resource closure is verified separately
from desktop signing and release qualification.

On the store host itself, staging hardlinks the store's files into the staging directory instead of copying them (store files are immutable once registered, and staged files are never mutated in place), so a model staged on the same filesystem as its canonical copy costs no extra disk; a filesystem that cannot link falls back to a real copy. When a model is missing from the store, the node asks the store host to fetch it from Hugging Face and then stages from the store, keeping the store the single source of truth. A node that cannot reach the store at all is handled differently: rather than starving with a working internet path, it downloads directly from Hugging Face (preserving any pinned source revision) and logs the topology problem loudly. That is the expected shape for a remote fabric member whose route to the home store does not exist; on a node that should reach the store, the same log line is the cue to fix the route. See [Model Store](model-store) for setup details.

A model card can bind its artifacts to an immutable Hugging Face commit through `source_revision`, and the repository plus pin are artifact identity rather than download hints. Metadata probes and byte downloads read from exactly that source, the store registry persists both values, and every staged copy records the revision in an on-disk marker; a staged or canonical directory carrying a different source identity is the wrong artifact and is replaced rather than reused, with the replacement landing only after the requested artifact has fully downloaded so a failed fetch never destroys the previous copy. Pinned models load from revision- and source-qualified canonical directories, so pinned bytes never occupy the mutable-`main` path and a changed upstream `main` can never silently substitute different weights for a qualified artifact.

Staged copies have a lifecycle: by default (`cleanup_on_deactivate: true`), a staged model becomes an eviction candidate when no live runner uses it (including as a companion repo: MTP sidecar, assistant, served draft, or split vision weights, which no instance names directly but which a live runner depends on just the same) and no instance placed on the node needs it (an RPC donor shard needs nothing, since a donor never reads the model). Candidates are kept newest-first by last use up to the `staging_keep_recent_gb` grace budget (default 40 GiB) and deleted beyond it; the in-use set is always kept and does not count against the budget. That recency pass runs at instance deactivation and node startup, where it reconciles copies orphaned by a crashed session. At startup no runner exists and the node id is new, so neither runners nor placements can say what was serving; instead the worker refreshes the last-use marker of every in-use model once a minute, and the startup pass keeps any copy used within the last 30 minutes whatever its size, so a restart, an update or the election winner's recreated worker does not re-copy the models it was serving. A separate safety trigger runs inside every store-backed staging transaction: after the store resolves the exact registered artifact set, Skulk counts only the additional manifest bytes (resumable data is credited and same-filesystem hardlinks add zero), protects every active base-plus-companion transaction and live runner, then evicts the least-recently-used idle copies until that allocation fits with 10 GiB of operating-system headroom. Capacity admission and transfer are serialized so concurrent launches cannot spend the same free bytes. Disk safety overrides the warm-cache grace budget and still applies when `cleanup_on_deactivate` is `false`; if all idle data is gone and capacity remains insufficient, the worker emits `DownloadFailed` before transfer. The store host's canonical path is never subject to either eviction path; instead, canonical Hugging Face downloads serialize exact selected-manifest admission with transfer and fail before writing when the authoritative volume cannot preserve the same reserve. Operators can cancel that canonical work through `DELETE /store/models/{id}/download`; cancellation preserves partial files so a later request can resume. Store-unreachable direct fallback uses the same mechanism against the actual model-cache filesystem, never the unrelated staging path. `GET /store/storage` reports artifacts across the staging cache, direct-download model root, and configured read-only roots so fallback downloads can reconcile when the store returns. Deleting a model from the store (`DELETE /store/models/{id}`) goes further than the lazy budget pass: it removes the canonical copy from the store host *and* broadcasts a cluster-wide eviction (the `EvictStagedModel` command → `StagedModelEvicted` event) so every node immediately drops its locally-staged copy, because a worker's staged shards are an independent cache the store-host delete would otherwise leave behind. `POST /store/purge-staging` clears staged copies without touching the store's canonical copy.

Companion repos follow a single download contract: `companion_download_specs()` (in `src/skulk/download/download_utils.py`) enumerates a card's companions (MTP sidecar, assistant model, split vision weights), each flagged required or best-effort, and every model resolution path (fresh download, already-staged fast path, store staging, direct-from-store) ensures companions through it before reporting the model ready. Required companions (vision weights, which the model cannot load without) fail the resolution loudly; best-effort companions (sidecar, assistant) log and continue, so a missing drafter degrades to plain decode instead of blocking the model.

### Custom model cards

User-added model cards live under `SKULK_CUSTOM_MODEL_CARDS_DIR` (default `SKULK_DATA_HOME/custom_model_cards`) as TOML files. On Linux that resolves to `~/.local/share/skulk/custom_model_cards`; on macOS/Windows to `~/.skulk/custom_model_cards`. They load after the registry and installed sources and therefore remain the final operator-owned override for the same `model_id`. Deleting one rebuilds the catalog: the signed or installed card for that `model_id` takes its place, or the model leaves the catalog when neither exists.

### Signed external model-card registry

Skulk's current supported catalog is the signed external registry.
`TufRegistryClient`
(`src/skulk/shared/models/registry.py`) starts from the public root embedded in
the Python package, verifies standard TUF metadata, and downloads the complete
`v1/catalog.json` target. Refresh is serialized across callers and runs at most
once per 60 seconds. A successful refresh also writes a hash-bound
last-known-good copy; when the registry is unreachable, that copy is accepted
for at most 30 days. Complete installed-card sidecars load before any registry
work and remain active indefinitely while their manifests verify, so that age
limit never expires an installed artifact. Skulk ships no model cards; when a
model is downloaded, so is its card. The catalog is the signed registry cards,
the installed cards, and the custom cards. `SKULK_OFFLINE=true` (equivalently
`skulk --offline`) suppresses registry network refreshes entirely, leaving
complete installed generations and custom cards as the catalog. Whenever the
registry cannot be read, the last verified catalog is also read without its
age limit, but only to associate installed artifacts
that predate their card records with the signed card they were downloaded
with. The cached catalog is never listed or placed from; an artifact it
matches gains its own installed-card record and from then on is listed and
served like any installed model. Custom cards still load last and override
every other source. A node that has never reached the registry and has no
installed or custom card has an empty catalog and logs a warning naming the
remedies: connect once, copy a model directory together with its
`.skulk/installed-card.json`, or add a custom card. Curated cards are maintained
in the `foxlight-model-registry` repository's `seed/cards/`, never in Skulk.

A registry card separates its selectable `model_id` alias from
`source_repository`. The alias is the fabric/store identity; metadata and byte
requests use the source repository. This allows one exact card per quant or
selected file even when several artifacts share a Hugging Face repository.
Signed aliases are restricted to path-safe repository identifiers, and signed
payloads are always forced to non-custom cards so they cannot survive catalog
replacement or revocation using operator-owned override semantics.
The external registry publishes provenance-stamped cards that pass deterministic
structural validation. Runtime qualification remains separate evidence for an
exact artifact, engine build, hardware class, and capability; it governs
verification and recommendation policy rather than global catalog existence.
Catalog provenance (`foxlight`, `agent`, or `community`) is signed metadata and
does not participate in the content-derived `registry_card_id`.

Repository-code authorization follows the card's entry path, not provenance or
vision capability. Every immutable card in a TUF-verified signed publication is
authorized for the exact revision and files it selects; provenance remains
evidence metadata. An explicit operator add authorizes the resulting custom
card, and ordinary Hugging Face additions resolve mutable `main` to a full
commit before metadata compilation. The MLX vision processor path may enable
repository code internally, but vision capability alone no longer creates a
separate permission prompt.
When a card names any separately hosted companion—vision weights or processor,
an MTP sidecar, an assistant model, a served-engine/vLLM draft, or a video
card's guide preprocessor weights—its signed
content must also name that repository's full immutable revision. Every download
and loader receives the corresponding pin; a companion in the base artifact
repository inherits `source_revision`. The card therefore authorizes immutable
processor code, not whatever its repository serves later, and qualification
continues to identify exact companion bytes. Immediately before load, a runner
rechecks that a signed card's installed sidecar, repository, revision marker,
selected file, and manifest all identify that card. A deterministic identity
failure reports `RunnerFailed` and tears down the instance without retrying the
unchanged generation. A worker requesting a canonical-store download forwards
the immutable card ID; the store host verifies it against its own signed catalog
before fetching bytes. Installed-card sidecars, revision markers, selected
files, manifests, and bundle identities remain independent integrity checks and
are never weakened by execution authorization.

Model discovery feeds this card system. `GET /models/search` searches Hugging Face repositories, and `POST /models/add` resolves the repository to an immutable commit and builds a custom card from its metadata, detecting GGUF repositories (which `mlx-lm` cannot load) and giving them a llama.cpp card instead of the MLX default. The ordinary add waits for command-correlated catalog convergence before acknowledging success. `POST /models/add-card` is the narrower exact-card operator boundary: it accepts an already compiled immutable card, retains its bundle and artifact pins, strips registry identity and provenance, and persists it as operator-authorized custom truth. Registry qualification uses that path before publication, then exercises the normal store, placement, runner, and cleanup lifecycle without manufacturing a private signing channel. Hugging Face's search indexes repository metadata, not file manifests, so a pasted GGUF filename can come back empty even when the file exists somewhere on the Hub. Filename-shaped queries therefore get a bounded fallback: Skulk progressively broadens the model-name prefix, inspects a capped set of candidate repositories' file manifests, keeps only repositories containing the exact basename, and returns the matched repo-relative path alongside each result. Adding such a result pins that exact quant file on the generated card instead of applying the default quant preference, and the pin is honored end to end: the store download request names the pinned file, a staged directory that lacks the pinned quant (or its complete shard group) is not treated as a cache hit, and the store recovers a missing selected file before staging.

Headless registry automation authenticates that temporary exact-card lifecycle
with one high-entropy `SKULK_EXACT_CARD_QUALIFICATION_TOKEN` shared with Scout.
Constant-time validation grants that token only the exact-card install and
its server-marked `qualification_only` custom-card cleanup operation, not
general cluster authority. Only service-authenticated installs receive that
marker. The service path rejects a collision with any pre-existing
non-qualification card and requires a full immutable source revision. Service
cleanup carries the complete expected temporary card to the elected master,
whose serialized command processor requires exact equality and advances a local ordered card view
before emitting the replicated event; API-node cache timing cannot authorize a
stale overwrite or let an older job delete a replacement under the same alias.
Indexed event echoes do not rewrite that view,
because an older echo may return after a newer command decision; a promoted
master lazily seeds its fresh view from the converged local catalog.
The add endpoint waits for that exact command ID's indexed event to persist and
update its local catalog before returning success, so a pre-existing identical
card cannot acknowledge a retry and callers cannot race a download or placement
against an uncommitted card.
Signed-registry refreshes are reconciled into the master's ownership view even
though they do not use the command/event stream. Cleanup waits for its own
command acknowledgement; downloaded qualification artifacts remain durable and
self-describing, but their `qualification_only` sidecars are not projected into
the catalog after the lifecycle-owned custom card file is removed.

## API adapters

Skulk exposes inference through several wire-format families. The adapters all converge on the same internal `Task`:

```text
OpenAI Chat Completions  → adapter → internal text generation Task
OpenAI Responses         → adapter → internal text generation Task
Anthropic Messages       → adapter → internal text generation Task
Ollama (chat / generate) → adapter → internal text generation Task
Skulk-native             → adapter → internal text / image / embedding Task
```

This is why one placed model can be accessed through several compatibility formats simultaneously: the underlying execution path doesn't care which adapter normalized the input.

The adapters live in `src/skulk/api/adapters/`. Each one handles request normalization (incoming) and chunk serialization (outgoing) for its wire format. The internal Task and Chunk types are the integration boundary.

## Extensions (plugins)

`extensions/proposal_review.py` defines provider-owned opaque references and bounded
plain-text proposal reviews. The optional node facet and two read-scoped plugin
HTTP routes retain canonical input, signing material and execution journals in the
provider. Pagination is advisory; review requires exact installed ID and digest
matching. This read path has no approval or execution method.

Managed owners can supply steward tools through fixed local control operations.
`extensions/managed_host.py` connects the separately supervised owner to live
steward policy, owned descriptor observations and exact-target ordinary Fabric
calls over a protected local socket. Connection loss invalidates pending callbacks;
reconnection never replays them. This channel supplies no approval authority.
Inert proposal preparation has a twenty-second steward deadline; reads retain five.

`api/operator_auth.authenticate_capability_owner` derives a process-local
`extensions/caller_identity.AuthenticatedOwner` from the actual direct dashboard
request. The identity names this node's owner realm, rather than an individual
human or a provider account. Socket, origin, verified Tailscale membership and
ASGI relay admission decide the result; request headers and payloads cannot
choose its caller or issuing node. Paired and relay credentials never fall back
to that owner identity. The value is neither an execution grant nor a bearer
credential: native dispatch still requires its separate current-policy and exact
destination admission. It is not placed in replicated State or discovery.

Separately supervised plugin owners connect through `extensions/managed.py`, a
generic owner-only Unix-socket adapter. Local protected registrations identify
the installation and service-state root; the API process imports no plugin SDK.
The adapter exposes ordinary node configuration and recently observed unary
contracts. `DynamicCapabilityProvider` lets the loader refresh discovery and
dispatch from cached snapshots without restarting inference. Static capability
IDs retain priority, conflicting dynamic claims are hidden, and owner failure
withdraws readiness. A loader-owned observer reconciles dynamic telemetry tags;
Skulk shutdown stops observation without stopping independent cleanup services.

Generic runtime verification and offline staging live beside the adapter in
`runtime_artifacts.py`, `runtime_files.py` and `runtime_install.py`. They authenticate
complete signed artifacts without loading a provider SDK, measure the exact core
build and install dependencies into a separate environment. A protected local
journal retains operation IDs, monotonic trust and interrupted generations.
Cancellation of a waiting interface does not abandon owned installation work;
only the fsynced completion marker publishes a staged generation. Staging never
switches the active owner or changes cleanup state.
Runtime envelope versions are interpreted with their signed release version.
The application-root pair `(3, 1)` keeps legacy manifests, plain canonical
signature bytes and its original digest. Native pairs `(3, 2)`, `(4, 2)` and
`(5, 3)` retain their domain-separated signatures and exact profile cohorts.
The host chooses one signing scheme from the declared pair before verifying;
it never retries a failed signature under another scheme. Strict record readers
refuse mixed application-root/native claims. Selection, retained-state identity,
management summaries and installation use the same distinction.

Native runtime envelope 3 carries release envelope 2 and exact canonical
protocol-five manifest bytes. `native_contracts.py` delegates their admission to
the qualified public compiled kernel; Core does not emulate its author/schema
rules. Native signatures and generation identities use the `skulk.runtime/3\0`
domain. The complete public source/profile identity and artifact-family wheel
hash/length are pinned. Staging retains `native-manifest.json` and checks the
fresh installed reader's full manifest identity and all four fingerprints before
completion. Legacy runtime envelope 2 retains its original signing bytes.
Runtime envelope 4 independently selects `control_profile: "skulk.calls/1"`,
public kernel 0.6.0rc1, and all six portable/managed/handshake/transport/composition/
calls fingerprints. Its signature and generation digest use `skulk.runtime/4\0`.
The installed reader also round-trips the compiled call codec. The bounded
migration window accepts envelopes 2, 3, 4 and 5; old envelopes retain their exact
0.4 binary closure and signing bytes. A compatible host reader cannot replace
an issued generation's pinned binary. Ordinary selection refuses changes between
legacy, native transport and native calls interpretations, even when state/schema
labels match. Such changes require explicit qualified state migration. Call-format
startup alone does not advertise native invocation or delegation capacity.
The PyInstaller native hook includes all seven cohort receipts and the selected
reader metadata/licenses, refusing a missing receipt during the build.

Runtime envelope 5 and release envelope 3 independently select the published
0.7.0rc3, 0.7.0rc4, 0.7.0rc5, 0.7.0rc7 or stable 0.7.0 inference cohort: portable2/managed2/handshake2/transport2/composition3/
calls2. Their signature/digest domains are `skulk.runtime/5\0` and
`skulk.release/3\0`. Staging validates the installed binary's thirteen baseline profiles plus
`skulk.discovery/1` for native7 and stable0.7.0, exact manifest identity and calls2 framing. Native inference
registration retains full descriptor identities; it does not imply readiness.
Old issued runtime closures and signing bytes remain unchanged. Selection also
fences transitions into this interpretation, regardless of equal state labels.
The frozen reader carries all seven cohort receipts, retaining all five published inference closures.

`inference_callers.py` owns original client authentication and credential custody;
`inference_enrollment.py` verifies exact signed, persisted destinations without
requiring readiness. `/v1/inference-access` supplies direct-owner revision-fenced
client/policy management. Credentials alone grant no effects, and provider login
never grants host permission. `native_inference_calls.py` and
the matching SDK 1 owner support delegated streaming over the protected role
channel. Exact-target resolution is read-only and requires the active parent's
authority. Core independently admits each child, intersects nullable parent,
request, caller and signed destination ceilings, and relays original binary
packets under the admitted scope ID. Terminal delivery still waits for target
end, control completion and cleanup; revocation cancels the owned call tree.
The private reverse operations require a matching owner/Core candidate and
preserve the issued native profile and signature bytes.

`native_inference_calls.py` and
`native_inference_hosts.py` serve `/v1/native-inference`: exact unary read/inference
calls and delegated calls over the existing role-authenticated owner channel.
`api/native_inference_service.py` shares a single broker across API adapters,
serializes protected host-generation replacement and drains before shutdown.
The owning API task retires an injected broker after all local/relay listeners
stop; an individual listener lifespan cannot close the shared broker. Standalone
routers retain ownership of their own service.
Trusted adapters can pin an observed full listing; fresh discovery must match
the runtime, child incarnation, native declaration and resource policy before
current caller admission. A selection is never a permission grant.
The explicit rc4 cohort also uses `native_inference_streams.py` for all three
stream modes. Its bearer WebSocket adapter carries exact protocol-six binary
packets; terminal delivery requires native end, control completion and call-tree
cleanup. `api/server_config.py` shares the production 2 MiB WebSocket
transport bound with installed qualification. Portable/2 JSON control values
remain bounded to 64 KiB; larger content uses per-frame-bounded input media. Per-call byte leases, independent directions and current write guards
keep cancellation scoped to its root. Signed connect/partial-I/O/write/cleanup
resource bounds do not become generation deadlines. Owner root retirement
requires actual cleanup acknowledgment or capture/reap of an uncertain process.
The owner independently checks current original-caller/effect/domain/runtime/mode
permission under the shared policy lock at the physical write; bounded authority
observation cancels active withdrawn work. Permission snapshots do not depend on
unrelated readiness. Native nullable caller, request and owner ceilings intersect
without a hidden generation deadline. Cancellation/uncertainty never permits
host replay. Governed effects and remote Fabric execution are not admitted by this adapter. Core holds no provider account/session or router
policy, and restoring capability state cannot restore Core client credentials.

Application-root envelopes 2 and 3 are accepted alongside native formats. Version two retains its original signed
wire shape. Version three signs one to eight canonical `application_roots`
distribution names so a capability can carry its own libraries in the isolated
wheelhouse. The generic verifier checks that every root exists and that the
dependency graph starting from those roots and launcher-provider wheels covers
the exact signed inventory. Missing, incompatible, external-URL, extra-dependent
or unreachable packages are refused before installation. No plugin or SDK is
imported to inspect the graph, and no package resolver runs on the host.
`runtime_integrity.py` seals installed files, permissions and interpreter identity.
Cached verification refuses a missing or changed seal before private Python can
execute startup code; runtime commands disable bytecode writes. The interpreter
is the one member that may change under a sealed generation: when an application
update or move leaves the sealed base behind, `adopt_current_interpreter`
re-points the interpreter links and `pyvenv.cfg` at the running interpreter of
the same Python minor version and reseals, but only after every other member
matches the seal exactly.
`runtime_selection.py` adds revision-fenced stopped-owner activation and rollback.
It revalidates the staged runtime under installer ownership, acquires the existing
supervisor lock, journals intent and atomically publishes one desired selection.
Explicit recovery completes only that local transition. Disable retains all
logical state and cleanup material, including when release trust is invalid.
A fenced explicit disable can supersede a stalled local activation/selection;
its journal links the retained old intent and can recover withdrawal without
executing the old release. Unpublished old transitions become `superseded`,
while already published transitions retain completion. Live operations are not
interrupted by a competing request.
The highest selected sequence survives rollback; incompatible state/configuration
changes require migration. Selection is separate from observed service health.
`runtime_service.py` is the separate nonroot launcher for that selected generation.
It recovers pending local selection, verifies current trust/core/artifacts and the
installed seal before starting the owner, either the archive's fixed `__owner__`
entrypoint or the `owner` launcher a signed wheel declares under
`skulk.capability_runtime`, and repeats
verification during its lifetime. A protected status record distinguishes selected
and observed active versions; process existence does not imply capability readiness.
Owner output is counted and discarded. Shutdown closes an inherited lifetime pipe,
reaps the owner within a bounded grace period and checks the supervisor fence before
reporting stopped. Surviving children must retain that fence. The launcher never
owns independent cleanup services or restarts a failed owner within its lifetime.
The controller above it supervises: an owner that exits unexpectedly is started
again as a new launcher lifetime after growing waits (5 s to 300 s, then every
300 s while failures continue; a ten-minute lifetime starts the waits over; a
launcher that raises after its teardown counts as a failed lifetime), a stop
during a wait starts nothing, and no lifetime replays work. Every tree walk in this subsystem (the
installation scan, the core build fingerprint, the core runtime copy, the
bootstrap's pre-start check and the installed seal) ignores the regular files
a desktop file browser leaves behind (`.DS_Store`, AppleDouble `._` files),
so browsing the service root cannot stop the manager.
`runtime_controller.py` adds durable stop/select/start operations. The explicit
`select` action verifies and retains a generation with its owner stopped for local
setup or migration before identity initialization. Starting it requires a separate
revision-fenced `activate`; interrupted stopped selection revalidates artifacts
and trust, unlike retained-state disable. Target preview
checks the current revision, signed artifacts, permissions and migration compatibility
before interrupting a healthy owner. A release that rewords a setting, changes a
default or adds an optional setting keeps an installation's settings without
migration when its owner speaks plugin protocol 3 or later, because such an owner
validates the stored settings against the new schema and rebinds them before its
child starts; an earlier owner binds settings to the exact schema, so its releases
still need an identical one. Accepted intent survives client disconnect;
restart reconciles the exact local selection across its atomic publication boundary.
`runtime_manager.py` exposes a fixed protected Unix socket shared by terminal and
HTTP management integration. It registers up to sixteen installations,
provisions their existing transport binding, supervises controllers and keeps broken
installations visible. It accepts no executable/path overrides or paid approvals.
`service_snapshot.py` prepares a separate copy of the existing qualified Skulk
runtime for the manager. It copies exact dependency files, the effective Skulk
source and native bindings, and declarative resources without resolving versions
or changing the source environment. Editable checkout redirection and old venv
startup shims are omitted; unknown path hooks or external links are refused.
Source identity and dependency inventory must remain unchanged throughout copying.
Declarative resources are packaged under `skulk/resources` in both wheels and
source distributions. Resource discovery first uses the imported package, then
retains the older source/service-copy and frozen desktop layouts. The repository's
root `resources` path is a compatibility symlink to the package directory.
`service_bootstrap.py` uses only the standard library with Python site initialization
disabled to verify the selected complete file seal before starting the fixed manager.
How it starts the manager depends on the platform. On macOS and Linux the
bootstrap replaces itself with the manager, so the process the OS service started
is the manager. Windows cannot replace a running process, so there the bootstrap
stays: it joins a Job Object that ends its processes when the bootstrap's own
handle closes, starts the manager as a child with the same fixed environment,
and waits. The manager runs in its own process group, so a request to stop
reaches it in one way whoever asks: Ctrl-C or Ctrl-Break at the bootstrap's
console, or local setup creating `service-stop` in the service root, makes the
bootstrap send Ctrl-Break to the manager's group. The manager shuts down in
order, after which the bootstrap exits with the manager's exit code. Started by
Task Scheduler the bootstrap has no console, so the manager gets one without a
window and the bootstrap attaches to it to send the request. For as long as it
runs, the bootstrap holds `bootstrap.lock`, which is how local setup knows a
Windows service is still there. If the bootstrap is ended outright,
the manager and everything the manager started end with it, so nothing is left
serving that the OS service does not know about.
The seal follows the platform too. A Windows environment contains no link to its
base interpreter, so the Windows check refuses every reparse point, requires each
file and folder to belong to the account and to grant access to nobody but the
account and SYSTEM, requires `home` in `pyvenv.cfg` to be the base interpreter's
folder, and records the base's library beside its program. Staging there builds
the environment in a child run on the base interpreter's real path, and refuses
in advance a copy whose deepest file would not fit below the service root on a
machine without long paths, saying how many characters too long it is.
Staging a copy starts by measuring the host, and a Windows host has a name for
that: `windows-x86_64` or `windows-aarch64`, taken from what the Python
interpreter was built for, because the usual question is answered from the
environment on Windows and the plugin manager runs with a fixed one. The name
describes the machine. It
is what lets a Windows node keep its own plugin service, and it admits nothing
else: a release says for itself which systems it may be installed on, the
release schema names macOS and Linux only, and so every install on Windows is
still refused. Only x86_64 has been run.
Core-runtime activation requires a stopped manager and leaves plugin state intact.
A manager knows which service copy it runs from. It works that out once, when it
starts, from where its own interpreter's environment lies and from that
generation's own manifest, and never from the selection, and its inventory reply
carries the answer (`runtime`: the generation and the SHA-256 of its manifest)
when it was started from a copy. Local setup counts the service as ready only
when the manager that answers names exactly the copy setup expects. That matters
after a refresh: the old manager goes on answering for a moment with its
successor already selected, and the successor may be a while in coming (ten
seconds on macOS and Linux, up to a minute on Windows). An answer from the old
manager, from a manager that names another copy, or from one that names none
leaves setup waiting within its usual bound, with the registration untouched.
Running setup again while such a manager still answers waits again; it does not
register the service a second time.
Explicit local setup with a changed source can supersede an interrupted operation;
its journal and logical profile remain retained while a new copy is staged before
stopping any existing manager. Linux registration emits a literal working directory
and recognizes the exact earlier quoted form only to repair that generated unit.
`managed_attachment.py` shares one local profile fence across an API's adapters
and reports the live process's measured core build. `runtime_attachment.py` journals
transport renewal after stopping affected owners; recovery finishes only exact
recorded local metadata before owner startup. Durable plugin identities and cleanup
records remain independent of Skulk's changing transport ID. Profiles and builds
must match, and foreign installation bindings are never silently adopted.
The attachment also tells plugins where they may serve beyond loopback. The bridge
reads the node's Tailscale address in the background, at most once a minute, and
keeps it once seen, so an attachment never waits on Tailscale and a failed read
never withdraws the address. It sends the address when it has one; without one the
manager keeps the address its installations already have. A new address stops the
owners, is written as an owner-only `serve.json` into each installation and then
into the manager's root, and the owners start again; the root record is written
last, so the next attachment finishes an interrupted write. Before any owner
starts, the manager brings its installation's `serve.json` to the recorded
address, which covers new registrations and repairs an interrupted one.
`serve.json` is separate from
`owner.json` and `host.json` because owners parse `owner.json` strictly and an
older owner or manager must keep starting; owners that speak plugin protocol 3
hand the address to their children as `Startup.serve_host`.
`service_setup.py` now owns the resumable local setup command. It stages a verified
runtime as the owner, generates the profile connection, and registers the manager in
one of two scopes. The default is a per-user service (a launchd agent in the owner's
`gui/<uid>` domain, or a systemd user unit) with the node's own lifetime, registered
by the owner through `service_registration.register_user` with no elevation; the node
runs this itself through `service_autosetup.ServiceSetupRunner` behind
`GET /v1/plugins/managed/service` and `POST /v1/plugins/managed/service/setup`, which
the dashboard's Plugins page calls on first use. The same status route covers the
minutes after a Skulk update: `ManagedServices` reports, from memory alone, whether
it is still bringing the manager to the new build (copying a matching runtime,
restarting the manager on it), and the route answers `setting_up` with
`purpose: "update"` until the manager attaches on that build, or `failed` with the
cause and next step, so the page shows an update in progress rather than an
unavailable inventory. `skulk-plugin-service setup --system`
instead registers a system LaunchDaemon or systemd service, for hosts that run
unattended, through the standalone standard-library-only `service_registration.py`
helper; only that helper runs elevated, and the manager still runs as the existing
nonroot account. Setup keeps whichever scope a configuration is already connected to. On Windows the
service is a Task Scheduler task that the account registers for itself with no elevation: Windows has no
service manager for an ordinary account. Its name ends in the account's SID, because task names are shared by
the whole machine. The task runs as that account, in its signed-in session and with its
ordinary rights, so the service runs only while the account is signed in, and a service for the whole machine
is not offered. Task Scheduler restarts a task only after a failure, and the manager also ends cleanly when it
wants to be started again, so the task is started every minute; a restart there takes
up to a minute where launchd and systemd take ten seconds. While the service runs, each of those starts finds
it there and ends at once, so Task Scheduler shows the task as running. To stop the service, setup switches the task off,
asks the bootstrap to stop through a file in the service root and waits up to 180 seconds before it ends the
task. That file stays until the service is installed again, and while it is there a start ends at once.
A Windows node that was never set up reads `absent`, like any other, and the Plugins page starts local setup
there. A host on a system Skulk has no name for refuses by name, before setup reads or writes anything, and the
status route answers `unsupported` with that sentence whether or not the node was ever set up, so the Plugins
page starts no setup there. Retained setup phase is
separate from current runtime integrity and manager availability. HTTP lifecycle and dynamic installation registration use this manager; setup progress, runtime integrity and live management availability remain separate observations.

`terminal_install.py` composes the manager's existing operations for the interactive
`skulk-plugin-service install-plugin` command. It generates installation/operation
identities, reads external source/trust settings and a hidden feed credential, and
separates trust, download and owner-execution consent. Resume observes existing
operations; interrupted downloads require explicit recovery. It never changes node
configuration or approves spending, and introduces no HTTP or privileged operation.

A host can also read a signed capability catalog for discovery. It reads one source at a time: the built-in capability store, or a private catalog. The built-in store needs no configuration. Skulk ships the store's TUF root as package data beside `extensions/capability_store.py` (so the plugin manager's staged copy of Skulk carries it), and the store's TUF repository signs one target, the publisher trust the store vouches for: publishers and their Ed25519 release keys, revocations, a revision and an expiry. A host with no source and no discovery trust uses the store: its first catalog read verifies that target from the embedded root, replaying any root rotation it has already verified, and records the trust in the same catalog state document an owner's configuration uses, so every trust floor and catalog revision floor applies unchanged. Each later read while the store is the source refreshes the TUF metadata first and applies a newer trust revision, never an older one, exactly as the store published it (TUF and the client's revision floor already keep that document from moving backward, so no held revocation is merged in, and none carries across a switch between the store and a private catalog in either direction); a hash-bound copy of the last verified trust is kept under the manager root and serves when the store cannot be reached or the node runs offline (the node passes its offline mode with each request, because the manager runs with a fixed environment), until that trust's own expiry. A tampered target, an expired trust, an older revision or a different document at the held revision is refused and the held trust stays. TUF anchors and renews trust only: the catalog and every release keep their own publisher signatures, floors and expiry. Skulk ships the store's root (version 1, two offline hardware root keys); a build without it has no built-in store and behaves as before. Alternatively the owner configures a private catalog address with its own discovery trust (a publisher-trust record separate from any installation's) and an optional write-only credential, which replaces the store as the source (the store's own address is reserved, and the owner can switch back to the store at any time). Each catalog address keeps its own discovery trust history, as it keeps its own catalog revision history: switching sources never lowers another address's trust floor, a private trust is compared only with that address's earlier trust, and returning to a private catalog still refuses a trust older than the one accepted there and keeps the revocations that catalog's trust held, which never move to the store or another address. The dashboard asks the host to number a new private trust one above that address's floor, so re-adding a catalog is never refused as a rollback; the manager fetches the document with the same no-redirect, identity-encoding policy as a release feed, verifies its signature and windows, and returns a review of the listed releases (what each can do and spend, and whether it matches this host) without any address or credential. The catalog is discovery and consent only: reading it selects, stages and installs nothing. Installing from a listing binds an installation's release source to the listed feed under the discovery trust (the listing must be the one the host last accepted, must fit the host, and the catalog credential is presented only to a feed at the catalog's own origin), then requires the record served there to be the record listed. A listing bound from the built-in store marks the installation as following the store, in its durable source record (`follows_store` in `release-source.json`, with the store trust revision it last took; a marker file from an earlier build is carried into the record when the record is read). The record and the trust change as one journaled step, completed on the next read if interrupted and always before the installation's owner starts, with release operations and the owner's start refused while a journal cannot be completed, so a change of trust authority is never half applied; a follower never takes a store trust older than the one it recorded, so a catalog read racing a renewal cannot roll it back. Its trust becomes the store's as published, rebased onto the installation's own trust revision history (the installer's trust floor requires that revision to rise), and the node's hourly `refresh_store_trust` request, and every store catalog read, bring it up to the store's current verified trust without changing its source revision. Every such renewal also moves the built-in catalog's discovery trust when the catalog reads the store, and an install from a listing reviewed earlier is checked against the newest verified store trust. Followers share one deadline for their installation fences; busy ones, and a renewal that finds no verified store trust for its followers, make the node retry within five minutes, including busy followers any catalog read reports (the manager flags them in its inventory, so a terminal read counts too), and a renewal already in flight when such a notice arrives keeps that five-minute retry. The running owner re-verifies its generation every 30 seconds against that file, so a renewal keeps it running past the earlier expiry and a store revocation stops it; offline, the held trust serves until it expires. An installation bound from a private catalog, or whose owner configures its source directly, stops following and keeps today's behavior; staging and activation remain their own consents on the ordinary path, where the release record itself is verified against installation trust, and an existing installation keeps its bundle and never goes back through a listing.

Extension startup and serving share one event loop. The API starts hooks only
once its runtime begins and invokes optional asynchronous shutdown hooks before
closing its lifetime, with discovery withdrawn and a shared thirty-second cleanup
budget. Optional cached `CapabilityReadiness` checks filter discovery and new
unary/stream admission; readiness failure cannot leave an executable stale
descriptor. Management-only API nodes publish extension tags and withdrawals on
the normal telemetry cadence without advertising inference backends.


Skulk can load separately installed Python packages as extensions and call
them at well-defined points in the serving path. Extensions are how
deployment-specific behavior (an audit logger, a request policy filter, a
prompt annotator) rides the fabric without forking Skulk: the package is
installed into the same environment as Skulk on each node, and Skulk
discovers it at startup through the `skulk.extensions` entry-point group.
The developer guide, with a complete worked example, is at
[Extensions (Plugins)](extensions.md).


`extensions/managed_services.py` observes the protected connection generated by
local service setup. It discovers newly registered installations without an API
restart, shares the API attachment fence, and merges their ordinary configuration
and cached capability facets with existing extensions. Static extension names
retain priority. Missing or stale manager observations withdraw capability
admission even if a child later reports healthy. An explicitly disabled owner
withdraws its cached capability reservations so a replacement can become visible
without an API restart; unknown manager or selection state retains conflict
protection. Cached
nodes remain available for management. API shutdown releases observers;
the OS retains ownership of runtime and independent cleanup supervision.
`api/managed_plugins.py` exposes explicit plugin-scoped inventory, registration,
selection and durable lifecycle operations under `/v1/plugins/managed`. The
Plugins page restores server-retained operation references after reconnect and
never automatically repeats a mutation whose response was lost.


`extensions/runtime_download.py` owns durable signed-release download/staging for
one owner-configured HTTPS source per installation. Source/trust updates require
direct owner authority; remote plugin grants cannot replace publisher keys or
credential destinations. Feed credentials are write-only protected references.
Metadata verification precedes artifact transfer; exact signed sizes/hashes,
redirect refusal and bounded transfers precede offline installation. Manager-owned
install operations survive browser disconnects and retain interrupted work without
automatic replay. `/v1/plugins/managed` adds source readiness/configuration,
release inspection and install/status routes. The dashboard separates release
review, staging and explicit permission acceptance/activation; `skulk-plugin-service
manage` uses the same operations through the generated local connection.

The dashboard generates installation identities and provides an owner source form
with explicit publisher-key confirmation. Credential-only rotation retains source
and trust, and trust renewal preserves earlier revocations. Credential values
bypass Redux and browser persistence. Explicit installation recovery keeps the
original digest and operation ID while retaining separate attempt evidence;
selected, pending and sealed generations cannot be repaired in place.


The optional `NodeCredentialProvider` facet (`extensions/credentials.py`) exposes
separate write-only replacement/retirement and reference readiness for each
installed node. The generic API and managed-owner adapter carry bounded values
only on authenticated requests and protected IPC. Providers own durable operation
IDs, credential revision/declaration fences and cleanup history. The dashboard
keeps values out of Redux/browser persistence and reads metadata after uncertain
writes. Ordinary settings and replicated State never carry credential values.

Plugins may also implement the optional `NodeConfigurationProvider` facet.
It lists stable installed node identities and exposes their ordinary-settings
schemas, values, validation and revision-fenced changes through `/v1/plugins`.
Management availability is separate from capability readiness, so a disabled
child can still be configured. The dashboard renders plugin-declared fields;
provider-specific settings and validation remain in the plugin. Configuration
stays out of replicated cluster State. Explicit paired-operator plugin scopes
are checked before broad operation permissions; grant changes require direct
owner administration. See [Plugin Node Configuration](api-guide.md#plugin-node-configuration).

The contract is deliberately small (`src/skulk/extensions/`):

- An extension exposes a zero-argument factory in the entry-point group. The
  returned object names itself, declares the Skulk versions it supports as a
  PEP 440 specifier, and can provide **chat middleware**.
- Chat middleware gets two hooks. `transform_chat_request` runs on the API
  node after the OpenAI adapter and before the request is dispatched to the
  cluster; it can return modified task params (for example, an augmented
  system region). `observe_chat_response` receives an immutable summary of
  the completed generation (final text, thinking text, finish reason) in a
  background task after the response ends.
- Both hooks also run on the steward's turns. The steward answers through its
  own investigation harness rather than the ordinary dispatch path, so the
  turn is presented to middleware in the same canonical shape: the steward's
  system prompt as `instructions` and the operator conversation as `input`.
  Those two are also the only channels read back, because the rest of the
  turn (model, sampling, tool surface) belongs to the steward. A transform
  that leaves the turn without a trailing user message is discarded, since a
  steward turn exists to answer an operator question. The response observer
  fires once for the turn: the investigation's individual tool steps and the
  liveness canary pass `extension_tap=False` to the shared tapped stream, so
  observers see conversations rather than the steward's internal machinery.
- Each hook invocation receives an `ExtensionContext` carrying the node
  identity, the running Skulk version, programmatic access to the cluster's
  embedding serving (the in-process equivalent of `POST /v1/embeddings`), and
  the telemetry-plane and capability surfaces described in the subsections
  below.

The trusted steward extension facet reads the current intelligent-fabric mode and global
`SKULK_FABRIC_CAPABILITIES_DISABLE` kill switch through `ExtensionContext.steward_actions_allowed`. Proposal
collection and dispatch recheck it; private approved-action adapters must also
recheck it on every dispatch or retry. The callback supplies no approval evidence
or signing authority, and omitted callbacks fail closed.


### Managed capability streaming

Separately supervised capabilities use the same Fabric I/O modes as in-process
extensions: unary, server streaming, client streaming and bidirectional. Cached
dynamic descriptors select the correct executable handler and retain static
namespace priority, readiness and conflicting-owner fences. Streaming requires
the protocol-4 managed reader and compatible owner/child SDK.

The API adapter opens one protected owner connection per call, pinned to the
installed node, exact descriptor and one remaining deadline. The owner admits
one active call per child and authenticates a separate child media connection;
health stays on the primary channel. JSON headers are capped at 64 KiB, raw
inline attachments at 1 MiB, and eight-frame ingress queues apply backpressure.
Input completion is a half-close. A public output terminal is withheld until
child cleanup, owner acknowledgment and clean connection closure complete.

Cancellation, crashes, deadlines and invalid frames invalidate that child
instance's channels and trigger its owner's ordinary process-group supervision.
Fresh local correlation IDs fence retried public IDs; sibling children remain
independent. The bridge introduces no replicated State, event-log media,
automatic replay, arbitrary file access or owner SDK import. See
[Managed streaming transport](extensions.md#managed-streaming-transport) for the
normative limits and protocol rollout order.

### Managed setup, authority and lifecycle

Managed capability nodes may expose the optional `NodePreflightProvider` facet.
The generic `/v1/plugins/{plugin_id}/nodes/{node_id}/preflight` read returns
bounded prerequisite results and observed revision metadata independently of
child readiness. Skulk owns authorization and response bounds; the plugin owns
provider-specific checks and fresh enable/restart enforcement. Dashboard setup
checks do not grant acquisition or spending authority.


Public setup files use the optional `NodeSetupProvider` facet in
`extensions/setup.py` and the read-scoped
`/v1/plugins/{plugin_id}/nodes/{node_id}/setup` route. The management provider owns
initial identity generation; the read returns only bounded public text artifacts
and observed revisions. Disabled children retain this facet. The dashboard uses
explicit downloads without changing credentials or granting lifecycle/spending
authority. Private values remain in the write-only credential path.


`extensions/local_setup.py` implements the explicit local
`skulk-plugin-service setup-plugin` path. It discovers one installed plugin by ID
through the protected service connection, validates retained authority and the full
selected runtime, and replaces the terminal process with the setup launcher:
the signed archive's fixed optional `__setup__` entrypoint, or the `setup` entry a
signed wheel declares under `skulk.capability_runtime`. Its installer lock survives exec until setup
exits. This is provider-neutral local dispatch; private prompts, credentials and
any local registration policy stay in the plugin. Remote HTTP management never
executes this entrypoint or accepts a module/executable path.



`extensions/proposal_actions.py` adds the distinct `NodeProposalActionsProvider`
facet: exact reviewed reference/revision approval, durable status, and explicit
interrupted-approval recovery. Both action routes require `plugins:approve` on
direct and relay paths; observations require `plugins:read`. Authenticated actors
come from the API, never request bodies. The Plugins dashboard renders safe terms
and retains only operation IDs across reconnect; it never replays submissions.
Provider policy, signatures, journals and cleanup remain outside core.

Nonbillable setup actions use the optional `NodeSetupActionsProvider` facet in
`extensions/setup_actions.py`. Installed nodes advertise `setup_actions_available`;
core exposes fixed form/start/observation/resume routes under `/v1/plugins` with
separate read/manage authorization. Actions declaring `requires_approval` also
require `plugins:approve`; resume preserves the original requirement even if the
current action changes. This permits protected setup, never paid proposal approval.
The managed adapter dispatches to the private
owner, which owns durable intent, reconciliation and background execution outside
the unary child slot. Dashboard reconnect only observes retained progress. Ordinary
forms cannot contain credential fields, and setup completion does not imply
preflight, enablement or paid approval. Public setup-file reads remain separate.


Installed capability discovery also reads selected staged metadata independently
of a child: `GET /v1/plugins/managed/capabilities` reports bounded declarations
alongside separate enablement, owner reachability and exact live readiness. A
digest-bound single-capability read returns full operation schemas. These reads
do not attach, repair setup, start children or call providers, and cover only the
API host's local manager. Steward's optional `get_installed_capabilities` tool
requires separately authorized `plugins:read` access and rechecks that caller on
every invocation. Large schemas remain available through the authorized HTTP
read instead of becoming truncated model input. A ready provisioner is distinct
from allocated inference capacity; provider lifecycle and approval remain owned
by their existing implementations.

Installed plugin terminal management uses `skulk-plugin-service manage-plugin`
and either the archive's optional `__manage__.py` or the `manage` launcher a signed
wheel declares under `skulk.capability_runtime`. `extensions/local_setup.py`
shares verification and inherited generation ownership with `setup-plugin`, while
keeping entrypoints distinct. The plugin derives durable coordinates and owns its
fixed CLI verbs; core accepts no executable/module selector and adds no HTTP exec
route. Terminal commands run as the existing nonroot owner and cannot self-approve
paid effects. The independent manager remains available for owner/runtime recovery.


The dashboard's `auth/operatorSession.ts` implements the existing Ed25519 pairing
and rotating-token protocol for a browser on a protected gateway URL. Its access
panel reviews cluster identity, retains credentials only in module memory, serializes
refresh and injects bearer headers below RTK Query request metadata. It never replays
an API mutation after authentication failure. Session changes clear caches and plugin
drafts; explicit direct-host selection is required after a paired session ends.
Plugin grant administration refuses a presented paired bearer even on the direct
listener. Native relay inner TLS remains a separate transport, not a browser shim.

Managed owner proposal observations may include separate receipt reconciliation
(`ProposalReconciliation`): lifecycle state, journal read time, stale health/access
and a safe code. The provider owns exact receipt correlation; core only authorizes
read access and transports bounded metadata. Later confirmed absence never rewrites
submission uncertainty. Dashboard and terminal show the same facts without retrying
an effect or claiming inference readiness from resource state.


Managed proposal phase `acknowledged` records durable asynchronous controller
acceptance, before any claim of provider completion. The private owner validates
request correlation, preserves acknowledgement across restart and reconciles later
receipt state without replay. Core and dashboard transport/display this bounded
phase alongside independent cleanup observations.


Managed-plugin `uninstall` is a retained-state withdrawal through the existing
`RuntimeController`, using the same owner stop and selection journal as disable.
The selected lifecycle operation determines inventory's `uninstalled` flag, separately
from pending-operation progress. No extra supervisor or provider call is added.
Configuration, credentials, receipts and runtime generations remain available;
independent cleanup continues. A verified `select` or `activate` reinstalls explicitly.
An explicit purge (`InstallationRequest(action="purge")`, `DELETE
/v1/plugins/managed/installations/{plugin_id}`, `skulk-plugin-service purge-plugin`,
the card's "Remove uninstalled plugin…" or the drawer's "Remove everything") is the end of that retention: an
installation that is uninstalled, or that never selected a release, leaves the
inventory and its directory goes; a live installation or one with work under way
is refused unchanged. The dashboard classes an uninstalled installation as
uninstalled even though its stopped service is never observed and so reads stale.

### Plugin-owned fabric attachment

An installed capacity plugin can read `GET /v1/plugins/host-network` through the
existing owner or explicit plugin-read authorization. The router queries native
listeners for actual control and data ports rather than guessing startup defaults.
The response identifies this process and its data transport, with a separate
namespace comparison fingerprint that cannot be used as the routing namespace.
No namespace secret enters the response or replicated state. The plugin owns its
secure transport and remote bootstrap; the core read never connects peers or
restarts existing inference. Missing TCP listeners fail closed, and observations
are bounded, uncached and refreshed after process restart.

### Steward adapter tools

Installed adapters may implement `StewardToolProvider` to offer namespaced
`extension_*` tools for bounded reads and inert proposals. The steward filters
proposal tools by the authenticated caller's mutation permission, binds each
model step to the offered tool revision and adapter, and rechecks eligibility
before invocation. A changed contract, withdrawal, shutdown, invalid argument or
ambiguous tool name fails closed. Discovery and invocation have cooperative
deadlines and payload limits; failures expose only sanitized diagnostics.
This hook passes no approval credential. An effect provider still requires its
own operator approval and policy checks; a proposal hook only stores an inert
request. Installed Python extensions are trusted code, not a process sandbox.

### Citizenship on the telemetry plane

An extension is not a guest process observing Skulk from outside; the context
gives it the same plane native nodes use to describe themselves.
`read_cluster()` is the read surface: an immutable per-node snapshot of the
cluster (backends, participation role, accelerator vendor, version, liveness,
advertised capabilities) so a plugin can discover the fabric it belongs to
without touching `State` or the event log. `advertise_capability(tag)` is the
write surface: it publishes an opaque capability tag this node offers onto the
plane, where peers discover it the same way they discover a node's backends;
`withdraw_capability(tag)` reverses it, and peers observe the shrunken set on
the next gossip round. Together these are first-class citizenship expressed as
plane access: a plugin both reads and writes the telemetry plane, and nothing
about a tag is event-sourced.

A plugin that runs a managed child with its own user interface (a capability
node) can also publish a bounded summary of it with
`publish_capability_node(summary)`: identity, owner-reported status, link
surfaces, and manifest-declared actions, never credentials or private paths.
The summary rides the same plane as a `NodeCapabilityNodes` reading, appears
as `capabilityNodes` in `GET /state`, and the dashboard draws it as a satellite
of its host in the topology with a flyout that opens the surfaces in a new tab
and runs descriptor actions through `POST /v1/capabilities/call`.
`withdraw_capability_node(plugin_id, node_id)` removes it. Satellite health is
mapped from the summary alone and never folds into the host's own health.
`SKULK_TEST_CAPABILITY_NODE=<url>` makes a host publish one stand-in node with
a single link surface so the topology layer can be exercised without a plugin.

### Providers and capability calls

An extension can also be a **provider**: a plugin that serves a capability of
its own. Because the set of future capabilities is open-ended, Skulk
standardizes the description, not the capabilities. A provider publishes one
`CapabilityDescriptor` per capability: an id, a semantic version, a human- and
LLM-readable description, JSON Schemas for input and output, and the call's
I/O mode (unary, server-streaming, client-streaming, or bidirectional). The
descriptor is self-describing on purpose: a caller that has never heard of a
capability can discover what it does, validate payloads against its schemas,
and pin the exact descriptor revision it read. Discovery is two-layered: the
descriptor's id is auto-advertised as the node's telemetry tag (cheap,
gossiped), and the full descriptor travels on demand through
`describe_node()` / `GET /v1/capabilities` (heavy, fetched). Providers also
get an `on_start` startup hook, since a pure provider has no chat hook through
which to reach the context. A reference provider lives at
`examples/extensions/echo-provider/`.

The unary capability call closes the loop: a provider implementing
`handle_call` is callable via
`call_capability(node, id, version, revision, payload)`. Calls are
node-addressed and direct (the master is never in the hot path and nothing is
event-sourced), pinned to the discovered descriptor revision so discovery and
invocation cannot silently disagree, schema-validated in both directions, and
bounded by a deadline, payload caps, and a per-node concurrency bound, with
every failure a typed machine-readable error rather than an exception.

### Provider streaming

The three streaming I/O modes are what make providers useful for media rather
than only JSON. Opening a stream is a control-sized peer-API request that
performs admission; an optional dynamic-admission hook can reject on live
conditions (a mounted model that just disappeared) before anything streams.
The media itself then flows on the dedicated `PROVIDER_DATA` data-plane topic
directly between the caller and provider nodes, with the master, `State`, and
the event log outside the path entirely.

Both directions follow one lifecycle contract: `started`, then ordered chunks,
then exactly one terminal (`completed`, `failed`, or `cancelled`) per active
direction. Skulk owns the mechanics so provider code cannot corrupt them: it
emits `started` itself, validates the handler's sequence and per-chunk
schemas, withholds the provider's terminal until the handler iterator has
returned and finished its `finally` cleanup (so dependent work can never
observe success before the provider is actually done), closes a misbehaving
handler's iterator before publishing a synthetic failure for malformed output,
expires sequence gaps, and explicitly cancels abandoned calls. Raw media rides
outside JSON as bounded inline bytes or staged blob references.

For client-streaming and bidirectional modes the caller receives an input sink
alongside the provider's output stream, and the two directions terminate
independently: the caller's `complete()` is input half-close, terminating only
the caller-to-provider direction while provider output stays active until the
provider finishes. That asymmetry is the point of the batch `stt@1.0.0`
transform (send all audio, half-close, then receive the transcript) and of the
realtime speech providers, where input and output run concurrently for a whole
utterance. Remote pressure is isolated per owner, call, and direction, so one
slow consumer cannot stall another provider's stream. The full frame-level
contract (bounds, deduplication, expiry, cancellation surfaces) is in the
[Architecture Reference](architecture-reference).

Production API nodes prepend the first-party providers described in
[Speech serving](#speech-serving) (`tts@1.0.0`, `stt@1.0.0`,
`stt.realtime@1.0.0`, `vad@1.0.0`) to the same guarded registry; they are
facades over mounted core serving rather than duplicate runtimes, and
first-party contracts take deterministic precedence over external extensions
claiming the same `id@version`.

### Invariants and version discipline

Three invariants shape the design. First, **a raising extension never breaks
inference**: every extension call is guarded, an exception is logged loudly
and skipped, and the request proceeds as if the extension did not exist (the
guarantee covers exceptions, not latency: a transform runs inline before
dispatch, so a hanging transform delays the request it is transforming, while
observers run in the background and cannot affect request latency). Second,
**extensions never own the response stream**: Skulk does the accumulation and
hands observers a summary, so a buggy extension cannot corrupt, reorder, or
stall token delivery. Third, **no extension installed means Skulk unchanged**:
the hooks are inert when nothing is loaded.

Version discipline matches the cluster rule. An extension whose version
specifier does not match the running Skulk is refused at load time with an
error: mixed plugin/fabric versions are the same anti-pattern as
mixed-version clusters, and the fix is the same (upgrade the fleet and its
extensions together). `SKULK_EXTENSIONS_DISABLE=1` is a node-local kill
switch that skips discovery entirely.

## NVIDIA / CUDA nodes

NVIDIA GPUs join a cluster the same way AMD Strix nodes do: through the
llama.cpp engines. The GPU is detected automatically and the node derives its
CUDA backends from it; declaring `SKULK_LLAMA_CPP_BACKENDS=cuda` remains
available as an explicit override, and either way the installed build is
cross-checked so a CPU-only wheel can never masquerade as a GPU node.
Telemetry comes from a passive NVML collector that fills the same
normalized accelerator profile as the Apple and AMD collectors (the
`nvidia-ml-py` binding is a hard dependency on Linux, so full NVIDIA
detection never hinges on an optional install), and
placement admission uses that telemetry identically. A one-shot install
recipe at `deployment/cuda/install-deps.sh` takes a machine with the NVIDIA
driver present (rented GPU pods ship it) to a serving node: build
toolchain, the CUDA llama-cpp-python build, the NVML binding, and
optionally the CUDA `llama-server` for native speculative decoding and the
RPC donor daemon for multi-node GGUF pooling.

## Field telemetry (opt-in)

Skulk can report anonymous performance and reliability samples to Foxlight's
benchmarks ledger, strictly opt-in and off by default. The first time an
operator opens the dashboard they are asked once (a browser-local marker
prevents re-asking; dismissing collects nothing), and both switches stay
permanently available in Settings. Consent persists in `skulk.yaml`, so it
survives restarts.

When enabled, the API node's collector records one sample per completed
generation: the model id, canonical hardware classes (for example
`apple-m4-24gb`), time to first token, decode throughput, token counts, and
a failure class when a generation errors. Node deaths are peer-observed (a
crashed node cannot report itself, but its peers see it vanish), so
reliability is measured alongside speed. Samples never include prompts,
outputs, node identifiers, addresses, or operator strings, and the ingest
service enforces the same allowlist independently. Batches flush every
minute, fail silent, and are bounded so telemetry can never affect
inference. Operators can inspect the exact pending batch at
`GET /v1/telemetry/preview`, disable collection at any time, and delete
everything previously sent using their install id, a random key that only
they hold. `SKULK_TELEMETRY_DISABLE=1` hard-disables collection on a node
regardless of fleet settings.

## Experimental features

Skulk stages in-development features behind a single node-local switch,
`SKULK_ENABLE_EXPERIMENTAL_MODE`, so a released build can carry work-in-progress
UX without exposing it by default. When a release carries active experiments,
the switch reveals an "Experiments" section in the dashboard's Settings; when
it is off, any feature that opts into the gate stays inert, so the node behaves
exactly as it does today. The gate (`src/skulk/shared/experimental.py`) is
deliberately feature-agnostic: it knows about no particular experiment. A
feature that wants to be gated reads the flag and, when it needs an
operator-facing switch, adds its own toggle under the same section, so its UX
is built alongside it. This is the fabric's discipline for shipping unfinished
work safely, and it composes with extensions: an out-of-tree capability can
ride the fabric as a plugin and still surface a gated toggle here.

No built-in experiment is currently active: every speech feature that
incubated here has graduated to standard. The persisted `experiments` config
section remains as deprecated parsing compatibility (the strict config would
otherwise refuse an existing `skulk.yaml` that still carries it):
`tts_streaming`, `stt_realtime`, and `speech_translation` are all accepted but
ignored. Stable `/v1/audio/speech` streaming follows the mounted card's
validated `audio.supports_streaming` declaration, realtime STT follows card
truth plus runner readiness, and `/v1/audio/translations` serves for any
mounted card that declares `audio.supports_translation = true`.

## The dashboard

The dashboard is the operator-facing UI for the same Skulk runtime. It's a React + TypeScript + styled-components SPA, built with Vite, served by the API at `/` (the API's static-files mount) on nodes where the built assets are present. A node without them (a headless or non-Mac worker built without the UI) still runs the full API; operators reach the dashboard from any node that has it.

Architecture decisions:

- **Redux Toolkit + RTK Query** for dashboard state (`dashboard-react/src/store/`). UI state lives in slices such as `uiSlice` and `chatSlice`; API reads/writes go through RTK Query endpoint modules.
- **Activity-style routing.** No react-router. Routes are managed via an `activeRoute` enum in `uiSlice`. Each top-level page renders based on the current value.
- **Hooks over services.** The cluster state subscription lives in `useClusterState`; topology rendering subscribes via the hook. No service singletons.
- **Tolgee localization.** `dashboard-react/src/i18n/tolgee.ts` initializes Tolgee with the `skulk` namespace and wraps the app through `TolgeeProvider`. Dashboard code uses Tolgee's `t()` function with an English fallback for each key rather than `<T>`. Runtime translations are fetched from a CDN/static prefix (`VITE_TOLGEE_CDN_PREFIX`, default `/i18n`), with English bundled in `src/i18n/en/skulk.json` as the offline fallback. `VITE_TOLGEE_AVAILABLE_LANGUAGES` is a comma-separated list of language tags to preload/allow; English is always present.
- **Theme-token-driven styling.** `dashboard-react/src/theme/theme.ts` exports `darkTheme` and `lightTheme`; styled-components reference tokens via `${({ theme }) => theme.colors.X}`. The palettes are Night (`dark`) and Noon Ridge (`light`), using Instrument Sans and JetBrains Mono. Amber marks ongoing work, Steward actions, and favourites. Components never branch on the theme name; all variation lives in tokens, including the optional scene: building with `VITE_NIGHT_SKY=1` sets the dark palette's `scene` token to the brand valley's star field, which enables the `SceneBackdrop` crown layer plus the `ShootingStars` animation and retires the background mesh for that palette.
- **Shared Steward conversation owner.** `StewardControllerProvider` remains mounted above the dashboard pages. The header drawer, legacy Steward page, and Chat's virtual Skulk model consume the same draft, messages, stream cancellation, speech and proposal decisions. Messages use the existing browser-saved Chat history and `skulk-chat` preference key, including rename/delete and New Chat. Unsent drafts remain transient per conversation. A drawer request does not change the underlying ordinary Chat selection; replies are pinned to their originating conversation, and replacing or deleting that Steward conversation cancels its stream. Opening a view never submits a prompt. `useModalFocus` coordinates one active modal and restores keyboard focus.

Ordinary Chat also pins asynchronous user and assistant writes to their originating history. Managed runtime cards retain release-installation and activation submission IDs outside the detail drawer, so dismissing or reopening it cannot erase an uncertain-operation fence.
- **Settings drafts and device actions.** Settings retains its unsaved draft while the Devices drawer is open; Save commits configuration and the theme preference. Device revocation and invitation actions remain immediate, independent operations. Pairing codes and QR payloads remain transient component state and are discarded when Devices closes. Existing device list/revocation endpoints accept the trusted direct-dashboard authority checks in addition to scoped bearer access; active credentials are never presented as online presence.
- **Evidence-preserving presentation.** Integration cards open existing recipe builders; copying a snippet is not connection evidence. Plugin details retain operation ownership and revision fences. Find Models reuses discovery, download polling and placement; signature provenance, downloaded availability and capacity suitability remain separate facts.
- **localStorage for cross-session preferences** (theme, observability panel width); sessionStorage for in-session UI state (which page, panel open/closed, scroll positions).

The dashboard's main surfaces:

- **Topology**: spatial cluster view, node-by-node status
- **Model Store**: search Hugging Face (including exact GGUF filename lookup), place models, monitor downloads
- **Chat**: chat client against placed text models, with mounted TTS playback
  and mounted STT microphone transcription when speech models are ready
- **Observability panel**: right-side resizable dock for live cluster health, per-node diagnostics, trace browsing (work in progress)
- **Settings**: cluster config (model store, KV cache backend, logging, tracing), plus a gated Experiments section on nodes running with `SKULK_ENABLE_EXPERIMENTAL_MODE`

Browser CORS on the API allows loopback, RFC 1918 LAN, Tailscale CGNAT IP (`100.64.0.0/10`), and `.local` origins without credentials (`allow_credentials=False`). Unrelated `*.ts.net` hosts are not wildcard-trusted (because Tailscale Funnel publishes public pages under `*.ts.net`); same-origin MagicDNS dashboard access works without CORS, and operators needing a specific cross-origin browser frontend can allowlist exact origins via `SKULK_CORS_ALLOWED_ORIGINS`.

## Trade-offs and constraints

The shape of Skulk reflects deliberate trade-offs. Knowing which ones helps explain why some things are the way they are:

- **Apple Silicon-first.** Skulk targets Apple Silicon as the primary deployment platform because that's where MLX runs. Linux/CUDA support exists but has fewer code paths exercised. If you're running on Linux, expect more rough edges.
- **MLX upstream coupling.** Skulk consumes mlx-lm's model implementations directly. When mlx-lm changes (model class shapes, cache APIs), Skulk has to follow. The `mlx-lm` fork pin in `pyproject.toml` (a Foxlight-built wheel of one fork commit, from `.github/workflows/fork-wheel.yml`) reflects which upstream issues we've worked around.
- **Subprocess-per-runner.** Each placed model runs in its own `mp.Process` daemon. The cost is higher memory overhead and more process orchestration; the win is that a runner crash or hang is contained, so the rest of the node keeps working.
- **Event sourcing with disk persistence.** Every indexed event is appended to the master's disk log so followers can replay it. Master itself does not rehydrate state from disk on restart: `Master.__init__` (in `src/skulk/master/main.py`) initializes a fresh `State`; continuity comes from followers retaining their own `State` and from the disk log preserving the index counter so new event IDs don't collide. Snapshotting bounds replay-log growth. The cost: bootstrapping a fresh node is more elaborate than just "ask for current state."
- **Ring transport by default.** `mlx.distributed`'s ring backend uses raw sockets; `jaccl` uses RDMA. Ring is simpler to set up but more sensitive to message-ordering bugs across consecutive jobs. RDMA needs hardware support and is more complex to configure.
- **No central coordinator process.** The same binary is master / worker / API on every node; the master role is elected. There's no separate `skulk-master` daemon. The win is operational simplicity; the cost is that elections and master changeovers happen as ordinary events.
- **Why `mp.Process` instead of `subprocess.Popen`.** `mp.Process` lets us pass typed channels (`mp.Queue`, `mp.Pipe`) between parent and child with native Python object transport (pickle under the hood). We avoid hand-written JSON serialization on this boundary and can share Pydantic models directly; pickle is still doing wire-format work, but it preserves Python types end-to-end.

## Where things live

A rough file map for orientation:

```
src/skulk/
├── api/                # FastAPI app, adapters (OpenAI / Ollama / Claude / Responses / Skulk-native)
├── master/             # event indexing, placement, snapshot publishing
├── worker/
│   ├── main.py         # worker loop: applies events, dispatches tasks
│   ├── plan.py         # decides what to do next (warmup, runner spawn, etc.)
│   ├── runner/
│   │   ├── bootstrap.py        # subprocess entrypoint, signal handlers, parent-pid watchdog
│   │   ├── runner_supervisor.py # parent-side lifecycle for one mp.Process runner
│   │   ├── llm_inference/      # text generation runner
│   │   ├── embeddings/         # embedding runner
│   │   ├── engine_package/     # the one runner for any installed engine package
│   │   └── image_models/       # image generation runner
│   └── engines/
│       └── mlx/        # MLX engine (auto_parallel, generator, vision, KV cache backends)
├── engines/            # engine packages: launch contract, control protocol, inventory, changes, engine orders
├── provisioning/       # managed engines; engine package manifests, trust, index and install
├── routing/            # libp2p pub/sub topics, event router
├── shared/             # types, capability resolver, tracing, election
│   ├── types/          # Pydantic models (events, commands, tasks, chunks, state, diagnostics)
│   ├── models/         # ModelCard, ResolvedCapabilityProfile, capability resolution
│   ├── tests/fixtures/model_cards/  # copies of registry cards, for tests only
│   └── apply.py        # (State, IndexedEvent) → State
├── store/              # config, model store, custom card management
├── utils/              # event log, channels, dashboard path, common helpers
└── main.py             # CLI entrypoint, top-level wiring

dashboard-react/        # operator UI (React + TypeScript + Vite)
deployment/             # Vector + VictoriaLogs + Grafana docker-compose
bench/                  # benchmark + repro harnesses
docs/                   # operator guides, design docs, this file
website/                # Docusaurus site that publishes the docs
resources/              # no model cards (curated cards live in foxlight-model-registry seed/cards/)
├── model_registry/     # embedded TUF root for the signed card registry
└── speech_reference_voices/  # packaged reference voice profiles
rust/                   # Rust crates: networking (libp2p), skulk_pyo3_bindings, system_custodian
```

## Glossary

**Bound instance**: A `Task` materializing a particular placement: the model card, the shard ranges per rank, the network configuration (ring or jaccl), the bound runners.

**Capability profile**: `ResolvedCapabilityProfile`. The runtime answer to "what does this model do?", derived from the model card plus family defaults plus tokenizer hints. Drives prompt rendering, output parsing, tool grammar, vision handling, and speech metadata.

**Card** / **Model card**: Per-model declarative metadata: model id, layer count, supported tasks, family, capabilities, modalities, audio metadata, tooling, runtime knobs. Stored as TOML.

**Command**: Imperative request on the `COMMANDS` topic. "PlaceInstance," "DeleteInstance," "SetTracingEnabled." Master decides whether to act on it.

**Event**: Past-tense control fact on `LOCAL_EVENTS` (pre-indexing) or `GLOBAL_EVENTS` (post-indexing). "TaskAcknowledged," "RunnerFailed," "InstanceCreated." Indexed events are immutable history. Runner IPC payload event types remain decodable for compatibility but the master rejects them before ordering.

**Indexed event**: An event with a monotonic index assigned by the master. The unit that gets persisted to the event log and replayed by followers.

**Instance**: One running placement of a model. Has runners across ranks. Tracked in `State.instances`.

**Master**: The currently-elected node that indexes events. Cluster has exactly one master at a time. Failover via election.

**Placement**: The mapping of a model's layers to specific runners on specific nodes. Master decides; workers execute.

**Rank**: A shard of a pipeline-parallel model. Rank 0 holds the input embeddings + initial layers; rank N-1 holds the output head. Layers send activations to the next rank in pipeline order.

**Runner**: A subprocess (`mp.Process` daemon) that owns one model and handles inference tasks for it. Exactly one runner per (instance, rank).

**State**: The cluster's current shared view, derived from applying indexed events. A Pydantic model treated as immutable by convention (`apply()` returns a new `State`; the model itself does not enforce `frozen=True`).

**Worker**: The per-node process responsible for downloads, runner supervision, and task dispatch. Every node runs a worker.

## Isolated operator qualification boundary

`bench/operator_workload_fixture.py` is a separate opt-in local process, not a
Node component. It combines real pairing, the encrypted authority journal,
signed on-demand connector and TLS authorization with a generated FastAPI app.
It starts no discovery, inference, or store clients. An independent watchdog
reaps its generated relay on expiry or parent EOF. See
[the fixture contract](operator-workload-fixture.md) for lifecycle and evidence
limits; generated data does not qualify released-device capacity.

An explicit programmatic public-rehearsal hook is separate from private ingress
and disabled in the CLIs. It requires a run-bound dedicated WSS hostname and a
one-hour maximum fixture lease. The injected controller owns bounded exposure,
independent expiry and verified provider cleanup; syntax validation does not
attest those effects. Production targets and existing authority remain excluded.
Public route startup alone has a 120-second readiness ceiling, further capped by
the remaining fixture lease, to allow fresh ingress setup; local/private retries
are unchanged. The controller verifies public readiness before exposing pairing.

`bench/observe_operator_workload.py` optionally adds a bounded loopback opaque
TCP bridge and ASGI metadata adapter. A digest-pinned local subprocess reduces
fixed categories, timings, and sizes to aggregate JSON; no raw trace or content
is retained. The measured boundary is gateway TCP/ASGI, not device WebSocket
delivery. Queue overflow and incomplete flows invalidate the observation.

## Where to read next

- [Architecture Reference](architecture-reference): dense, structured fact-sheet for AI assistants and operators who prefer reference style over narrative
- [API Guide](api-guide): every endpoint with examples
- [Build and Runtime](build-and-runtime): how to build, run, and configure
- [Model Cards](model-cards): declarative model metadata, including runtime knobs
- [Model Capabilities](model-capabilities): the capability spine and how the resolver works
- [Model Behaviors](model-behaviors/gemma4): family-specific notes (Gemma 4, GPT-OSS, DeepSeek V3.2)
- [KV Cache Backends](kv-cache-backends): operator trade-offs across cache backends
- [Tracing](tracing): task-scoped tracing operator workflow
- [Model Store](model-store): shared model artifact hosting

Maintenance discipline for this doc and the [Architecture Reference](architecture-reference) lives in [AGENTS.md](https://github.com/Foxlight-Foundation/Skulk/blob/main/AGENTS.md). Architectural shape changes (new component, new event, new pubsub topic, new state field, new major API endpoint, new family adapter) update these docs in the same commit as the code.


### Native image engine

`stable_diffusion_cpp` serves typed `image` model profiles through one resident,
headless, authenticated loopback subprocess per single-host, single-GPU instance.
Its compute lanes are `metal`, `cuda`, `vulkan`, and `rocm`; CPU-only serving is
excluded. SDXL's `image.unet_structure` describes nonuniform input, middle
and output module channels and first/final convolution channels. Its generic
layer count is the module sum and hidden width is the maximum module output
width; these fields do not imply text KV geometry or image splitting.
`/v1/models.image.unetStructure` exposes that intrinsic structure; signed
publication rejects provisional or inconsistent SDXL dimensions. Complete immutable component files are verified before load. Model
placement can schedule an `InstallEngine` task for an exact published package;
browsing does not acquire packages. `NodeResources.installable_engine_builds`
records those candidates separately from measured `engine_builds`.
Existing placements retain their `resolved_engine_build` across upgrades.
Retained immutable package descriptors preserve each build's source-specific
cache path and verified identity. Each native instance waits for its own exact
`InstallEngine` preparation, even when another default build is installed; the
runner prefers that exact cache over its inherited default. Preparing a retained
build does not change the default for new placements. Known pre-FLUX.3 builds
remain eligible for older families but cannot serve FLUX.3 profiles.
Explicit operator builds retain the previously accepted source/probe contract;
their measured executable/runtime identity must still match the stamped build.
Native package descriptors and build manifests additionally declare compiled
CPU helper instructions. Package discovery also matches the interpreter's
standard wheel-platform tags, rejecting older glibc, musl and older macOS before
acquisition. Package discovery refuses incompatible hosts, and
managed-binary probing checks these prerequisites before execution.
Declared engine compatibility, actual package ABI/compiled targets, implemented
runner operations and live resource fit govern placement. Exact build identity
verifies the selected executable. Empirical qualification is scoped reporting
evidence and never a hardware permission list. A source build alone does not
prove installed or ready runtime capacity.

Image downloads select every pinned file in the owning card's repository/revision
group, including a same-repository VAE. External groups retain the durable
`image_component` artifact role and the complete owning card; store approval
checks that exact source group. Store transfers verify declared sizes and object
identities, recover missing component files from partial caches, and exclude
unrelated quants/projectors. Direct-Hub fallback carries the same exact file
bundle, so store unavailability does not widen the download.

The runner serializes image work with bounded admission, forwards previews and
final PNG/JPEG/WebP through the existing image chunks, and cancels/deletes owned
native jobs. The native watchdog exits on owner death. `SKULK_STABLE_DIFFUSION_CPP_BIN`
selects a preprepared binary; package preparation obeys offline mode and
`SKULK_NO_ENGINE_AUTOPROVISION`. Ordered reference edits use slot-indexed
`VISION_MEDIA` frames and worker-local media, never replicated input bytes.

FLUX.3 Klein and Klein Base have distinct `flux_3_klein` and
`flux_3_klein_base` image profiles. Their pinned diffusion transformer,
Qwen3-VL-4B text encoder and FLUX.2 VAE use the existing native runner;
ordered edits accept up to ten references. Checkpoint cards carry their own
sampling defaults. The API forwards captions literally, including textual
bounding-box instructions, and does not silently invoke a prompt upsampler.
Model users can prepare full scene captions using any suitable language model.


MOSS Base and SFT use the `moss_image` profile with a pinned Qwen3.5-9B
text encoder, external `tokenizer` component and FLUX.2 VAE. Both expose image
generation with 50-step Euler/CFG 3 defaults and 16-pixel alignment; prompts,
including JSON layout descriptions, are forwarded literally. These checkpoints
do not advertise reference-image editing.

Native components may declare `tensor_format` and `parameter_count` to identify
serialized packing and logical weight geometry. FLUX.3 BF16 native weights load
directly. `flux3_diffusers` preparation verifies the complete shard index and
copies dense tensor bytes into a native-name cache. `modelopt_fp8` preserves its
per-output-channel scaling and reserves conservative 16-bit fallback residency.
`modelopt_nvfp4` preparation expands verified block-16 E2M1 weights and E4M3/FP32
scales to BF16; it does not provide an FP4 execution kernel. Original downloads
remain immutable. Derived caches use bounded reads/arrays, a disk-space check,
per-artifact locks, atomic receipts and output hashes checked on reuse. Placement
and worker guards budget effective precision rather than compressed download size.

`NodeResources.native_image_families` binds implemented families to measured
native build identities. Legacy probes inherit their recognized source's
implementations; custom backports may report a bounded `model_families` array in
`--skulk-probe`. Master placement, worker fallback and the runner apply this
implementation evidence independently of hardware qualification. Retained builds
remain eligible for families they implement, and compatible untested GPUs remain
eligible.

Qwen Image 2.1 and Turbo CUDA/Vulkan instances enable Flash Attention at load time
to reduce attention memory pressure at the default 2048-square canvas. ROCm
instances also enable it to avoid observed native kernel-launch failures at
that canvas.
SDXL Metal loads disable batched classifier-free guidance to avoid blank
outputs and enable Flash Attention at the default 1024-square canvas.
Native shutdown retains process ownership through a bounded 30-second graceful
wait and 15-second forced reap. Its supervisor allows 50 seconds for this cleanup,
including large BF16 GPU contexts; failed reaping remains a visible failure.

The native image candidate build workflow covers Metal ARM64, CUDA ARM64/x86_64,
Vulkan x86_64 and ROCm x86_64. Linux compiler images are digest-pinned; CUDA
embeds runtime/BLAS with an external driver, Vulkan bundles its loader, and the
ROCm candidate records runtime libraries plus gfx942 code objects. Builds retain
component notices and nested payload hashes and remain unqualified until exact
hardware/model, loader and lifecycle gates pass. See
`packaging/skulk-stable-diffusion-cpp/README.md`.

Qwen Image 2.1 Vulkan loads also select 512-pixel VAE tiles with 25% overlap.
This avoids the tested device single-buffer limit at 2K and its expensive CPU
decode retry. Native teardown checks for an already-reaped process before
signalling its former group; the runner retains ownership until exit is confirmed.

Native image runners revalidate the exact installed package at model load when
their inherited environment predates installation. This cache lookup never
downloads and keeps model/engine preparation parallel while preventing a first-use
runner crash. Explicit binary overrides still take precedence.

Managed native image build identities include the executable and bundled runtime
file digests. Probes verify these bytes before execution and select the managed
library/code-object paths rather than inherited SDK overrides. Wheel descriptors
carry exact archive and expanded sizes, bounded at 3 GiB and 8 GiB respectively;
installation checks staging space for both plus a 1 GiB reserve. Legacy candidate
packages retain the earlier executable identity and conservative size defaults.

Metal native image instances keep parameters on their verified GPU to avoid
duplicated residency in unified memory. CUDA/Vulkan/ROCm retain CPU parameter
offload. Metal SDXL and Z-Image Turbo additionally use Flash Attention and
512-pixel VAE tiles with 25% overlap; SDXL uses separate guidance passes.
The tested Q8 SDXL and Z-Image default workflows stayed below kernel warning
pressure on a 16 GiB Apple host.

Apple hardware inventory retains the generic `apple:apple-gpu` class and adds
the passively observed chip class (for example `apple:apple-m4`) when macOS
reports it. Missing chip observations add no exact class. Native image package
eligibility and signed support claims can therefore select measured Apple
hardware without broadening qualification to every Metal device.

Native image placement requires one pipeline rank and one observed GPU; tensor
sharding or ambiguous multi-device install offers are rejected before preparation.
Base image downloads select every pinned primary-repository component, including
its VAE/encoders, while companions in other repositories use their own pinned
transactions. Dashboard native image requests own SSE responses so Stop closes
the stream and cancels the underlying command rather than only aborting an
unobserved non-streaming fetch.

Exact image qualification uses `POST /v1/instances/{instance_id}/images/generations`. The API verifies every rank against a persistent installation allowlist and dispatches `ImageGeneration.target_instance_id`; the master fails an unavailable target without selecting another replica. Both JSON and SSE return the selected instance identity.


## Managed vLLM first-use runtime

`provisioning/vllm_runtime.py` consumes three SHA-256-pinned runtime recipe wheels
(CUDA 12.9 x86_64/aarch64, ROCm 7.2.3 x86_64). They bind upstream vLLM 0.32.0,
complete hashed binary dependencies, and managed Python 3.12.13. The upstream
vLLM wheels are mirrored without modification. Runtime environments stay separate
from Skulk and model weights, keyed by the complete recipe digest.

Node facts expose `vllm_installable_builds`; the observed
`vllm_managed_variant` binds installed tags to the verified recipe even on a
mixed-vendor host. Explicit backend selection chooses the corresponding
visible GPU variant. Backend derivation marks installable tags
on demand, separately from installed backends. Existing `NodeResources.engineBuilds`
and `onDemandBackends` carry installed identities and readiness;
`installableEngineBuilds` separately binds recipes available for first use.
`InstallEngine` serializes and shares installation, holds load until completion,
publishes fresh resources, and gives every waiter a named failure on error.
Cross-process file locks, staged adoption, hash/version/GPU checks and cancellable
subprocess groups protect first use. The child runner resolves completed cache
paths independently because it may start before the worker installs the engine.

Startup only wires a completed cache, including offline restarts. Explicit
`SKULK_VLLM_BIN` runtimes win; offline, opt-out and management policy prevent new
downloads. `install.sh --with-vllm` eagerly invokes the same provisioner. Build and
exact-byte promotion live in `.github/workflows/vllm-runtime-wheel.yml`; source
recipes and lockfiles live in `packaging/skulk-vllm-runtime/`. Publication is
append-only and qualification never becomes a tested-hardware allowlist. The
runner's `--kv-cache-dtype auto` keeps the full-precision shared estimate; new
compressed cache modes need explicit runner and admission support. A shared
3 GiB minimum runtime reserve covers cold compilation in placement, worker
admission, context sizing and server memory allocation. Native MTP adds a
geometry/concurrency/depth workspace estimate independent of weight precision;
`EngineMemorySettings.vllm_max_concurrent_requests` binds node advertisement,
placement and worker admission to the same sequence cap as the runner. The
text runner disables unused encoders with `--language-model-only` without
shrinking model modality truth. See
[the vLLM runtime guide](vllm-engine.md) for user setup and prerequisites.

### Native Apple video runtime

The `mlx_video-metal` runner executes LTX-2.5 through a Foxlight-owned wheel containing pinned MLX pipeline source and all locked binary dependencies. The existing `InstallEngine` task acquires the exact published digest into a versioned isolated environment. Verification binds installed code and libraries to the original archive, checks interpreter isolation and performs a real Metal operation before node resources advertise readiness. Placement records the exact build; missing benchmarks never exclude an otherwise compatible Apple GPU.

Archive integrity checks stream bounded chunks and retain only digests. Nested dependency wheels use temporary files to prevent ZIP seeks from retaining expanded libraries in the parent before memory admission.

Each job uses one supervised process group and a bounded progress channel, with parent-death cleanup, cancellation and bundled media encoding. Only card-selected local pack members are exposed. Missing Gemma 4, projection, VAE, tokenizer or quantization files fail before upstream fallback loading; Hub access stays offline. Distilled, dev and native HQ pipelines use their pinned schedules; unsupported explicit controls fail. Transformer streaming and staged decode do not pool cluster memory or prove single-Mac fit. The shared admission guard remains in force, and model qualification/memory profiles are separate from a weightless engine probe.

Native staged admission uses `shared/models/video_memory.py` to charge the larger of the selected encoder/connector group and the remaining pack, retaining common runtime overhead and the worker's live capacity check. Unknown layouts keep full-artifact accounting. `worker/runner/mlx_video/memory.py` reads bounded local tensor headers before rendering and checks each request's geometry, joint sampling, source buffers and decoder workspace against that reservation. `runtime.video_memory_budget_bytes` can raise the reservation for larger workloads; it cannot lower the artifact-derived estimate. The process supervisor supplies only its checked decode budget after stripping inherited upstream tuning, refuses a convolutional decode whose smallest tile cannot fit, and reaps the group on live memory pressure or excess RSS. These estimates and pressure backstops are not a hard Metal allocator quota. Qualification coverage never supplies a GPU eligibility list.

LTX advanced requests carry explicit source-audio, retake/extension and timed-local-prompt controls. `shared/models/video_support.py` filters request placement by the exact installed engine protocol without requiring hardware qualification. `worker/runner/video_input.py` is the standalone bounded PyAV preparation source bundled in the owned native wheel and executed by the selected Comfy interpreter; `video_input_process.py` owns deadline, cancellation and descendant cleanup. Normalized source audio is frozen in both sampling stages and its waveform supplies audible output. Native timeline operations bind upstream probing to fully decoded worker facts, so no host ffprobe is required. New controls remain absent on baseline JSON jobs for immutable v0.1.0 compatibility; advanced support is bound to published wheel features. Published Comfy extension features `retake` and `extend` enable source-bound temporal video/audio masks. Retake and Dev extension use one full-resolution pass; distilled extension uses two passes and restores full-resolution source latent context before refinement. Each VAE uses its own causal clock. The owned nodes restore unchanged decoded source frames and normalized PCM before lossy container encoding; they never mutate cached input tensors. The worker verifies the complete source and bounds both source and output decoded pixel volumes to 2 GiB. Exact instance-build checks and startup node-schema checks keep older sampler-only extensions from offering editing.


Model metadata projects Union preprocessing under `union_guides`, separate from ordinary ControlNet `guides`; each offer binds to its explicit request contract.

LTX Union control uses the selected `union_control` IC-LoRA only in the distilled base stage. `VideoUnionControl` separates prepared guides from native Comfy Canny, SDPose/RT-DETR and DA3 preprocessing; preprocessor weights remain selected companions. The worker fully decodes and bounds an exactly aligned control video before the graph loads it. Output dimensions use a 128-pixel grid because the half-resolution stage carries a half-size reference. The owned `SkulkLTXUnionGuide` validates the actual loaded adapter metadata and delegates dilation, masks, causal positions and attention entries to pinned Comfy. Guide tokens are cropped before upscaling; the original transformer performs refinement. Union capability derives from the selected LoRA companion without a redundant persisted card flag. Card truth, issued feature builds and hardware qualification remain separate; unpublished candidates and old instances add no Union execution eligibility.

Comfy timed scene prompts require an exact issued extension declaring `prompt_relay`. The encoder measures text columns using the placed Gemma4 tokenizer, encodes the combined global and local text once, and retains a positive-only constant through conditioning. Video text attention applies the fixed native-compatible soft Gaussian profile on actual surviving query coordinates; start tokens, global text, connector registers and appended guide rows remain free. Audio uses the complete prompt without temporal routing. Each base, spatial-refinement and temporal-refinement stage binds its own actual grid. Query chunks bound temporary bias storage to 32 MiB while retaining Comfy's original projections, all-head normalization, position handling, gating and selected attention kernel. Cloned object patches and forward-scoped context restore original methods and clear job tensors after success, failure or cancellation. Each query chunk honors Comfy's normal interrupt flag, including its BaseException cancellation path. Candidate source alone creates no installation offer or hardware qualification.

Comfy source-audio encoding uses a shallow view of the selected audio VAE with generic spatial cropping disabled. The pinned wrapper otherwise crops the waveform's time axis to 4096-sample boundaries before encoding, shortening source context. The view shares weights and managed placement while retaining the complete normalized waveform and leaving the cached VAE unchanged. Retake continues to preserve the encoder's causal tail rather than forcing source audio onto a different generation grid.

Media preparation and native rendering share `utils/process_groups.py`. Supervisors observe child exit without reaping the session leader, stop its remaining descendants, then release its PID. This preserves process-group ownership through cancellation, memory refusal and normal completion. Darwin's permission refusal is ignored only when no live group member remains; real termination failures propagate, and command-private protocol files are removed even when cleanup fails.

Native video engine v0.2.1 marks decoding at the actual decode-and-save call. The headless decoder's private verbose profiler is disabled so its counter reset cannot erase earlier encoder/sampling memory peaks. The reported Metal peak covers the complete render; it is distinct from host RSS and the two counters must not be added.

### Durable model preservation owner

The actual `ModelStoreServer` owns a `PreservationHost` around its existing
`ModelStore`, normally on demand and at explicit startup for a configured persistent mirror; it does not instantiate a competing store writer. Private operator
controls on the Core API expose enrolled storage, exact expiring plans and a
bounded Library/Activity view. Core's protected SQLite journal holds permanent
request reservations, jobs and verified-copy receipts outside capability
lifetimes. The current host effects are private Preserve and Check.

An exclusively owned subprocess performs byte work while Core holds the store's
existing mutation fence. Its archive directory is opened and pinned before
launch; it uses a process-local working directory on that descriptor and private
local snapshot staging. Capacity checks cover both snapshot and archive devices
and combine their needs on a shared filesystem. Before publication, the worker waits for Core's durable
expected-manifest acknowledgement. Parent control loss exits the worker; restart
marks uncertain work interrupted and requires an explicit outcome check. Page
or capability restart has no byte-worker ownership. The standalone public mirror
and recovery tools retain their independent trust/transport boundaries.


Mounted preservation I/O uses `preservation_io.py`: two effect slots and a separate capped
availability pool, 250-ms reused probes, cancellation draining and retained directory
leases. Journal ownership is released only after actual filesystem work finishes.

Explicit trusted-operator folder setup (`preservation_folders.py`) reviews one
existing private folder or one new leaf below an already mounted parent. Consent
binds a ten-minute review to parent/root device and inode. No recursive mount
creation or fallback is allowed. Private signing custody stays on Core; enrolled
folders retain only `archive-trust.json` public verification keys. Incomplete
snapshot setup blocks byte work until explicitly repaired on the recorded root.
The journal lists bounded private locations directly and retains a default for
new copies; existing copies/plans/jobs keep their original location. Only these
setup controls accept an operator path, outside cards and governed copy inputs.

### Library recovery kits

The existing `PreservationHost` also owns portable kit export and whole-closure
restore. `preservation_uploads.py` separates bounded resumable binary ingress
from JSON controls. `preservation_live.py` coordinates the known byte worker’s
verified isolated home with the actual ModelStore owner; one nested generation
and one durable index commit precede receiver custom-card admission. Explicit
retry verifies an already committed exact closure; existing aliases and deletion
tombstones remain protected. `preservation_provenance.py` retains matching offline
registry evidence and reuses recovered original cards without rewriting signed
bytes. Installed-card discovery follows indexed nested generations, while hidden
unindexed staging remains ineligible. `/preservation/kit-uploads` and `/kits/{job_id}`
provide operator-gated byte transfer, separate from SDK envelopes. The 24-hour
active-worker watchdog kills only the owned process; EOF, cancellation and
uncertainty retain the journal’s established semantics. Public sharing and public
capability distribution remain separate component surfaces.

The normal base, model-companion and sidecar path resolvers consult the committed
local recovery index before legacy directory names. They verify the indexed
installed record without constructing a second store owner; hidden unindexed
staging never becomes a loader candidate.

The preservation host also owns explicit public-data mirror import and bounded
HTTP/BitTorrent sessions. Public copies occupy separate immutable archives;
mirroring never parses a runtime model card or grants model-store admission.
Two serving slots operate separately from the single preservation/recovery byte
queue. Owned worker processes verify files before binding, enforce reviewed
session allowances, and stop on control-pipe loss. Core restart records stopped
sessions and never replays participation. Standard torrent metadata and public
verification keys use authenticated operator downloads; the public data listener
exposes neither control routes nor private archives.


`preservation_delivery.py` adds exact public publication and receive-only invitation
workers. Publisher custody is separate from private Preserve storage. Metadata-only
plans authenticate the original source and bind all terms/notices, public identity
and distinct key. Full byte checks and durable parent intent precede atomic public
copy publication; no listener or runtime admission starts. Output parents are
pinned and checked against recorded device/inode custody.

The operator-only public-copy review authenticates the enrolled exact archive
offline and returns every signed member's existing terms and notices, including
notice-only companions. Supported PMF reviews authenticate both the outer archive
and original source profile without conversion. The all-or-nothing response is
bounded to 48,000 JSON bytes; no weights or network are read, no serving starts,
and the prior byte-check timestamp is unchanged. This metadata adapter does not
add public PMF transport or imply redistribution permission or current file health.

Invitations retain the original signed public manifest, candidate keys and bounded
HTTP(S) hints. Offline inspection never enrolls keys or contacts a supplier.
Explicitly selected fingerprints/threshold and finite policy precede receiving.
Restart stops work. A specialized fresh-review resume action retains the original
job/plan, staging inode and cumulative transfer allowance with permanent replay
reservations; generic Start cannot consume a resume plan. Completed local objects
can finish offline after rehashing. Accounting stays in private work rather than
the immutable public copy. Whole-closure restore/code consent remains separate.
Binary ingress purposes separate kit transfers from 8-MiB publication/invitation
metadata; no weights enter SDK controls. Public reachability, independent custody,
anonymity and frozen distribution remain separately qualified.

Stopped public-import, publication, receiving and sharing jobs expose an explicit temporary-work inspection
and cleanup path (`preservation_work.py`). The host excludes queued tasks and
owned processes, pins private directory descriptors and checks durable device/inode
custody before bounded logical-size inspection. Removal quarantines the exact
directory before symlink-safe deletion and remains retryable after a crash.
Legacy work needs its matching host-authored request. Cleanup drains despite
caller cancellation; history retirement retains jobs until their work is gone.
It retains all archives, installed models, signing keys,
kits and torrent artifacts; it never replays participation.

### Comfy LTX detailing

LTX-2.5 Comfy DFR uses the selected pixel-spatial IC-LoRA with generated
keyframe carry between base and spatial refinement. An explicit optional temporal
x2 pass requires its pinned latent upscaler, doubles frame density and conditioning
FPS together, and freezes the existing audio. Request admission checks selected
companions and modes independently of hardware qualification. Image-conditioned
DFR retains the stock-node path. Text-only DFR requires a placed issued extension
advertising `dfr`; unknown/base-only builds are refused before dispatch. The owned
`SkulkLTXAddGeneratedKeyframes` bridge supplies a compact float32 five-dimensional
sampling mask after upsampling removes it, preserves existing image/guide masks,
and delegates token/conditioning creation to the pinned stock node. If anchors
occupy every default detailing candidate, it selects one interior pixel in the
largest free gap (earliest on ties); a fully occupied canvas is refused. Samples
and metadata remain intact, and input masks are cloned. Schema readiness and
archive-member checks require the bridge for a build advertising that feature.
Candidate source alone creates no issued build or installation offer.


### Trusted Comfy workflow extensions

Additional Comfy code uses an issued Foxlight wheel, selected through the existing
`InstallEngine` flow. Its build identity combines the exact Comfy source, actual
torch version and authenticated extension payload. Each wheel retains its own
Comfy API and upstream algorithm revisions. Candidate bytes cannot create an
installation offer. Weight companions remain separate selected model artifacts.

Node facts keep an installed base advertised as installed when a compatible
extension upgrade is available. New LTX placements bind the offered build;
existing instances keep their recorded build. A worker verifies that exact
payload for each instance before model load. Offline or opted-out nodes may
reuse a complete verified cache, and explicit base overrides are measured rather
than replaced. A missing compatible retained base fails visibly.

The extension archive, package files and selected interpreter are verified before
launch. The isolated child disables bytecode generation, all unrelated custom
nodes and remote API nodes. Its bootstrap confines custom-node searches to the
verified library, including when an operator has a same-named plugin elsewhere.
Readiness additionally checks that the expected node schema registered. A failed
probe tears down the process before the runner reports ready. Hardcoded family
graphs and exact issued features remain separate gates; a numerical solver check
does not qualify an advanced model workflow or a hardware class.

### Comfy Motion Track media

Motion Track is a distinct single-stage LTX workflow. `shared/types/video_motion.py`
validates bounded version-one trajectory media and strength-only task controls.
Coordinates use `application/json` data references on the existing verified
reference-media plane; replicated state and events contain only media metadata.
Both API and worker check the complete requested timeline. The exact selected
adapter and issued engine feature are required independently of qualification.
The managed wheel draws the pinned BGR trail format one high-resolution frame
at a time, with cancellation between frames and a bounded retained guide. The
full-resolution base applies its opening image and half-grid IC-LoRA guide, then
crops guide tokens before ordinary tiled decoding; it has no spatial refiner.
Existing Union/H3 and retained older engine builds keep their own contracts.

Motion Track admission resolves canvas defaults before dispatch, independently of opening-image delivery. The Core and independent wheel retain byte-identical pure geometry policy, checked by the package tests. Retained guide pixels and transient trained-resolution raster/overlap/resize workspace have separate bounds. Single-stage offers publish their own frame mode and eight-step defaults, and do not require an unused spatial upscaler.

Masked inpainting uses strict `VideoInpainting` source placement, distinct from
temporal editing. Source dimensions belong to decoded worker facts; requests
carry only nonnegative offsets on an explicit bounded canvas. Intrinsic pack
support derives from the named `inpaint` LoRA without a persisted duplicate flag.
Capability projection and placement require an exact issued `inpaint` engine
feature; a candidate alone supplies no execution authority. Hardware qualification
remains separate from this code compatibility check.
Native runners refuse this unavailable workflow before reading weights, and
Comfy planning repeats the issued-build guard before constructing a graph.

Inpainting preflight uses the selected interpreter's bounded media helper to
measure complete source/mask geometry and verify their native frame clock. Still
masks alone broadcast; video masks are complete, silent timelines. The worker
checks offsets and a combined 16-GiB cached pixel/audio/latent plus framewise
pyramid reservation before Comfy constructs full image batches. This bound is
separate from model weights and sampling memory, with no hardware allowlist.
Legacy helper requests retain their exact reply shape; only inpainting reports
new private measured dimensions.

The issued extension supplies strict source placement, area-mask preparation,
framewise native Laplacian blending, actual factor-one adapter metadata checks,
and frozen causal reference audio. The eight-interval base appends its guide,
crops it before tiled decode and blends at half resolution. Lanczos pixels are
re-encoded for the two-interval Euler refiner, which shares the LoRA and frozen
audio but does not append another source guide. Both stage contexts use the
native SDR green cue. A full-canvas opening uses JPEG18/strength0.7 at base and
uncompressed strength1 at refinement. Normal output, progress and cancellation
lifecycles apply; startup verifies all advertised node output contracts.


Native preservation jobs write draft PMF 0.1 via `store/preservation_pmf.py`.
Metadata, full-byte verification and restored evidence dispatch on explicit
signing domains; existing v1 copies/kits remain readable. The optional source
profile retains the exact original signed capture and cards. Both source and
PMF signatures must satisfy enrolled archive trust; registry proof and code
consent remain independent. Live publication rechecks the retained PMF/source
projection. Public publication explicitly converts a private PMF to its original
v1 selection in private staging, then applies the existing terms/sanitization and
separate publisher signature. This starts no serving. PMF kit v2 remains usable
through standalone tools without Core; generic profiles do not imply Skulk
runtime support. Automatic Library restore currently supports the lossless
preservation profile signed by the enrolled source keys.




Preservation's I2P HTTP pilot uses the same known metadata/byte worker and durable
journal. `I2PSourcePolicy` binds an operator-selected numeric loopback proxy and
I2P-only metadata locators to the original source identity; it stays private and
is persisted before membership. Every protected job rechecks that exact policy
and grants no direct/peer fallback. Exact receiving plans retain the proxy and
finite byte/deadline controls across explicit resume. Network locations are
unsigned hints; original cards, envelopes, TUF/model/registry/code authorities and
complete companions stay unchanged. Installing/opening Core starts no I2P router
or sharing. External proxy software remains operator-trusted; schema availability
and source integration are not anonymity, full UI delivery or broad qualification.

Core also owns followed source discovery through `store/discovery_host.py` and
`api/discovery.py`. Stock TUF-authenticated listings, source-root history and
last-good evidence stay in the preservation owner's protected local cache.
Search is local, off the event loop, and does not expose queries or inventory to
suppliers. The typed metadata-job table shares the existing exclusive journal
owner, while retaining a separate client namespace and four-slot metadata queue.
`store/discovery_worker.py` runs through the known source/frozen preservation
entry, with no archive/signing-key placeholders, model-store mutation or serving.
The parent retains serialization through actual worker stop, limits output and
deadline, and drains local IO before releasing journal ownership. Parent EOF
ends the child; restart records interruption without network replay.

Discovery outcomes stay pending through request cleanup and release of the source
serialization lock. The parent publishes the terminal receipt synchronously after
unlock, allowing immediate source withdrawal after observed completion. A cleanup
failure reports interruption rather than a premature success.

First-contact source-file trust authorizes discovery only. Selecting exact
source/entry/manifest and explicitly accepting that source's model-reference keys
can create a validated metadata-only invitation upload. The ordinary receiving
and Restore paths still own weight verification, complete companions, original
cards/proofs, registry assurance and code consent. Metadata permissions do not
become model-supplier/download grants. Source listings and private queries are
not replicated on cluster topics or treated as runtime model cards. Standalone
source following/cache interchange/search remain usable without Skulk.

Preservation's optional `PeerHost` supervises a finite stock-Kubo receive-only
session for an explicitly reviewed discovery or receive job. It shares the
existing protected journal and drained storage owner, uses known/frozen worker
commands, and stops the actual native process group before completion or owner
release. Dedicated public/private receiving scopes retain separate block caches;
neither serves blocks or advertises providers. This public IPFS/IPNS adapter is
separate from Skulk's fabric listener and uses the same standalone TUF/model trust
and original card/provenance contracts. Library remains an HTTP presentation
client; cached search and source enrollment do not start networking.

`RuntimeSetupHost` adds separately authorized native-software acquisition under
that same owner/gate. It journals exact plan/operation consent, supervises a
known `RuntimeSetupWorkerRequest`, and independently verifies pinned managed
bytes before readiness. Library closure retains the job; stop/EOF/shutdown drain
acquisition, while restart records interruption without replay. Private managed
generations require no administrator or PATH change. Software setup grants no
peer access, public serving, source authority, model trust or code permission.

`peer_share` reuses that native lifetime owner with a fresh mirror profile and a
separate public participation grant. A separately supervised peer worker keeps
wire monitoring active while the preservation byte worker verifies/pins the
complete public closure and writes a portable handoff. The runtime gate stays
held through actual native process-group drain. Parent EOF stops the native
worker, and restart cannot replay sharing. Neither receiving caches nor old pins
are adopted. The host records only an export hash and aggregate wire counters;
contact hints and original signed metadata use the bounded file byte plane.
Archives, exported files and native caches survive stop; cache cleanup is an
explicit stopped-job maintenance action. Handoff import unwraps unchanged model
or source references and returns contact drafts without enrolling settings,
trust, registry authority or repository-code permission.

The retained receiving invitation preview projects its original local
`receiving` policy, including the exact numeric I2P proxy and limits. This is
read-only control metadata, omitted from fresh invitation inspection; it does
not enter signed portable evidence or renew the explicit Resume grant.


### Persistent public mirror owner

`store/mirror_host.py` adds one managed mirror beneath the existing preservation
owner. `mirror_contracts.py` and operator-gated `api/mirrors.py` give it dedicated
strict controls and bounded history; existing finite sharing/copy wire contracts
stay unchanged. The journal retains permanent request identities before effects,
with two active slots and a fixed receipt limit. Configuration and public-copy
admission are offline and grant no serving; caller paths, executables and signers
are never accepted. Public-copy input retains its already accepted trust and
same pinned archive descriptor through actual child drain. Opaque/future card
properties and full original evidence/companion closure stay on the standalone
verification path, with no runtime card parsing or new registry authority.

The mirror also holds the owner's Sovereign sharing choices. Upload caps are
optional. A standing intake policy (share mode, licences, withheld copies) is
part of what the restart grant covers, so when a publish, receive or import
completes with a public copy the policy covers, Core itself stops the running
resume controller, retains the copy and resumes it under the same grant; an
operator Stop during those steps ends the admission and nothing replays after
restart. An announced public address waits for a recorded disclosure. Catalog
withdrawals are advisory unless the operator chooses to follow them. Receive
plans carry each member's licence so restricted terms are accepted, and
recorded, before any download.

Exact retained-selection lookup and complete authenticated member review do not
depend on Library import records or list pagination. Metadata reads never scan
weight bytes. An explicit `prepare_kit` job can run beside the serving controller
within the same two-job bound, using standalone recovery export without its
service lock. The child writes through an enrolled directory descriptor; Core
records the completed digest and file fingerprint before exposing a download.
`mirror_kits.py` owns durable preparation and explicit removal receipts, while
`api/mirror_kits.py` streams bounded, resumable ranges through a pinned lease.
Each read checks the prepared fingerprint without repeating the full hash;
recipients still verify original signatures and every object. Close cancels and
drains downloads before storage release. Stop, restart and download never delete
an artifact; only an exactly confirmed, stopped preparation can be removed.
All mirror-worker withdrawals start together during Core close, so an earlier
preparation's stalled or failed drain cannot leave a later controller serving.
Drain failures retain their owned process and journal for explicit retry; they
do not cancel other workers' shutdown.

The separate `recover` job uses standalone 0.19 to complete one already selected
pending closure offline after an intake/receipt crash. It requires the controller
to stop, verifies original authority and every object, and can republish only the
unchanged retained local intent. Core clears sharing restart intent before work;
pin/block/accounting and separate registry/runtime trust remain. It never fetches,
re-admits a removed selection, starts sharing or deletes partial bytes. Client
loss retains its durable receipt; Core loss interrupts without replay.

`mirror_worker.py` runs through the known source/frozen worker dispatcher and
reuses the public core's exact-policy ledger, local retention, HTTP/native
controller, expiring grants, pin/block and journaled prune. Native configuration
selects the existing qualified Core runtime and reviewed peer settings, while
using independent per-model mirror custody rather than Core's receive-only
repository. The known outer worker supplies the public core's direct `serve_peer`
adapter, keeping daemons and command helpers in its owned group. No nested
Python module launcher or detached native supervisor is needed in a source or
frozen worker. `mirror_process.py` reads bounded observations without reaping the
leader, signals/drains the owned group and only then releases descriptors,
request files or terminal job state. Group drain confirms every member is absent
or stopped as a zombie before reaping the leader; timeout retains ownership.
A successful Stop retry reconciles the failed task and private request after
actual drain, rather than replaying its historical timeout or byte operation.
The Node lifetime shields current-store cleanup after its task group exits.
Normal signal shutdown and parent-scope cancellation therefore drain sharing
before loop teardown while retaining only the previously approved resume intent.
If close fails, a later attempt can complete cleanup after owner recovery;
successful closes remain idempotent and admission stays closed throughout.
The outer preservation host begins finite-job cancellation and mirror,
discovery and native-peer close together before waiting for their cleanup.
It collects every drain outcome before propagating a failure, retaining the
storage/journal owner while any cleanup is pending.
That entire close is an owned shielded task, including storage/journal release;
caller cancellation cannot abandon it and failure permits a later cleanup retry.
Normal exit, Stop and close use one drained-owner reconciliation path. A failed
worker cannot rerun its own cleanup; shutdown retry removes its private request
only after confirmed drain and retains the prior approved resume intent.
Parent EOF stops the real controller and
native descendants. A bounded process-control executor per owned worker drains
independently of the two storage effect slots, so stalled archive mounts cannot
defer withdrawal of public participation. Disk cleanup remains owned until it
actually finishes. Live activity includes preparation/drain and is never a
public replica count.

Only explicit `ModelStoreServer.start()` consults a configured mirror's previous
running intent and separately approved exact unexpired standing grant. Host
construction and reads never resume. Finite runs never gain standing intent;
a saved grant alone starts nothing. Core close drains while retaining the prior
standing intent; user Stop clears it before signalling and records the disk's
pause after drain, so a stalled pause write cannot defer the network signal.
Core close also drains controllers before awaiting unrelated cancelled model
cleanup; that filesystem work remains owned until it actually finishes.
An unavailable disk still has Core's durable Stop fence. New actions refuse
while cancellation still owns work. Policy changes/new local selections clear
authority as appropriate; reboot or retry cannot reset resource reservations.
Deletion remains an exact stopped-owner, blocked/unpinned operator action.

The current Library release uses the existing finite routes. These dedicated
Core controls and standalone tools do not establish a native desktop package,
public-network anonymity, reachable replicas or independently operated custody.
Direct public PMF transport is refused; PMF's existing kit/Restore paths retain
their supported scope. See the API guide for exact request and lifecycle fields.

## Delegated capability inference

Explicit client-owned continuation uses `api/inference_continuation.py` and the
same chat/media adapter. Core checks detached proof shape, exact bytes and the
advertised same-provider relationship; independently registered client authority,
encrypted checkpoints and upstream execution remain capability-owned. Successful
receipts are exposed only after clean transport completion. Separate signed
receipt lookup never replays inference. Input half-close, collection and cleanup
failures withhold the receipt and return a bounded 503 uncertainty response.
Iterator cleanup is time-bounded and cannot skip provider cancellation when it
fails; caller cancellation still propagates. Streaming has no aggregate generation
cap; collected JSON retains a documented memory guard. Existing full-history
gateway clients keep their original contract.
Dashboard `store/chatContinuation.ts` owns a nonextractable origin-local
Ed25519 key in IndexedDB and validates public enrollment. Conversation metadata
retains only public scope, receipts and pending attempts. Chat independently
checks exact public history, including complete tool rounds and summaries;
uncertainty requires explicit recovery or abandonment. No management-session
cookie or private key crosses between Chat and a capability surface.

`store/chatCoordination.ts` serializes changed-field snapshot writes with a
transactional IndexedDB compare-and-swap check and, where available, a
same-origin Web Lock.
`skulk-chat-history-v2` owns canonical public history/receipts and committed
revisions; `skulk-chat-v2` localStorage is only a bootstrap cache, isolating
current history from legacy whole-snapshot writers. A separate per-conversation lock spans
preparation, generation, client tools and final persistence on HTTPS/localhost;
brief writes and long writer presence are distinguished. Ordinary private-network
HTTP retains transactional saves and per-tab ownership. Protected continuation
requires a secure browser context. Storage events adopt committed data after
pending local changes settle. Draft acknowledgment and recovery/reset controls
preserve explicit continuation custody across refusal and advertisement withdrawal.
Ordinary edits survive temporary database-open/transaction failures in process;
foreign deletion or model reassignment requires explicit selection and preserves
the draft. Cancellation before HTTP dispatch restores the preceding attempt,
while failure to restore retains the pending fence.
Conversation IDs keep their original model even when empty; substantive field
writes also compare that model identity. Receipt recovery rechecks the refreshed
public transcript while holding writer ownership before acknowledging custody.
Durable metadata adoption retains transient images/tokens/file bytes only for
unchanged messages in the same model; it does not persist those transient fields.

`store/chatDatabase.ts` upgrades that IndexedDB database to schema version two.
Canonical snapshots, document blobs and retained edits share one transactional
boundary. A resumable cursor copies one legacy blob at a time before retiring
the old document database; competing renderers cannot rewind the cursor or
reimport a collected blob. Snapshot publication validates new document references
and claims their staging lease atomically. Cleanup reads canonical and retained
references in the same write transaction as deletion. Unexpired foreign staging
leases survive cleanup; unused staging expires after one day. Unreadable
reference metadata aborts collection and preserves the bytes.

`store/chatRetainedEdits.ts` quarantines complete local conversation intent before
releasing its conflicting writes, allowing independent conversations to proceed.
Up to 64 retained versions remain until an explicit resolution; quota refusal
leaves unsaved intent in the current tab and never claims durable custody.
`ChatRetainedEdits` compares local and saved messages. An acknowledged fork
creates a fresh conversation from visible public history and document handles,
without continuation grants/attempts/receipts, opaque tool turns or origin
affinity. Adoption removes only the retained copy. Resolution and document
reference publication commit together, so a failed or competing resolution
cannot discard either version.


- **Delegated inference gateway (experimental):** `api/inference_gateway.py`
  adapts provider-neutral `chat.completions@0.1.0` and `@0.2.0` catalog/signature/stream
  contract into `/v1/models` and `/v1/chat/completions`. Direct owner authority
  precedes signing; capability-owned policy independently admits the request.
  Gateway keys stay host-local; `utils/runtime_files.py` supplies owner-only
  POSIX/Windows custody and durable complete-before-publish key creation without
  replacing a concurrent winner. Unsafe existing state is refused without key
  rotation. No account credentials or provider HTTP clients
  enter Core. Capability models are separate from mounted instances; chat reuses
  Markdown, function-call handling and mounted TTS. Discovery is local-host only.
  Version 0.2 keeps a signed body digest/length in control messages and transfers
  bounded UTF-8 request bytes through the existing bidirectional provider media
  path. It preserves model IDs and independently authorized provider admission;
  native text/vision adapters refuse document parts before normalization.
  V2 model features separately declare text-file and PDF input. The dashboard
  follows those serving-path claims; submitted documents live in browser-local
  IndexedDB with handles in persisted conversation metadata. Request-scoped
  hydration preserves original bytes across turns without putting files into
  localStorage, replicated State or logs. Missing/unsupported files stop sends.
  Up to eight cached catalogs are read concurrently under five-second individual
  and six-second aggregate deadlines, including managed-owner validation overhead
  and retaining completed results. Overlapping callers share that read, including
  queue time in its budget; later callers always read afresh. Transient overload
  or provider errors allow at most three cached-read attempts inside the same
  budget; successful withdrawal is immediate and generation is never replayed.
  The macOS manager uses launchd `Interactive` scheduling in both scopes, so
  owners, children and isolated schema workers inherit responsive CPU/I/O policy.
  Only the exact prior generated `Background` unit is accepted for scheduling
  migration; unrelated definition changes remain refused.
  Cached empty-input unary metadata may opt into `skulk.admission=metadata`
  with supporting SDK owners. Its separate bounded slot and control connection
  keep discovery independent of stream media without stale availability caching.
  Workloads retain fail-fast admission; identity, deadlines and capability-owned
  authorization remain enforced.
  Stream cleanup owns cancellation and
  local receiver retirement before the first assistant-role event is yielded.


### Managed declaration metadata bounds

`extensions/managed_limits.py` separates rich declaration metadata from ordinary
calls: one managed application may declare sixteen capabilities, descriptions
and exact selected contract reads use 512 KiB response envelopes, and an
individual selected descriptor is bounded to 256 KiB. Signed runtime metadata
uses a separate 512 KiB bound consistently through download, review, staging,
recovery and installed inventory. Catalog and registration summaries accept
sixteen declared operations. Ordinary invocation frames, settings, credentials,
manager requests and binary media retain their own existing limits.

One owner may report at most sixteen application nodes and 128 total capability
contracts, within the discovery byte bound. Refresh refuses an oversized
aggregate before reporting availability and withdraws readiness until a valid
inventory returns. Discovery, dynamic dispatch and host callbacks share this
aggregate bound, preventing a ready owner whose contracts cannot be dispatched.

Expanded SDK manifests require a compatible Skulk 2.0.3 reader. Deploy readers
before publishing larger signed records; declared contracts and successful
metadata verification do not establish live provider readiness or authorize
execution. Legacy descriptor revisions and signed identities remain unchanged.

Catalog protocol 3 carries the expanded identifier count at the separate
`catalog/catalog-v3.json` address. Protocols 1 and 2 keep their original eight
identifiers, and the publisher maintains a signed legacy `catalog/catalog.json`
projection. Version filtering follows whole-catalog validation, so a release's
version requirement cannot protect an older catalog parser. Updated built-in
Store readers prefer v3 and fall back only on an initial 404 before accepting
it. Invalid signatures, malformed data and other failures never downgrade.
Acceptance atomically switches the source and retains both histories; a v3
revision below the accepted legacy revision is refused. Restart, a failed
retained-document write or returning from a private catalog cannot restore
legacy fallback. Introduce both catalogs using existing releases, deploy the
reader, then publish expanded releases.

Native-aware catalogs use protocol 4 at `catalog/catalog-v4.json`, signed over
`skulk.catalog/4\0` followed by canonical catalog claims. Native entries retain
runtime protocol 5, release protocol 3, the full managed/2 manifest revision,
the exact kernel source/version and profile cohort, and all declared processing
domains (`local`, `private_site`, `external`). Installation compares these
facts and the callable and management summaries against the independently
verified runtime. An older listing cannot describe a runtime-five application.
These facts establish discovery and consent, never caller or execution authority.
The same authenticated binding is retained in release reviews for recovery,
so catalog, retry/finish, direct-source and terminal consent can present the
processing locations and full declaration and ABI identities before acceptance.
The built-in reader probes v4, then v3, then the original catalog within one
bounded request. Only a genuine 404 before accepting a version allows fallback.
Accepted version and revision floors survive restart, failed document retention
and private-source switches. Existing catalog schemas and signatures are unchanged.

### Native ACE model contract

Native ROCm requests synchronize the selected device and release unused Torch
allocator cache before beginning the next admitted request. Live model tensors
and the fixed memory ceilings remain in force. Request-entry reclamation cannot
release cache accumulated later in a long edit. Before readiness, the candidate
ROCm adapter therefore installs a public forward pre-hook on that resident's
VAE encoder, synchronizing and returning unused blocks before each original
encoding window. Inputs, parameters, codec math, window size and overlap remain
unchanged; CPU, CUDA and Metal handlers do not install this hook. Candidate
package availability remains separate from exact-payload hardware acceptance.
Each exact inventory package resolves its own pinned producer revision. An AMD
repair can therefore advance the ROCm object while retaining the five already
qualified CPU/Metal/CUDA objects and their original source provenance. Inventory
CI reproduces each profile from its own source and matches the full descriptor
before publication.
A native process failure is
drained before its bounded, escaped stderr tail is attached to the private runner
exception's traceback notes; shared startup failures and public job failures stay
path-free. Device-ceiling diagnostics include the observed allocation and the
admitted byte ceiling.

Native ACE base cards preserve `TextToMusic` and `MusicEditing` as intrinsic
tasks. Their `[music.native]` profile binds the primary safetensors/config/latent
selection and independently pinned text encoder/tokenizer and audio autoencoder
bundles, with complete identities, sizes and loader roots. Model-repository Python
is excluded; the runtime owns its implementation. `/v1/models` reports intrinsic
variant, edit modes, part classes and native audio geometry. This is distinct from
the audio.cpp GGUF artifact contract. Placement filters these native profiles out
of existing runners, and worker startup rejects incompatible legacy/manual
assignments explicitly. A card reader does not establish native execution or a
new editing API. Absent native metadata preserves existing signed music bytes.
`ModelCard.native_music_artifact_sources()` groups the complete data closure by
exact repository/revision. Shared encoder/VAE sources transfer once as a required
`music_component`; primary-source roles join the base transfer without replacing
their loader roots. A base store Download completes only after every required
source is verified. Installed sidecars, offline cache checks and preservation
export/recovery use the same exact selection; missing components fail the request
without stopping the download coordinator. A fixed receiver-owned preservation
notice may accompany these data files; arbitrary repository files remain excluded.
Byte custody does not advertise native runner readiness or remove placement guards.

Each external native source has a data-only alias hashing its repository,
immutable revision and complete grouped bundle identity. This key is shared by
in-flight deduplication, store/staging paths, peer admission and preservation
mapping. Exact data-equivalent owners can reuse it without rewriting the retained
owner's card; each primary card independently supplies trust, loader roots and
licenses. Different selections cannot share a task or mix files in one generation.
Native primary transaction directories also bind their complete source group.
Verified matching files can be linked into independent generations after original
object-pin checks; deleting one alias does not delete another's directory.
Legacy repository aliases remain exact-data read candidates and are blocked by
deletion tombstones. Source resolution runs outside the coordinator event loop,
including cached completion checks. Missing required files invalidate success;
failed/cancelled replacements leave the previous canonical generation registered.
Native completed-cache admission verifies retained digests and original object
pins in a worker thread under the canonical publication fence. In-progress
requests still deduplicate by exact selection. A shared source's retained owner
is provenance: deleting that model preserves surviving owners' source discovery
and preservation; deleting the source alias itself blocks automatic resurrection.
Cache verification waits for the publication fence and hashes outside the short
download-admission lock, then rechecks the selected status before returning.
Unrelated admission and active-transfer cancellation remain available. Cancelled
verification drains its file thread before releasing that fence. Pinned existing
files are checked against their original object identity during download reuse:
online retries replace corrupt bytes; offline reuse refuses them.
Capacity admission verifies selected immutable pins before treating a same-size
target as complete. Zero-byte members require an existing regular file before
hash verification; absent empty members are created by the normal downloader.
HTTP metadata must explicitly declare a nonnegative length; zero-byte Git/SHA
objects are valid, while missing or invalid size headers remain rejected.
Repairs cannot credit blocks retained by other hardlinks.
Cancelled capacity checks drain before the transfer fence is released. Verified
shared native cache reuse restores missing adjacent installed-card records from
the original indexed owner, including companions reached through a cached base.

### Native music editing job contract

`shared/types/music_edits.py` defines closed, discriminated Add a part, Repaint
and Continue inputs. Requests describe ranges in the measured original WAV's
sample clock. Starts floor and ends ceil onto the native 48 kHz grid using
integer arithmetic. Continue extends beyond the complete source; in-place edits
retain its exact duration. Model-card modes, part classes, lyrics rules and the
120-second ceiling constrain resolution. The accepting API owner supplies and
persists one seed before dispatch; a restart never rerandomizes accepted work.

`MusicEditing` commands/tasks carry immutable source geometry and digest, model,
caption, lyrics, seed and resolved native extent. Original/result bytes and local
paths stay outside replicated State. Master admission shares pending reservations
between native generation and editing until indexed events apply. It requires a
complete single-host model, idle `RunnerReady`, and the placed backend/build in
current node resources. An installable package cannot satisfy that gate.

`api/music_edit_jobs.py` owns a bounded durable edit index. Both it and separation
use `api/media_job_storage.py` for exclusive lifetime ownership and durable file
replacement. Uncertain writes fence reads until reopening. Completion requires
the correlated native manifest, render finish, independently verified and synced
local WAV, and a drained return acknowledgement. Restart fails interrupted jobs
without replay. `api/music_edit_media.py` uses the existing WAV assembler in a
separate private root, checks PCM24/stereo/48 kHz geometry, size, digest and peak,
and rechecks completed content on adoption. Results retain the 64 MiB/24-hour
bounds; failed deletion retains its capacity charge.

The edit API bounds placement to 45 seconds, the placed job to two hours to
accommodate CPU execution under the native runner's hard deadline, and
post-render delivery to five minutes. Expiry cancels the same accepted task,
drains partial media and retains failed metadata without replay.
`NATIVE_MUSIC_RENDER_SECONDS` also supplies the native process's existing typed
cooperative timeout, avoiding a lower inner cutoff without changing its package.

Both edit and separation metadata consumers retain the native task until the
verified output acknowledgement drains (all four acknowledgements for stems).
Render metadata closes only its receiver; it cannot emit `TaskFinished` while
the worker still owns result delivery. Failure and cancellation submit
`TaskCancelled` before stream finalization so task deletion cannot race the
still-running producer.

The encoded source owner and crash journal accept read-only audio-task protocols
so actual strict music tasks reuse separation's four-source bound and reader
fences. Native result reclamation is injected per owner; ACE must supply its own
ownership-aware result cleanup. `AudioInputReceiver` shares the admitted-source
handshake while concrete separation/edit receivers keep their own task selectors
and payload roles. `api/audio_uploads.py` and `audio_source_delivery.py` share
bounded multipart parsing, spool closure and joined, hashed original delivery.

`api/music_edit_api.py` registers six `/v1/music/edits` routes before the legacy
dynamic music-ID route. The host applies its existing authentication boundary;
the operator gateway requires inference scope for this route family. Closed
request schemas are embedded in multipart OpenAPI metadata. A path-free
`MusicEditingChunk` carries native provenance on DATA; `music_edit_source` on
VISION_MEDIA and `music_edit` on OUTPUT_MEDIA carry addressed original/result
bytes. API queues, generic cancellation, task failure and session replacement
all include edits. Reverse ACK/cancellation sends run outside the result actor
lock, and source/control drains retain admission until joined. Local routing
filters reverse ACK echoes to prevent same-node rendezvous deadlock. The same
role filtering covers generation's `music` purpose: only APIs consume WAV
frames, and only Workers consume `accepted` and `cancelled` controls. An
unrelated receiver cannot hold the other role's zero-buffer delivery; transport
failures remain visible to both roles. Video/thumbnail subscriptions retain
their existing admission. Native
resident/worker activation and Studio integration remain acceptance-gated.
Cancellation submits its bounded `TaskCancelled` attempt before stream
finalization can publish `TaskFinished`. A durable-index uncertainty fence
cancels accepted work from retained identities, stops that service's sweeper and
returns actionable HTTP 503 responses; unrelated host API tasks remain running.
A separate bounded cleanup actor retains accepted identities and admission until
original and partial-result stores both drain. It does not read the job index,
so filesystem retries continue after an index fence retires the job sweeper.
Terminal metadata and repeated cancellation cannot discard that ownership or
resubmit native cancellation. Original-only cleanup preserves completed WAVs;
delete returns 503 and keeps metadata while physical removal remains pending.
The media owner also retries known content orphaned by metadata eviction and
refuses startup readiness if best-effort orphan deletion left unaccounted bytes.

### Native ACE package and process boundary

`packaging/skulk-ace-step/` defines a separate Python 3.12 package family; Core
and capability applications retain their own Python environments. The sealed
format includes exact interpreter/dependency archives, a selected pinned library
source inventory and explicit owned source-override provenance. Three reviewed
implementation modules belong to that runtime, not the model repository. The
shared `provisioning/demucs_package.py` verifier/bootstrap recognizes the two
built-in audio layouts and checks their source/namespace ownership. Demucs cache
preparation independently refuses an ACE package even when feature names match.

Native package publication reproduces the fixed inventory's adapter Git revision,
not whichever newer Core reader is being validated. That revision is part of
the sealed payload identity. Explicit inventory builds compare both independent
archives with the six reviewed package pins and retain hosted provenance. A
separate same-source publication operation requires the complete fixed set,
original sizes/digests, successful trusted workflow and hosted attestations,
then reuses the append-only engine index publisher without rebuilding. New
package availability does not advertise a ready device, load a model or grant
hardware qualification. Model artifacts remain independent downloads.

Before loading a model, the native CLI's distinct `--probe` mode executes native
library math without model configuration, paths or downloads. Its strict
`NativeMusicLibraryProbe` receipt identifies the actual installed payload and
executed device/precision policy. It is separate from `NativeMusicReady`, which
additionally binds model identity and observed loaded components. CUDA policy
uses BF16 from compute capability 8 and FP16 before it, including when Torch
reports emulated BF16 on earlier hardware. Explicit unavailable lanes fail.

Native library preparation uses `provisioning/ace_step_runtime.py` and
`ace_step_manager.py`. They retain exact package/payload pins, verify the complete
cached interpreter and import tree before execution, and run the same weights-free
probe under the install guardian's existing session/fence. The resident CLI is
not nested inside that guardian. `demucs_runtime.py::SealedRuntimeCache` and
`native_runtime_manager.py` share publication, cancellation, retained cleanup and
observation lifetime with Demucs, whose CPU/Metal policy stays unchanged.
Candidate availability does not appear in `engine_builds`; only successful actual
preparation does, and loaded-model readiness remains independent.

Native ACE and separator package preparation classify their known disk-reserve
refusals into a path-free public error asking the operator to free worker storage
and retry. The ordered completion remains unsuccessful with no ready resources;
unknown exception details remain in worker logs. A fresh request can retry on
the same preparation owner after capacity recovers.

Trusted storage profiles bound complete packages/installed trees to CPU 1/4 GiB,
CUDA 4/8 GiB and ROCm 3/10 GiB. GPU dependency archive members are capped at
768 MiB and expanded members at 1 GiB. Installed accounting includes both retained
nested archives and expanded imports. Manifests cannot raise these Core-selected
bounds. The ROCm raw Linux target makes no inferred complete GPU-library libc
claim; its independently known Python 2.28 requirement is still enforced.
The producer has separate exact CPU, Linux x86_64/ARM64 CUDA and Linux x86_64 ROCm
inputs. The pure ROCm metapackage records original source/tool/epoch/target pins
and is reproduced twice by `build_rocm_metapackage.py`; runtime installs only its
sealed wheel. Its producer tool is independent of runtime dependencies.
Only the fixed ROCm producer traverses declared dependency extras; each active
extra must have a complete exact wheel closure. CPU/CUDA still refuse extras.
The six native CI jobs cover three CPU targets, two Linux CUDA targets and Linux x86_64
ROCm, with matching variant selection in the producer, stager and verifier.
Hosted GPU-package jobs run CPU boundary checks; real accelerator probing and
model qualification remain separate. Actual ABI/loader/device qualification remains required. These
definitions do not yet register native worker placement or published inventory.

Core observes and journals the private workspace, requests and loader inodes
before admitting native writes. The model view is `workspace/loader`; results
remain under `workspace/requests` with independent per-request receipts. The
child requires the exact owned directories, an empty loader at initialization
and an empty Core-created result inode at request admission. It never infers
ownership from a plausible pathname or from completion after the writes.

`worker/runner/ace_step/workspace.py` retains an inherited service fence across
native execution. Only actual process-group drain or successful exclusive fence
acquisition permits loader recovery. It validates the complete bounded view
before deleting known partial model copies and private cache files; unexpected
names, replaced inodes, links and incomplete removal refuse recovery. Results
awaiting transport are neither walked nor removed by loader cleanup. Additional
loader disk reservation accounts for all fourteen selected model files, three
reviewed code copies capped at 2 MiB each and 256 MiB of dynamic caches; these
disk bounds do not estimate resident or peak inference memory.

The separate Core `ace_step/process.py` verifier checks private file ownership,
bounded complete metadata, request/model/build/seed/execution lineage, actual
PCM24 WAV digest/geometry/peak, the original WAV and aligned FLOAT conditioning.
It does not repair or truncate files. Native attenuation is recorded provenance,
not a property inferred from the finished waveform. These owned components
remain distinct from complete Worker/bootstrap activation and installed acceptance.

The Core resident supervisor in `ace_step/resident.py` takes the prepared workspace
and starts one dedicated native session with inherited service/source-reader
fences. It verifies model/payload/component readiness before exposing its ready
receipt, admits one call at a time with contiguous sequence/correlation, and
separates coalesced progress from bounded non-dropping terminal capacity. Its
control writes are nonblocking and obey an absolute deadline; bounded private
stderr is retained independently. Calls and idle supervision recheck actual
process liveness, while an injected resource guard can retire loading/inference.
Cancellation or failure drains the actual group and joins both pipe readers
before removing the current partial result and temporary loader copies. Failed
drain/deletion retains the owner for retry. Prior completed output and receipts
survive cancellation, model close and subsequent loading; only independent
delivery/custody owns their eventual removal. This process owner still needs the
Worker preparation, shared peak-memory admission and Studio execution integration.

`shared/models/native_music_layout.py` reads the optional all-three-role
`music.native.tensor_layouts` contract. Counts and prefix digests describe exact
serialized objects, not a universal memory requirement. The bounded projection
retains scalar/empty tensors and refuses malformed shapes, duplicate keys,
overflow, holes, overlaps and unindexed trailers. Absent metadata is omitted from
serialization, preserving existing card identities. The data identity in
`native_music_runtime.py` binds all three selected repositories, revisions,
loader roots and file pins, independently of aliases, attribution corrections,
header metadata, runtime build or tested hardware. Its execution policy binds
the actual library probe and component dtype/device settings, two CPU threads
and the card/global duration ceiling. Floating tensor state is projected at
those effective precisions; unknown buffer/packed semantics stay unknown.
Neither that projection nor the policy is a complete peak-memory estimate.

The Core `ace_step/artifacts.py` observer rehashes every selected data file with
bounded reads and cancellation checkpoints, including Git blob framing for
metadata pins. Relative ancestors and final files are opened without symlink
following; normal store hard links remain eligible. Header projection follows
complete-file integrity and must agree with card/admitted facts. It neither
imports Torch nor mutates model-store files. The native loader independently
verifies its fresh copies before reading them.

`ace_step/model.py::NativeMusicModel` binds one complete rank-zero single-host
assignment, exact prepared runtime/build and `native_music_policy` captured on
the shard. File/header/precision drift fails before loader creation or spawn.
Absent optional header facts may be refined by verified observations without
changing the admitted execution policy; declared geometry still must match.
Loaded readiness must still match actual model/payload/component execution.
One model actor covers inspection, result pre-write ownership and inference;
concurrent close requests stop inspection and wait for that actor, preventing
late spawn after shutdown. A separate short readiness handover joins an existing
idle poll before submission; polls during inference use the last observed
readiness instead of competing for the resident's request actor.
Only closed `MusicGeneration`/`MusicEditing` fields
reach the native protocol. Generation requires an already resolved seed; edits
reverify the worker-private original and retain exact resolved native frame
coordinates. Completed results remain in independent delivery custody; failed
unsubmitted cleanup and native drain retain handles for retry. Failed pre-write
preparation reclaims only its new empty directory and matching receipt.
Failed rollback fences the
model and retains the original parent/child identities for close retry;
replacement directories or new content are preserved. This adapter is
responsible for retaining that empty-result fallback until successful resident
completion; early resident refusal cannot leave a handover gap. Close drains the
resident before attempting fallback reclamation. This adapter is not yet
activated by Worker placement. Native placement guards remain until
shared peak-memory admission, resource publication and media execution are wired.

The separate `ace_step/runner.py::Runner` connects a validated model binding to
the shared runner dispatcher. Generation and editing share one active request
and at most four admitted waiters. Load and warmup observe the actual resident;
idle readiness is checked again after each task. Cancellation or native failure
drains the retired binding before a factory supplies a fresh unloaded lifetime
for the same placement. Failed replacement withdraws readiness after the task's
terminal event, preserving completed renders already handed to output custody.
The runner independently checks completion correlation, operation, seed and
model/payload identity, and publishes only typed metadata. Closing a model never
recursively removes completed result files. Worker placement does not yet supply this lifecycle adapter with its private
prepared context. Preparation, shared peak-memory
admission and end-to-end media execution remain required before activation.

The native CLI arms a detached custody guardian before importing Torch or
starting native threads. It retains the inherited service/source locks even if
Core and the native leader both die; descendants need not preserve descriptors.
An unreaped anchor in the original group prevents numeric group identity reuse.
The guardian drains actual live members before releasing ownership. Core also
waits for EOF on its private drain pipe before recovery; an uncertain or stalled
drain retains files and locks for retry, including after the leader was reaped.

The native CLI owns one loaded model and accepts bounded contiguous private
requests. It verifies all three data components before importing constructors,
probes the explicit compute lane, and observes each component's loaded device and
precision. Canonical conditioning preserves the original WAV and records any
headroom attenuation; the real upstream source tensor must equal the complete
canonical samples. Generation, LEGO addition, repaint and padded-tail Continue
use a closed adapter. PCM24 WAV/result metadata are exclusively written and
synced before completion. Media remains in private files, never control frames.
Conditioning adds only a zero tail to the pinned codec's 1,920-sample grid and
records `conditioning_padding_frames`, separate from Continue's intentional
extension. Original samples and requested edit ranges remain unchanged. Only
the tail from that exact aligned extent or the decoder's 128-latent minimum
(5.12 seconds) is removed after validating the whole tensor. Metadata records
the removed frames; other length mismatches fail.

Before readiness, the native adapter binds only that resident handler's source
encoder to at most 15-second windows (720,000 samples), or 10-second windows
(480,000 samples) for explicit ROCm policy, retaining the pinned
2-second overlap-discard algorithm and any shorter explicit window. This avoids
upstream's 30-second choice based on total GPU capacity rather than the admitted
instance workspace. Codec computation and the full source clock stay upstream;
the class and other handlers stay unchanged. The same instance's typed decoder
binding caps each window at 256 latent frames (10.24 seconds), preserving shorter
automatic and explicit windows, upstream overlap/discard assembly, offload selection, CPU
fallback and the stricter MPS clamp. Native automatic sizing is re-evaluated on
every decode, preserving its 128-frame low-memory/failed-query fallback. Global
free GPU memory cannot authorize a
larger window than this instance's workspace. The full output clock and live
allocation guard remain unchanged. Long-edit memory fit and fidelity require
execution against the exact new payload; the bounds grant no qualification.

The native ACE reader pins ROCm build5 from its independent producer revision,
retaining all five CPU/Metal/CUDA build3 objects and their original producer.
Build5 uses wheel build tag `5` and matching `Build: 5` WHEEL metadata for both
request-boundary and per-encoder-window ROCm cache release and the 10-second
encoding bound. Original untagged and build1 through build4 archives retain their
immutable identities; the reader admits only these forms and build5. Exact
inventory hashes select bytes. Source selection does not publish a package,
establish hardware qualification or advertise ready model capacity; the normal
verified preparation, device probe and placement gates still apply.

Any native request/protocol failure retires the model. A cooperative upstream
timeout can leave an inference thread active, so the CLI terminates its dedicated
process group even when the control pipe has closed. Parent loss also terminates
that group. The supervisor must drain it before cleaning partial files. Package
builds and library/process checks do not register a ready Core engine, remove
native placement/startup guards, or add an HTTP editing route. Native model-byte
custody has the separate source-group lifecycle above; engine preparation and
runner integration remain separate boundaries from this package format.

### Native music load context

`ace_step/context.py::NativeMusicRunnerContext` retains the prepared package,
private roots, inherited source-reader fence and required live resource guard
for local spawning. Its unloaded wrapper resolves complete installed source
groups only at `LoadModel`, after ordinary downloads, and requires the primary
installation to match the exact card. Source resolution and native loading
share one bounded cancellation/deadline budget.
Worker load preflight uses that same recorded primary-source resolver off the
event loop, accepting a verified installed generation without requiring a
generic normalized-name alias. Missing or stale primary records refuse dispatch;
deferred loading still resolves and verifies the entire source group.
The native process and
its guardian inherit the existing reader lock; closing Core's duplicate cannot
release files while those descendants still run. Close permanently retires a
wrapper and retains failed cleanup for retry; the runner must create a fresh
unloaded replacement. Bootstrap accepts this private context only for native music; the supervisor
retains its reader until process exit and routes edit completion alongside
generation on addressed DATA and media callbacks. MusicEditing participates in
the same acknowledgement, cancellation and terminal lifecycle as generation.
Worker preparation does not yet supply this context or advertise native
capacity. Existing audio.cpp execution remains separate.

The built-in ACE and Demucs preparation controllers share one bounded
asynchronous lifetime in `worker/native_runtime_preparation.py`. Queue time
consumes the original deadline; cancellation joins the native thread, and a
failed drain remains owned for retry. The ACE manager's `library_probes()`
snapshot exposes current path-free device/precision receipts and withdraws
them on failed revalidation or shutdown. The additive
`NodeResources.native_music_probes` contract rejects a receipt that disagrees
with its ready backend or engine payload. A library probe supplies math facts
for later admission. Empty observations are omitted from telemetry so inactive
native support does not introduce an unknown field to older strict readers.
The probe is neither a loaded-model receipt nor a memory-fit decision. Worker
publication and placement consume it through the explicit preparation and full
phase-admission paths below.

### Native music memory policy

The native policy binds `memory_policy_version = 1`.
`shared/models/native_music_memory.py` computes separate loading and forward
reservations for host memory and one selected device. It includes all three
component casts, temporary FP32 encoder/VAE copies, libraries, bounded original
and result buffers, and upstream's temporary CPU VAE decode fallback. The forward
workspace allowance is unqualified conservative policy: at least 2 GiB, scaling
to 8 GiB at the mounted 120-second ceiling. It requires measured peak validation
before release claims. Missing or nonfloating header facts retain explicit upper
bounds and can be reassessed from complete verified objects without a model or
hardware compatibility ban.

Unified admission combines distinct simultaneous allocations within each phase
and takes the larger phase. It does not add independently timed host/device
maxima. The shared reservation helper caps observed free capacity by total
commitments and subtracts the still-unallocated peak of every pending or loaded
instance from the free reading. A loaded state is not an allocation receipt:
`NativeMusicMemoryReservation` credits only verified exclusive host/device or
unique shared physical allocations included in the exact same capacity snapshot.
Absent or stale allocation facts reserve the full peak conservatively; a
resident model retains its future forward workspace even while idle. CPU never borrows VRAM, and GPU
execution must satisfy host staging/fallback capacity too. Native model load
recomputes the projection from verified selected files and refuses a larger
phase before opening its workspace or starting native model allocation.

The package's `memory_probe` reports a timestamped
`NativeMusicMemoryCapacity` alongside its library math receipt. CUDA/HIP query
the native runtime's actual device zero and its driver-reported memory topology;
another GPU's maximum or total cannot fund this model. MPS reports its own
working-set limit and the single physical host pool. Cache preparation requires
a sampled receipt. Shared admission requires data no more than two minutes old
and allows at most thirty seconds of forward clock skew. Worker preparation and
ordinary/exact placement consume this actual observation. Continuous resident
resource publication uses the owned native process's existing memory frames.

The separate `live_resource_guard` package feature binds the admitted
`NativeMusicMemoryBudget` into the actual native process. A synchronous sample
must pass before loading begins. The observer continues every half-second while
loading, generating and idle, measuring the native leader's RSS, CUDA Torch
reserved allocation, MPS driver allocation on Metal, ROCm process-owned DRM
buffer totals, and raw physical capacity. ROCm binds its actual HIP device zero
to kernel PCI/client identities and counts every requested memory region,
including driver workspaces and nonresident buffers. Duplicate descriptors use
conservative per-region maxima for one client; distinct clients remain counted.
Incomplete or ambiguous sensing fails closed. This independent allocation
query avoids the Torch allocator-statistics lock during decoder convolution;
allocation ceilings and heartbeat deadlines are unchanged.
The same portable fit policy is used by Core and the isolated process. Admission
normalizes pressure headroom once before reservations: up to 512 MiB for host
and shared memory and 256 MiB for the device, capped at 5% of each small pool.

Once resident, the guard enforces process allocation ceilings and current
pressure floors. It does not charge the whole future workspace against free
memory again. RSS is not an exclusive allocation credit, nor is RSS plus GPU
allocation a measurement of unique physical pages. Unified RSS uses the
simultaneous physical phase ceiling; shared pressure is checked independently.
Actual peak and sustained workload qualification still reassesses the estimate.

The native process retires its private group if sensing, limits or control
egress fail; closed diagnostics cannot prevent retirement. Core keeps only the
latest private memory frame, validates its process, payload, device and sequence,
requires a sample before readiness, and checks five-second freshness after
waiting for a terminal. Startup allows thirty seconds for initial sensing.
Native control writes are serialized and fail if the owning reader does not
drain within two seconds. Resource frames carry no media and never enter State
or the event log. Existing guardian custody remains until actual group drain.
Current pre-guard candidates must be rebuilt before engine inventory activation;
this process wiring alone does not enable Worker placement or music capacity.

The Worker now connects a separate `NativeMusicMediaOwner` to task creation,
snapshot recovery, addressed input/output and shutdown. Before native generation
can dispatch, it reserves a durable writer intent even though there is no
uploaded original. Edits wait for the verified `music_edit_source` handshake.
Both use four shared source/result journal slots and captured local reader roots.
A replacement Worker fails uncertain jobs instead of silently repeating an edit;
old originals and results remain until their inherited reader fence drains.

The native result producer verifies complete PCM24 stereo 48 kHz WAVs, then sends
bounded `music` or `music_edit` frames. Reverse acknowledgements must match the
owner, model, role and an emitted terminal. Even a synchronous same-node ACK
cannot remove files before the sender returns. Failed cleanup keeps its slot.
The API may retire execution after terminal DATA while addressed WAV delivery
is still pending. Removing that completed task does not cancel a registered
result's independent bounded media custody; explicit failure, cancellation and
verified reverse control still do.
This path preserves the existing audio.cpp, speech and separation contracts.

`NativeMusicHostGuard` is the spawn-safe outer callback: immutable admitted
ceilings and physical host identity, with fresh child/host/RSS checks on every
bounded poll. It captures no Worker State and imports no native libraries.
The private native observer remains responsible for actual GPU allocation and
heartbeat observations. Both owners use Core's reclaimable file-cache Mach
semantics on macOS, from a one-second-bounded `vm_stat` snapshot with psutil
fallback. RSS still earns no exclusive physical allocation credit.

Native library preparation uses an explicit ordered barrier. `PrepareAceStep`
names a fixed complete-package digest and device; the master emits
`AceStepPreparationRequested` with a thirty-minute absolute budget. The Worker
verifies the package and actual compute lane off its event loop through its
persistent cache/controller. Offline mode reuses verified cached bytes only.
Completion binds the original request/package/device and carries either fresh
verified resources or an actionable bounded failure. The master checks the
fixed payload before making those resources available to placement.

Periodic Worker advertisements use the same owner and derive builds and native
probes from one locked observation snapshot. Merely installable CPU/Metal,
CUDA or ROCm packages never become ready backends. Failure leaves unrelated
engines intact, and shutdown drains both native preparation controllers.

At Worker startup, one owned background task rechecks retained ACE and Demucs
libraries so ordinary restart restoration can see freshly verified backends.
Each engine has a 120-second total budget. Discovery reads only exact eligible
fixed-inventory archive paths; it neither scans arbitrary installations nor
trusts completion receipts. Full byte and actual-device verification always runs
offline, including on online nodes. A clean base installation therefore remains
engine-free. Missing, corrupt, incompatible or capacity-blocked caches produce
diagnostics and remain unready; startup never downloads an engine to repair them.
CPU is rechecked after Metal when they share one archive, so a failed Metal probe
cannot withdraw the final CPU fallback. Resource publication follows verification;
ordinary placement, model loading and native memory admission remain required.
Shutdown joins cache discovery and native work before releasing their owners.

Native loader recovery recognizes the pinned service's exact timing-cache file
`.cache/acestep/progress_estimates.json`, with a 1 MiB file cap inside the existing
256 MiB combined cache allowance. Other `.cache` contents remain unknown and
block cleanup before deletion. Inherited reader/service locks and inode checks
still protect live loaders; request results and their receipts remain separate.

`AceStepMountPreparer` connects the public ordinary/exact mount routes to this
ordered barrier. Genuine OS/CPU and generic device requirements choose fixed
package candidates. Installability never counts as readiness. Four requests may
wait per accepting API, with one absolute thirty-minute deadline across every
candidate, send, command queue and verification. The Master refuses expired or
unknown-profile requests and caps long direct requests without renewing an
earlier deadline. The result must match request, API, worker, package digest and
device, then pass the shared actual complete memory assessment. Placement gets
these ordered resources even if a lossy older telemetry packet arrived later.
Failures return actionable mount diagnostics and retain other worker engines.

Typed native ACE profiles identify intrinsic `ace_step` compatibility without
changing immutable card bytes or requiring empirical qualifications. Engine
vocabulary has exactly CPU, Metal, CUDA and ROCm lanes; native Vulkan is absent.
GGUF music stays on audio.cpp, and native ACE cannot receive unrelated cards.
Native platform filtering admits only these explicit lanes for the exact native
artifact contract, with current fixed payload/probe and full phase admission.
Installed platform and music acceptance remain separate from these connections.

The pure shared native assessment now combines the current pinned library's
actual math and timestamped device-zero observations with all existing placement
commitments. It applies physical pressure headroom once, holds an idle native
model's complete future workspace, and charges shared GPU storage when assessing
a CPU-only target. Other engines retain their concrete-shard footprint policy;
unknown topology earns no host-memory saving and unknown RPC partitions cannot
be invented. The exact unchanged Worker creation may exclude itself to avoid a
duplicate reservation. Raw physical capacity remains separate from reserved
capacity so the live guard does not compare a reduced ceiling to host identity.
Automatic and exact Master placement use this assessment against raw native
observations and all pending, Steward and indexed commitments. Generic reserved
RAM/VRAM inputs cannot charge the native workload again. Exact callers cannot
invent a smaller policy or split an unshardable native model. Other model
placements reserve full native phase costs, including idle future workspace and
discrete-GPU host staging. Missing restored policy refuses the affected pools;
GPU coexistence is capped by the native runtime's actual device zero rather
than another/larger GPU or an additive shared-memory carve estimate.

Worker creation refreshes the exact library/math/memory observation off-loop
before acquiring the native media reader fence. Under the staging transition
lock it rechecks current authoritative placement, trust, runtime ownership,
policy and complete commitments, excluding only this exact creation owner.
The real supervisor receives an immutable live host guard and lazy native
context, so a first mount can still download model sources through the normal
lifecycle. Failure or cancellation before custody transfer closes the fence.
Removal or snapshot replacement cancels its owned preparation request.
These source connections do not establish installed music/platform acceptance.

The resident reader forwards each validated memory frame through bounded,
non-blocking local diagnostic IPC. A full channel drops a sample without
blocking inference; later samples can refresh it. The supervisor requires its
actual runner identity, native payload/device, fresh native and local clocks,
and a live runner process. It retains one transient observation, with no phase
transition, flight-recorder entry or replicated event. Periodic Worker gathering
uses it only while the same authoritative instance and verified library remain
owned, and only when physical host/device/shared totals and topology are
unchanged. RSS and allocator counters never grant allocation credit. A dead,
stale, foreign or withdrawn owner cannot republish native capacity. Cold or
expired placement repairs require the mount preparation barrier and return
actionable pending diagnostics instead of promoting installable packages.

### Native separator fixed-inventory promotion

The separation package workflow distinguishes current-source verification from
explicit fixed-inventory reproduction and same-source promotion. Only the latter
builds `DEMUCS_ADAPTER_REVISION`, verifies all three original CPU archive/payload
pins and emits hosted provenance after the existing offline/cache/model/resident
checks. Separate producer and current-controller checkouts preserve immutable
package identity while exercising the current installation and execution seam. A separately dispatched publisher requires successful same-workflow,
same-repository, same-source candidates from initiative-merged reviewed source.
The shared bounded archive selector checks every fixed filename, size and digest;
the Demucs CLI selects three profiles and the ACE CLI retains six. Hosted
workflow/source attestations precede the serialized append-only engine index
writer. Publication never rebuilds bytes and still requires complete public
readback and the private ledger. Model weights stay separate, and package
availability is not loaded readiness or empirical hardware/music qualification.

## Explicit node-download retry

The operator-authorized `POST /download/start` dispatches `RetryDownload` on
`DOWNLOAD_COMMANDS` after validating exact catalog truth. This distinct typed
variant preserves the existing `StartDownload` wire shape and automatic planner
semantics. `DownloadCoordinator` consumes only a same-artifact terminal failure
for an explicit retry, clears that attempt's progress throttle and starts a new
attempt identity through the normal verifier/offline/capacity path. A retry
arriving during failure publication suppresses old callbacks and waits on the
existing cleanup-to-queued-start handoff; it does not overlap owners or delete
files. One admission lock orders the entire handoff preflight and registration
with targeted start, cancel and delete commands, so a second request cannot
create a competing owner. Unscoped cancellation also withdraws a queued retry;
an old attempt-scoped cancellation cannot withdraw that new intent.
Active/completed starts remain idempotent. Deploy compatible target
readers before using the new command. This does not reset coordinator state for
master-generated `DownloadPending` placement recovery; that cross-component
recovery remains a separate contract and test obligation.

### Protected installed native reads

The native read host connects the serving API to independently installed owners
without moving application/provider logic into Core. `api/native_calls.py`
registers direct-owner discovery, revision-fenced enrollment and unary read
invocation. `extensions/native_calls.py` matches discovery to current signed
installed manifests, mints the original caller context and owns a bounded active
call tree. Public compiled composition/schema contracts remain the native
admission implementation; legacy descriptor revisions and transports keep their
existing meanings.

Discovery probes independently signed owners concurrently under one three-second
observation deadline, with at most64 active probes shared by the host. Pending
RPC cancellation is drained before returning partial results and may add up to
three seconds. Per-installation connection locks coalesce only that owner's
handshake; an unresponsive owner cannot serialize other owners' connections.
Each installation admits one probe at a time before reserving shared capacity,
so duplicate waiters cannot fill the host-wide slots. Each probe retains its
scanning caller's cancellation ownership and obtains a fresh signed observation.
Successfully verified results retain installed-path order, and no directory
cache substitutes for current policy/runtime checks. Discovery reads signed
envelopes using the normal installer's512KiB metadata bound.

Invocation-scoped inference discovery is a read-only query on the protected
Core/owner connection. Core resolves the actual active parent from that peer,
then intersects fresh observations with the parent context's exact targets,
processing domains, ancestry and the original caller's current credentials and
policy. An application cannot supply a replacement caller or borrow the owner's
permissions. Discovery excludes the executor and its ancestors across version
aliases and returns no grants. It has its own monotonic sequence and one pending
query per parent, held through guarded physical response delivery. Completion,
revocation or cancellation withdraws the observation. A separate bounded lane
allows discovery to progress when all ordinary root and media slots are occupied.
This is native managed-target metadata; it performs no model selection or routing.

The native7 discovery candidate omits observed runtime generations outside the
original caller's current exact grants before constructing a scoped directory.
Other permitted destinations remain visible; guarded delivery still repeats
caller, policy, parent and owner checks. An empty eligible directory is valid.

Threaded metadata verification retains separate ownership after an observer
times out: at most one in-flight task per installation and64 across the host.
Repeated scans may join only the same binding and exact metadata bytes. The
installer fence remains held until the worker finishes; completed observations
are never cached. Normal or cancelled host shutdown drains this owned work.
Owner startup waits up to 30 seconds for the installer fence before verifying
or executing a generation, so transient discovery contention does not count as
another crashed owner lifetime. Selection and stop intent are rechecked before
launch; an interrupted provider call is never replayed.

Normal manager startup provisions a profile-owned Core signing key outside
application startup data and a separate `core-host.json` attachment for each
owner lifetime. The attachment binds profile, installation, signed generation,
transport identity and lifetime. Mutual role admission combines a fresh server
proof with a Core signature; subsequent frames use connection-specific,
directional authentication and sequence fencing. This host role is separate
from the original caller identity. Neither a parsed context nor an author node
ID establishes caller authority.

Compatible owners give each actual child channel an incarnation after its
protected native hello. Their single reader multiplexes health, results and
ordered delegation. The owner imports only Core-admitted contexts, preserving
original caller, issuer, root, parent, ancestry and exact body hash while binding
execution to its own live child socket. Core independently recomputes delegated
contexts from its active parent and current policy. An installation/runtime/
descriptor enrollment and a shared policy lock protect the final synchronous
policy read and actual native write; the lock is released before backpressure.

Raw bodies remain ephemeral and retain aggregate byte/frame reservations through
delivery and cleanup. They never enter replicated State or the master event log.
Cancellation, stale processes, lost channels and premature parent completion
withdraw affected scopes without replay. Controlled cancellation retires the
actual process without consuming genuine crash recovery. Valid application
refusal replies are distinct from malformed control frames or invalid output.

The current host admits explicitly enrolled trusted local unary reads under the
node's direct owner realm. Same-account installed code remains trusted code;
this mechanism is not an OS sandbox. It establishes neither remote Fabric
admission, individual-client identity, inference/model routing nor governed
execution. Existing managed inference remains capability-owned.

Inference caller authority uses the stable `core-profile:<profile_id>` issuer
namespace. The current transport and owner-process lifetime are authenticated
separately. Normal journaled Core reattachment preserves enrolled bearers,
credential lifetimes, revocations and exact grants; stale transport attachments
still refuse. Authority records share an explicit 128 KiB protected-storage
bound, independent of author wire-frame limits.

Native inference WebSocket ingress has one receive owner throughout discovery, startup and streaming. Its bounded eight-frame queue never blocks disconnect observation; current socket liveness guards protected dispatch and descendant writes.

Protected stream readiness, input and output RPCs retain the selected signed cleanup grace. Owner authority withdrawal also cancels the captured root during pending terminal/end delivery after its execution scope has finished, releasing retained media without withdrawing sibling roots.
The protected RPC channel independently admits 32 ordinary roots/metadata requests and 96 stream readiness/input/output requests, reserving progress for every admitted stream under the existing shared byte/frame budgets.
Pre-write response cancellation withdraws only its call and retains resource ownership through the cancellation acknowledgment; uncertain partial writes still fence the authenticated connection.

### Native management surface origins

The experimental native owner retains correlated compiled surface health and
matches it to the signed declaration and actual child process. Ready management
proxies use dedicated owner-local IPv4 loopback origins; the private upstream
port is withheld. Core carries a ready facade as an ordinary topology open
action after screening it as an uncredentialed loopback URL. It never mounts
capability JavaScript under its dashboard origin or grants inference by opening
the page. The owner checks listener custody before sending HTTP bytes, validates
Host/browser Origin, preserves application session/CSRF checks, and fences active
HTTP/WS connections on health withdrawal or process retirement. This is local
browser management, not remote delegation or an OS sandbox. Model selection,
provider account handling and routing remain separate.


### Native caller setup (experimental)

Settings exposes direct-owner inference access independently of its general configuration draft. `GET /v1/inference-access/owner` returns the authenticated manager-profile principal for explicit enrollment; it creates no credentials or permission. The UI presents signed native observations as unchecked choices, shows read/inference and processing domains, and saves exact caller grants under the existing policy revision fence. API-client credentials are disclosed once in component memory, outside Redux, persistent browser storage and capability state. Caller revocation and capability updates retain their existing backend authority checks. Opening a capability or connecting its account does not enroll the dashboard or an API client.

### Native unified chat adapter (experimental)

`api/native_chat_catalog.py` reads only this authenticated caller's metadata,
chat and optional continuation grants. Explicit application-envelope annotations
pair same-plugin/runtime/child/incarnation declarations without deriving an
application proof revision from a native digest. `api/native_chat.py` composes
those entries into the no-store model endpoints and prepares exact Chat/API
requests. `api/native_chat_stream.py` owns HTTP writes inside the revocable
native invocation, retaining output leases through delivery and requiring
native end/control/descendant completion. Valid semantic refusals also drain
terminal/end/control completion before their safe error is delivered. Trusted final delivery runs after
retirement drains, with original-caller/disconnect custody still active and
completed execution unable to delegate. A failed already-started collected
response aborts its transport instead of acknowledging a successful JSON body. Receipt recovery selects transport
with `native_model`; its independent application proof target is unchanged.
The dashboard authenticates catalog reads, withdraws choices on operator
identity changes and keeps receipt recovery on the saved conversation's native
address. Provider account/session/catalog behavior remains capability-owned.
This is explicit destination dispatch; it implements no task routing policy.


## Native music preparation during restart

ACE-Step cached restoration, explicit engine preparation and runner creation
share a bounded worker preparation scope. At most four owners, including
waiters, are admitted. One owner retains the scope from full library verification
through resource publication and, for runner creation, reader acquisition and
supervisor registration. Another preparation cannot withdraw the verified
library during that handoff. Queue time consumes the original request deadline;
cancellation, expiry and errors release the slot and ownership lock. The final
runtime, placement, trust and memory-policy checks remain mandatory.
Authoritative placement withdrawal or a replacement snapshot cancels queued
creation ownership immediately. Active native preparation drains before releasing
its ownership lock; a snapshot retaining the same placement preserves the owner.

Restart recovery reconciles surviving operator placements again while it waits
for missing library information. Accepted placements not yet replicated also
count. Each instance is credited only once, including instances recovery itself
already created, so multiple recorded copies of a model remain distinct. A dying
instance cannot satisfy recovery, and a newly advanced intent receives its own
information-wait budget. This adds no State field, event type or inference replay.
