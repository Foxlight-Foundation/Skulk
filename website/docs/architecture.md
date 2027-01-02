---
id: architecture
title: Skulk Architecture
sidebar_position: 5
---

<!-- Copyright 2025 Foxlight Foundation -->

:::note

Every part of the system now has its own page, starting from the [system map](architecture/overview.md). Those pages are the current description and take precedence over this one; the sections still here are being folded into them.

:::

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
- **Restart recovery.** Each node keeps a small record of what the cluster runs, so a cluster that starts cold brings its models back, and a machine that restarts gets its models back when it returns. See [Restart recovery](architecture/restart-recovery.md).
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

- **Router** wraps libp2p (via PyO3 Rust bindings) and exposes typed pub/sub topics: `GLOBAL_EVENTS`, `LOCAL_EVENTS`, `LOCAL_EVENT_RECEIPTS`, `COMMANDS`, `DOWNLOAD_COMMANDS`, `STATE_SYNC_MESSAGES`, `ELECTION_MESSAGES`, `AUTHORITY_MESSAGES`, `CONNECTION_MESSAGES`, `TELEMETRY`, `DATA`, `PROVIDER_DATA`, `PROVIDER_RPC`, `REALTIME_AUDIO`, `SPEECH_MEDIA`, `TRACE_DATA`, `VISION_MEDIA`, and `OUTPUT_MEDIA`. Components subscribe by topic; every topic has a machine-checked control, authority, telemetry, or data plane assignment and payloads are validated Pydantic types.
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
- **Data plane** has eight typed families. `DATA` carries generated token, image, video-progress, embedding, transcription, and audio output; `PROVIDER_DATA` carries extension-provider stream frames without adding arbitrary provider payloads to `DataChunk`; `PROVIDER_RPC` carries node-addressed unicast capability control requests and responses (`describe` with `if_none_match` revision caching, `call`, `stream_open`, `stream_cancel`) over Zenoh so capability-only nodes (`participation="capability"`, `api_available=False`) need no inbound HTTP port while older peers retain HTTP fallback; `REALTIME_AUDIO` carries built-in realtime STT PCM from an owning API to the selected speech worker; `SPEECH_MEDIA` carries bounded request-scoped TTS reference audio and batch STT uploads; `TRACE_DATA` carries terminal per-rank diagnostic traces to the owning API; and `VISION_MEDIA` carries VLM and image-edit input from the owning API directly to every MLX worker rank selected by the master's authoritative `TaskCreated` decision, or only to the driver of a llama.cpp RPC instance, and carries video reference attachments as raw slot-keyed bytes with their own larger bounds; and `OUTPUT_MEDIA` carries a finished video container from the producing worker back to the owning API, which assembles and verifies it in its video store and acknowledges before the worker releases its copy. A video job is complete only when both the terminal progress frame on `DATA` and the verified container on `OUTPUT_MEDIA` have arrived. Streaming families use explicit per-stream lifecycles and every family uses node-addressed same-node short circuit/remote delivery on Zenoh. Vision uses `opened -> chunk* -> completed -> accepted`, with a source-side deadline requiring acceptance from every selected target. Batch STT waits for `TaskCreated`, then sends raw frames to the selected worker and gates runner dispatch on exact sequence, task owner, count, and SHA-256 verification. Trace assembly is best-effort and bounded by task count and age. Vision ingress has its own bounded network-receive lanes and remote dispatcher, stream/owner admission limits, five-minute lease, and `NodeDiagnostics.visionMediaEgress` counters so a large upload cannot delay control receive or consume generated-output capacity. Workers retain incomplete input only within fixed frame, per-command byte, process byte, stream-count, and age bounds; they expose it to planning only after the completion frame, sequence set, metadata, authoritative task owner, and SHA-256 digest verify and the acknowledgement is admitted to transport. `NodeDiagnostics.visionMediaIngress` reports API-staged commands/bytes, pending worker acknowledgements, retained worker streams/frames/bytes, verified streams, completions, rejections, and expirations. A generated-output command queue has a separate 30-minute no-frame resource lease, renewed by every producer frame observed by egress. The master never indexes, persists, or application-relays payloads from these families. OpenAI response models retain their required base64/JSON shapes, while provider, realtime audio, speech media, and vision media cluster framing uses bounded headers plus raw bytes. See [how the cluster communicates](cluster-communication) for transport and trust details.

  Vision admission is hard-bounded: an API accepts at most 64 staged plus active commands, 32 MiB per command, and 512 MiB across staged plus active transfers. The isolated remote dispatcher admits 16 streams total and per destination owner, with a 66-frame queue holding one open frame, at most 64 half-megabyte payload frames, and one completion frame per stream (512 MiB maximum queued media), 64 bounded rejection tasks, and a five-minute idle lease. Network receive has a separate 66-frame payload lane and 1024-frame metadata-only terminal lane. A worker admits 64 streams, 64 media chunks and 32 MiB per command, 512 MiB process-wide, and retains at most 64 pre-task failure reports; both worker retention and source acknowledgement expire after five minutes. Same-process delivery uses rendezvous channels rather than hidden packet queues.
- **Election** runs the bully algorithm and broadcasts `ELECTION_MESSAGES`. The winner takes the master role. The topic has its own bounded Python egress queue and is negotiated on a dedicated gossipsub protocol with its own per-peer handler queue, so saturation from control or telemetry fan-out cannot consume election capacity. A compatibility copy on the legacy protocol lets old and new nodes elect during staggered upgrades; identical candidates received on both paths count once. If a better same-round proposal arrives after the local campaign timeout, the node corrects its completed result using the original vote ordering. Connected nodes also republish the unchanged completed winning vote every five seconds, so losing both startup broadcasts does not require another connection change to repair conflicting masters. The receive deadline keeps repair active under continuous incoming traffic. Republication starts no campaign, changes no clock or seniority, and pauses while a newer round is running. A management node (one started with `--no-worker`, or declaring management participation, as every Windows node does) is a last-resort candidate: it loses the election to any inference node and becomes master only when the cluster has none, because a new master's configuration, including the model-store host, replaces every follower's. `--force-master` overrides this for a dedicated coordinator.
- **Operator authority consensus** is a separate crash-fault protocol over signed, stable-installation-addressed `AUTHORITY_MESSAGES`. Ballot promises, accepted values, votes, certificates, and bounded catch-up suffixes contain public consensus metadata only; credentials, prompts, relay keys, and decrypted authority records never enter the topic. The topic has its own bounded Python egress queue so ordinary Python control backlog cannot queue ahead of a ballot or certificate, while the current Rust transport carries it on the default authenticated libp2p gossipsub behavior. The consensus service lifecycle is not started yet, so registering the topic alone grants no operator capability.
- **Master** admits only an explicit allowlist of durable control decisions and ordered connectivity facts, indexes those events into the event log (writing them to disk via `DiskEventLog`), publishes indexed events on `GLOBAL_EVENTS` for followers, and decides instance placements when a model is launched. Decodable payload events, observational telemetry, and transient download progress are skipped at their source sequence before ordering, persistence, replay, state application, or global broadcast. Snapshot-tail replay runs on one coalescing background worker and emits 32-event bursts at a bounded cadence, so a joining node cannot make a retained 10k-event tail monopolize command processing or overflow slower peers. The master also warns when the log grows above 60 events/min for a full minute while no task or download is active, identifying periodic control-plane amplification before it becomes replay pressure.
- **Worker** receives indexed events, applies them to its local view of `State`, downloads model weights to disk when assigned a placement, and spawns / supervises runner subprocesses. Before spawning, it refuses a shard that won't fit local memory (a last-resort guard below the master's admission check, using the same shared estimator), and a crash circuit breaker gives up on a runner that keeps failing rather than relaunching it into another GPU-memory leak. When the give-up is driven by that *memory* guard (not a crash) the worker asks the master to re-place the model one node wider via `RefuseInstancePlacement` instead of letting the placement silently disappear (see "Placement memory admission" below).
- **Runner** is *not* in the same process; it's a `mp.Process` daemon spawned by the worker. It owns one model and serves inference tasks for it. Multiple runners (one per pipeline rank) coordinate via `mlx.distributed` collectives.
- **API** is a FastAPI app that exposes inference endpoints in four wire formats (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Ollama) and Skulk-native control endpoints (placements, diagnostics, traces, config). Scoped chat at `/v1/instances/{instance_id}/chat/completions` binds generation to one existing instance and an explicit persistent installation allowlist, using the existing targeted command path with no replica fallback. It also serves the dashboard build at `/` when those assets are present; a headless node built without the UI skips that mount and serves the API alone. The listener is open to the LAN by design, so `BrowserOriginGuard` refuses state-changing requests and WebSocket handshakes whose browser `Origin` is not a private-fabric address, a loopback page on a loopback connection, one of the node's own hostnames, or an operator-allowlisted origin. CORS only governs reading responses; this guard stops cross-site and DNS-rebound pages from causing side effects. Origin-less clients are unaffected.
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

How nodes find each other, elect a master, join, stay alive and leave is described on
[Cluster membership and election](architecture/cluster.md). How messages move between
them (the typed topics, libp2p, peer discovery and the Zenoh data plane) is on
[Networking and routing](architecture/networking.md).

### Deployment & versioning

Every node in a cluster must run the same Skulk version and source build before serving
workloads; a mixed-build fleet is a degraded deployment window, not a supported mode. The
full rule and how a mismatch is reported are in
[Deployment and versioning](architecture/cluster.md#deployment-and-versioning).

## Lifecycle of a request

See [Text inference](architecture/text-inference.md) for the path of a text request, from the API formats through instance selection, dispatch and streaming back.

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
that serves it best. One launch setting already depends on the GPU: on an NVIDIA
GB10 (DGX Spark class) the runner starts vLLM with `VLLM_DISABLED_KERNELS` set to
`CutlassFp8BlockScaledMMKernel`, because vLLM's CUDA 12.9 build picks that FP8
routine there and it fails on its first call; vLLM then uses another one. Other
GPUs keep every routine, and a value you set on the node yourself is used as is.
Unlike the in-process MLX batch loop, the vLLM runner creates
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
  stays on the Macs; a speech card lists a speech engine (`mlx_audio` for the
  Apple build of a model, `audio_cpp_speech` for the audio.cpp GGUF build), so
  it can only land on a node that advertises that engine. This is what keeps an MLX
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
To keep node memory constant as the signed catalog grows to thousands of
models, Skulk stores the in-process catalog maps (`_card_cache`,
`_registry_current_cards`, `_offline_catalog_cards`) in
`CompactModelCardMap` (`src/skulk/shared/models/card_store.py`): an OS-managed
unnamed temporary SQLite database (`sqlite3.connect("")`, bounded to a 1 MiB
page cache and deleted automatically on exit) holding zlib-compressed JSON with
secondary indexes on `registry_card_id`, `artifact_repository`, and
`is_custom`, paired with a bounded in-memory LRU of hydrated cards controlled
by `SKULK_MODEL_CARD_LRU_SIZE` (default `128`). Catalog refreshes stream
verified cards through a temporary staging store and copy compressed rows in
bounded batches, while recurring background scans iterate bounded off-loop
batches via `iter_model_cards()`.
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
behind a sustained stream of later small ones. When `max_tokens` is omitted,
generation may use the whole remaining window. A request without tools then starts
with its input plus 4096 tokens reserved and grows in 4096-token steps as it
generates; running replies are served before new admissions. llama-server fails
every in-flight request at once if the pool runs out, so a reply the pool has
no room to grow is ended by the runner with `finish_reason: "length"` first.
Tool requests reserve their whole possible output, because ending one early
would cut a tool call in half. The client's `stream` flag does not change
either rule, because the runner always streams from llama-server. If token
counting is unavailable, the request
reserves the whole pool and runs alone instead of risking an underestimate.
Thus the shipped 16-slot ceiling supports concurrent bounded traffic without
allowing a burst of long requests to exhaust and terminate the server.
`SKULK_LLAMA_SERVER_PARALLEL=1` remains an explicit serial-isolation option.

External-server proxy runners (`llama_server` text/embeddings, `vllm`,
`rpc_donor`, `audio_cpp`, and `comfy`) run in-process on a worker supervision
thread (`InProcessRunnerHandle` over zero-pickle `local_mp_channel` queues with
thread-scoped diagnostics propagated to `ServedConcurrentDispatch` pool
workers), avoiding a separate Python wrapper subprocess per mounted model; set
`SKULK_INPROCESS_SERVED_RUNNERS=0` to revert to `multiprocessing.Process`
supervision. Native engines (MLX, `llama_cpp`, `stable_diffusion_cpp`, native
media/speech) and all pluggable engine packages remain subprocess-isolated.
To keep idle node memory low on Linux GPU hosts, `facts/probe.py:probe_llama_cpp`
runs `llama_cpp` import and GPU-offload detection in a cached one-shot subprocess
(preventing CUDA/Vulkan/LLVM driver libraries and driver threads from staying
mapped inside the main `skulk` process), and `skulk.cli` / `skulk.main` cap
Linux glibc per-thread malloc arenas via `mallopt(M_ARENA_MAX, 2)`
(`SKULK_MALLOC_ARENA_MAX` overrides or disables with `0`, while honoring an
operator-exported `MALLOC_ARENA_MAX`).

Cluster-wide or per-node KV-cache quantization is opt-in and wire-compatible
with older nodes (default values are omitted on the wire). Fleet defaults live
in `skulk.yaml` / `PUT /config` (`inference.kv_cache_backend`,
`inference.kv_cache_bits`, `inference.llama_server_kv_cache_type`, and
`inference.vllm_kv_cache_dtype`, surfaced in `GET /config` under `effective`
and propagated via `SyncConfig`), while explicit node environment variables
take precedence: `SKULK_KV_CACHE_BACKEND=mlx_quantized` with
`SKULK_KV_CACHE_BITS` (`2`, `3`, `4`, `6`, or `8`) runs MLX with
`BatchableQuantizedKVCache` / `BatchQuantizedKVCache`
(`src/skulk/worker/engines/mlx/batch_quantized_cache.py`), preserving full
`BatchGenerator` continuous batching and `KVPrefixCache` reuse (bounded in
entry count by `SKULK_PREFIX_CACHE_MAX_ENTRIES`, default `32`, alongside the
memory-pressure eviction threshold, and keeping assistant-turn prompt prefixes
warm for multi-turn chat; single-rank `SkulkBatchGenerator` batches/interleaves
text prefill via `PromptProcessingBatch` across `KVCache`,
`BatchableQuantizedKVCache`, and hybrid `ArraysCache` + KV models, including
VLM-card text-only requests, non-zero temperature, and `repetition_penalty`);
`SKULK_LLAMA_SERVER_KV_CACHE_TYPE`
(`f16` default, `q8_0`, or `q4_0`) flows through `NodeResources.llama_server_settings`
into placement/load-guard `per_token_kv_bytes` and launches `llama-server` with
`--cache-type-k`/`--cache-type-v` plus `--flash-attn on` for quantized caches;
`SKULK_VLLM_KV_CACHE_DTYPE` (`auto` default, `fp8`, `fp8_e4m3`, or `fp8_e5m2`)
flows through `EngineMemorySettings` into `--kv-cache-dtype`,
`per_token_kv_bytes`, and `resolve_gpu_memory_utilization`.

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
requires an exact projector pin, and only the two speech engines, `mlx_audio`
and `audio_cpp_speech`, own TTS/STT), so catalog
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

See [Media](architecture/media.md) for the video card contract: modes, frame grid, canvas, audio, reference limits and companions.

### Video jobs

See [Media](architecture/media.md) for `/v1/videos` jobs: creation, reference upload, results, the video store and cancellation.

### ComfyUI engine provisioning

See [Built-in engines](architecture/engines.md) for how the managed ComfyUI engine is provisioned on demand.

### ComfyUI runner

See [Media](architecture/media.md) for how a video request binds to a ComfyUI graph, and [Built-in engines](architecture/engines.md) for how the ComfyUI runner is launched and supervised.

### Test video engine

See [Built-in engines](architecture/engines.md) for the deterministic test video engine.

### Advisory model requirements

See [Model catalog](architecture/model-catalog.md) for advisory whole-model sizing from `GET /models/requirements`.

## Music engine admission

See [Music and source separation](architecture/music-and-separation.md) for music engines, preparation, admission and the `/v1/music` jobs.

## Source-separation native boundary (initiative)

See [Music and source separation](architecture/music-and-separation.md) for source separation: the Demucs runtime, custody of source and result files, and `/v1/audio/separations`.

## Speech serving

See [Media](architecture/media.md) for speech serving.

### Text to speech

See [Media](architecture/media.md) for text to speech.

### Speech to text

See [Media](architecture/media.md) for speech to text.

### Realtime transcription

See [Media](architecture/media.md) for realtime transcription.

### The realtime WebSocket

See [Media](architecture/media.md) for the realtime WebSocket.

### Voice activity detection

See [Media](architecture/media.md) for voice activity detection.

## Intelligent fabric (internal steward role)

See [The steward](architecture/steward.md) for the intelligent-fabric mode, the resident steward model, its tools, proposals and approvals.

## The dashboard voice loop

See [Media](architecture/media.md) for the dashboard voice loop.

## A node that just works

See [Node facts, the doctor and installation](architecture/node-facts.md) for how a node finds out what it has and what it can serve.

### Detection and derivation

See [Node facts, the doctor and installation](architecture/node-facts.md) for detection and derivation of node facts.

### The node doctor

See [Node facts, the doctor and installation](architecture/node-facts.md) for `skulk doctor`.

### Managed engine provisioning

See [Node facts, the doctor and installation](architecture/node-facts.md) for engine provisioning as seen from the node, and [Built-in engines](architecture/engines.md) for each engine's provisioning.

### Engine packages (add-on engines)

See [Add-on engines](architecture/add-on-engines.md) for engine packages: their identity, trust, install, launch, control protocol, eligibility and fallback. Schema 2 packages carry signed `descriptor.json` capability and option metadata per exact build digest so placement evaluates broad structural compatibility (`compatible`, `unknown`, `incompatible`) from generic artifact facts without per-model allowlists or qualification gates, supports optional bounded metadata-only `inspect` (timeout degrades to `unknown`), caches `unsupported_model` refusals strictly per `(build, artifact_identity, operation, options_digest, node_conditions)` scope, and resolves optional per-model engine options (`State.model_engine_options`, `SetModelEngineOptions` / `ModelEngineOptionsSet`, persisted by `ModelEngineOptionsRecorder`) independently of signed model cards.

Installed single-stream Metal packages can declare an exact disk-backed weight file
through the signed `foxlight.whole_file_v1` extension. The planner keeps the higher
of the host's resident estimate and both signed memory peaks. Every current node
must advertise a compatible reader. Set `SKULK_DISABLE_FILE_RESERVATIONS=1`
before startup to retain full accounting. See [memory admission](architecture/add-on-engines.md#memory-admission).

Protocol 1 / Schema 1 builds and single-stream builds stay at `parallel_streams` = 1. Protocol 2 builds that declare `multi_stream` admit concurrent streams up to the descriptor's `max_parallel_streams`, bounded by the optional per-node `SKULK_ENGINE_PACKAGE_MAX_PARALLEL_STREAMS` environment variable (unset by default, meaning no host cap beyond the descriptor's declaration up to the hard upper bound of 256; integer values are clamped to 1 through 256, with 1 forcing single-slot execution).

Each node's package inventory (`NodeEnginePackage` in `NodeResources.engine_packages`) independently reports its active or staged builds on disk alongside any newer compatible build in the followed channel from the kept verified index (`update_available`, `available_build`) and its current pin (`pinned_build`, `pin_revision`), without performing network I/O during inventory reads. Per-node, per-lane build pins live in `State.engine_package_pins` (`SetEnginePackagePin` producing `EnginePackagePinSet` or `EnginePackagePinRefused`) and are mirrored atomically on disk by `EnginePackagePinRecorder` (`engines/pin_record.py`): every mutation increments `revision` under an `expected_revision` check, and unpinning records an explicit tombstone (`pinned_build = None`) so startup reconciliation by highest revision never resurrects an older pin. Placement, first-use offers, and `Worker._local_shard_fit_error` resolve to the pinned build and its declared `conservative_overhead_bytes`. Separated staging, discovery refresh, stage-and-activate updates, guarded activation/rollback, bounded operation progress, and cancellation run through `EngineUpdateService` (`engines/updates.py`, ordered cluster-wide via `StartEnginePackageOperation` and `CancelEnginePackageOperation` producing `EnginePackageOperationRequested`, `EnginePackageOperationCancelRequested`, and `EnginePackageOperationCompleted`), enforcing `expected_active_build` and pin guards atomically inside the lane commit lock and reconciling interrupted staging directories at worker startup (`reconcile_engine_installations`).

### Packaged apps and the source installer

See [Node facts, the doctor and installation](architecture/node-facts.md) for the packaged apps and the source installer.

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

See [Built-in engines](architecture/engines.md) for the MLX KV cache backends.

### Runner memory on a Mac

After loading a model, an MLX runner raises the Metal wired limit to the device's recommended working set and caps MLX's freed-buffer cache. MLX keeps freed buffers for reuse and, left alone, lets that cache grow to its memory limit, about one and a half times the recommended working set. Generation allocates buffers of many sizes, so on a 24 GB Mac a 12B model with 7.7 GB active was measured holding 9.5 GB of cache after one 400-token response: memory every other app on the machine had to do without. The cap keeps a tenth of the recommended working set (at least 512 MiB, about 1.8 GiB on that Mac), which measured the same decode speed and time to first token while returning about 7 GiB. `SKULK_MLX_CACHE_LIMIT_MIB` overrides it per node; 0 disables the cache.

Most of that cache came from speculative decoding on sliding-window models such as Gemma 4. Each speculative round writes several positions into every sliding-window cache at once, and the plain sliding-window cache appends such a write by building a new, slightly larger buffer, so every round left behind a buffer too small to reuse. During speculation the runner now uses mlx-vlm's buffered sliding-window cache, which writes into preallocated room instead, and turns it back into a plain cache when the response ends. The same response now leaves about half a gigabyte behind instead of 9.5 GB, and decodes slightly faster. The cap stays as a backstop for every other allocation pattern.

### Per-model runtime knobs

Qwen4 native MLX drafting uses the issued MLX-VLM language model's pre-mixer
hyper-connection streams and native MTP head. The target's final mixer and output
projection preserve its ordinary logits. The head loads an exact floating-point
sidecar through its own strict sanitizer, resets its private QSA cache per request,
and trims every speculative suffix before returning drafts; target recurrent and
PLE state remain owned by the verification loop. Qwen4 cards set
`runtime.speculative_multi_node = false` to keep speculation on a single host.

The model card's `runtime` section carries Skulk-specific behavior overrides, the most operationally significant being `metal_fast_synch`. Gemma 4 cards explicitly disable Metal FAST_SYNCH because it deadlocks the GPU command queue under multimodal pipeline-parallel load. Cards that declare any speculative-decoding mechanism (`mtp_heads`, `mtp_sidecar_repo`, or `assistant_model_repo`) also default FAST_SYNCH off: the flag collapses the speculative loop's per-round small-eval pattern by ~46x while leaving vanilla decode unaffected. All other models use the cluster default. Operator overrides (`--fast-synch` / `--no-fast-synch`) and explicit card pins beat both defaults.

The `runtime` section also carries `speculative_multi_node` (default unset, meaning no restriction, since only an explicit `false` gates): set `false` on cards where multi-node speculation measures slower than plain sharded decode. Fast-decoding MoE models are the known case (gemma-4-26B-A4B measured −7% on a 2-node pipeline while keeping ~2.2× single-node). The gate is evaluated rank-symmetrically from the card and world size, so every rank makes the identical speculate-or-not choice and the distributed collective schedule stays aligned. See [Model Cards](model-cards) for the full set of runtime knobs.

## Diagnostics and observability

See [Diagnostics and observability](architecture/diagnostics.md) for diagnostics endpoints, the flight recorder, traces, logging and performance envelopes.

### Always-on flight recorder

See [Diagnostics and observability](architecture/diagnostics.md) for the always-on flight recorder.

### On-demand capture bundles

See [Diagnostics and observability](architecture/diagnostics.md) for on-demand capture bundles.

### Task-scoped traces

See [Diagnostics and observability](architecture/diagnostics.md) for task-scoped traces.

### Centralized logging

See [Diagnostics and observability](architecture/diagnostics.md) for centralized logging.

### Debugging MLX hangs

See [Diagnostics and observability](architecture/diagnostics.md) for debugging MLX hangs.

## Operator identity and authority foundation

See [Operator identity and remote access](architecture/operator-identity.md) for stable identities, the authority foundation, phone pairing, the relay and the management boundary.

## Storage

### Event log

`src/skulk/utils/disk_event_log.py` is an append-only log: the live file (`events.bin`) is uncompressed length-prefixed msgpack records (4-byte big-endian length + msgpack payload). When the log rotates or the master shuts down, the live file is zstd-compressed into a rotated archive (`events.*.bin.zst`); only the rotated archives are compressed, not the active write target. Every indexed event passes through here. Followers replay from this log on bootstrap. Snapshots can be written periodically; events older than a snapshot can be compacted (with a guarded rollout window, see "State and events" above).

The log degrades rather than crashes when the disk fights back: any persistence failure (ENOSPC at init, append, or compaction) drops it into a counting-only mode where indices keep advancing (so follower replay coherence and event ordering survive) while nothing further is written. A proactive free-space floor (2 GiB, checked every 1024 appends) triggers the same degradation *before* the disk hits zero, and archive rotation is capped by total bytes (1 GiB) in addition to count, so the log can never be the thing that fills a node's disk.

### Model cache

Models live under `SKULK_MODELS_DIR`: by default that resolves to `SKULK_DATA_HOME/models`, which is XDG-based on Linux (`~/.local/share/skulk/models`) and `~/.skulk/models` on macOS/Windows. `SKULK_HOME` overrides the base; `SKULK_MODELS_DIR` overrides the models path directly. See `SKULK_MODELS_DIR` / `SKULK_DATA_HOME` in `src/skulk/shared/constants.py`. The cache stores tokenizers, weights, processor configs, and metadata. Multiple nodes on the same physical machine share a cache; nodes on different machines each maintain their own.

### Model store (optional)

With a preservation host, the Sovereign capability can search approved sources
and keep verified copies in a separate, host-owned Library. The standalone
Library stays private until its owner connects this local installation and
cluster. Starting Skulk and granting Library access are separate choices.
Model Store lists exact registry matches and eligible text copies signed
by this Library. **Approve and start** adds the selected custom card to the
cluster after verifying its files. A different card at the same alias blocks
the request. Approval cannot grant permission to run repository code.
A copy of a catalog model needs no such permission: the signed card already covers
the code in its own files, exactly as when Skulk downloads that model.
This works on every node of the cluster, Windows included, wherever Model Store
is hosted.

The Library lives on one computer and drive that the operator chooses, from any
node. That computer need not host Model Store, and changing one never moves the
other. The Library's computer keeps the record of the choice and announces it;
every other node remembers it, so a Library that is switched off is reported as
unreachable instead of being replaced. Saving from, and restoring to, a Model
Store on another computer copies the model over the cluster connection. See
[Model preservation](./architecture/preservation.md).

Model Store never gains a copy. The node that runs the model stages one from the
Library, as it would from the store: cloned or copied when the Library is on that
node, otherwise streamed from the node that has it. The receiving node checks
every file against the approved card, resumes an interrupted transfer, and keeps
the staged copy only as evictable cache. The Library must be connected when a
node without a staged copy starts the model. If a connected Library offers the
copy but its files cannot be loaded, the start fails instead of downloading the
model again. Revoking access stops new starts and transfers, and leaves running
instances alone.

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
remembers the card of the generation the store holds per alias. A launch reads
it as well: the API node reads the store before it resolves the model's card,
and the master reads it once more before it refuses a placement whose card
differs from its own. A model launched seconds after the store takes a newer
card is therefore placed with that card, and not with the one a node read a
minute earlier, which the store would refuse to serve. That card is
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

Add Model, Sovereign and registry ingestion share the offline
`foxlight-card-compiler` package. The caller supplies the pinned inventory
and file reads. The registry retains authority over published cards.
See [Model catalog](architecture/model-catalog.md) for custom model cards.

### Signed external model-card registry

See [Model catalog](architecture/model-catalog.md) for the signed model registry, installed cards and repository-code authorization.

### Post-quantum signatures on the signed feeds

Skulk's signed feeds (the model registry, the capability store and the documents the store's publishers sign) are signed with Ed25519 or ECDSA P-256. To move them to post-quantum signatures without cutting off released Skulk, each signed file gets a sibling `.mldsa` companion carrying ML-DSA-65 signatures, and each feed publishes a policy signed by its offline post-quantum root key, which Skulk embeds. Released versions never fetch these files. A new reader checks them and remembers, per feed, the newest policy it accepted and whether the feed requires post-quantum signatures. Until a feed requires them, a failed check is reported and the classical signature decides; once it does, the check is as binding as the classical one, and a refused refresh leaves the last verified copy serving, exactly as a classical failure does. The verifier lives in `src/skulk/security/`; see the reference for the exact format.

The phone link's inner TLS, the listener the relay forwards a paired phone's encrypted bytes to, prefers the hybrid key exchange X25519MLKEM768 and falls back to classical X25519 or P-256 for phones that do not offer it. On Skulk's Python 3.13 this comes from the bundled OpenSSL 3.5 defaults; a build with an older TLS library logs a warning and `skulk doctor` reports it.

The model registry and capability store readers check companions on every refresh, but only for Foxlight's own feeds: Skulk embeds post-quantum roots for those, so a node pointed at another registry or a private catalog checks classical signatures only. Engine trust comes from the store's repository and is checked the same way. The store's catalog, which its publisher signs outside TUF, is checked under the store policy's publisher role, and so are the engine package index, each engine package manifest (fetched or carried in a local bundle) and the release metadata of managed plugins installed from the store. Plugins from a private source with their own trust check classical signatures only.

## API adapters

See [Text inference](architecture/text-inference.md) for the API formats Skulk speaks (OpenAI, Responses, Ollama, Claude).

## Extensions (plugins)

See [Extensions and managed plugins](architecture/extensions.md) for in-process extensions and managed plugins.

### Managed capability streaming

See [Extensions and managed plugins](architecture/extensions.md) for managed capability streaming.

### Managed setup, authority and lifecycle

See [Extensions and managed plugins](architecture/extensions.md) for managed setup, authority and lifecycle.

### Plugin-owned fabric attachment

See [Extensions and managed plugins](architecture/extensions.md) for plugin-owned fabric attachment.

### Steward adapter tools

See [Extensions and managed plugins](architecture/extensions.md) for steward adapter tools.

### Citizenship on the telemetry plane

See [Extensions and managed plugins](architecture/extensions.md) for how extensions take part in telemetry.

### Providers and capability calls

See [Extensions and managed plugins](architecture/extensions.md) for providers and capability calls.

### Provider streaming

See [Extensions and managed plugins](architecture/extensions.md) for provider streaming.

### Invariants and version discipline

See [Extensions and managed plugins](architecture/extensions.md) for extension invariants and version discipline.

## NVIDIA / CUDA nodes

See [Built-in engines](architecture/engines.md) for CUDA nodes and their engines.

## Field telemetry (opt-in)

See [Diagnostics and observability](architecture/diagnostics.md) for opt-in field telemetry.

## Experimental features

See [Diagnostics and observability](architecture/diagnostics.md) for experimental features.

## The dashboard

See [The dashboard](architecture/dashboard.md) for how the dashboard is built, served and stores its data.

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
├── engines/            # engine packages: launch contract, control protocol, inventory, updates, pins, engine orders
├── provisioning/       # managed engines; engine package manifests, trust, index and install
├── routing/            # libp2p pub/sub topics, event router
├── security/           # post-quantum companion and policy verification, embedded PQ roots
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

See [Operator identity and remote access](architecture/operator-identity.md) for the isolated operator qualification fixture.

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

See [Media](architecture/media.md) for image profiles and jobs, and [Built-in engines](architecture/engines.md) for the native image engine itself.

## Managed vLLM first-use runtime

See [Built-in engines](architecture/engines.md) for the managed vLLM runtime installed on first use.

### Native Apple video runtime

See [Media](architecture/media.md) for MLX video renders and their memory admission, and [Built-in engines](architecture/engines.md) for the native Apple video runtime itself.

### Durable model preservation owner

See [Model preservation](architecture/preservation.md) for the durable preservation owner.

### Library recovery kits

See [Model preservation](architecture/preservation.md) for library recovery kits.

### Comfy LTX detailing

See [Media](architecture/media.md) for Comfy LTX detailing.

### Trusted Comfy workflow extensions

See [Media](architecture/media.md) for what trusted Comfy workflow extensions mean for a job, and [Built-in engines](architecture/engines.md) for how they are installed and verified.

### Comfy Motion Track media

See [Media](architecture/media.md) for Motion Track and inpainting, and [Model preservation](architecture/preservation.md) for the preservation formats, discovery and peer sharing that used to be described here.

### Persistent public mirror owner

See [Model preservation](architecture/preservation.md) for the persistent public mirror.

## Delegated capability inference

See [Native capability calls](architecture/native-calls.md) for delegated capability inference and client continuation, and [The dashboard](architecture/dashboard.md) for chat storage in the browser.

### Managed declaration metadata bounds

See [Extensions and managed plugins](architecture/extensions.md) for managed declaration metadata bounds.

### Native ACE model contract

See [Music and source separation](architecture/music-and-separation.md) for the native ACE model contract.

### Native music editing job contract

See [Music and source separation](architecture/music-and-separation.md) for the native music editing job contract.

### Native ACE package and process boundary

See [Music and source separation](architecture/music-and-separation.md) for the native ACE package and process boundary.

### Native music load context

See [Music and source separation](architecture/music-and-separation.md) for the native music load context.

### Native music memory policy

See [Music and source separation](architecture/music-and-separation.md) for the native music memory policy.

### Native separator fixed-inventory promotion

See [Music and source separation](architecture/music-and-separation.md) for native separator package promotion.

## Explicit node-download retry

See [Model store and downloads](architecture/model-store.md) for explicit download retries (`RetryDownload`).

### Protected installed native reads

See [Native capability calls](architecture/native-calls.md) for protected installed native reads.

### Native management surface origins

See [Native capability calls](architecture/native-calls.md) for native management surface origins.

### Native caller setup (experimental)

See [Native capability calls](architecture/native-calls.md) for native caller setup.

### Native unified chat adapter (experimental)

See [Native capability calls](architecture/native-calls.md) for the native unified chat adapter.

## Native music preparation during restart

See [Music and source separation](architecture/music-and-separation.md) for native music preparation during restart.
