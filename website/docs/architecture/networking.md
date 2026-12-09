---
id: networking
title: Networking and routing
---

<!-- Copyright 2025 Foxlight Foundation -->

Every message between Skulk nodes, and between the parts of one node, goes
through the **Router**: commands, events, votes, telemetry readings, tokens and
media. This page explains how the Router sorts messages onto typed topics, how
those topics reach other nodes over libp2p (for control and telemetry) and
Zenoh (for model output and media), how peers find each other, and how the
whole fabric is scoped to one cluster by a shared key. For setting up
networks as an operator, see [How the cluster communicates](../cluster-communication.md),
[Tailscale](../tailscale.md) and [Thunderbolt clustering](../thunderbolt-clustering.md).

## How it works

### Typed topics

Components never open sockets to each other. They ask the Router for a sender
or receiver on a **topic** (`routing/topics.py`), and every topic is a
`TypedTopic` that fixes:

- **The message type**: a strict Pydantic model. Bytes that do not validate
  are dropped with a warning rather than crashing the receive loop, so one bad
  message never takes a topic down.
- **The plane** (`MessagePlane`): control, authority, telemetry or data.
  `TOPIC_PLANE_CENSUS` lists every topic's plane, and tests check it is
  complete.
- **The publish policy**: `Always` (deliver locally and to the network),
  `Minimal` (only to the network when nothing local listens) or `Never`
  (local only; `CONNECTION_MESSAGES` is the one topic that never leaves the
  process).
- For data topics, a **routing key** (the node a message is addressed to), a
  **stream key** (which stream it belongs to) and a **terminal** test (whether
  it ends its stream). Data families may also supply their own binary
  serializer: a bounded JSON header plus raw bytes.

Each registered topic gets a `TopicRouter`, which fans messages out to local
receivers and hands them to a network egress lane. Receivers may pass a
predicate that runs before their queue, so a consumer sharing a topic never
blocks on a message it would ignore.

### The planes on the wire

The [system map](./overview.md#the-four-planes) lists the four planes and
what they carry. This is how each one travels:

| Plane | Topics | Transport | Python egress lane | Rust gossipsub behaviour |
|---|---|---|---|---|
| Control | `COMMANDS`, `GLOBAL_EVENTS`, `DOWNLOAD_COMMANDS`, `STATE_SYNC_MESSAGES` | libp2p gossipsub | Shared publish loop | Default |
| Control | `LOCAL_EVENTS`, `LOCAL_EVENT_RECEIPTS` | libp2p gossipsub | Own one-packet lane | Default |
| Control | `ELECTION_MESSAGES` | libp2p gossipsub | Own lane, 128 packets | Election protocol, plus a copy on the default one |
| Control | `CONNECTION_MESSAGES` | None: local only | None | None |
| Authority | `AUTHORITY_MESSAGES` | libp2p gossipsub | Own lane, 128 packets, bounded admission | Default |
| Telemetry | `TELEMETRY` | libp2p gossipsub | Own lane, one packet, behind a 256-key latest-value map | Telemetry protocol |
| Data | `DATA`, `PROVIDER_DATA`, `REALTIME_AUDIO`, `SPEECH_MEDIA`, `TRACE_DATA`, `VISION_MEDIA`, `OUTPUT_MEDIA` | Zenoh by default, gossipsub when Zenoh is off | Per-stream queues on three dispatchers | None when on Zenoh |

```mermaid
flowchart LR
  subgraph Py["Python Router"]
    Shared["Shared lane<br/><sub>commands, events,<br/>downloads, state sync</sub>"]
    Local["Local-events lane"]
    Elect["Election lane"]
    Auth["Authority lane"]
    Tel["Telemetry map<br/>+ one-packet lane"]
    Data["DATA dispatcher"]
    Vis["Vision dispatcher"]
    Out["Output-media dispatcher"]
  end
  subgraph Rust["Rust bindings"]
    G["gossipsub (default)"]
    GE["gossipsub (election)"]
    GT["gossipsub (telemetry)"]
    Z["Zenoh session"]
  end
  Shared --> G
  Local --> G
  Auth --> G
  Elect --> GE
  Elect --> G
  Tel --> GT
  Data --> Z
  Vis --> Z
  Out --> Z
```

The separate lanes exist so that pressure on one kind of traffic cannot delay
another. A burst of commands cannot queue ahead of an election vote; a flood of
telemetry readings cannot use the capacity of control or election traffic; a
slow consumer of model output cannot stall the control plane. The election and
telemetry topics also negotiate their own gossipsub protocols in Rust
(`/skulk/election/meshsub` and `/skulk/telemetry/meshsub`), which gives each
its own per-peer handler queue, so the isolation holds below Python too.
Authority messages have their own Python lane but share the default gossipsub
behaviour with ordinary control traffic.

### The libp2p stack

`create_swarm` in `rust/networking/src/swarm.rs` builds the control transport
in layers:

1. **TCP** with `TCP_NODELAY`, listening on `0.0.0.0` at `--libp2p-port`
   (default 52416, `SKULK_LIBP2P_PORT`; 0 lets the system choose).
2. **A private-network handshake** (libp2p `pnet`) with a 32-byte pre-shared
   key: a peer without the same key cannot even begin the next step. The key
   is described [below](#the-cluster-key-and-the-namespace).
3. **Noise** authentication: the peer proves it owns the keypair behind its
   peer ID, which is the `NodeId`.
4. **Yamux** multiplexing.

On top run three gossipsub behaviours (default, election, telemetry), each
with signed messages, strict validation and an 8 MiB maximum message size.
**The election topic is published and subscribed on both its own protocol and
the default one**: a node counts the second copy of a vote as the same vote,
and either subscription succeeding is enough. This keeps elections working
between nodes built before and after the election protocol was split out.

Skulk carries a patched copy of `libp2p-gossipsub` in
`rust/vendor/libp2p-gossipsub/` (provenance and tests in its
`FOXLight-PATCH.md`). Upstream, a connection handler can take a peer's topic
subscription announcement with it when that one connection closes, leaving a
connected peer with no known subscriptions. The patch repeats the local
subscriptions on every additional connection and when a connection closes
while another remains. It changes no protocol, topic or message format.

Skulk also carries a patched copy of Zenoh's TLS link, `zenoh-link-tls` 1.9.0,
in `rust/vendor/zenoh-link-tls/` (provenance and tests in its
`FOXLight-PATCH.md`). Every data-plane link is TLS, and the released link
returns from a write without flushing: when the socket is full, the end of a
large message waits in the TLS buffer for the next write on that link, which
on an idle link is the keep-alive 2.5 s later. The patch is upstream's own
fix, which no Zenoh release contains yet: it flushes before a write returns
and keeps the receive and transmit tasks from entering one TLS connection at
the same time. It changes no Zenoh message, key or framing.

**Publishing outcomes** are handled per kind (`_publish_gossipsub_packet` in
`routing/router.py`). "No peers subscribed" is normal for a lone node and is
ignored, except on telemetry (below). "All peer queues full" drops the message
and logs an aggregate count at most every ten seconds. A message over the size
limit is dropped with a warning. A payload over 1 MiB logs a warning before it
is sent.

### Finding peers

The discovery behaviour (`rust/networking/src/discovery.rs`) combines several
sources:

- **mDNS** on the local network (IPv4). A node repeats its query every 60
  seconds and records live for 2,500 seconds, so a lost multicast packet costs
  at most about a minute of unawareness. Every address a peer announces is
  dialed when it is discovered, so a direct Thunderbolt path is found as well
  as the LAN path.
- **Bootstrap peers** from `--bootstrap-peers` or `SKULK_BOOTSTRAP_PEERS`, as
  libp2p multiaddrs, for networks without mDNS. A bootstrap address is skipped
  on retry while its IP already holds a connection; bootstrap dials carry no
  peer ID, so without that check every retry would open another socket.
- **Tailscale.** With `connectivity.tailscale.enabled`, startup asks
  `tailscaled` for the tailnet's peers and adds each as a bootstrap peer on the
  node's libp2p port, plus any listed in config (`main()` in `main.py`). A
  non-Skulk tailnet device fails the private-network handshake and is ignored.
  Auto-discovery is skipped when the libp2p port is 0, because peers could not
  know it.

Every five seconds discovery redials all known mDNS addresses and unconnected
bootstrap peers. Once a peer is connected on any path, its link-local
addresses are redialed only every twelfth round (once a minute) instead of
every five seconds. Each connection is pinged every five seconds with a
five-second timeout, and only **three consecutive failures on the same
connection** close it, so one delayed ping cannot drop a healthy link and a
bad path on a multi-homed peer does not affect its good ones.

On Windows, outbound dials bind a fresh local port (`DIAL_FROM_FRESH_PORT`)
because Windows refuses to reuse the listening port for a second attempt to the
same peer. On macOS, startup checks for the Local Network privacy permission
(`connectivity/local_network.py`) and logs how to grant it if it is missing,
because a denied process silently fails to reach LAN and Thunderbolt peers.

If the libp2p port is held by another program, startup fails with the port and
the operating system's reason (`listen_failure` in Rust,
`peer_listener_refused` in Python).

### Connection updates

When discovery reports a connection opening or closing, the Rust stream yields
`Discovered` (with the connection's observed remote IP and port) or `Expired`.
The Router turns each into a `ConnectionMessage` on `CONNECTION_MESSAGES` for
local consumers: the election, which counts connections per peer to decide
membership changes, and the worker, which records live sessions as topology
edges. The Router also keeps its own per-peer connection count and one remote
address for the node's life (`current_session_connections`), so a component
recreated after an election can start from the true set of live connections.
What these consumers do with the updates is on
[Cluster membership and election](./cluster.md).

### Telemetry egress

Telemetry is latest-value-wins, so it is built to drop old values rather than
queue them (`TelemetryTopicRouter`):

- A producer's send never waits. It lands in a map of at most 256 keys, one
  per node and reading type (download progress also keys by model). A newer
  reading replaces the pending one; at the bound, the oldest key is evicted.
- The map drains through a one-packet network queue. Local readers receive
  each value before network egress is attempted, so a stalled network never
  delays the local view.
- Counters for offered, coalesced, dropped and published readings, queue depth
  and age are at `GET /v1/diagnostics/telemetry`.

A node whose telemetry reaches nobody is invisible to membership even though
its events and votes flow. So **"no peers subscribed" on telemetry is counted**
(`noPeerPublishes`), and when it persists for 30 seconds on a node with live
connections, Python logs a warning to suspect a build or protocol mismatch. The
Rust publisher also logs, at most once a minute, a counts-only snapshot of the
telemetry protocol's state (connected peers, known telemetry peers, protocol
counts, topic subscribers, mesh peers, local subscription). A standalone node
stays quiet.

### Model output and media: per-stream egress

The seven data topics are node-addressed: each message names the one node that
should receive it (`routing_key`). The Router gives each **stream** (topic,
owner node, stream key) its own bounded queue and publisher task, so a slow or
missing owner fills only its own queue and never stalls another stream.
There are three independent dispatchers with their own bounds
(`routing/router.py`):

| Dispatcher | Topics | Per-stream queue | Streams per owner | Streams in total | Idle lease |
|---|---|---|---|---|---|
| DATA | `DATA`, `PROVIDER_DATA`, `REALTIME_AUDIO`, `SPEECH_MEDIA`, `TRACE_DATA` | 256 frames | 64 | 1,024 | 30 minutes |
| Vision | `VISION_MEDIA` | 514 frames | 16 | 16 | 5 minutes |
| Output media | `OUTPUT_MEDIA` | 64 frames | 8 | 32 | 5 minutes |

- **Every publish has a five-second deadline.** A failed or late frame is
  dropped for that stream only. For the media families (realtime audio, speech,
  vision, output media), a failure ends the stream with a terminal
  `transport_failed` frame sent back so the caller learns at once.
- **Admission is refused, not queued, when a dispatcher is full.** A new stream
  over its owner's or the global cap is rejected, and the owning API receives
  a `started` plus `failed` pair (or the family's failure frame) saying egress
  capacity was exhausted. Rejection tasks are themselves bounded.
- **A stream that goes quiet is reclaimed.** The idle lease is renewed by every
  frame. It allows long prefill but frees the slot of a producer that vanished
  without a terminal frame, again with a failure frame to the owner.
- **Finished video paces the producer.** The output-media lane hands frames to
  its stream with a blocking send, so a slow receiver throttles the worker's
  file reads instead of filling memory.
- **Vision input has its own receive lanes.** Inbound vision frames go to a
  66-frame payload lane and a separate 1,024-frame lane for acknowledgements
  and failures, off the shared receive loop, so an upload burst cannot delay
  control messages. A full payload lane sends a transport failure back to the
  source.

What travels on each data family, and the acknowledgement protocols on top, is
on [Media](./media.md), [Text inference](./text-inference.md) and
[Extensions](./extensions.md).

### Same-node short circuits

A message addressed to the node that produced it never touches the network.
`TopicRouter.run` checks the routing key: if it names the local node, the
message goes straight to local receivers. Model output from a runner on the
same node as the API that took the request, for example, never leaves the
process. Two control cases short-circuit too: a master's own `LOCAL_EVENTS`
go straight to its indexer, and its own `LOCAL_EVENT_RECEIPTS` round trips stay
local. The self-master path is taken before the producer queue, so a master
promoted while an earlier publication is still blocked does not wait for it.

### Local event delivery

Workers send events to the master on `LOCAL_EVENTS`; the master indexes them
and broadcasts the ordered result on `GLOBAL_EVENTS`. At the transport level:

- **Admission is a rendezvous.** `LOCAL_EVENTS` and `LOCAL_EVENT_RECEIPTS` have
  no producer buffer and a one-packet egress lane, because retention belongs to
  the `EventRouter`'s bounded outbox (`routing/event_router.py`), which keeps
  every unacknowledged event until the master's echo or receipt. Retry copies
  must not pile up in the network path as well.
- **Oversize is refused at the source.** A local event whose frame would exceed
  8 MiB minus 4 KiB (headroom below the gossipsub limit) is rejected with an
  error to its producer before it takes a sequence number.
- **Receipts never block reception.** Each receipt subscription holds at most
  256 frames of 4 KiB, coalesces retries for the same requester, source and
  session, keeps the highest acknowledged prefix and replay target, and evicts
  its oldest entry when full; ordinary retry repairs an eviction.

The outbox, retry backoff, receipts and replay are described on
[State and events](./state-and-events.md).

### The Zenoh data plane

**Zenoh** is a separate peer-to-peer messaging system. Skulk uses it for the
seven data topics, because it delivers a message to one addressed node instead
of gossiping it to all of them. Control, telemetry, election and authority
always stay on libp2p.

**When it is on.** `_resolve_zenoh_enabled` in `main.py`:
`SKULK_ZENOH_DATA_PLANE` unset or blank means on (the shipping default,
including a fresh install with no configuration); `1/true/yes/on` means on;
`0/false/no/off` means off; any other value stops startup rather than guessing.

**Where it listens.** `SKULK_ZENOH_LISTEN` takes one or more comma-separated
`tls/HOST:PORT` endpoints, so a node on both a LAN and Tailscale can bind both
without exposing every interface. Unset, the node binds its best address on
port 7447: a private LAN address (10/8, 172.16/12, 192.168/16) first, then
Tailscale's 100.64/10 range, and loopback if it has neither, so a node with
only a public address never listens publicly by accident. Docker, VM and
container bridge interfaces are never chosen. Binding `0.0.0.0` logs a
warning. Endpoints written as `tcp/` are rewritten to `tls/` on the same
address with a warning; any other protocol, and IPv6 literals (the TLS dialer
cannot dial one), stop startup.

**How peers are found.** With no `SKULK_ZENOH_CONNECT`, nodes find each other
by **multicast scouting** on group `224.0.0.224`, at a UDP port derived from
the cluster key (in 20000 to 26999, skipping two well-known ports). Each
cluster therefore scouts on its own port, never on Zenoh's shared default, and
the port is logged at startup so host firewalls can allow it. Setting
`SKULK_ZENOH_CONNECT` to peers' `tls/` endpoints turns multicast off; that is
the shape for routed or overlay networks such as Tailscale. Zenoh's own gossip
scouting stays on in both cases.

**Who may connect** (`rust/networking/src/data_plane_trust.rs` and
`zenoh_session.rs`):

- **Mutual TLS only.** TLS is the one link protocol the session opens or
  accepts, and both sides must present a certificate chained to the cluster's
  authority.
- **The authority comes from the cluster key.** Every node derives the same
  Ed25519 certificate authority from the libp2p pre-shared key by HKDF, and
  each process issues itself a fresh member certificate signed by it. A device
  without the key cannot complete a handshake, and a passive observer sees
  only TLS 1.3. The key and the authority's private key never leave Rust.
- **Access control checks the member name.** Zenoh's TLS dialer also trusts
  the public web certificate authorities, so a chain check alone would accept
  any publicly trusted certificate. Member certificates therefore carry a
  cluster-specific name under the reserved `.invalid` domain, which no public
  authority can issue, and a default-deny access-control policy admits traffic
  only from links presenting that name. Each peer gets at most one link,
  because the access-control subject is fixed when the first link forms.
- **Keys are namespaced.** Zenoh prefixes every key with `ns` plus the SHA-256
  of the namespace token, which keeps two clusters apart in routing even if
  their scouting ports collide.

**Addressing.** A node subscribes only to `<topic>/<its own NodeId>` and never
to a bare topic, so a message published to `data/<owner>` reaches the owner
alone. Publishers are declared reliable, with blocking congestion control on
one fixed priority, so one publisher's messages on one key arrive in order.
Inbound samples wait in a 4,096-entry buffer for Python; when it is full, new
samples are dropped rather than growing memory, and the stream protocols above
turn a gap into a terminal error.

**Isolation is detected and named.** The libp2p control plane can be healthy
while a node's Zenoh session has no peers, for example a remote member that
multicast scouting cannot reach. Every remote stream through that node then
fails. To make this visible:

- `ZenohPeerSampler` (`routing/zenoh_status.py`) counts the session's
  authenticated member peers; a link without the member name never counts. It
  reports "unknown" for the first 90 seconds after start, unless a peer
  connects sooner, so normal mesh formation does not raise an alarm.
- Each node advertises the count as `NodeResources.zenoh_connected_peers`,
  together with its resolved `data_transport`.
- Cluster health raises an error-level `zenoh_isolated` reason when a node
  reports 0 while at least one other live node advertises Zenoh, and an
  error-level `data_transport_mismatch` when live nodes disagree on the
  transport (`api/node_health.py`).
- Placement excludes every candidate cycle that touches an isolated node
  (`master/placement.py`), so a model is never loaded where its output could
  not return.
- The isolated node itself logs a warning every five minutes while the
  condition lasts, naming `SKULK_ZENOH_CONNECT` and `SKULK_ZENOH_LISTEN` as
  the fix.

**With Zenoh off**, the data topics ride gossipsub to every node instead:
`DATA`, `PROVIDER_DATA`, `REALTIME_AUDIO`, `SPEECH_MEDIA` and `TRACE_DATA`
through the shared publish lane, vision and output media through their own
dispatchers with a target-filtered fallback (a node drops frames not addressed
to it). Same-node short circuits still apply, and the API demultiplexes output
by command ID. Mixing
Zenoh and gossipsub nodes in one cluster is not bridged; it is reported as
`data_transport_mismatch`.

### The cluster key and the namespace

One 32-byte key scopes the whole fabric (`preshared_key_for` in `swarm.rs`):

```
key = SHA3-256("skulk_discovery_network" || NETWORK_VERSION [|| "\0" || SKULK_LIBP2P_NAMESPACE])
```

- **`NETWORK_VERSION`** (currently `v0.0.3`) always contributes. Builds with
  different network protocols derive different keys and fail loudly at
  connect instead of half-working. Any wire change in `rust/networking`
  (protocol IDs, topics, framing, behaviour composition, transport upgrades,
  or a libp2p or Zenoh dependency bump) bumps it in the same commit with an
  entry in `rust/networking/WIRE_COMPAT.md`, or records there why the change
  is wire-neutral; CI checks the pairing. A bump also bumps the bindings
  package version, which is what makes `uv sync` rebuild the bindings on the
  next restart.
- **`SKULK_LIBP2P_NAMESPACE`**, when present, is added after a NUL separator,
  so `(version, namespace)` pairs can never collide, and an empty value
  derives a different key from an unset one.
- **The same key gates both transports.** The pnet handshake uses it directly;
  the Zenoh scouting port, certificate authority and member name all derive
  from it one way. Python mirrors the token for the Zenoh key prefix
  (`_libp2p_namespace_token` in `main.py`), and a lockstep test
  (`tests/test_zenoh_namespace_lockstep.py`) parses the Rust source so the two
  cannot drift. If they did, two nodes in one libp2p cluster could land in
  different Zenoh namespaces and silently lose all output between them.

**The default namespace is public.** With the variable unset or blank, any
Skulk node of the same network version can derive the key and join: traffic is
encrypted against passive observers, but membership is open to anyone who can
reach the node. Startup logs a warning in that case. Setting a private value
on every node restricts membership.

**The namespace is never logged or served.** Logs, `/v1/diagnostics/node` and
`GET /v1/plugins/host-network` carry only a domain-separated
`namespace_fingerprint`, enough to confirm two nodes share a namespace without
revealing the token or the Zenoh prefix derived from it.

### The Rust bindings

`rust/skulk_pyo3_bindings` exposes the networking crate to Python:
`NetworkingHandle` (swarm control: subscribe, publish, receive, listen
addresses), `ZenohHandle` (session control and peer count), `Keypair`, the
`PyFromSwarm` event type, and three error classes for publish outcomes
(`NoPeersSubscribedToTopicError`, `AllQueuesFullError`,
`MessageTooLargeError`). Async calls run on one shared tokio runtime and return
asyncio futures.

**Tokio threads outlive the interpreter.** While Python is shutting down, the
runtime's threads are still running, and attaching to a finalized interpreter
panics. So code on those threads never attaches to Python directly
(`src/exit_safety.rs`):

- Rust log records reach Python through `ExitSafeLogger`, which drops them once
  an `atexit` hook has marked the interpreter as exiting.
- Futures start with `exit_safety::future_into_py`, which delivers results to
  asyncio only while the interpreter is alive.
- Functions return plain Rust data that becomes a Python object only at
  delivery.

`routing/tests/test_bindings_interpreter_exit.py` covers this. The bindings
also suppress warning-level logs from `libp2p_gossipsub::behaviour`, which
would otherwise print a full dump of every failed message when a peer queue
fills; Python reports aggregate counts instead.

macOS and Linux build the bindings from source; Windows installs a published
wheel of the pinned version. The startup script rebuilds them when the last
commit touching the Rust tree moves.

## Where the code is

| Module | What it does |
|---|---|
| `routing/topics.py` | Every `TypedTopic`: type, plane, publish policy, routing and stream keys; `TOPIC_PLANE_CENSUS`. |
| `routing/router.py` | `Router` (registration, lanes, receive loops, gossipsub and Zenoh publish, per-stream data egress, session-connection tracking), `TopicRouter`, `TelemetryTopicRouter`, `get_node_id_keypair`. |
| `routing/event_router.py` | `EventRouter`: local-event outbox and the 8 MiB admission check (transport side summarized above). |
| `routing/connection_message.py` | `ConnectionMessage`, the local form of a connection update. |
| `routing/telemetry_plane.py` | Telemetry counters and the no-peer warning window. |
| `routing/data_plane.py` | Egress observer behind data-plane diagnostics. |
| `routing/zenoh_status.py` | `ZenohPeerSampler` and its 90-second grace. |
| `routing/vision_media.py`, `output_media.py`, `speech_media.py`, `realtime_audio.py`, `provider_streams.py`, `trace_data.py` | Packet types and binary framing for each data family. |
| `main.py` | Zenoh resolution (enable, listen, connect, namespace), Router creation and topic registration, Tailscale bootstrap peers, isolation warning. |
| `connectivity/local_network.py`, `connectivity/tailscale.py` | macOS Local Network check; Tailscale status queries. |
| `shared/data_plane_health.py` | `zenoh_isolated_nodes`, shared by health and placement. |
| `extensions/host_network.py` | `namespace_fingerprint`, `private_namespace_configured`, the host-network projection. |
| `rust/networking/src/swarm.rs` | Transport layering, the three gossipsub behaviours, `NETWORK_VERSION`, key derivation, telemetry no-peer snapshot. |
| `rust/networking/src/discovery.rs` | mDNS, bootstrap dials, retries, ping-failure counting. |
| `rust/networking/src/zenoh_session.rs` | Zenoh session configuration, access control, publish and subscribe, peer count. |
| `rust/networking/src/data_plane_trust.rs` | Scouting port, certificate authority, member certificates and name. |
| `rust/networking/WIRE_COMPAT.md` | The log of every wire change and wire-neutral judgment. |
| `rust/vendor/libp2p-gossipsub/` | Patched gossipsub with subscription reannouncement. |
| `rust/vendor/zenoh-link-tls/` | Patched Zenoh TLS link that flushes each write. |
| `rust/skulk_pyo3_bindings/src/` | Python bindings, exit safety, logging bridge. |

## What it stores

The networking layer persists nothing. Everything is in memory for the life of
the process:

| What | Where | Owner |
|---|---|---|
| The node keypair (and so `NodeId`) | Memory, new each start | `Router` |
| Topic routers, receivers and their predicates | Memory | `Router` |
| Pending telemetry (up to 256 keys) | Memory | `TelemetryTopicRouter` |
| Per-stream data queues, rejected-stream tombstones | Memory | The three dispatchers |
| Live connection counts and one remote address per peer | Memory | `Router` |
| mDNS-discovered addresses, connected IPs and peers, ping failures | Memory | Rust discovery behaviour |
| The cluster key, Zenoh authority and member certificate | Memory, derived at start | Rust; never exposed to Python |
| Egress, telemetry and vision diagnostics counters | Memory | Observers in `routing/` |

## How it connects

- **Every component** gets its senders and receivers from the Router: the
  master, workers, API, election, download coordinator and event router. See
  [State and events](./state-and-events.md) for what travels on the control
  topics, and [Cluster membership and election](./cluster.md) for what the
  election and workers do with connection updates.
- **Data families**: model output and streaming on
  [Text inference](./text-inference.md); images, video, audio and separation
  media on [Media](./media.md); provider streams on
  [Extensions](./extensions.md); trace packets on
  [Diagnostics](./diagnostics.md).
- **Authority messages**: the consensus that uses `AUTHORITY_MESSAGES` is on
  [Operator identity](./operator-identity.md).
- **Telemetry content** (resources, memory, heartbeats, downloads, inventory)
  and its consumers: [Node facts](./node-facts.md),
  [Placement and memory](./placement-and-memory.md).
- **Endpoints**: `GET /v1/diagnostics/telemetry` (telemetry pressure),
  `GET /v1/diagnostics/node` (data-plane metrics and namespace fingerprint),
  `GET /state` (`nodeResources`, `zenoh_isolated` and
  `data_transport_mismatch` reasons), `GET /v1/plugins/host-network` (live
  listeners). See the [API guide](../api-guide.md).
- **Topic lookup tables**: [reference](../architecture-reference.md#pubsub-topics).

## Rules it keeps

- **Pressure on one plane never delays another.** Election, telemetry, local
  events, authority and each data dispatcher have their own lanes, and
  election and telemetry have their own gossipsub protocols, because a shared
  queue let floods of one kind starve liveness traffic.
- **A slow stream hurts only itself.** Data egress is per stream with bounded
  queues, a publish deadline and an idle lease, and a refused or failed stream
  gets a terminal error rather than silence.
- **Telemetry drops old values, never new ones.** Producers never wait; the
  latest reading replaces the pending one.
- **A bad message is dropped, not fatal.** Validation and serialization
  failures are contained to the message.
- **Local traffic stays local.** A message addressed to this node, or a
  master's own control event, never waits on network egress.
- **One key gates both transports.** The pnet key, Zenoh scouting, authority
  and member name derive from the same secret, so a namespace or version
  change re-keys both together.
- **Every wire change bumps `NETWORK_VERSION` or is recorded as neutral.**
  Incompatible builds must refuse to connect rather than half-work.
- **The namespace is never logged or served**; only its fingerprint is.
- **Nothing on a tokio thread attaches to an exiting interpreter.**

## Limits

- **The default namespace is open.** Without a private
  `SKULK_LIBP2P_NAMESPACE`, any Skulk node of the same network version that can
  reach a node can join the cluster.
- **Gossipsub messages are limited to 8 MiB**, and local events to 8 MiB minus
  4 KiB.
- **mDNS is IPv4 only**, and Zenoh endpoints must be IPv4 or DNS names.
- **Multicast scouting does not cross routed or overlay networks.** A remote
  member needs `SKULK_ZENOH_CONNECT` (and a reachable `SKULK_ZENOH_LISTEN`),
  or it will be reported as `zenoh_isolated`.
- **Mixed transports are not bridged.** All nodes must agree on whether Zenoh
  is on.
- **Zenoh's inbound buffer drops when full** (4,096 samples); data streams
  treat the gap as a transport error.
- **Knobs**: `--libp2p-port` / `SKULK_LIBP2P_PORT`, `--bootstrap-peers` /
  `SKULK_BOOTSTRAP_PEERS`, `SKULK_LIBP2P_NAMESPACE`, `SKULK_ZENOH_DATA_PLANE`,
  `SKULK_ZENOH_LISTEN`, `SKULK_ZENOH_CONNECT`,
  `connectivity.tailscale` in `skulk.yaml`. Lane and stream bounds are code
  constants. The full list is in the
  [reference](../architecture-reference.md#configuration-knobs).
