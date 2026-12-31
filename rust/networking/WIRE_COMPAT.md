# Wire-compatibility log for rust/networking

Every change to this crate's wire behavior (gossipsub protocol ids, topics,
message framing, behaviour composition, transport upgrades) MUST bump
`NETWORK_VERSION` in `src/swarm.rs` in the same commit and add an entry
here. The pnet pre-shared key derives from `NETWORK_VERSION`, so a bump
makes wire-incompatible builds refuse to connect, loudly, instead of
half-working.

A `NETWORK_VERSION` bump MUST also bump the bindings package version in
`rust/skulk_pyo3_bindings/pyproject.toml` (plus `uv lock`). That version is
the rollout forcing function: `uv sync` rebuilds the cached bindings wheel
only when it moves, and every installed startup script runs `uv sync`, so
the bump makes auto-updating nodes rebuild their bindings on the FIRST
restart instead of running new Python against stale wire code.

Windows nodes do not build the bindings: they install the published
`win_amd64` wheel of the version pinned for `win32` in the root
`pyproject.toml`. A bindings version bump therefore also moves that pin, and
the Windows wheel is published (`.github/workflows/bindings-wheel.yml`, manual
dispatch from the branch) before `uv lock`, or Windows nodes would keep the
old wire code.

CI enforces the pairing: a PR touching anything under this crate's `src/`
tree, this crate's `Cargo.toml`, or the workspace `Cargo.toml`/`Cargo.lock`
at the repo root, or the pinned gossipsub vendor source/manifests (a libp2p
or zenoh dependency bump changes protocol behavior without touching our source) must either change the
`NETWORK_VERSION` line or add an entry below explicitly recording that the
change is wire-neutral (timing, comments, logging, refactors that provably
keep protocol behavior identical). Deciding wire-neutrality is a review
judgment; recording it here makes that judgment auditable.

Why this exists: the telemetry-isolation change (31e3f333, 2026-07-14)
moved TELEMETRY onto its own gossipsub protocol without a bump. A fresh
build connecting to a stale fleet half-worked: events and election flowed
(main protocol and the election legacy copy), telemetry silently reached
nobody, and the node was fully event-log-synced yet invisible to
membership. Eight days later the live fleet was still running the stale
bindings while `versionStatus` reported "consistent".

## Entries (newest first)

- **negotiation-compatible, no bump** (2026-12-31): the Zenoh data plane's
  TLS 1.3 links (vendored `zenoh-link-tls`) now build every client and server
  config from an aws-lc-rs provider whose key-exchange groups put the hybrid
  post-quantum X25519MLKEM768 first, then X25519, P-256 and P-384, instead of
  the process-default ring provider (X25519, P-256, P-384). TLS negotiates the
  group per handshake: two new peers agree on X25519MLKEM768; a new client and
  an old server, or an old client and a new server, agree on X25519 exactly as
  before (the new client may take one HelloRetryRequest). Certificates, the
  key-derived authority, mutual TLS, the access-control policy, protocol ids,
  framing and the pnet key are unchanged, and `pq_tests.rs` proves all three
  pairings, so `NETWORK_VERSION` remains v0.0.3. Nodes that build bindings
  pick this up on their next rebuild; Windows nodes keep classical key
  exchange until the bindings wheel is republished.

- **wire-neutral** (2026-12-20): local host-side concurrency, memory, and
  build-surface improvements only. `Swarm::spawn_with_peer_count` runs the
  libp2p swarm loop on a dedicated Tokio task with a non-blocking, event- and
  byte-bounded inbound handoff queue so Python GIL/GC stalls or slow consumers
  cannot block libp2p pings, gossipsub heartbeats, Yamux keepalives, or
  `ToSwarm` commands. `ZenohSession` keeps inbound samples as ref-counted
  `ZBytes` through the in-process channel (avoiding a double copy across PyO3),
  switches the cached publisher map to `RwLock` (with monotonic `fetch_max`
  recency updates), adds synchronous `try_recv_many`, and bounds local Zenoh
  TX threads (`transport/link/tx/threads = 1`). Cargo manifests trim unused
  `libp2p`, `zenoh`, and `tokio` features while preserving every active
  transport and protocol (`tcp`, `pnet`, `noise`, `yamux`, `mdns`, `ping`,
  `gossipsub`, `ed25519`, Zenoh `tls/` over TCP + multicast scouting +
  `access-control`). Protocol ids, topics, framing, `max_transmit_size` limits,
  behaviour composition, key derivation, and TLS/access policy are unchanged,
  so `NETWORK_VERSION` remains v0.0.3.

- **wire-neutral** (2026-12-15): local host-side performance and resource bounds
  only. `ZenohSession` bounds its cached publisher map with a 512-entry LRU so
  churned peer node IDs do not accumulate stale publisher handles across
  restarts (active peers retain single-publisher-per-key FIFO ordering) and adds
  `recv_many` to drain already-queued inbound samples in one batch. `Swarm` adds
  `into_stream_with_peer_count` to mirror `swarm.connected_peers().count()` into
  an atomic counter for lock-free peerless publish short-circuiting. Protocol
  ids, topics, framing, behaviour composition, key derivation, TLS/access
  policy, and Zenoh session configuration are completely unchanged, so
  `NETWORK_VERSION` remains v0.0.3.

- **wire-neutral** (2026-12-09): security patch releases plus one vendored
  backport. The pinned `libp2p-gossipsub` 0.49.5 copy now ignores a PRUNE
  entry for a topic the node has no mesh for (upstream 0.50.1,
  RUSTSEC-2026-0534); before, such an entry still recorded backoff state, so
  any connected peer could grow it without bound. PRUNE for subscribed
  topics, backoff durations, PX handling and framing are unchanged. The
  lockfile moves `tokio` 1.48.0 to 1.54.1, `h2` 0.4.12 to 0.4.21,
  `quinn-proto` 0.11.15 to 0.11.19, `quinn-udp` 0.5.14 to 0.5.16, `rustls`
  0.23.45 to 0.23.48, `rustls-webpki` 0.103.15 to 0.103.17, `webpki-roots`
  and `webpki-root-certs` to 1.0.12, `snow` 0.9.6 to 0.9.7, `serde_json`,
  `url`, `rustix`, `anyhow`, `crossbeam-epoch` and `event-listener` to
  patched releases, with `mio`, `socket2`, `libc` and a few support crates
  moving alongside. These fix panics, unbounded memory and validation bugs
  on malformed input only. Protocol ids, topics, framing, behaviour
  composition, key derivation and session configuration are unchanged, so
  `NETWORK_VERSION` remains v0.0.3. Bindings advance to 0.2.15 so every
  updating node rebuilds with these fixes and a Windows install takes the
  new wheel. Not covered: `hickory` 0.25 (via `libp2p-dns` and
  `libp2p-mdns`) and `lz4_flex` 0.10 (via `zenoh-transport`) still need
  their parents upgraded; `yamux` 0.12.1 remains compiled only for the
  unused legacy mode.
- **wire-neutral** (2026-12-09): Zenoh's TLS link is now the pinned copy in
  `rust/vendor/zenoh-link-tls/`: the 1.9.0 source with upstream commit
  `169d9182` (eclipse-zenoh/zenoh pull request 2910), which no release through
  1.10.2 contains. The released link returns from a write without flushing,
  so when the socket is full the end of a large message stays in the TLS
  buffer until the next write on that link, which on an idle link is the
  keep-alive 2.5 s later. Measured between two machines: the first 574 KB
  messages on a new connection arrived 2.5 s late. The commit flushes before a
  write returns and stops the receive and transmit tasks from entering one
  rustls connection together. Zenoh messages, keys, QoS, framing, the TLS
  version, certificates and the access policy are unchanged; the same bytes
  leave sooner. One addition on the link: a closing side sends TLS
  `close_notify` before the TCP shutdown, which a peer on the released link
  reads as an orderly end of stream. `NETWORK_VERSION` stays v0.0.3. The
  networking crate names the pinned crate as a direct dependency only so the
  bindings' source archive carries it. Bindings advance to 0.2.14 so every
  node rebuilds with it and Windows gets a new wheel.
- **wire-neutral** (2026-11-28): no source in this crate or in the bindings
  changes. Bindings advance to 0.2.13 so that the Windows wheel can be
  published signed: Windows can refuse to load an unsigned library (Smart App
  Control does), the wheels up to 0.2.12 are unsigned, and the wheel index
  never replaces a published file, so a signed wheel needs a new version.
  Nothing is sent or accepted differently, so `NETWORK_VERSION` stays v0.0.3.
  macOS and Linux build the same source as 0.2.12 under the new version.
- **wire-neutral** (2026-11-26): `create_swarm` in `src/swarm.rs` no longer
  passes libp2p's listen failure on as it is. That error
  (`TransportError::Other`) prints as nothing, so a node whose peer port was
  in use ended with an error that had no message; the error now names the
  port and carries the reasons along its source chain. Only the text of a
  local start-up error changes. Nothing is sent or accepted differently:
  protocol ids, topics, framing, behaviour composition, transport upgrades
  and key derivation are untouched, so `NETWORK_VERSION` stays v0.0.3.
  Bindings advance to 0.2.12, because the Python side recognises the new
  text and Windows nodes take the bindings as a published wheel.

- **wire-neutral** (2026-11-20): the coordinated host combines the one-minute
  mDNS query interval with the subscription-reannouncement repair and bounded
  telemetry diagnostics below. Protocol ids, topics, frame shapes, authentication,
  namespace/key derivation and behavior composition remain unchanged;
  `NETWORK_VERSION` stays v0.0.3. Bindings advance to 0.2.10 so installations
  carrying either earlier branch's 0.2.8 or 0.2.9 rebuild all three repairs.

- **wire-neutral** (2026-11-19): the mDNS query interval drops from 1,500 s
  to 60 s (`MDNS_QUERY_INTERVAL` in `src/discovery.rs`); the record TTL stays
  2,500 s. libp2p ends its start-up probing at the first answer, so each pair
  of nodes used to get one query/answer exchange per 25 minutes, and a
  measured LAN lost a real share of those multicast packets. This is timing
  only: the mDNS service name, record contents, protocol ids, topics, framing,
  behaviour composition and key derivation are unchanged, and old and new
  nodes discover each other as before, so `NETWORK_VERSION` remains v0.0.3.
  Bindings advance to 0.2.8 so ordinary upgrades rebuild them instead of
  keeping a cached wheel with the old interval.
- **wire-neutral** (2026-11-19): on Windows only, `src/discovery.rs` dials
  from a fresh local port (`PortUse::New`) instead of the listening port.
  Windows refuses the listening-port rebind on a redial (error 10048) and
  crossing dials from two listening ports can fail the noise handshake. Only
  the local source port of an outbound TCP connection changes; protocols,
  topics, framing, upgrades and the pnet key are untouched, and POSIX builds
  compile the same dial options as before, so `NETWORK_VERSION` stays v0.0.3.
  A peer that accepts a Windows node's connection now observes an ephemeral
  remote port, as it already does for any dialer behind address translation.

- **wire-neutral** (2026-11-13): the workspace uses the pinned
  `libp2p-gossipsub` 0.49.5 source with a subscription-reannouncement backport.
  A handler can prefetch `Subscribe` and take it with it when its connection
  closes while another survives. Existing local subscriptions are repeated on
  additional authenticated connections and on close-with-remaining. Only the
  timing/repetition of existing idempotent subscription RPCs changes; protocol
  ids, topics, frame shapes, authentication, namespace/key derivation, behavior
  composition and session configuration stay identical. Old peers already
  understand these announcements, so `NETWORK_VERSION` remains v0.0.3. Bindings
  advance to 0.2.9 so ordinary upgrades rebuild the repaired library.

- **wire-neutral** (2026-11-06): persistent telemetry publication failures with
  authenticated connected peers now emit a bounded local warning after 30
  seconds, then at most once per minute. The warning reads negotiated protocol,
  subscription and mesh counts without changing publications, subscriptions,
  protocol identifiers, framing, key derivation or behaviour composition.
  `NETWORK_VERSION` remains v0.0.3. Bindings advance to 0.2.8 so ordinary
  upgrades rebuild the wheel and acquire the diagnostics on their first restart.

- **wire-neutral** (2026-10-10): the lockfile moves to security-fixed
  patch releases. `libp2p-gossipsub` 0.49.2 to 0.49.5 ignores invalid and
  bounds remote PRUNE backoff values, caps subscriptions at 2,000 topics per
  peer and per request, and discards a GRAFT for a topic the peer never
  subscribed to. `yamux` 0.13.8 to 0.13.10, `quinn-proto` 0.11.13 to
  0.11.15, `libp2p-quic` 0.13.0 to 0.13.1, `rustls` 0.23.35 to 0.23.45 and
  `rustls-webpki` 0.103.8 to 0.103.15 fix panics and unbounded memory on
  malformed input. `libp2p-rendezvous`, `bytes`, `time`, `serde_with`,
  `rand` and `keccak` move with them. Protocol ids, topics, framing,
  behaviour composition, key derivation and session configuration are
  unchanged; the new behavior differs only toward malformed or abusive
  peers, and Skulk subscribes to far fewer than 2,000 topics, so
  `NETWORK_VERSION` remains v0.0.3. Bindings advance to 0.2.7 so ordinary
  upgrades rebuild them instead of keeping a cached wheel without the fixes.
  Not covered: `hickory` 0.25 (via `libp2p-dns`) and `lz4_flex` 0.10 (via
  `zenoh-transport`) need their parents upgraded, and `yamux` 0.12.1 is
  compiled only for `libp2p-yamux`'s legacy mode, which Skulk does not use.

- **v0.0.3** (2026-10-08): the Zenoh data plane is scoped to and
  authenticated by the cluster key. Everything derives one-way from the
  pnet pre-shared key (`src/data_plane_trust.rs`):
  - Multicast scouting keeps the `224.0.0.224` group but uses a port
    derived from the key (20000 to 26999, never Zenoh's shared 7446), so
    clusters with different keys normally scout apart. The port is a hash
    into 7,000 values, so two keys can share one (about 1 in 7,000 pairs);
    such clusters exchange scout packets but the mutual TLS handshake
    refuses the foreign key, so the port is not the security boundary. Explicit
    `SKULK_ZENOH_CONNECT` endpoints still turn multicast off.
  - Every link is TLS 1.3 with mutual authentication: each node derives the
    same Ed25519 certificate authority (HKDF-SHA256 over the key) and each
    process issues itself an ephemeral member certificate. `tls/` is the
    only link protocol the session opens or accepts (`tcp/` endpoints in
    environment files are rewritten to `tls/` by Python), with one link per
    peer.
  - Zenoh's TLS dialer also trusts the public Web PKI roots, so member
    certificates carry a key-derived common name under `.invalid` and a
    default-deny access-control policy admits traffic only on links whose
    peer presents it.
  - `connected_peer_count()` counts only peers whose links present that
    name.

  The bump re-keys pnet and the Zenoh session together: upgraded nodes
  refuse old nodes on libp2p, and on Zenoh they scout on a different port
  and speak only TLS, so old and new meshes cannot exchange data. Upgrade a cluster as
  a whole. On the default namespace the key is public, exactly as on libp2p,
  so links are encrypted against passive observers but any Skulk node can
  join. Bindings advance to 0.2.6.

- **wire-neutral** (2026-10-09): comment wording in `src/data_plane_trust.rs`
  and `src/zenoh_session.rs` now says the key-derived scouting port normally
  separates clusters and that a rare port collision is refused by mutual TLS.
  No code, protocol, key derivation or session configuration changes.

- **wire-neutral** (2026-09-12): bound-listener queries read `swarm.listeners()`
  and `session.info().locators()` through the local PyO3 boundary. The new
  `ToSwarm::ListenAddresses` variant stays on an in-process channel; it is not
  serialized onto the network. No protocols, topics, framing, namespace/key
  derivation, connection policy or session configuration change, so
  `NETWORK_VERSION` remains v0.0.2. Bindings advance to 0.2.5 so ordinary
  upgrades rebuild the Python-visible methods instead of retaining a cached
  wheel without them.

- **wire-neutral** (2026-07-24): `ZenohSession` gains `connected_peer_count()`,
  a read-only introspection of the local session's live peer transports via
  `session.info().peers_zid()`, exposed to Python for data-plane isolation
  health. Nothing about the session posture (mode/scouting/namespace), Zenoh
  keys, QoS, framing, topics, or payloads changes, and no gossipsub or pnet
  surface is touched, so no `NETWORK_VERSION` bump. The bindings package
  version bumps to 0.2.4 so auto-updating nodes rebuild and expose the new
  method on first restart.
- **wire-neutral** (2026-07-23): Zenoh multicast scouting can now be enabled for
  zero-config local peer discovery. Explicit-endpoint fleets retain multicast
  off, and Zenoh keys, namespace derivation, QoS, framing, topics, and payloads
  are unchanged. Old and new Zenoh peers therefore remain wire-compatible; this
  changes default discovery/configuration, not the protocol.
- **wire-neutral** (2026-07-22, #662): `FromSwarm::Discovered` gains
  `remote_ip`/`remote_tcp_port` fields describing the connection's observed
  remote endpoint. This enum crosses only the in-process PyO3 boundary to
  Python (`PyFromSwarm.Connection`); nothing about gossipsub protocols,
  topics, framing, transports, or the pnet key changes, so no
  `NETWORK_VERSION` bump.
- **v0.0.2** (2026-07-22, #659): retroactive bump covering the
  telemetry-isolation protocol split (31e3f333: TELEMETRY moved to
  `/skulk/telemetry/meshsub`, ELECTION to `/skulk/election/meshsub` with a
  temporary legacy dual-publish). Establishes this log and the CI pairing
  guard.
- **v0.0.1**: initial versioned network (pnet key seeded from
  `skulk_discovery_network`, #324).
