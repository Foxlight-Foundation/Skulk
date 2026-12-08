---
id: operator-identity
title: Operator identity and remote access
---

<!-- Copyright 2025 Foxlight Foundation -->

This part lets a person reach and control their cluster from somewhere other
than a browser on the same network: a paired phone through the public relay,
or a browser over Tailscale. It gives every machine and every cluster a
durable identity, lets the owner pair a small number of devices, hands those
devices scoped credentials, and decides which requests count as coming from
the owner. It is kept apart from the rest of Skulk on purpose: no key,
credential or membership record ever enters the cluster's shared state,
telemetry, diagnostics or event log.

## How it works

### Two identities that outlive a restart

A node's runtime identity (its libp2p peer ID, which Skulk calls the node ID)
can change every time the process restarts. Anything that must remember a
machine across restarts, such as a phone's history, a paired-device record or
a restart target, needs something steadier. Skulk keeps two:

- **The installation identity.** `OperatorIdentityRepository` in
  `operator/identity.py` creates one random `node_install_id` (a UUID) per
  host, the first time it is asked, under a file lock, and stores it in
  `node-installation.json` in the operator configuration folder. It is not
  secret. The node publishes it in its `StaticNodeInformation` telemetry
  reading, and `GET /state` shows it under `nodeIdentities`.
  `POST /admin/restart` accepts it and resolves it to whichever live node
  carries it right now before sending the ordinary `RestartNode` command.
- **The cluster identity.** `create_cluster_identity` makes an Ed25519 key
  pair plus a random `cluster_id`, an editable display name (default
  "Cluster"), and a fingerprint (`sha256:` plus the base64url SHA-256 of the
  public key). A phone checks this fingerprint before it trusts a cluster.
  The private key is never written in plaintext: it becomes the first
  encrypted record of the authority journal described next.

### The encrypted authority journal

`EncryptedAuthorityStore` (`operator/authority.py`) is a small SQLite
database, `authority.sqlite3` in the operator data folder, that holds every
secret this part keeps: the cluster private key, pairing sessions and
invitations, device credentials and grants, and the relay route. It is an
append-only journal of records, each with a commit index, a type and an ID.

- **Encryption.** Each record's JSON is sealed with AES-256-GCM. The
  authenticated metadata binds the ciphertext to its cluster ID, authority
  term, commit index, record type, record ID, schema version and key version,
  so a record cannot be moved to another position or cluster without failing
  to decrypt. The database holds ciphertext and public metadata only.
- **The key.** The data key comes from an injected key provider and is never
  stored in the database. Today that provider is
  `LocalFileAuthorityKeyProvider` (`operator/key_provider.py`): 32 random
  bytes in `authority-key-v1.bin` in the operator configuration folder,
  created with mode `0600`, and refused if group or others can read it.
- **Compare-and-set.** Every append names the commit index the writer last
  saw (and optionally the last commit of that one record). If anything moved,
  the append fails and the caller re-reads and retries. This is what keeps
  concurrent pairings, refreshes and revocations from overwriting each other.
- **Hygiene.** Every open repairs the folder and file modes on POSIX. The
  public cluster identity is checked against the decrypted private key before
  use, so a swapped public record is caught.

### One designated gateway

Today the cluster's remote access runs on one node, the **gateway**: the node
whose journal holds the cluster identity and the paired devices. Every node
with an API constructs an `OperatorPairingService`
(`operator/pairing.py`), but a node becomes the gateway only when the owner
pairs through it, from `skulk operator pair` or the dashboard's **Pair a
phone**. If the gateway or the relay is down, remote access is down; the
cluster and its local dashboard carry on. This is a chosen trade: a simpler
availability contract now, with replicated authority still to come (see
"The dormant authority quorum" below).

### Pairing a device

Pairing turns a QR code shown by the owner into a device credential, without
the secret ever crossing in the clear.

```mermaid
sequenceDiagram
  participant Owner as Owner (CLI or dashboard)
  participant GW as Gateway
  participant Phone
  Owner->>GW: create session or invitation
  GW-->>Owner: QR (cluster id, fingerprint, nonce, route)
  Phone->>GW: challenge (nonce, device name, Ed25519 public key)
  GW-->>Phone: random challenge
  Phone->>GW: exchange (signature over the challenge)
  GW-->>Phone: access and refresh credentials, once
```

1. **The owner creates a pairing package.** There are three package versions,
   all rendered as a `skulk://pair` URL in a QR:
   - Version 1: a one-off five-minute session reached through a direct URL
     (`--exchange-url`, HTTPS, or HTTP on loopback only).
   - Version 2: the same five-minute session, reached through the relay. It
     also carries the relay route's app-side material: the app WebSocket URL,
     the route locator, the app-role carrier credential, and the gateway's
     self-signed TLS certificate to pin. The gateway's own carrier credential
     never goes in a QR.
   - Version 3: a reusable invitation, created when `--valid-for` or
     `--max-pairings` is given or from the dashboard. It lives from one
     minute to 90 days and allows at most twenty successful pairings. Each
     scan creates its own five-minute attempt record, separate from the
     invitation, with at most ten live and one hundred total attempts per
     invitation.

   Relay packages use compact JSON compressed with zlib so the QR stays
   scannable. A package over the QR size limit is refused before anything is
   stored.
2. **The device proposes a key.** The phone (or a browser) generates an
   Ed25519 key pair and sends `POST /v1/auth/pairing-sessions/challenge` with
   the nonce, a device name and its public key. The gateway answers with a
   random challenge.
3. **The device proves it holds the key.** It signs a domain-separated
   message (cluster ID, nonce and challenge; version 3 adds the invitation and
   attempt IDs) and sends `POST /v1/auth/pairing-sessions/exchange`. The
   gateway checks the signature and returns an access credential and a
   refresh credential exactly once, plus the cluster identity so the device
   can confirm the fingerprint.

Nonces and tokens are never stored in plaintext: the journal holds one-way
digests of them inside encrypted records.

### The five-device cap

A cluster allows at most five active paired devices. A device is active until
it is revoked or its refresh credential expires. The cap holds under any
number of concurrent scans: both exchange paths read one journal snapshot,
count the active devices from it, and fence their credential append on that
snapshot's head, so a pairing that commits in between forces a retry and a
recount. Creating a session or invitation is refused when no slot is free; an
invitation's pairing limit is cut down to the free slots; and a scan is
refused at the challenge step rather than after the phone has done its work.
`GET /v1/auth/pairing-capacity` reports the count, and
`skulk operator devices list` and `skulk operator devices revoke` free a slot
on a headless host.

### Credentials and scopes

- **Lifetimes.** An access credential lasts 15 minutes. A refresh credential
  lasts 30 days. `POST /v1/auth/token` rotates both together and the old pair
  stops working at once.
- **Revocation.** `DELETE /v1/auth/devices/{device_id}` (or the CLI) revokes
  a device immediately. Revoking an invitation stops new and unfinished
  attempts but leaves already paired devices alone.
- **Scopes.** A newly paired device gets five scopes: `cluster:read`,
  `models:read`, `chat:write`, `operations:write` and `devices:manage`.
  Three plugin scopes (`plugins:read`, `plugins:manage`, `plugins:approve`)
  are never granted by pairing; see "Plugin grants" below.

### Relay registration

The relay (`relay.foxlight.ai` by default) lets a phone reach a gateway that
sits behind a home router without opening a port. The gateway registers a
**route** with it:

1. `register_relay` (`operator/relay_registration.py`) generates every
   secret on the gateway: a P-256 connector key, a 16-byte authority epoch and
   two 32-byte carrier credentials (one for the app role, one for the gateway
   role).
2. It sends `POST /v1/registrations` with only the connector key's
   identifier and SHA-256 digests of the two credentials. Nothing the relay
   stores yields a usable credential.
3. The relay answers with a route locator, a region and three WebSocket URLs
   (app, gateway control, gateway data). The gateway stores the result as a
   version-two route in the encrypted journal and creates its inner TLS
   identity: a self-signed TLS 1.3 certificate named from the locator's
   digest, with the private key in an owner-only file.

The relay origin comes from `connectivity.relay.registration_url` in
`skulk.yaml`, or the build default; `connectivity.relay.enabled: false` stops
the node from registering at all. `skulk operator configure-relay` installs a
route that was provisioned by hand instead, which can also be the older
version-one kind. `skulk operator forget-relay` appends a tombstone to the
route record, then deletes the TLS files; the relay is not contacted. A later
registration replaces exactly that tombstone and first deletes any TLS files
a crash left behind.

### The relay connection

```mermaid
flowchart LR
  Phone["Paired phone"] -- "outer WebSocket<br/>(app carrier credential)" --> Relay["Relay"]
  Connector["Gateway connector"] -- "control socket<br/>(signed lease)" --> Relay
  Relay -- "one data socket<br/>per request" --> Connector
  Connector --> TLS["Loopback TLS listener<br/>127.0.0.1:52417"]
  TLS --> Auth["Bearer check<br/>(OperatorGatewayAuthorization)"]
  Auth --> App["Canonical Skulk API"]
```

The phone and the gateway both dial out to the relay. Inside the outer
WebSocket, the phone runs TLS straight to the gateway, pinned to the
gateway's certificate from the QR, so the relay carries only opaque bytes. It
never sees the inner TLS keys or the connector's private key.

`OperatorGatewayConnector` (`operator/relay.py`) speaks one of two route
versions:

- **Version two (on demand).** Before each control connection the connector
  durably reserves the next connector generation in the journal, so a crash
  can skip a generation but never reuse one. It then opens one control socket
  and sends a hello signed with the connector key, carrying a lease that
  lasts just under five minutes and is renewed every two minutes. Heartbeats
  run at the interval the relay negotiates. When the relay asks for a
  connection, the connector claims one fresh data WebSocket, acknowledges it,
  and bridges it to the loopback TLS listener. Data sockets stay bound to the
  original hello proof for the life of the control session; renewals extend
  the lease without changing that binding. At most 64 data lanes run at once;
  a request beyond that is left unclaimed and expires at the relay. There are
  no idle data lanes.
- **Version one (warm lanes).** The connector keeps a fixed pool of waiting
  gateway WebSockets (four by default, at most 32) and bridges each one when
  an app connects.

The connector reports a route as permanently refused when the relay revokes
it, or when the relay has answered 401 for ten minutes.

### Following the stored route at runtime

`OperatorRemoteAccessSupervisor` (`api/operator_remote_access.py`) keeps the
relay ingress in step with the journal, so registering, forgetting or
replacing a route needs no restart. It reads the stored route every five
seconds, and at once when asked. When a route appears it starts the
loopback TLS listener and the connector; when the route is forgotten it stops
them; when the route's identity changes (locator, port, server name or
connector key, but not the generation counter) it restarts them. A session
that ends unexpectedly is retried after 5 seconds, doubling to at most a
minute. A route the relay permanently refused stays stopped until it changes.
A failed read of the route keeps the current session running. None of this
can stop or delay the ordinary local API on port 52415.

### Pair a phone from the dashboard

`RemotePairingController` (`api/remote_pairing.py`) backs the dashboard-only
`/v1/auth/remote-pairing` routes: read status, turn on, turn off.

- **Status** is one of `not_set_up`, `registering`, `connecting`,
  `connected`, `relay_unreachable`, `revoked` or `managed_elsewhere`. A stored
  route reads `connecting` for up to 20 seconds without a live relay session,
  then `relay_unreachable`; it reads `connected` while the connector holds the
  accepted control socket (version two) or at least one live warm lane
  (version one); it reads `revoked` once the supervisor holds a permanently
  refused route.
- **Turn on** is serialized per process. It refuses if another node already
  manages pairing or if no device slot is free, then registers a route and
  asks the supervisor to start at once. The dashboard's **Pair a phone** does
  this, waits for `connected`, then creates an invitation in one action.
- **Turn off** forgets the route and revokes the active invitations made for
  it, since their QRs can no longer reach this node. Devices paired through
  the route keep their records, and their slots, until revoked or expired.

### One gateway per cluster

A second gateway would hold a second set of five devices and quietly double
the cap. So the node holding a route advertises it: the API sets
`local_pairing_gateway_active` on the shared telemetry view whenever the
supervisor's state is anything but `not_configured`, and the node sends a
`NodePairingGateway` telemetry reading on every poll while active (every 15
seconds from a worker's gatherer, every 2 seconds from a management-only
node's publisher). When
the role ends it sends the withdrawal at once and then about once a minute,
because telemetry has no replay and a peer that missed a single withdrawal
would otherwise report pairing as managed elsewhere until it restarted. Other
nodes then read `managed_elsewhere` and name the gateway. The CLI has no
telemetry view, so `skulk operator pair` asks the node on its own machine
through the same loopback dashboard route and refuses in the same case.

### The management boundary

Some actions create lasting remote access or change what remote devices may
do: managing invitations, reading capacity, turning relay pairing on and off,
and editing plugin grants. These are owner actions, and the owner is
recognized by how the request arrives, not by a password.
`_direct_dashboard_authority_request` in `api/operator_auth.py` accepts a
request only when all of these hold:

- No forwarding header is present (`Forwarded`, `X-Forwarded-*`,
  `X-Real-IP`, `CF-Connecting-IP`, `True-Client-IP`), because a proxy would
  hide the real peer.
- It carries the dashboard marker header `X-Skulk-Dashboard: pairing-v1`.
- Its `Origin` (or `Referer`) exactly matches the URL the request was sent to:
  same scheme, host and port.
- Either the socket peer is loopback and the origin host is `localhost` or a
  loopback address, or the socket peer is in Tailscale's address ranges, the
  origin host is a MagicDNS name, a `*.ts.net` name or a Tailscale address,
  and the local `tailscale whois` confirms that exact address belongs to a
  tailnet node (`connectivity/tailscale.py`). A machine that merely shares the
  CGNAT range, or a host without Tailscale, fails closed.

Ordinary LAN peers, unverified CGNAT peers, forwarded requests and the relay
are all refused, with a message telling the operator to open the gateway's
dashboard through localhost or Tailscale. Created invitation codes come back
once with `no-store` headers; list responses never contain secrets. The
dashboard keeps the code only in the mounted component's memory and clears
the QR after five minutes, independently of the invitation's own lifetime.

### What a relayed request can reach

The loopback TLS listener serves the canonical FastAPI application wrapped in
`OperatorGatewayAuthorization` (`api/operator_gateway.py`). Skulk adds no
separate model, inference or command API for remote devices.

- Challenge, exchange and token refresh pass without a bearer.
- The owner management prefixes (`pairing-capacity`, `pairing-invitations`,
  `plugin-grants`, `remote-pairing` under `/v1/auth`) answer `404` before any
  bearer check, so no paired device, however scoped, can mint invitations or
  grant itself privileges through the relay.
- Every other request needs exactly one valid bearer with the smallest
  matching scope: plugin routes need their plugin scope; `/v1/auth/devices`
  needs `devices:manage`; inference paths (chat, responses, embeddings, audio,
  images, realtime, speech chains, music edits, benchmarks) need
  `chat:write`; model and store reads need `models:read` and their writes need
  `operations:write`; any other read needs `cluster:read`; any other write
  needs `operations:write`. A failed WebSocket check closes with code 1008.
- After success the wrapper marks the ASGI scope
  (`skulk.operator_gateway_authorized`), never a caller header, so later code
  can tell a relay-authenticated request apart.
- For the released mobile app, five JSON reads (`/v1/models`, `/models`,
  `/store/registry`, `/store/storage`, `/state`) pass through a compatibility
  sanitizer (`api/mobile_compat.py`) that keeps the app's strict schemas from
  failing on newer fields. Direct and dashboard callers get the canonical
  responses unchanged.

### Plugin grants

Plugin privileges are separate from ordinary operations because installing,
configuring and approving plugins can spend money or run code. Pairing grants
none of them, and `operations:write` does not imply them. The owner grants
them per device with `GET /v1/auth/plugin-grants` and
`PUT /v1/auth/plugin-grants/{device_id}`, which compare a revision so two
editors cannot overwrite each other. A change applies to existing access
tokens at once, and refresh cannot bring back a removed privilege.
`required_plugin_scope` (`operator/plugin_scopes.py`) maps each `/v1/plugins`
route: reads need `plugins:read`; approve, release and proposal resume need
`plugins:approve`; everything else needs `plugins:manage`.

Two authorization helpers in `api/operator_auth.py` use this:

- `authorize_plugin_request` accepts either the direct owner boundary (no
  bearer) or one scoped bearer, and a presented bearer is always checked,
  never replaced by ambient dashboard authority. A bearer must also arrive
  over the relay listener, HTTPS or the direct owner boundary.
- `authorize_plugin_owner_request` reserves grant editing, publisher trust and
  credential destinations for the direct owner and refuses any request that
  carries a bearer, even on the direct listener. `authenticate_capability_owner`
  builds on it to produce the process-local owner identity that native
  capability calls use.

### The dashboard operator session

A browser can also pair as an operator device, for use through a protected
gateway URL. `dashboard-react/src/auth/operatorSession.ts` implements the same
protocol in the browser: it decodes and shows an invitation for review
without a network call, generates a non-extractable Ed25519 key, signs the
same proof, and checks the returned cluster key against the invitation's
fingerprint. It works only over HTTPS or on localhost. The credentials live
only in that module's memory, never in Redux or browser storage. It renews
the access credential when less than 30 seconds remain, with one refresh at a
time, and injects the bearer below the data layer. It never replays a request
after an authentication failure: a `401` ends the session, while a `403` is
treated as a missing grant and keeps it. Leaving paired mode requires an
explicit choice of direct host access.

### The dormant authority quorum

Replicated authority, where several nodes jointly hold the cluster's
authority so the gateway is not a single point of failure, is built but not
switched on. Its pieces:

- **Quorum certificates** (`operator/replication.py`). Each authority
  transition names the cluster, a term and a contiguous index, the previous
  commit's digest, the payload's digest, and the active membership's digest
  (or two digests during a joint membership change). Voters sign it with
  Ed25519, bound to their stable `node_install_id`. A strict majority of every
  named membership is required; learners never count; duplicate nodes, keys
  or votes fail; a joint change needs consecutive generations and a majority
  in both the old and new configurations. The first log position derives from
  the cluster public key and deliberately excludes the editable display name.
  Only an exact certified payload can pass the final compare-and-set append.
- **Consensus protocol** (`operator/consensus.py`). A two-phase protocol that
  tolerates crashes. A ballot is a monotonic counter plus the proposer's
  installation ID. Voters durably promise before replying and durably accept
  before signing; a new proposer must adopt the highest accepted value its
  prepare quorum returns. Removed voters are fenced by the committed
  membership. Replicas fill gaps from bounded certificate suffixes (64 entries
  at a time). Every network envelope signs its message ID, source, target and
  typed payload. Secret payloads never travel in these messages.
- **Consensus log** (`operator/consensus_store.py`).
  `authority-consensus.sqlite3`, a separate SQLite database in WAL mode,
  holding promise and accept state, immutable bootstrap anchors and an
  append-only certificate log, all committed together by compare-and-set
  revision. Every load re-verifies the whole chain of signatures, quorums,
  digests, indices and memberships from the bootstrap anchors. It stores no
  secret payload or key, and repairs its file modes (database, WAL and
  shared-memory files) on every open.
- **Transport** (`operator/transport.py`). Envelopes travel on the
  `AUTHORITY_MESSAGES` topic, which broadcasts, so the adapter drops envelopes
  addressed to other installations before consensus sees them.
- **Service** (`operator/service.py`). An asynchronous driver that admits one
  local proposal at a time, uses bounded queues (128), per-phase deadlines (2
  seconds) and bounded retries (3 attempts), recovers an earlier proposer's
  accepted value before advancing its own, persists the certificate locally
  before reporting success, and broadcasts commits for catch-up. Its
  diagnostics are queue depths and counters only.

The node registers the `AUTHORITY_MESSAGES` topic at startup, but nothing
starts the service, and none of these pieces authorizes any API route. Leader
selection, encrypted replication of authority payloads, OS-protected key
wrapping, gateway fencing leases and automatic gateway failover are not built.

### The isolated qualification fixture

`bench/operator_workload_fixture.py` (outside `src/skulk/`) is an opt-in
local process, not part of a node, for observing unchanged released operator
apps against real pairing and relay code. It combines real pairing, the
encrypted journal, the signed on-demand connector and the TLS authorization
wrapper with a generated FastAPI app, using freshly generated authority and QR
files. It starts no discovery, inference or store clients. An independent
watchdog stops its generated relay when the fixture lease expires or its
parent goes away.

- **Public rehearsal.** A programmatic hook, disabled in the command-line
  tools, can expose the fixture publicly. It requires a dedicated WSS hostname
  bound to the run and a fixture lease of at most one hour. The injected
  controller owns bounded exposure, independent expiry and verified cleanup,
  and must confirm public readiness before pairing is shown. Public route
  startup alone may take up to 120 seconds, capped by the lease's remaining
  time; private retries are unchanged.
- **Observation.** `bench/observe_operator_workload.py` can add a loopback
  TCP bridge and an ASGI metadata adapter. A digest-pinned recorder subprocess
  reduces fixed categories, timings and sizes to aggregate JSON and keeps no
  raw trace or content. Queue overflow or an incomplete flow invalidates the
  observation. It measures the gateway's TCP and ASGI boundary, not delivery
  to a device.

What the fixture shows is not evidence of released-device capacity. Its
contract is in [the fixture guide](../operator-workload-fixture.md).

## Where the code is

Paths are under `src/skulk/` unless they say otherwise.

| Module | What it does |
|---|---|
| `operator/identity.py` | Installation identity file; cluster identity creation and fingerprint. |
| `operator/key_provider.py` | The local-file authority data key (`0600`). |
| `operator/authority.py` | `EncryptedAuthorityStore`: the AES-GCM SQLite journal with compare-and-set appends. |
| `operator/pairing.py` | `OperatorPairingService`: sessions, invitations, challenge and exchange, the device cap, refresh, bearer validation, devices, plugin grants, relay register and forget. |
| `operator/plugin_scopes.py` | The three plugin scopes and the route-to-scope rule. |
| `operator/relay.py` | Relay route storage and tombstones, inner TLS identity, connector generations, `OperatorGatewayConnector`. |
| `operator/relay_protocol.py` | The signed binary connector protocol (hello, lease renewal, heartbeats, open-connection). |
| `operator/relay_registration.py` | Self-service route registration and the default relay origin. |
| `operator/cli.py` | `skulk operator pair`, `configure-relay`, `forget-relay`, `invitations list/revoke`, `devices list/revoke`. |
| `operator/replication.py` | Quorum certificates and memberships (dormant). |
| `operator/consensus.py` | Two-phase consensus participant and signed envelopes (dormant). |
| `operator/consensus_store.py` | Public consensus SQLite log (dormant). |
| `operator/transport.py` | `AUTHORITY_MESSAGES` adapter filtering by installation ID (dormant). |
| `operator/service.py` | Bounded proposal driver (dormant; not started by `Node`). |
| `api/operator_auth.py` | `/v1/auth` routes; the direct-owner boundary; plugin authorization helpers. |
| `api/operator_gateway.py` | `OperatorGatewayAuthorization`: bearer and scope check on the relay listener. |
| `api/operator_remote_access.py` | `OperatorRemoteAccessSupervisor`: follows the stored route at runtime. |
| `api/remote_pairing.py` | `RemotePairingController`: dashboard Pair a phone status and on/off. |
| `api/mobile_compat.py` | Response sanitizer for the released mobile app on the relay listener. |
| `connectivity/tailscale.py` | `is_tailscale_peer`: confirms a Tailscale peer with `tailscale whois`. |
| `utils/info_gatherer/info_gatherer.py` | `StaticNodeInformation` (carries `node_install_id`), `NodePairingGateway` and its publishing policy. |
| `dashboard-react/src/auth/operatorSession.ts` | Browser operator pairing and session. |
| `dashboard-react/src/components/layout/PairingSettings.tsx` | Settings, Devices & pairing: Pair a phone, invitations, devices. |
| `bench/operator_workload_fixture.py`, `bench/observe_operator_workload.py` | Isolated qualification fixture and its observer. |

## What it stores

| What | Where | Owner |
|---|---|---|
| Installation identity | `node-installation.json` in `SKULK_CONFIG_HOME/operator/` (mode `0600`, folder `0700`) | Every node, created on first use |
| Authority data key | `authority-key-v1.bin` in `SKULK_CONFIG_HOME/operator/` (`0600`) | The gateway |
| Authority journal | `authority.sqlite3` in `SKULK_DATA_HOME/operator/`: encrypted cluster key, pairing sessions, invitations and attempts, device credential digests and scopes, relay route | The gateway |
| Inner TLS identity | `relay-tls-v1.pem` and `relay-tls-v1-key.pem` in `SKULK_CONFIG_HOME/operator/` (`0600`) | The gateway, while a route is stored |
| Consensus log | `authority-consensus.sqlite3` in `SKULK_DATA_HOME/operator/` | Dormant; nothing writes it in a running node |
| Pairing-gateway role | `local_pairing_gateway_active` and `node_pairing_gateways` on the in-memory `TelemetryView` | The API sets the local flag; telemetry fills the set |
| Installation IDs of peers | `node_identities` on the `TelemetryView`, shown as `nodeIdentities` in `/state` | Telemetry |
| Browser operator credentials | Module memory in `operatorSession.ts` | The browser tab |

Nothing here is in `State`, the event log or diagnostics, apart from the
non-secret `node_install_id`, which travels in telemetry.

## How it connects

- **Telemetry.** `StaticNodeInformation` carries `node_install_id`;
  `NodePairingGateway` carries the gateway role. See
  [networking](./networking.md) and [state and events](./state-and-events.md).
- **Authority topic.** `AUTHORITY_MESSAGES` has its own bounded producer and
  egress queue but shares the default gossip transport. It is registered but
  unused. See [networking](./networking.md).
- **Stable machine references.** `node_install_id` is used by
  `POST /admin/restart`, by scoped exact-instance requests
  (`allowed_node_install_ids`), and by [restart recovery](./restart-recovery.md)
  to recognize machines across restarts.
- **Endpoints.** Under `/v1/auth`: `pairing-sessions/challenge`,
  `pairing-sessions/exchange`, `token`, `devices`, `devices/{id}`,
  `pairing-capacity`, `pairing-invitations`, `pairing-invitations/{id}`,
  `remote-pairing`, `plugin-grants`, `plugin-grants/{id}`. The full contracts
  are in the [API guide](../api-guide.md#operator-device-pairing).
- **Extensions and native calls.** Plugin routes use
  `authorize_plugin_request` and `authorize_plugin_owner_request`; native
  capability calls take their owner identity from
  `authenticate_capability_owner`. See [extensions](./extensions.md) and
  [native calls](./native-calls.md).
- **Dashboard.** Settings, Devices & pairing drives Pair a phone, invitations,
  devices and plugin grants; the operator session wraps data fetching. See
  [dashboard](./dashboard.md).
- **Configuration.** `connectivity.relay.enabled` and
  `connectivity.relay.registration_url` in `skulk.yaml` control registration.
- **Outside services.** The relay, through `POST /v1/registrations` and the
  route's WebSockets; the local `tailscale` binary for peer verification.
- **Everything else.** The relay listener serves the same API as port 52415,
  so remote devices reach [text inference](./text-inference.md),
  [media](./media.md), the [model store](./model-store.md) and the rest
  through their ordinary routes.

## Rules it keeps

- **Secrets never enter shared state.** Keys, credentials, membership and the
  journal stay out of `State`, telemetry, diagnostics and the event log, so a
  cluster-wide view, log or support bundle can never leak remote access.
- **A durable reference uses `node_install_id`, never the node ID.** The node
  ID can change on restart; a phone's history or a device record must not.
- **No plaintext nonce or token is stored.** The journal holds one-way
  digests inside encrypted records, so a copied database does not yield a
  working credential.
- **Every journal write is compare-and-set.** Concurrent pairings, refreshes,
  revocations and grant edits retry instead of overwriting each other.
- **At most five active paired devices, under any concurrency.** The count
  and the append share one fenced snapshot, so parallel scans cannot slip
  past the cap.
- **One pairing gateway per cluster.** A second gateway would double the cap,
  so the role is advertised and a second one is refused.
- **Owner actions require loopback or a verified Tailscale peer, with an exact
  same origin and no forwarding headers.** A shared address range or a
  header is not proof of who is asking.
- **The relay can never manage pairing or grants.** Those prefixes return
  `404` on the relay listener before any bearer is read, so even a fully
  scoped device cannot extend its own access.
- **Pairing grants no plugin privilege, and a presented bearer is always
  checked.** Plugin actions can spend money or run code, so they need an
  explicit owner grant, and ambient dashboard authority never stands in for a
  bad bearer.
- **The relay carries only opaque bytes.** Inner TLS ends at the gateway and
  is pinned from the QR; the relay never holds the connector key or the TLS
  keys, and registration sends it only digests.
- **Connector generations are reserved durably before use.** A crash may skip
  one but never reuses one, so a stale connector cannot impersonate a new
  session.
- **Remote access never affects the local API.** The relay listener and
  connector run as an optional, supervised unit; corrupt material or a failed
  bind leaves port 52415 serving.
- **The dormant quorum authorizes nothing.** Until it is started and wired,
  no route depends on it.

## Limits

- **Single point of failure.** Remote access depends on one gateway and one
  relay. There is no automatic gateway failover, leader selection, replicated
  authority payload or gateway fencing lease yet.
- **Key at rest.** The authority data key is a `0600` file, not wrapped by
  hardware or the OS keychain.
- **Forgetting a route does not revoke devices.** Phones paired through it
  lose remote access but keep their slots until revoked or until their refresh
  credential expires.
- **Version-two relay routes are not capacity-qualified.** The self-service
  registration path produces version-two routes, but mixed-version upgrade and
  rollback, released-app regression, relay-side authority persistence and
  revocation, and measured qualification at 1,000 to 10,000 devices have not
  been done.
- **Tailscale is optional but load-bearing for remote owner access.** Without
  it, owner actions work only from the gateway machine itself.
- **Relay settings.** `connectivity.relay.enabled: false` keeps phone pairing
  to direct `--exchange-url` addresses; `registration_url` points at a
  self-hosted relay.
- **Lookup detail** (record types, every limit and port) is in the
  [reference](../architecture-reference.md#operator-identity-and-authority-foundation).
