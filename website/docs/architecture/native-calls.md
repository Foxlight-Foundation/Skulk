---
id: native-calls
title: Native capability calls
---

<!-- Copyright 2025 Foxlight Foundation -->

A **capability** is a separately installed application that a managed owner
process runs on a node (see [Extensions and capabilities](./extensions.md)).
This page covers how Skulk calls into those applications directly: how it
reads from them, how it sends them inference requests on behalf of a person
or an API client, how one capability may call another, and how capability
chat models appear in the ordinary chat API. The theme throughout is that
Skulk (called **Core** here, to separate it from the installed applications)
decides *who* is calling and *what they may reach*, while the capability owns
its own accounts, providers and business logic.

Several parts are experimental. The protected read host and the native
inference routes are integrated source, narrow by design (local, explicitly
enrolled, no automatic replay). The capability chat gateway, client
continuation, the native unified chat adapter, the dashboard's caller setup
and native management surfaces are **experimental**; each section says so.

## How it works

```mermaid
flowchart LR
  Client["Dashboard or API client"] -->|"HTTP / WebSocket"| API["Core API<br/><sub>authenticates the caller</sub>"]
  API --> Broker["Native broker<br/><sub>discovery, policy, active call tree</sub>"]
  Broker <-->|"authenticated host channel<br/>(Unix socket or named pipe)"| Owner["Managed owner<br/><sub>one per installation</sub>"]
  Owner <--> Child["Native child<br/><sub>the application</sub>"]
  Broker -. "reads signed manifests" .-> Disk["Installed generation<br/>and policy files"]
```

### Two kinds of caller

Every native call starts with Core establishing the **original caller**: the
person or program the work is ultimately for. Nothing the caller sends (a
header, a JSON field, a prompt) can name that caller; Core derives it from the
connection itself.

- **The direct owner.** `api/operator_auth.authenticate_capability_owner`
  admits a request only from a direct dashboard connection (loopback, or a
  socket peer the local Tailscale authority verifies) that carries no
  `Authorization` header and did not come through the operator gateway. It
  returns `extensions/caller_identity.AuthenticatedOwner`, a process-local
  value with the fixed identity `direct-owner`. It is one owner *realm*, not a
  named human, and it grants nothing by itself.
- **An enrolled inference client.** For the native inference routes only,
  `api/inference_access.authenticate_inference_request` also accepts exactly
  one `Authorization: Bearer ski_<id>_<secret>` header. The connection must be
  HTTPS, loopback, or a verified Tailscale peer, and must carry no forwarding
  headers (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`, `CF-Connecting-IP`,
  `True-Client-IP`). A bad or duplicated bearer is refused with 401; it never
  falls back to owner access. WebSockets require a bearer.

Paired phones and other operator-gateway credentials are refused on both
paths. Native calls are local-owner and enrolled-client features only.

### The host channel between Core and an owner

Core talks to each owner over one private, mutually authenticated stream. It
is separate from the ordinary managed-plugin socket and exists only for owners
built for it.

**Provisioning.** When the manager launches an owner
(`extensions/runtime_service.py` calls
`native_host_binding.provision_native_host`), it makes sure a profile-owned
Ed25519 **Core host key** exists (`native-host-key.json` in the manager root),
then writes a fresh **host binding** for that owner lifetime. The binding names
the manager profile, the installation, the selected signed runtime digest, the
serving node's transport identity, the owner process lifetime and the Core
public key, plus a random server secret. One copy goes to the owner
(`core-host.json` in its installation); Core reads its own copy from
`native-host-bindings/<installation>.json`, never from anything the
application can write. An older owner ignores the file; only a qualified owner
opens a host listener, and the file alone advertises nothing.

**Handshake** (`native_host_protocol.admit_owner` on Core,
`admit_core` on the owner, three-second limit). Core proves it holds the host
key; the owner proves it knows the binding's server secret; both mix fresh
nonces. From the result each side derives two directional HMAC keys. Every
later frame carries a sequence number that must be exactly one more than the
last, a bounded JSON header (at most 256 KiB), an optional raw body (at most
16 MiB), and an HMAC over all of it. A gap, a bad MAC or a malformed frame
**poisons** the channel: it is closed and every pending request fails. The
handshake authenticates the *host role*; it says nothing about who the
original caller is.

**RPC** (`native_host_rpc.Peer`). One reader task owns each channel. Requests
carry increasing IDs and a closed set of operations (`describe`, `invoke`,
`delegate`, `describe_inference`, `infer`, `infer_stream`, `stream_ready`,
`stream_input`, `stream_next`, `delegate_inference`,
`delegate_inference_stream`), and each direction accepts only its own
operations. Replies report one of three outcomes: `complete`, `pre_dispatch`
(provably nothing happened) or `unknown`. Admission has three independent
lanes, enforced on both sides:

| Lane | Operations | Limit |
|---|---|---|
| Ordinary | roots, metadata, delegation | 32 in flight |
| Stream media | `stream_ready`, `stream_input`, `stream_next` | 96 in flight |
| Scoped discovery | `describe_inference` | 32 in flight |

The media lane reserves three slots for each possible ordinary root, so
admitted streams can always make progress; the discovery lane keeps a
capability's directory query from waiting behind a full ordinary lane.

**Cancellation.** If a caller gives up after its request was written, the peer
sends a `cancel` frame and keeps the request's slot until the owner
acknowledges it, within a cleanup bound (three seconds by default; for
inference streams, the bound the signed manifest declares, computed as
`max(3, 3 x shutdown + health + 1)` seconds). No acknowledgment poisons the
whole channel, so a late result can never be matched to a different request.
On the answering side, a reply still queued when it is cancelled withdraws
only that call and sends an `unknown` acknowledgment; a write that was
partly sent poisons the channel. A reply whose per-call guard refuses just
before writing becomes `unknown` without touching the rest of the channel.

**Bytes.** Every raw body is charged to one `NativePayloadBudget`
(`native_host_budget.py`: 64 MiB and 256 frames across all connections, owned
by the event loop) before it is read, and the charge is held until the bytes
are delivered or dropped. Bodies never enter cluster `State` or the event log.

### Discovery: what is installed and live

Both read and inference discovery go through
`NativeCalls.scan_signed_owners` (`extensions/native_calls.py`):

1. List the host bindings (at most 64 installations).
2. For each, in parallel under one shared three-second deadline: take that
   installation's probe lock *first*, then one of 64 shared slots, so many
   waiters for one stalled owner cannot fill the host-wide slots.
3. Check the binding against the current selection (same profile, same
   transport identity, selection enabled, same runtime digest).
4. Read the generation's signed `staged.json` (512 KiB bound) and verify it
   with the installer. Verification runs in a thread that cannot be cancelled,
   so it keeps its own ownership after a timed-out observer leaves: at most one
   per installation and 64 overall; a later scan may join it only for the same
   binding and identical metadata bytes, and the installer fence stays held
   until it finishes. Results are never cached.
5. Connect (one connect lock per installation, so a slow owner never
   serializes others), ask the owner to `describe` its children, and require
   that each child reports the signed manifest digest and exactly the signed
   descriptors.

Owners that fail, time out or disagree contribute nothing. Cancelled RPCs drain
before the scan returns, which can add up to three seconds. Results keep
installed-path order, because policy attenuation compares ordered target lists.
Every listing names the installation, runtime digest, child **incarnation**
(the owner's identifier for one live child channel) and a full target
(child node, capability, version, compiled descriptor revision).

Reads accept only runtime envelope 4 (the native calls profile) with `read`,
`unary` descriptors. Inference accepts only runtime envelope 5 with `read` or
`inference` descriptors, and reads the persisted child identity from the
installation. Stream-mode descriptors are listed only when the owner says the
child supports streaming and the host stream kernel is present. How these
envelopes are signed is on [Extensions and capabilities](./extensions.md).

### Native reads: `/v1/native-capabilities`

`api/native_calls.py` exposes direct-owner routes over a `NativeCalls` broker
built lazily from the protected connection file
(`SKULK_CONFIG_HOME/managed-service/connection.json`):

- `GET /v1/native-capabilities` lists live signed reads. Discovery grants
  nothing.
- `GET` and `PUT /v1/native-capabilities/policy` read and replace the **read
  policy**: a revision, an enabled flag and up to 64 exact grants
  (installation, runtime digest, capability, version, descriptor revision,
  processing domain `local`). It starts disabled. An update must name the
  current revision, and enabling requires every grant to match a live listing.
  Writing the policy cancels every active read.
- `POST /v1/native-capabilities/{plugin}/{capability}/{version}/call` invokes
  one enrolled read with an `application/json` body (16 MiB bound, 10 seconds
  to upload) and an optional `timeout_seconds` (default 10, at most 30).

A call runs like this:

1. Authenticate the direct owner. Reserve body bytes before reading.
2. Run fresh discovery and find exactly one listing; check it against the
   current policy.
3. Mint a root **context**: a record in the public compiled kernel's
   composition contract naming the scope, the caller, the issuing node, the
   executor, the SHA-256 of the exact input, the policy revision, every
   enrolled target, the allowed domain `local`, an empty ancestry and a
   deadline. Core builds this from the authenticated owner; the application
   never supplies it.
4. Check the input against the descriptor's schema, register the call in the
   **active call tree** (at most 64), and send `invoke`. Just before the
   physical write the channel rechecks the policy and the owner lifetime, so
   a policy change that lands while the frame is queued still stops it.
5. Accept only a `complete` outcome with no uncertain or still-running
   children, recheck policy, check the output schema, and stream the bytes
   back while still holding their budget charge.

A client disconnect cancels the call tree. Any unavailable outcome returns 503
with "do not replay automatically".

**Delegation.** While a read is running, its application may ask Core
(`delegate` on the same channel) to call another enrolled read. Core finds the
actual active parent from the requesting peer and call ID, requires a request
number above the last one used, runs fresh discovery, rebuilds the policy
record, and has the public kernel compute the child context from the parent
context, the delegation request and the exact body. If that differs from the
candidate the owner sent, the delegation is refused. The child inherits the
parent's deadline at most. A failed delegation marks the parent uncertain, so
the parent cannot then report success.

### Native inference: `/v1/native-inference`

Inference uses the same host channel with a separate broker,
`extensions/native_inference_calls.NativeInferenceCalls`. One
`api/native_inference_service.NativeInferenceService` is shared by every API
adapter that needs it; it serializes broker replacement when the connection
file changes and drains the old broker first. The API task closes it after
all listeners stop; a standalone router closes its own.

**Caller enrollment** lives at `/v1/inference-access` (`api/inference_access.py`,
direct owner only, bodies at most 128 KiB, `no-store` responses):

- `GET /owner` returns the owner's principal (`direct-owner` under issuer
  `core-profile:<profile_id>`). It is not a credential.
- `GET`, `POST /clients` and `DELETE /clients/{id}` list, create and revoke
  client credentials under a revision fence. A new bearer is returned once;
  Core stores only an HMAC digest of it (`extensions/inference_callers.py`).
  New clients can do nothing until the policy grants them something.
- `GET` and `PUT /policy` read and replace the **inference policy**
  (`native_inference_authority.InferenceAccessPolicy`): per caller, up to 64
  exact grants (installation, runtime digest, persisted child identity,
  capability, version, descriptor revision, behavior `read` or `inference`,
  processing domain `local`, `private_site` or `external`, and I/O mode), plus
  an optional maximum duration. Enabling it requires each client to be
  enrolled and unexpired and each grant to match the currently selected,
  signed runtime-5 declaration (`inference_enrollment.py`). It does **not**
  require the target to be running: an offline target stays a permission
  and supplies no capacity.

Client creation, revocation and policy writes all take the same
`native-policy.lock` used by the read policy. The caller issuer is the stable
manager profile, not the transport identity, so ordinary Core reattachment
keeps clients, lifetimes, revocations and grants; a stale transport attachment
is still refused because every check compares the current `host.json`.

**A unary call** (`POST /v1/native-inference/{plugin}/{capability}/{version}/call`,
JSON input at most 64 KiB):

1. Authenticate the owner or client; run fresh discovery; find one listing.
2. Authorize the caller against that exact grant.
3. Intersect every deadline that exists: the optional `timeout_seconds`, the
   caller's maximum, the manifest's `inference_seconds` and the credential's
   expiry. If none exists, there is no generation timeout. Health, startup and
   partial-I/O bounds stay separate resource limits.
4. Mint a composition-3 context. Its allowed targets are the caller's grants
   (only `read` grants when the target itself is a read), and its domains are
   the domains of those grants.
5. Dispatch as for reads, with the guard rechecking current caller, policy
   revision, owner lifetime and deadline at the physical write. A background
   watcher re-runs that check every 250 ms and cancels any active call whose
   authority is gone.

Owners see the full directory; a client sees only targets it is granted.

**A stream** (`WS /v1/native-inference/{plugin}/{capability}/{version}/stream`,
bearer only) carries the three stream modes. The first text message is the
JSON input; Core then sends `{"type":"ready","call_id":...,"mode":...}`, after
which binary packets in the native transport format flow in both directions
(`extensions/native_inference_streams.py`). One receive task owns the socket
for the whole call, so disconnect is always observed, even during discovery,
startup or a blocked write; it hands frames to a queue of eight, each holding
a budget charge, and a full queue ends the call rather than blocking.
Each output is checked against the descriptor's schemas and keeps its byte
charge until it is written. Success needs the native `end`, completion of the
control RPC and every descendant finished. The server applies a 2 MiB
WebSocket message bound shared with the realtime API
(`api/server_config.py`).

**Delegation and scoped discovery.** During an inference call, the
application may ask Core three things on the host channel:

- `describe_inference` for one exact target: Core checks it is in the
  parent's allowed targets and returns its descriptor. Nothing is dispatched.
- `describe_inference` with `query_kind: "directory"`: a read-only directory
  for this parent. Core binds the query to the parent's scope and input hash,
  requires a fresh monotonic query number, and allows one query per parent at
  a time. It returns only listings the original caller is granted *now*
  (exact runtime generation included), within the parent's targets and
  domains, excluding the executor and its ancestors, and nothing once the
  ancestry is eight deep. At most 4,096 offers and 8 MiB. The query holds its
  slot until the reply is physically written, and the reply is withdrawn if
  the parent completes or loses authority first. The directory grants
  nothing and selects nothing.
- `delegate_inference` or `delegate_inference_stream`: as for reads, Core
  recomputes the child context through the public kernel and refuses any
  difference. The child's deadline is the smallest of the parent's and the
  requested budget; a delegated stream is also capped by the caller's maximum
  and the target's manifest bound.
  Delegated stream media then flows through `stream_ready`, `stream_input`
  and `stream_next` on the media lane.

The parent holds custody of its children until they finish cleaning up, and
a parent whose execution has completed can no longer delegate.

### Capability chat gateway (experimental)

`api/inference_gateway.py` lets a capability offer chat models through the
ordinary OpenAI-style API without Core holding any provider credentials. It
works with the existing managed-capability call path rather than the native
host channel.

1. **Catalogs.** A capability declares a unary descriptor annotated
   `inference.catalog` with contract `chat.completions@0.1.0` or `@0.2.0`.
   `API._read_capability_chat_catalogs` reads at most the first eight such
   descriptors concurrently on the local node, each with a five-second budget
   inside a six-second total, retrying at most three times only on
   `overloaded` or `provider_error`. Completed reads survive the aggregate
   timeout. Callers arriving during a read share it (queue time counts against
   their budget); later callers always read afresh. A successful empty
   catalog withdraws the models at once. A catalog is accepted only if the
   same owner also serves the matching chat stream descriptor.
2. **Models** appear in `/v1/models` as `capability/<callable>/<model>`. They
   are not mounted instances.
3. **Admission.** A `capability/...` chat request is direct-owner only. Its
   `inference_policy` (`local_only`, `included_only`) is a hard filter on the
   catalog's processing domain and usage class.
4. **Signing.** `GatewaySigner` keeps one Ed25519 key at
   `SKULK_DATA_HOME/inference/gateway.key`, created complete-before-publish
   with `utils/runtime_files.py` (owner-only on POSIX and Windows); a
   concurrent creator never replaces the first winner, and unsafe existing
   state returns 503 without rotating. `GET /v1/inference/gateway` returns the
   public key. Each request is signed with the target, descriptor and catalog
   revisions, the model, a nonce and a 30-second expiry. Version 0.1 signs the
   whole request (at most 48 KiB encoded). Version 0.2 signs only the body's
   size and SHA-256, then uploads the exact bytes (at most the catalog's
   bound, never above 16 MiB) as 1 MiB chunks on the stream's input within 30
   seconds, then half-closes. The capability verifies the signature against
   its own delegation policy.
5. **Response.** `chat_response` adapts provider frames to chat completions.
   Success needs both a completion event and transport completion; otherwise
   the caller gets a safe error and no `[DONE]`. Streaming has no total output
   cap; collected JSON stops at 262,144 characters as a memory guard. Cleanup
   (closing the iterator and cancelling the provider output, three seconds
   each) is entered before the first event is yielded and is shielded from
   ASGI cancellation; a close failure never skips provider cancellation.

Version 0.2 catalogs declare per-model features, including `text_file_input`
and `pdf_input`, separately. Core's native text and vision paths refuse
document parts; attachment interpretation belongs to the capability.

### Client continuation (experimental)

Continuation lets a registered browser or client continue a conversation the
capability stores, without resending full history and without Core holding the
key or the conversation (`api/inference_continuation.py`).

- The client sends a detached `Skulk-Continuation-Proof` header: unpadded
  base64url (at most 4,096 characters) of a signed request naming the
  contract `chat.continuation@0.1.0`, `start` or `continue` (a handle is
  required exactly for `continue`), the target, the exact HTTP body's size and
  SHA-256, a nonce and an admission deadline no more than 60 seconds ahead.
- Core checks the encoding, the body hash and the deadline, and checks that
  the target is a continuation descriptor (`inference.chat` pointing at this
  chat callable, authorization `caller.ed25519@0.1.0`) served by the same
  owner as the chat. The capability verifies the signature, the client
  registration and current authority.
- A successful terminal carries a content-free **receipt** (conversation,
  handle, history fingerprint, request nonce). Core exposes it only after
  clean transport completion.
- `POST /v1/chat/continuation/receipt` looks up a receipt with a separately
  signed query; it can never start inference. Half-close, collection or
  cleanup failure returns a fixed 503 meaning "uncertain"; caller cancellation
  still propagates as cancellation.

In the browser, `dashboard-react/src/store/chatContinuation.ts` keeps a
non-extractable Ed25519 key in its own IndexedDB database
(`skulk-chat-client-v1`), which needs a secure context. Conversation metadata
keeps only public enrollment, receipts and pending-attempt fences. How Chat
stores history, coordinates writers and recovers uncertain attempts is on the
[dashboard page](./dashboard.md).

### Native unified chat adapter (experimental)

The same chat surface also exposes native inference destinations, so a chat
model can be served through the protected host with per-caller grants.

- `api/native_chat_catalog.native_chat_catalogs` reads, for this caller only,
  each granted unary `read` descriptor annotated `inference.catalog` (at most
  eight, five seconds each, six seconds in all, never cached across callers).
  It pairs the catalog with exactly one chat destination on the **same child**
  (same installation, runtime, incarnation and child) through explicit
  `skulk.application-envelope@1.0.0` annotations, and optionally one
  continuation destination the caller is also granted.
- `api/native_chat.NativeChatGateway` adds these to `/v1/models` as
  `native/<installation>/<capability>@<version>/<model>`. An invalid API key
  adds no native models and does not fall back to owner access. A chat
  request is still signed by the gateway key, so both the native grant and
  the capability's own delegation apply.
- `api/native_chat_stream.NativeChatResponse` performs the HTTP writes inside
  the native invocation, so revocation cancels the write itself. Output
  leases are held through delivery. Semantic refusals drain the terminal,
  `end` and control completion before the safe error is written. The final
  write runs after native retirement has drained, still guarded by the
  original caller and disconnect checks; completed execution cannot delegate.
  A collected response that fails after it started aborts the transport
  rather than sending a body that looks successful.
- Receipt lookup selects the transport with `?native_model=`; the signed
  application target inside the proof is unchanged.

This is explicit destination dispatch, not routing: Core picks no model and
classifies no task.

### Native caller setup in the dashboard (experimental)

Settings has an **Inference access** panel
(`dashboard-react/src/components/layout/InferenceAccessPanel.tsx`) that saves
immediately, separately from the general Settings draft. It reads the owner
principal, clients, policy and directory, presents signed listings as unchecked
choices labelled with effect and processing domain, and writes exact grants
under the policy revision. A new client key is shown once from component
state only. Opening a capability or connecting its account enrolls nobody.

### Native management surfaces (experimental)

A native application may declare a management web page. The owner runs it
behind a proxy on its own `127.0.0.1` port and reports it as a ready
`proxied` surface. `extensions/managed.summaries_for` carries it to the
topology as an ordinary "open" action only if the URL is plain `http` on
`127.0.0.1`, port 1024 to 65535, with no credentials, query or fragment. The
dashboard opens it in its own browser origin; Core never mounts capability
JavaScript under the dashboard's origin, never shows the child's private
port, and opening the page grants no inference. Listener custody, Host and
Origin checks, the application's own session and CSRF checks, and closing
connections when health is withdrawn are the owner's job.

## Where the code is

| Module | What it does |
|---|---|
| `api/native_calls.py` | `/v1/native-capabilities` routes: directory, read policy, unary read call. |
| `api/native_inference.py` | `/v1/native-inference` directory, unary call and stream WebSocket. |
| `api/native_inference_service.py` | One shared inference broker per API, with serialized replacement and drain. |
| `api/inference_access.py` | Caller authentication and `/v1/inference-access` enrollment routes. |
| `api/inference_gateway.py` | Capability chat catalogs, gateway signer, body upload and chat response adapter (experimental). |
| `api/inference_continuation.py` | Continuation proofs, receipts and their checks (experimental). |
| `api/native_chat_catalog.py`, `api/native_chat.py`, `api/native_chat_stream.py` | Native unified chat adapter (experimental). |
| `api/main.py` | Wires the routers; `/v1/inference/gateway`; capability chat dispatch and catalog sharing; receipt route. |
| `api/operator_auth.py` | `authenticate_capability_owner`: direct-owner admission. |
| `extensions/caller_identity.py` | `AuthenticatedOwner`, the process-local owner realm. |
| `extensions/native_host_protocol.py` | Host binding, handshake, frames, MAC and sequence fencing. Mirrored byte for byte in the owner. |
| `extensions/native_host_rpc.py` | Bidirectional RPC peer: lanes, cancellation, reply guards. Mirrored in the owner. |
| `extensions/native_host_binding.py` | Core host key and per-lifetime binding provisioning. |
| `extensions/native_host_budget.py` | Shared byte and frame budget. |
| `extensions/native_calls.py` | Read broker: signed discovery, read policy, active call tree, read delegation. |
| `extensions/native_contracts.py`, `extensions/native_call_contracts.py` | Signed native manifests and the public compiled call kernel. |
| `extensions/native_inference_calls.py` | Inference broker: authorization, deadlines, streams, delegation, scoped discovery. |
| `extensions/native_inference_hosts.py` | Runtime-5 inference discovery and listings. |
| `extensions/native_inference_streams.py` | One guarded native stream and its output leases. |
| `extensions/native_inference_contracts.py` | Inference manifests and the public inference kernel and its cohort receipts. |
| `extensions/native_inference_authority.py` | Principals, grants, policy and credential records; 128 KiB bound. |
| `extensions/inference_callers.py` | Client credentials and per-call authorization. |
| `extensions/inference_enrollment.py` | Verifies grants against selected signed runtime-5 declarations. |
| `extensions/managed.py` | Projects ready loopback management surfaces into topology. |
| `dashboard-react/src/store/chatContinuation.ts` | Browser continuation key and proofs. |
| `dashboard-react/src/components/layout/InferenceAccessPanel.tsx` | Settings caller setup. |

## What it stores

All of these are local to one node. None is cluster `State`, an event or
telemetry, and capability backup or restore never replaces Core's files.

| What | Where | Owner |
|---|---|---|
| Protected connection to the plugin manager | `SKULK_CONFIG_HOME/managed-service/connection.json` | Local service setup |
| Manager attachment (profile, transport identity) | `host.json` in the manager root | Manager |
| Core host key | `native-host-key.json` in the manager root | Core, under `native-host-key.lock` |
| Host binding, Core copy | `native-host-bindings/<installation>.json` | Manager launcher |
| Host binding, owner copy | `installations/<installation>/core-host.json` | Manager launcher |
| Read policy | `native-read-policy.json` | Core, under `native-policy.lock` |
| Inference clients (HMAC digests, never bearers) | `inference-clients.json` | Core, under `native-policy.lock` |
| Inference policy | `native-inference-policy.json` | Core, under `native-policy.lock` |
| Gateway signing key | `SKULK_DATA_HOME/inference/gateway.key` | API |
| Open channels, active call trees, metadata inspections, byte budget | Memory in the brokers | One broker per API |
| Shared chat catalog read | Memory in `API` | API |
| Browser continuation key | IndexedDB `skulk-chat-client-v1` | Dashboard |

Policy and credential files are owner-only and bounded (128 KiB for
inference authority records).

## How it connects

- **Managed owners and the plugin manager** ([Extensions and capabilities](./extensions.md)):
  install, select and launch the applications; the launcher provisions the
  host binding; runtime envelopes and their signing are defined there.
- **Managed capability streams** ([Extensions and capabilities](./extensions.md)):
  the capability chat gateway uses the existing capability call and stream
  path, not the native host channel.
- **Operator identity** ([Operator identity](./operator-identity.md)): direct
  dashboard authority and the refusal of paired and gateway credentials.
- **Text inference** ([Text inference](./text-inference.md)): the shared
  `/v1/chat/completions` and `/v1/models` endpoints, which branch to these
  adapters on the `capability/` and `native/` model prefixes.
- **Dashboard** ([Dashboard](./dashboard.md)): Chat model selection,
  continuation controls, browser chat storage, Settings caller setup and
  topology surfaces.
- **Endpoints**: `/v1/native-capabilities`, `/v1/native-inference` (HTTP and
  WebSocket), `/v1/inference-access`, `/v1/inference/gateway`,
  `/v1/chat/continuation/receipt`. Contracts are in the
  [API guide](../api-guide.md); lookup tables are in the
  [architecture reference](../architecture-reference.md).

No topic, event or command belongs to this part. Nothing here crosses
between nodes.

## Rules it keeps

- **Only the connection establishes the original caller.** Headers, payloads,
  prompts, gateway-signed bodies and author node IDs never name or replace
  it, because an application must not be able to borrow another caller's
  permissions.
- **Discovery and identity grant nothing.** Listing a target, holding a
  bearer or logging into a provider never permits a call; only an explicit
  owner grant does, so a new client or a newly installed capability starts
  with no reach.
- **Authority is checked at the physical write.** Every send rechecks caller,
  policy revision and owner lifetime just before bytes leave, and a 250 ms
  watcher cancels withdrawn inference work, so revocation stops queued and
  running work, not just new requests.
- **An uncertain outcome is never replayed.** Lost replies, cancellation and
  channel failure report "unavailable, do not replay"; only `pre_dispatch`
  proves nothing ran, because a model call may have spent money or changed
  state.
- **Core recomputes every delegated context.** The owner's candidate is
  compared with what the public kernel derives from the actual active parent,
  so an application cannot widen targets, domains, deadline or ancestry.
- **Bytes are owned until delivered.** A body keeps its budget charge from
  read to write or discard, so memory stays bounded under load and nothing
  leaks on cancellation.
- **A malformed channel is fenced whole.** A bad MAC, a sequence gap, a
  partial write or an unacknowledged cancellation closes the channel, because
  a late frame could otherwise match the wrong request.
- **Bodies stay off the cluster.** Native inputs and outputs never enter
  `State`, the event log or telemetry.
- **Core holds no provider state.** No provider account, credential, HTTP
  client, checkpoint or continuation private key lives in Core; the
  capability owns and independently enforces them.
- **A stream succeeds only on a verified terminal.** Native `end`, control
  completion and drained descendants are all required, so a truncated stream
  is never reported as complete.

## Limits

- **Local only.** All native calls go to owners on the same node as the API.
  There is no remote Fabric admission, and the capability chat gateway reads
  only local catalogs.
- **Not a sandbox.** Installed code runs as the same account and is trusted
  code; the host channel authenticates roles, it does not isolate them.
- **No routing.** Nothing here chooses a model or classifies a task; every
  call names an exact destination.
- **Reads are narrow.** The read host admits only enrolled `local` unary
  reads from the direct owner, with a 30-second ceiling. Governed or write
  effects, paired clients and streaming reads are not admitted.
- **Owner-only gateway.** `capability/` chat admits only direct-owner
  requests. Enrolled clients reach capability chat only through `native/`
  models.
- **Fixed bounds**: 64 installations, 64 active calls per broker, 64 grants
  per caller and 64 callers, 256 stored clients, 16 MiB native bodies, 64 KiB
  native inference JSON input, eight queued stream frames, 4,096 discovery
  offers or 8 MiB; scoped discovery returns nothing once ancestry is eight
  deep.
- **Catalog reads stop at eight.** Only the first eight catalog descriptors
  are read; a ninth is not queued.
- **Same-build owners.** The host protocol modules are mirrored in the owner,
  and only owners built for the current native profiles open the host
  listener; older owners keep their previous behavior and expose nothing
  here.
