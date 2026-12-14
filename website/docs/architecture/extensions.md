---
id: extensions
title: Extensions and managed plugins
---

<!-- Copyright 2025 Foxlight Foundation -->

Extensions let behavior that Skulk does not ship ride the cluster without a
fork of Skulk: an audit logger, a request filter, a speech service, a cloud
GPU provisioner. There are two kinds. An **in-process extension** is a Python
package installed beside Skulk and loaded into the API process. A **managed
plugin** is a signed release that Skulk installs into its own isolated
environment and runs as a separate process, under a local plugin manager
service. Both speak the same contract to the rest of the cluster: they can
watch chat, describe themselves on the telemetry plane, and serve
**capabilities** (named, versioned, schema-described calls) that other nodes
can discover and call. This page is the design; writing an extension is in the
[Extensions developer guide](../extensions.md).

Native capability calls and inference delegated through installed
capabilities are a separate part: see
[Native calls and delegated inference](./native-calls.md).

## How it works

```mermaid
flowchart LR
  subgraph APIProc["API process (one node)"]
    Loader["LoadedExtensions<br/><sub>guarded dispatch</sub>"]
    InProc["In-process extensions<br/><sub>entry points</sub>"]
    Builtin["Built-in providers<br/><sub>tts, stt, stt.realtime, vad</sub>"]
    Adapter["Managed owner adapters<br/><sub>managed.py</sub>"]
    Services["ManagedServices<br/><sub>watches the manager</sub>"]
  end
  subgraph Svc["Plugin service (separate OS service)"]
    Manager["Plugin manager"]
    Ctl["Controller per installation"]
    Owner["Owner process<br/><sub>signed release</sub>"]
    Child["Children<br/><sub>capability nodes</sub>"]
  end
  InProc --> Loader
  Builtin --> Loader
  Adapter --> Loader
  Services --> Adapter
  Services -- "protected socket" --> Manager
  Manager --> Ctl --> Owner --> Child
  Adapter -- "control.sock / host.sock" --> Owner
  Loader -- "tags, summaries" --> Tele["TELEMETRY"]
  Loader -- "stream media" --> PD["PROVIDER_DATA"]
```

Everything an extension does reaches Skulk through one object,
`LoadedExtensions` in `extensions/loader.py`. It holds every loaded extension,
the built-in providers and the adapters for managed owners, and it is the only
place extension code is called. That is how one rule can hold everywhere: a
broken extension is logged and skipped, and serving goes on.

### In-process extensions

At node startup, on nodes that run an API, `load_extensions()` scans the
`skulk.extensions` entry-point group once. Each entry point is a zero-argument
factory that returns an object with a `name`, a `skulk_requires` PEP 440
version specifier and an optional `chat_middleware()`. The loader reads that
metadata once under a guard and checks the specifier against the running
Skulk version. A mismatch is refused with an error, for the same reason a
mixed-version cluster is refused: a plugin built for another Skulk is untested
against this one, and the fix is to upgrade the fleet and its extensions
together. Every other failure (an entry point that will not import, a raising
factory, unreadable metadata) is logged and skipped; the loader never raises.
`SKULK_EXTENSIONS_DISABLE=1` is the node-local kill switch: it skips
entry-point discovery and disables capability admission for managed owners.

Chat middleware has two hooks:

- **`transform_chat_request`** runs on the API node after the OpenAI adapter
  and before the request goes to the master. It may return changed task
  parameters, for example a longer system prompt. Middlewares run in order; a
  raising one is skipped and the request continues with the last good
  parameters.
- **`observe_chat_response`** gets an immutable `ChatResponseSummary` (final
  text, thinking text, finish reason, whether it ended in error) in a
  background task once the response ends. Skulk does the accumulating itself
  (`tap_chat_stream`), so an observer can never reorder, corrupt or stall the
  tokens a client receives. A stream that ends without a terminal chunk, such
  as a client disconnect, still produces a partial summary.

Both hooks also run on the [steward's](./steward.md) turns, which do not go
through the ordinary dispatch path. The turn is shown to middleware in the
same shape as any chat: the steward's system prompt as `instructions` and the
operator conversation as `input` (`API._steward_extension_transform`). Only
those two are read back, because model, sampling and tools belong to the
steward, and a transform that leaves the turn without a trailing user message
is discarded. The observer fires once per turn: the investigation's own steps
and the liveness canary pass `extension_tap=False`, so observers see
conversations, not the steward's internal machinery.

Every hook call receives an `ExtensionContext` (`extensions/types.py`): the
node's identity, the running Skulk version, `embed_texts` (the in-process
equivalent of `POST /v1/embeddings`), the telemetry-plane surfaces, the
capability verbs `describe_node`, `call_capability` and `stream_capability`,
and `steward_actions_allowed`, described below.

The API starts extensions only once its runtime begins, on the same event loop
that serves requests. `on_start(context)` runs once, guarded; it exists so a
pure provider, which has no chat hook, can still register at startup. At
shutdown the API withdraws discovery first, then runs every `on_stop()` hook
concurrently under one shared, cancellation-shielded thirty-second budget, so
one slow extension cannot stop another from flushing its state.

### Citizenship on the telemetry plane

An extension is not a guest watching Skulk from outside: the context gives it
the same plane a node uses to describe itself.

- **`read_cluster()`** returns an immutable per-node snapshot
  (`ClusterNodeView` in `extensions/telemetry.py`): backends, participation
  role, accelerator vendor, version, RAM, last telemetry time and advertised
  capability tags. A plugin discovers the fabric it belongs to without
  touching `State` or the event log.
- **`advertise_capability(tag)`** publishes an opaque tag this node offers, in
  the node's `NodeCapabilities` telemetry reading; peers see it the way they
  see a node's backends. **`withdraw_capability(tag)`** removes it, and peers
  see the smaller set on the next gossip round. Nothing about a tag is
  event-sourced.
- **`publish_capability_node(summary)`** publishes a bounded summary of a
  managed child that has its own user interface (a **capability node**):
  identity, owner-reported status, link surfaces and declared actions, never
  credentials or private paths. It rides the plane as a `NodeCapabilityNodes`
  reading (at most 16 per host), appears as `capabilityNodes` in `GET /state`,
  and the [dashboard](./dashboard.md) draws it as a satellite of its host
  whose flyout opens the surfaces and runs actions through
  `POST /v1/capabilities/call`. Satellite health comes from the summary alone
  and never folds into the host's health.
  **`withdraw_capability_node(plugin_id, node_id)`** removes it.
  `SKULK_TEST_CAPABILITY_NODE=<url>` publishes one stand-in node so the
  topology layer can be exercised without a plugin.

Management-only API nodes (no worker) publish these tags and withdrawals on
the normal telemetry cadence without advertising inference backends.

### Providers and capability calls

An extension can also be a **provider**: it serves capabilities of its own.
The set of future capabilities is open, so Skulk standardizes the description,
not the capabilities. A provider publishes one `CapabilityDescriptor`
(`extensions/capabilities.py`) per capability: an id, a semantic version, a
description written for people and models, JSON Schemas for input and output,
and the **I/O mode**: unary, server streaming, client streaming or
bidirectional. A caller that has never heard of a capability can read what it
does, validate payloads against its schemas, and pin the exact descriptor
revision it read.

Discovery has two layers. The descriptor's id is advertised automatically as
the node's telemetry tag (cheap, gossiped). The full descriptor is fetched on
demand through `describe_node()` or `GET /v1/capabilities` (heavy, read from
the node itself or proxied to a peer's API). A reference provider lives at
`examples/extensions/echo-provider/`.

A provider that implements `handle_call` serves unary calls:
`call_capability(node, id, version, revision, payload)`. The call goes
directly to the named node (the master is never in the path and nothing is
event-sourced), names the descriptor revision the caller discovered so
discovery and invocation cannot silently disagree, and is schema-checked in
both directions. It is bounded by a deadline (30 seconds by default, 300 at
most), a 1 MiB payload and result cap, and eight concurrent calls per node
(`extensions/calls.py`, `API` in `api/main.py`). Every failure comes back as a
typed `CapabilityResult` error (`not_found`, `revision_mismatch`, `overloaded`,
`timeout` and so on), never an exception.

One `id@version` has one provider per node. Built-in providers are prepended
(`with_builtin_extensions`), so first-party contracts win deterministically
over an external extension that claims the same `id@version`.

### Provider streaming

The three streaming modes make providers useful for media rather than only
JSON. Opening a stream is a control-sized peer API request that performs
admission, including an optional `admit_stream` hook that can refuse on live
conditions (a mounted model that just went away) before anything streams; a
node runs at most eight streams at once. The media then flows on the
`PROVIDER_DATA` topic directly between caller and provider nodes, with the
master, `State` and the event log outside the path. See
[Networking](./networking.md) for the data plane itself.

Both directions follow one lifecycle (`extensions/streams.py`): `started`,
ordered chunks, then exactly one terminal (`completed`, `failed` or
`cancelled`) per active direction. Skulk owns the mechanics so provider code
cannot break them: it emits `started` itself, checks the handler's sequence
and each chunk's schema, withholds the terminal until the handler's iterator
has returned and run its `finally` cleanup, closes a misbehaving handler's
iterator before publishing a failure for malformed output, turns a sequence
gap that does not resolve within its deadline into a failure, and cancels
abandoned calls. Raw media travels outside JSON, as bounded inline bytes (up
to 1 MiB) or staged blob references.

For client-streaming and bidirectional calls the caller gets an input sink
beside the output stream, and the two directions end independently: the
caller's `complete()` is a half-close of input only, and output continues
until the provider finishes. That is what the batch `stt@1.0.0` transform
needs (send all the audio, half-close, receive the transcript), and what the
realtime speech providers need (input and output run together for a whole
utterance). Back-pressure is kept per owner, call and direction, so one slow
consumer cannot stall another stream.

Production API nodes prepend the first-party providers `tts@1.0.0`,
`stt@1.0.0`, `stt.realtime@1.0.0` and `vad@1.0.0` (`extensions/speech.py`,
`extensions/vad.py`). They are facades over core speech serving, not second
runtimes; see [Media](./media.md).

### Managed plugins: the moving parts

A managed plugin runs outside the API process, as a signed release in its own
environment, so that a capability can bring its own dependencies, survive a
Skulk restart and be stopped or rolled back on its own.

```mermaid
flowchart TB
  OS["OS service<br/><sub>launchd, systemd or Task Scheduler</sub>"]
  Boot["service_bootstrap.py<br/><sub>stdlib only, verifies the copy</sub>"]
  Mgr["runtime_manager.py<br/><sub>protected local socket</sub>"]
  Ctl["runtime_controller.py<br/><sub>durable stop/select/start</sub>"]
  Svc["runtime_service.py<br/><sub>one owner lifetime</sub>"]
  Own["Owner process<br/><sub>signed release</sub>"]
  OS --> Boot --> Mgr --> Ctl --> Svc --> Own
  Dl["runtime_download.py,<br/>runtime_catalog.py"] --> Inst["runtime_install.py<br/><sub>verify, stage, seal</sub>"]
  Mgr --> Dl
  Inst --> Sel["runtime_selection.py<br/><sub>journaled selection</sub>"]
  Sel --> Ctl
```

- The **plugin manager** (`runtime_manager.py`) is a long-running service with
  one fixed, owner-only local socket, shared by the terminal tools and the
  API. It registers up to sixteen installations, supervises a controller for
  each and keeps broken installations visible. It accepts no executable or
  path from a caller and approves no spending.
- The manager runs from its **own copy of Skulk** (`service_snapshot.py`):
  exact dependency files, the effective Skulk source, the native bindings and
  the declarative resources under `skulk/resources`, copied without resolving
  versions or touching Skulk's own environment. Editable-checkout redirection
  is dropped; unknown path hooks and outside links are refused. The copy is
  why a Skulk update cannot break a running plugin service mid-flight.
- `service_bootstrap.py` uses only the standard library, runs with site
  initialization disabled, verifies the selected copy's complete file seal
  and then starts the manager. On macOS and Linux it replaces itself with the
  manager. On Windows it stays as the manager's parent inside a Job Object,
  so ending it ends everything the manager started.
- Each installation has a **controller** (`runtime_controller.py`) holding
  durable stop, select, activate, disable and uninstall operations, and a
  **launcher** (`runtime_service.py`) that runs one owner lifetime.
- The **owner** is the release's own entry point: the archive's fixed
  `__owner__` module, or the `owner` launcher a signed wheel declares under
  `skulk.capability_runtime`. It in turn runs the **children** that serve
  capabilities.

### Installing a release

Each installation has one owner-configured HTTPS release source
(`runtime_download.py`) and a publisher trust record: the publishers and
their Ed25519 release keys, revocations, a revision and an expiry. Changing
the source or trust needs direct owner authority, never a remote plugin grant.
Feed credentials are write-only references. The signed metadata is verified
before any artifact is transferred; transfers refuse redirects, are bounded,
and must match the signed sizes and hashes exactly.

`runtime_artifacts.py` then authenticates the complete signed artifact without
importing any plugin code. A runtime envelope's version is read together with
its signed release version, and the pair picks exactly one signing scheme:
the application-root pair `(3, 1)` keeps plain canonical signature bytes,
and the native pairs `(3, 2)`, `(4, 2)` and `(5, 3)` use domain-separated
signatures (`skulk.runtime/<n>\0`). A failed signature is never retried under
another scheme, and a record that mixes application-root and native claims is
refused. Envelope 3 (application roots) signs one to eight distribution
names; the verifier walks the dependency graph from those roots and the
launcher-provider wheels and refuses anything the graph does not reach, or
any external URL, extra-dependent or incompatible package. No package
resolver runs. The native envelopes and their profile cohorts are described in
[Native calls](./native-calls.md); the full list is in the
[reference](../architecture-reference.md#extensions-plugins).

`runtime_install.py` measures the exact Skulk build and installs the wheels
offline into a separate environment. A protected journal keeps operation IDs,
the trust floor and interrupted generations. Cancelling the caller does not
abandon owned install work, and only an fsynced completion marker publishes a
staged generation. Staging never switches the active owner.

`runtime_integrity.py` **seals** an installed generation: every file, its
permissions and the interpreter identity. A missing or changed seal is refused
before private Python can run, and runtime commands disable bytecode writes.
The interpreter is the one member allowed to move: when a Skulk update or an
application move leaves the sealed base behind, `adopt_current_interpreter`
repoints the environment at the running interpreter of the same Python minor
version and reseals, but only once every other file matches the seal exactly.
Every tree walk in this subsystem ignores the `.DS_Store` and AppleDouble
`._` files a desktop file browser leaves, so browsing the service root cannot
stop the manager.

`runtime_selection.py` makes a staged generation the desired one. Under the
installer and supervisor locks it re-verifies the generation and its seal,
journals the intent and atomically publishes one selection. Rollback keeps the
highest selected sequence. A change between incompatible state or
configuration shapes, or between the legacy, native-transport and native-calls
interpretations, needs an explicit migration. A release that only rewords a
setting, changes a default or adds an optional setting keeps its settings
without migration when its owner speaks plugin protocol 3 or later, because
such an owner revalidates stored settings against the new schema before its
child starts. An explicit disable can supersede a stalled activation: its
journal links the old intent, unpublished old transitions become
`superseded`, and published ones stay complete. Live work is never
interrupted by a competing request.

The controller adds **preview before stop**: activating a different target
first checks revision, signed artifacts, permissions and migration
compatibility, so a healthy owner is not stopped for a change that would
fail. `select` keeps a verified generation with its owner stopped (for setup
or migration); starting it needs a separate `activate`. Accepted operations
survive client disconnects and manager restarts, and are reconciled across
the atomic publication boundary. The dashboard and `skulk-plugin-service
manage` separate release review, staging and the acceptance of permissions
and activation into distinct consents.

### The capability catalog and the built-in store

A host can read one signed **capability catalog** at a time for discovery
(`runtime_catalog.py`): the built-in store, or a private catalog the owner
configures with its own discovery trust and an optional write-only credential.
Reading a catalog selects, stages and installs nothing.

The built-in store (`capability_store.py`) needs no configuration. Skulk ships
the store's TUF root as package data (`capability_store_root.json`, so the
manager's copy of Skulk carries it), and for plugins the store's TUF
repository at `skulkapps.foxlight.ai` signs the target
`v1/publisher-trust.json`: the publisher trust the store vouches for. (The
same repository signs engine publisher trust as a separate target, kept in a
separately named copy; see [Add-on engines](./add-on-engines.md).) A host with no source uses the store.
Each read refreshes the TUF metadata and applies a newer trust revision exactly
as published, never an older one. A hash-bound copy of the last verified
trust serves while the store is unreachable, until that trust expires. TUF
only anchors and renews trust: the catalog and every release keep their own
publisher signatures, floors and expiry. A build without the root has no
built-in store.

Each catalog address keeps its own trust history and revocations, so
switching between the store and a private catalog never lowers another
address's floor or moves revocations between them. The dashboard asks the
host to number a new private trust one above that address's floor, so
re-adding a catalog is never refused as a rollback.

The store serves three catalog documents: the original `catalog.json`,
`catalog-v3.json` (up to sixteen capabilities per application) and
`catalog-v4.json`, which is native-aware and signed over `skulk.catalog/4\0`.
A v4 native entry carries the full declaration, processing domains (`local`,
`private_site`, `external`) and the exact kernel and profile identities, and
installation compares them with the independently verified runtime. The
reader probes v4, then v3, then the original within one 20-second request,
and falls back only on a genuine 404 for a version it has not yet accepted.
A bad signature, malformed data or any other failure never downgrades, and
accepted version and revision floors survive restarts and source switches.

**Installing from a listing** binds an installation's release source to the
listed feed under the discovery trust; the record served there must be the
one listed, and the catalog credential is shown only to a feed at the
catalog's own origin. An installation bound from the store **follows the
store**: `follows_store` and the store trust revision it last took are kept in
its `release-source.json`, and source and trust change together as one
journaled step, completed before the owner next starts. The node asks the
manager to `refresh_store_trust` hourly and on every store catalog read; busy
installations, or a renewal that finds no verified store trust, are retried
within five minutes. A follower never takes an older store trust than the
one it recorded. The launcher re-verifies the running owner's generation
against that trust every 30 seconds, so a renewal keeps it running past the old expiry and
a store revocation stops it. An installation bound from a private catalog, or
configured directly, does not follow.

### Running an owner

The launcher (`runtime_service.py`) recovers any pending selection, verifies
current trust, Skulk compatibility, the artifacts and the seal, and only then
starts the owner, holding an inherited lifetime pipe and the supervisor
fence. It waits up to 30 seconds for installer ownership before verifying, so
a discovery read that briefly holds the generation does not count as a failed
start and consume restart backoff. Every 30 seconds while the owner runs it verifies the generation again.
Owner output is counted and discarded. A protected status record separates
the selected version from the observed running one, and a running process
does not mean a ready capability. On stop it closes the lifetime pipe, reaps
the owner within 30 seconds and reports stopped only once no child still
holds the fence.

The launcher never restarts an owner itself; the controller does. An owner
that exits unexpectedly is started again as a new launcher lifetime after
growing waits (5, 15, 45, 120, then 300 seconds for as long as failures
continue). A lifetime of ten minutes or more starts the waits over, a stop
during a wait starts nothing, and no lifetime replays work: the owner's own
journal decides what an interrupted operation means.

### Connecting owners to the API

Two things connect the API process to the plugin service.

**`ManagedServices`** (`managed_services.py`) reads the connection file local
setup generates (`managed-service/connection.json` under Skulk's config home)
and polls the manager's inventory. New installations appear without an API
restart, and their configuration and cached capabilities merge with the
in-process extensions; a static extension name always wins. If the manager is
missing or its observation stale, capability admission is withdrawn even if
a child later reports healthy. An explicitly disabled owner releases its
claims so a replacement can appear; unknown manager state keeps its claims,
so ownership never moves silently. Cached nodes stay available for
management. `api/managed_plugins.py` exposes all of this under
`/v1/plugins/managed`.

**`ManagedOwner`** (`managed.py`) adapts one owner through its owner-only
`control.sock`, without importing the owner's SDK. It refreshes the owner's
description every second and admits a capability only when the owner was
observed ready in the last three seconds and belongs to this Skulk host. It
implements `DynamicCapabilityProvider`, so discovery and dispatch read cached
snapshots and a new owner needs no inference restart. A loader observer
reconciles the dynamic tags on telemetry once a second. Conflicting claims to
the same capability from two owners hide it, and static ids keep priority.

**Managed streaming.** Managed owners serve all four I/O modes; streaming
needs an owner speaking protocol 4. Each call opens its own connection to the
owner, pinned to the installed node, the exact descriptor and the remaining
deadline (`managed_streams.py`). JSON headers are capped at 64 KiB and inline
media at 1 MiB. Input completion is a half-close. The public terminal is
withheld until the owner acknowledges that the child's handler and cleanup
have finished and the connection closes cleanly, so a child cannot release
admission early. Cancellation, a crash, a deadline or an invalid frame ends
that call's channels and leaves the owner's ordinary supervision to deal with
the child; sibling children are unaffected. Every unary call also opens its
own control connection, so a cached, empty-input unary read whose descriptor
carries the annotation `skulk.admission=metadata` can be answered while stream
media is active: owners whose SDK supports it give such reads one separate
metadata slot. Ordinary workloads keep fail-fast admission.

**Host callbacks** (`managed_host.py`) run the other way, over `host.sock`:
an owner can ask for three fixed things only: the current
`steward_actions_allowed` answer, the revisions of its own ready descriptors,
and an ordinary call to one of its own exact ready capabilities. Requests are
sequenced; a replayed request ID ends the connection, and a lost connection
drops pending callbacks without replaying them. No approval authority crosses
this channel.

**Attachment.** `managed_attachment.py` shares one local profile fence across
the API's adapters and reports the live process's measured Skulk build;
`runtime_attachment.py` renews transport metadata with the affected owners
stopped, and recovery finishes only the exact recorded write before owners
start. Durable plugin identities never depend on Skulk's transport ID, which
changes at startup. The attachment also tells plugins where they may serve
beyond loopback: the bridge reads the node's Tailscale address in the
background at most once a minute and keeps it once seen. A new address stops
the owners, is written as an owner-only `serve.json` into each installation
and then the manager's root (last, so the next attachment can finish an
interrupted write), and the owners start again. `serve.json` is separate from
`owner.json` because owners parse `owner.json` strictly and older owners must
keep starting; protocol 3 owners hand the address to their children as
`Startup.serve_host`.

**Host network facts.** `GET /v1/plugins/host-network` gives a plugin that
attaches remote capacity the node's actual libp2p and Zenoh listening ports,
its identity and data transport, and a namespace fingerprint that can be
compared but not used as the namespace. It is uncached and fails closed when
no TCP listener exists. The plugin owns its own secure tunnel; this read never
connects peers or restarts inference.

### Setting up the plugin service

`skulk-plugin-service setup` (`service_setup.py`) stages a verified copy of
Skulk as the owner, generates the profile connection, and registers the
manager with the operating system. Setup is journaled and resumable, and a
changed source can supersede an interrupted run while keeping its journal and
profile. The node runs the same setup itself on first use
(`service_autosetup.py`), behind `GET /v1/plugins/managed/service` and
`POST /v1/plugins/managed/service/setup`, which the dashboard's Plugins page
calls. The status reads `absent`, `setting_up`, `ready`, `unavailable`,
`failed` or `unsupported`. After a Skulk update it reads `setting_up` with
purpose `update` while the node brings the manager to the new build, or
`failed` with the cause and next step, so the page shows an update in
progress rather than an empty inventory.

There are two scopes:

- **User scope** (the default): a launchd agent in the owner's GUI domain or
  a systemd user unit, registered by the owner with no elevation
  (`service_registration.register_user`). On macOS both scopes use launchd
  `Interactive` scheduling so owners, children and schema workers are not
  throttled as background work; the only existing definition setup will
  replace for this is the exact one it generated earlier with `Background`.
- **System scope** (`setup --system`): a LaunchDaemon or system unit for
  unattended hosts, registered through the standalone, standard-library-only
  `service_registration.py`, the only code that runs elevated. The manager
  still runs as the ordinary account.

Setup keeps whichever scope a configuration already uses. It counts the
service ready only when the manager that answers names exactly the copy setup
expects (`_serves()`): a manager records once, at start, which copy it runs
from (`service_bootstrap.started_from`) and reports it as `runtime` in its
inventory. Right after a refresh the old manager keeps answering for a moment
with its successor already selected; an answer from it, from a manager naming
another copy, or from one naming none leaves setup waiting, and running setup
again then waits again rather than registering twice.

**Windows** has no service manager for an ordinary account, so the service is
a Task Scheduler task the account registers for itself, named with the
account's SID, run in the signed-in session with ordinary rights and started
every minute; a restart there takes up to a minute rather than ten seconds.
Stopping switches the task off and leaves a `service-stop` file that makes any
start end at once. Local streams use named pipes, a Windows host names itself
`windows-x86_64` or `windows-aarch64`, and generation folders use a shortened
digest because of the path-length limit. Only x86_64 has been run. The
Windows detail is in the
[reference](../architecture-reference.md#extensions-plugins).

### Provider facets

A plugin talks to the dashboard and the terminal through optional **facets**:
small protocols a provider implements if it has something to offer. Core owns
authorization, routing and response bounds; the plugin owns everything
provider-specific. All of them live under `/v1/plugins/{plugin_id}/nodes/{node_id}/…`
(`api/plugins.py`) and work for in-process extensions and managed owners
alike.

| Facet | Module | What it gives |
|---|---|---|
| `NodeConfigurationProvider` | `configuration.py` | Stable installed node identities, their settings schemas, values, validation and revision-fenced changes. Available even when the child is disabled. |
| `NodeCredentialProvider` | `credentials.py` | Write-only replacement and retirement of credentials, plus readiness of each reference. Values cross only on authenticated requests and protected IPC. |
| `NodePreflightProvider` | `preflight.py` | Bounded prerequisite checks with observed revisions, independent of child readiness. Grants no spending. |
| `NodeSetupProvider` | `setup.py` | Up to eight public setup files to download. Private values stay on the credential path. |
| `NodeSetupActionsProvider` | `setup_actions.py` | Durable nonbillable setup actions: form, start, observe, resume. Actions marked `requires_approval` also need `plugins:approve`, and resume keeps the original requirement. |
| `NodeProposalReviewProvider` | `proposal_review.py` | Advisory listing and exact-ID-and-digest review of retained proposals. No approval or execution method. |
| `NodeProposalActionsProvider` | `proposal_actions.py` | Approval of an exact reviewed proposal revision, durable status, and explicit recovery of an interrupted approval. |

The provider keeps the durable journals behind these: operation IDs,
credential revisions, canonical proposal input, signatures and cleanup
history. A managed proposal may report phase `acknowledged` (the owner's
controller durably accepted it, before any claim of completion) and a
separate receipt reconciliation (`ProposalReconciliation`); a later confirmed
absence never rewrites an earlier uncertain submission. The dashboard keeps
credential values out of Redux and browser storage, keeps only operation IDs
across a reconnect, and never resubmits a mutation whose response was lost.

**Installed declarations.** `GET /v1/plugins/managed/capabilities` reads what
each selected release declares (purpose, version, operation digest, I/O mode,
runtime and credential prerequisites) beside separate enablement, owner
reachability and live readiness, and
`GET /v1/plugins/managed/{plugin_id}/capabilities/{qualified_id}` returns one
exact full descriptor. These reads attach nothing, repair nothing, start no
child and call no provider, and cover only this API host's manager. A
declaration grants no execution.

**Terminal commands.** `skulk-plugin-service install-plugin`
(`terminal_install.py`) walks the manager's existing operations
interactively, with trust, download and owner execution as separate consents.
`setup-plugin` and `manage-plugin` (`local_setup.py`) verify the selected
runtime and then hand the terminal to the release's own `__setup__` or
`__manage__` module (or the `setup` and `manage` launchers a wheel declares),
keeping the installer lock until it exits. None of these has an HTTP
equivalent, and none can approve spending.

**Uninstall and purge.** `uninstall` is a retained-state withdrawal through
the same owner stop and selection journal as disable: configuration,
credentials, receipts and runtime generations stay, independent cleanup
continues, and a verified `select` or `activate` reinstalls. An explicit
purge (`DELETE /v1/plugins/managed/installations/{plugin_id}` or
`skulk-plugin-service purge-plugin`) ends that retention for an installation
that is uninstalled or never selected a release; a live one, or one with work
under way, is refused unchanged.

### Authority

Who may do what is decided by the API, never by a request body.
`authenticate_capability_owner` (`api/operator_auth.py`) derives a
process-local `AuthenticatedOwner` (`caller_identity.py`) from the actual
direct request: socket, origin, verified Tailscale membership and relay
admission. It names this node's owner realm, not a person or a provider
account; headers and payloads cannot choose it, and paired or relay
credentials never fall back to it. Paired devices get explicit
`plugins:read`, `plugins:manage` and `plugins:approve` grants, administered
only by the direct owner at `/v1/auth/plugin-grants` (a presented paired
bearer is refused there even on the direct listener); broad operator write
permission does not imply them. See
[Operator identity](./operator-identity.md).

### Steward adapter tools

An extension may implement `StewardToolProvider` (`extensions/steward.py`) to
offer the [steward](./steward.md) tools named `extension_*`, either bounded
reads or **inert proposals** (a stored request, not an effect). The steward
offers proposal tools only to callers with mutation permission, binds each
model step to the exact adapter and tool revision, and checks eligibility
again before each invocation. A changed contract, withdrawal, shutdown,
invalid argument or ambiguous name fails closed. Reads have five seconds and
proposal preparation twenty; failures expose only sanitized messages. Managed
owners offer the same facet through `managed.py`.

`ExtensionContext.steward_actions_allowed` reports the intelligent-fabric
mode and the global `SKULK_FABRIC_CAPABILITIES_DISABLE` kill switch. Proposal
collection and dispatch check it, and private approved-action adapters must
check it on every dispatch or retry. It carries no approval evidence, and a
host that omits it fails closed.

## Where the code is

All under `src/skulk/extensions/` unless noted.

| Module | What it does |
|---|---|
| `types.py` | The contract: `SkulkExtension`, `ChatMiddleware`, `ExtensionContext`, provider and readiness protocols. |
| `loader.py` | Entry-point discovery, version gating, `LoadedExtensions` guarded dispatch, startup and shutdown hooks, dynamic tag observer. |
| `telemetry.py` | `read_cluster()` snapshots. |
| `capabilities.py`, `calls.py`, `streams.py` | Descriptors, unary call envelopes and bounds, the stream lifecycle contract. |
| `speech.py`, `vad.py` | Built-in `tts`, `stt`, `stt.realtime` and `vad` providers. |
| `steward.py` | Steward tool facet. |
| `configuration.py`, `credentials.py`, `preflight.py`, `setup.py`, `setup_actions.py`, `proposal_review.py`, `proposal_actions.py` | Provider facets. |
| `caller_identity.py` | `AuthenticatedOwner`. |
| `managed.py` | Adapter for one managed owner. |
| `managed_streams.py` | Protocol-4 local media framing. |
| `managed_host.py` | Owner-to-host callbacks. |
| `managed_services.py` | Watching the plugin manager; store trust renewal timer. |
| `managed_attachment.py`, `runtime_attachment.py` | Profile fence, transport renewal, serve address. |
| `managed_limits.py` | Declaration and metadata bounds. |
| `installed_capabilities.py` | Installed declaration reads. |
| `host_network.py` | Host listener facts for plugins. |
| `runtime_artifacts.py` | Signed envelope verification, platform naming. |
| `runtime_install.py`, `runtime_files.py`, `runtime_integrity.py` | Offline staging, protected files (re-exported from `utils/runtime_files.py`), the seal. |
| `runtime_download.py` | Release source, trust and downloads. |
| `runtime_catalog.py`, `capability_store.py` | Catalog reading and the built-in store's TUF trust. |
| `runtime_selection.py`, `runtime_controller.py`, `runtime_service.py` | Selection journal, lifecycle operations and supervision, one owner lifetime. |
| `runtime_manager.py` | The plugin manager and its socket. |
| `service_snapshot.py`, `service_bootstrap.py` | The manager's copy of Skulk and its standard-library starter. |
| `service_setup.py`, `service_autosetup.py`, `service_registration.py`, `_service_registration_windows.py` | Local setup and OS registration. |
| `terminal_install.py`, `local_setup.py` | Terminal install, `setup-plugin`, `manage-plugin`. |
| `api/plugins.py`, `api/managed_plugins.py` | The `/v1/plugins` HTTP routes. |
| `api/main.py` | `/v1/capabilities` routes, context wiring, call and stream bounds. |
| `utils/local_transport.py`, `utils/owned_process.py` | Local sockets and pipes, owned child processes, per platform. |

The `native_*` and `inference_*` modules belong to
[Native calls](./native-calls.md).

## What it stores

| What | Where | Owner |
|---|---|---|
| Loaded extensions, descriptors, handlers | `LoadedExtensions`, in memory | API process |
| Advertised tags and capability-node summaries | `TelemetryView`, gossiped as `NodeCapabilities` and `NodeCapabilityNodes` | Each node, latest value wins |
| Managed owner registrations (at most 16) | `SKULK_CONFIG_HOME/managed-plugins/*.json` | Local setup |
| Manager connection | `SKULK_CONFIG_HOME/managed-service/connection.json` | Local setup |
| Service root: manager copy, installations, locks | User scope: `~/Library/Application Support/Skulk/…` or `$XDG_STATE_HOME/skulk/…`; Windows: `Skulk\plugins` in local app data | Plugin manager |
| Per installation: `owner.json`, `serve.json`, `release-source.json`, `publisher-trust.json`, `runtime-selection.json`, staged generations with `staged.json` and seal, `service-status.json` | Installation directory under the service root | Manager, controller, installer |
| Catalog state: source, discovery trust, floors per address | `catalog-state.json`, plus the hash-bound last store trust | Manager |
| Provider journals, credentials, receipts | Inside the plugin's own state | The plugin |

Nothing here enters `State`, the event log, or replicated settings:
configuration, credentials and capability state never leave the node that
holds them.

## How it connects

- **Topics.** `TELEMETRY` carries capability tags and capability-node
  summaries; `PROVIDER_DATA` carries provider stream media. See
  [Networking](./networking.md) and the
  [reference](../architecture-reference.md#pubsub-topics).
- **Endpoints.** `GET /v1/capabilities`, `POST /v1/capabilities/call`,
  `/v1/capabilities/stream` and its cancel route; `/v1/plugins` (facets,
  host network) and `/v1/plugins/managed` (service, installations, catalog,
  releases, declarations); `/v1/auth/plugin-grants`. Every route is in the
  [API guide](../api-guide.md#managed-plugin-lifecycle-and-setup).
- **[Text inference](./text-inference.md)**: chat middleware hooks around
  dispatch and the stream tap.
- **[Steward](./steward.md)**: middleware on steward turns, `extension_*`
  tools, `get_installed_capabilities` and `get_capability_nodes`.
- **[Media](./media.md)**: the built-in speech and VAD providers.
- **[Dashboard](./dashboard.md)**: the Plugins page, satellites in the
  topology, the store catalog.
- **[Operator identity](./operator-identity.md)**: owner authentication and
  plugin grants.
- **[Native calls](./native-calls.md)**: signed native runtimes, capability
  calls and delegated inference over the same installations.
- **[Add-on engines](./add-on-engines.md)**: engine publisher trust is a
  second target signed by the same capability store.

## Rules it keeps

- **A raising extension never breaks inference.** Every call into extension
  code is guarded, logged and skipped. This covers exceptions, not time: a
  transform runs inline before dispatch, so a hanging transform delays its own
  request, while observers run in the background and cannot.
- **Extensions never own the response stream.** Skulk accumulates and hands
  observers a summary, so a buggy observer cannot corrupt, reorder or stall
  tokens.
- **No extension installed means Skulk unchanged.** The hooks are inert when
  nothing is loaded.
- **An extension built for another Skulk is refused.** Mixed plugin and fabric
  versions are the mixed-version-cluster problem in another form.
- **Discovery and invocation cannot silently disagree.** Calls name the
  descriptor revision they discovered and are schema-checked both ways.
- **Success is never reported before cleanup.** A stream's terminal waits for
  the handler's cleanup, and for managed owners also the owner's
  acknowledgment and a clean close.
- **Readiness fails closed.** Unknown, stale, stopping or raising readiness
  hides a capability and refuses new calls; a managed owner unseen for three
  seconds is not ready.
- **Ownership never moves silently.** Two owners claiming one capability hide
  it, unknown manager state keeps claims reserved, and static and first-party
  ids keep priority.
- **Nothing is replayed.** Lost responses, lost connections, restarts and
  cancellations never repeat a mutation, a callback or an owner's work.
- **No caller chooses what runs.** No HTTP request or plugin grant can supply
  an executable, module, path, unit definition, publisher key or credential
  destination; only fixed entry points of verified, sealed releases execute.
- **Private code runs only after verification.** Trust, Skulk compatibility,
  artifacts and the seal are checked before an owner starts and every 30
  seconds while it runs.
- **Trust only moves forward.** Catalog and trust revisions have floors per
  address; a follower never takes an older store trust; a failed or
  unauthenticated read never downgrades a catalog.
- **Declarations are not permissions.** A catalog listing, a declared contract
  or a verified metadata read establishes discovery and consent, never
  readiness or authority to execute.
- **Secrets and plugin state stay local.** Credentials, configuration and
  journals never enter `State`, the event log, telemetry or diagnostics.

## Limits

- **In-process extensions are trusted code, not a sandbox.** They run inside
  the API process with its permissions. Managed owners run as the same
  ordinary account, also without an OS sandbox.
- **Metadata bounds** (`managed_limits.py`): one application declares at most
  sixteen capabilities; describe and full-contract responses are capped at
  512 KiB and one selected descriptor at 256 KiB; signed runtime metadata at
  512 KiB everywhere it is read. One owner may report at most sixteen nodes
  and 128 contracts in total; a larger inventory is refused before it is
  reported available, so a ready owner can never have contracts that dispatch
  would drop. Ordinary call frames, settings, credentials and media keep their
  own smaller limits. Publishing records that use the larger bounds requires
  readers that know them, so readers are deployed first.
- **One catalog source at a time**, and one release source per installation.
- **Call bounds**: 1 MiB payloads, 30-second default and 300-second maximum
  deadlines, eight concurrent calls and eight concurrent streams per node.
- **Managed streaming** needs protocol-4 owners; older owners serve unary
  calls only.
- **Plugin service restarts** take about ten seconds on macOS and Linux and up
  to a minute on Windows, where the service runs only while the account is
  signed in and system scope is not offered.
- **Knobs**: `SKULK_EXTENSIONS_DISABLE=1` (node-local extension kill switch),
  `SKULK_FABRIC_CAPABILITIES_DISABLE` (steward action kill switch),
  `SKULK_TEST_CAPABILITY_NODE=<url>` (stand-in satellite). Everything else is
  in the [reference](../architecture-reference.md#extensions-plugins) and the
  [Extensions developer guide](../extensions.md).
