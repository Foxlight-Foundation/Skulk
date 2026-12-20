---
id: add-on-engines
title: Add-on engines
---

<!-- Copyright 2025 Foxlight Foundation -->

An **add-on engine** is an inference engine that Skulk does not name anywhere
in its own code. It reaches a node as a signed **engine package**: one build of
one engine for one platform and one accelerator class, plus a small adapter
program that Skulk talks to. A node installs a package by itself the first time
a model placed there needs it, so a new engine, or a new build of one, needs no
Skulk release. TensorFold (`foxlight.tensorfold`) is the one engine published
this way today. This page is the design; installing and managing engines is in
the [Add-on engines user guide](../add-on-engines.md).

## How it works

```mermaid
flowchart LR
  Trust["skulkapps.foxlight.ai<br/><sub>v1/engine-trust.json:<br/>who may sign engines</sub>"]
  Store["engines.foxlight.ai<br/><sub>signed index,<br/>manifests, files</sub>"]
  subgraph Node["One node"]
    Index["Kept index<br/><sub>what fits this node</sub>"]
    Facts["Node facts<br/><sub>held and offered builds</sub>"]
    Install["InstallEngine<br/><sub>verify, unpack, activate</sub>"]
    Gen["Generation on disk<br/><sub>named by build identity</sub>"]
    Runner["Generic package runner"]
    Adapter["Adapter process<br/><sub>own process group</sub>"]
  end
  Master["Master placement"]
  Trust --> Index
  Store --> Index
  Index --> Facts
  Facts -- "telemetry" --> Master
  Master -- "placement stamped<br/>with tag and build" --> Install
  Store --> Install
  Install --> Gen
  Gen --> Runner
  Runner -- "control frames<br/>(stdin/stdout)" --> Adapter
  Runner -- "chat over loopback HTTP" --> Adapter
```

### The package and its identity

A package is described by a **manifest** (`EnginePackageClaims` in
`provisioning/engine_packages.py`) that an engine publisher signs. It names:

- the **engine archive** (tar, tar.gz, tar.xz or zip) with its exact size,
  SHA-256, declared unpacked size and the path of the engine executable inside;
- the **adapter**: either a single standard-library Python program, run by the
  node's own interpreter, or a native executable, each pinned by size and
  digest;
- any **external requirements**: files the package needs but does not carry,
  such as a vendor library, each pinned by exact address, size and digest. A
  `.whl` or `.zip` requirement may list the members to unpack (`unpack`), so
  only those files stay on the node and the publisher redistributes nothing;
- what the build needs from a host: platform, accelerator class (`metal`,
  `cuda`, `rocm`, `vulkan` or `cpu`, called the **lane** in code), exact
  compiled device targets (such as `sm_121` or `gfx1151`; empty means any
  device of the lane), the range of Skulk versions, the range of
  control-protocol versions, and the adapter's Python range;
- `conservative_overhead_bytes`: the memory the build takes beyond a model's
  weights, used for admission until the engine answers for itself;
- `drafting`: whether loads on this build are stated with drafting on;
- in **Manifest Schema 2** (`schema_version: 2`), a required `descriptor` pin
  (`filename` ending in `.json`, exact `size` up to 256 KiB, and `sha256`) that
  binds a signed, bounded `descriptor.json` capability and options document into
  the manifest's canonical claims and revocation check (`descriptor` is
  forbidden in `schema_version: 1`);
- provenance (upstream repository, version and commit, and whether upstream or
  the publisher built the archive), recorded and never used to decide fit;
- a validity window. A manifest past its expiry can no longer be installed; an
  installed build keeps working.

The engine ID is `publisher.engine`, and a package advertises the **backend
tag** `<engine name>-<lane>`, for example `tensorfold-rocm`.

The **build identity** is the SHA-256 of the canonical form of the signed
claims. Because those claims pin the archive, the adapter and every
requirement by digest, the identity covers every byte the package brings. It
is the name of the build's directory on disk, the value a node advertises in
`NodeResources.engine_builds`, and the build stamped on every shard placed on
it (`resolved_engine_build`). The identity is computed over the claims exactly
as signed, so an optional claim added later (such as `drafting`) is simply
absent from an older manifest, and that manifest keeps the identity it always
had.

### Who may sign one

Engine publishers are listed in their own signed document,
`v1/engine-trust.json`, a second target of the capability store's TUF
repository (`provisioning/engine_trust.py`). It is read by its own client into
its own folder (`SKULK_DATA_HOME/engine-trust`), with its own retained copy and
revision floor, so a key that may sign a capability release is not, by that
fact, a key that may sign an engine. An engine signature also covers a domain
prefix (`skulk-engine-package-v1\n`), so a capability signature is never
accepted as an engine manifest. Verification takes the publisher named in the
unverified document, selects that publisher's key, checks the signature, and
only then parses and believes the claims (`verify_engine_manifest`). A revoked
publisher, or a revoked digest of the build or any of its files, is refused.

Engine trust is consulted **at install and at no other time**. A build that is
already installed starts without it, so an expired trust document or an
unreachable store stops only a new installation, never a node serving with the
engines it has.

### The engine store and the index

The engine store, `https://engines.foxlight.ai/` (`ENGINE_STORE_URL`, fixed in
host code), is a separate address from the capability store. The capability
store keeps a single writer and vouches only for which keys may sign an engine.
The engine store holds files that are each covered by such a signature, or by a
digest inside a signed manifest, so it is trusted for nothing: a node refuses
any byte that does not verify. Skulk reads two kinds of file from it: the
**package index** and, per build, a directory holding `manifest.json`, the
archive and the adapter. Publishing to the store happens outside Skulk.

The index (`provisioning/engine_index.py`, `index-v1.json`) is one signed list
of every published build: engine, version, generation, **channel** (`stable` or
`candidate`), platform, lane, device targets, version ranges, the build
identity, its directory, download size and declared overhead. It is signed by
an engine publisher under its own domain prefix, so a manifest signature can
never be replayed as an index or the reverse. A build the trust document has
revoked is dropped from the index rather than failing the whole list.

A node keeps the last index it verified
(`SKULK_DATA_HOME/engine-index/last-known-good-index.json`). That copy is the
**revision floor**. An older index or a different document at the same
revision is refused. Each worker asks for a newer index about a minute after
it starts and then hourly (`_keep_engine_package_list_fresh` in `worker/main.py`).
An online refresh also verifies each build's signed manifest and any
descriptor it pins, then saves the pair under `engine-index/offers/<digest>`.
The index alone cannot authorize an installation.

Preview and placement use local evidence. For first use the selected build
must have a current, verified manifest and any required descriptor. Missing,
expired or revoked evidence withholds that offer. The node never infers
Schema 1 from a missing descriptor or silently substitutes an older build.
An upgrade with only an index in the cache needs one successful online
refresh to establish first-use offers. Installation verifies the exact build
again. Active builds remain in the separate installed inventory.

### What a node offers and reports

Each time it gathers its facts, a node reads two things, both without network
access:

- **What it holds** (`engines/inventory.py`). For each engine lane under the
  packages folder, the active build is given a quick check against the
  inventory taken at install: names, sizes, links and executable bits, with no
  hashing, no trust document and no clock. The Skulk-version, protocol and
  adapter-Python ranges are read again too, because Skulk can be updated under
  an installed package. A lane whose active build fails is reported as
  **unusable** with a short reason and is not offered. A held package whose
  lane the node's hardware does not show (a `cuda` build on a machine with no
  NVIDIA GPU) raises an `invalid_engine_binary` capability conflict instead of
  a backend ([node facts](./node-facts.md)).
- **What it could install** (`engines/on_demand.py`). From the kept index, the
  node picks per backend tag the one build that fits it
  (`installable_engine_packages`): its channel is followed, and the host meets
  every stated requirement (`engine_host_refusal`, the same rule install
  uses). Among fitting builds the highest generation wins; at the same
  generation a build compiled for the node's exact device beats a generic one,
  and `stable` beats `candidate`. An active build stays selected until an
  explicit change or pin. A lane with only staged builds can still require a
  verified first-use offer.

When a runner restarts, its stamped digest identifies the exact generation
to check in the lane. A revocation affecting only a newer generation leaves
an intact, compatible earlier build available to its existing placement.
Ambiguous ownership, damaged files or a revocation of the requested build
still prevent launch.

For a profiled placement the worker must have observed a successful load
for that same live instance. It checks current reader and pin evidence and
both installed digests before reopening the retained generation. This
local observation expires when the placement or worker is replaced.
First loads and activations still require the current selection.

A device target the node could not detect is treated as unknown, not as a
mismatch: the engine's own start-up is the final check. Nothing here is a list
of tested hardware.

**A tag claimed twice is offered by neither.** The engine name is only the last
part of the engine ID, so two publishers could claim one tag. Both are then
reported as `backend_tag_ambiguous`. A package can never take a built-in
engine's tag (`package_engine_of` in `shared/backends.py` refuses any tag a
built-in engine owns).

The result reaches `NodeResources` ([node facts](./node-facts.md)): a held tag
in `backends` with its identity in `engine_builds`; an offered tag in both
`backends` and `on_demand_backends` with its identity in
`installable_engine_builds`, the way built-in on-demand engines are offered;
each tag's declared overhead in `engine_memory_settings`; and one
`NodeEnginePackage` entry per lane (status `active`, `unusable` or `offered`,
the builds on disk, the rollback build, how the last load on each build ended,
and the models a build refused) in `engine_packages`, which backs
`GET /v1/engines`. From that last list placement reads only
`unsupported_models`, and a preview reads an offered build's download size. The field list is in the
[reference](../architecture-reference.md#engine-packages-add-on-engines).

### Which models a package may run

A package is **eligible** for a model in one of three ways
(`_card_platform_backends` in `master/placement.py`):

- The card names it in `placement.compatible_backends`, as a bare engine name
  (`tensorfold`, any lane the node holds) or as one backend tag. This is how a
  person lists an engine for a card they add.
- The registry's signed engine-support list has a `supported`,
  `upstream_compatibility` entry matching the card's architecture, artifact
  format and quantization and one of its claimed capabilities, naming the
  engine or one of its tags (`registry_compatible_backends_for_node` in
  `shared/models/model_cards.py`). This is how an engine is listed for a signed
  card nobody on the cluster can edit. A signed card without a curated
  architecture carries the architecture `unknown:<card id>` from the registry,
  so an entry for it covers that card and no other.
- The node's selected build for that tag is a Schema 2 build with a signed
  descriptor, and `evaluate_card_descriptor_compatibility`
  (`engines/compatibility.py`) classifies the card against it. The evaluator
  reads the card's verified artifact facts (artifact format, architecture,
  encoding, structural features and available components) and the operation
  the placement asks for (the card's primary operation by default). A
  `compatible` or `unknown` verdict admits the build directly, with no curated
  registry entry, card edit or qualification record.

An `incompatible` verdict is a scoped technical contradiction, and it works the
other way: that build's tag, and its bare engine name, are removed even when
the card or the registry named the engine. A card that declares no operation a
package serves is classified `incompatible`.

Three filters then apply:

- **A system placement is never put on a package.** `place_instance` takes
  every package tag off offer for a placement with a `system_role` (today the
  [steward](./steward.md)), whichever way the package became eligible
  (`without_engine_packages`).
- **Only text generation.** Placement's filter drops a package tag from a
  card that serves music, images, video, speech, embeddings or source
  separation when the build is Schema 1, which declares no operations; a
  build covered by a Schema 2 descriptor is judged by the descriptor's
  operation check above instead. In this release, though, the host serves
  only text generation through an add-on engine for both schemas: it
  negotiates only the `chat` operation (`DEFAULT_HOST_OPERATIONS` in
  `engines/descriptor.py`), and the package runner accepts only
  `TextGeneration` tasks (`worker/runner/engine_package/runner.py`). A
  descriptor that declares other operations does not make them usable. A
  text card that also has a vision section stays eligible: the package serves
  its text, and a request that carries an image is refused when it arrives
  unless the serving build declares image support (`images`, a Protocol 2
  capability; see [Requests the dialect cannot carry](#requests-the-dialect-cannot-carry)).
- **A build that refused the model is off offer** (below).

### Which engine runs a model

When several engines are eligible, the first of three levels that has an
answer for a node decides (`_engine_order`, `layered_engine_order`):

1. a person's order for the model (`State.model_engine_orders`, set only by
   `SetModelEngineOrder`);
2. the card's `placement.backend_preference`;
3. the built-in fallback, in which installed packages come after the built-in
   engines.

A launch may also carry an order for that launch only
(`PlaceInstance.engine_order`), which is read ahead of the person's order and
stamped on the instance, so a repair ranks engines the way the launch did.

An order only ranks: an entry a node does not have is skipped, so an order can
never make a model impossible to launch. Installing a package therefore never
draws a model away from a built-in engine nobody asked to replace. The full
ranking is on [placement and memory](./placement-and-memory.md#2-which-engine).

Replicated state holds the orders while the cluster runs. Each node also keeps
a copy in `SKULK_DATA_HOME/engine-orders/model-engine-orders.json`
(`engines/order_record.py`), written only from a view that has applied at least
one event, so a master starting with no replicated view (every node restarted)
reads its own file back.

### Memory admission

Admission counts a package shard as its weights, plus the build's declared
overhead in place of the built-in engines' weight multiplier (never less than
the usual 256 MB floor; `declared_package_overhead` in
`shared/models/memory_estimate.py`), plus the attention cache for the stamped
window like any other engine. Before a build is installed, the overhead comes
from the index; the install refuses a manifest whose overhead differs from the
index entry, because the launch was admitted on that figure.

An active Metal package can include a signed `foxlight.whole_file_v1` profile
for a single-node, single-stream chat load. It binds one model revision, all
selected files, one explicit context and the canonical effective options. Two
different SHA-256 weight files must account for the entire weight size. One
stays resident and the engine reads rows of the other from disk. The download,
storage and integrity checks still cover the entire selection.

Skulk subtracts only the latter file from its ordinary memory estimate, keeps
cache and overhead, then reserves at least the higher of the signed load and
serving peaks. Every node in the current topology must advertise
`host:whole-file-v1`. Management-only nodes advertise this ability to read
placements even though they provide no compute. A disabled or older reader,
missing telemetry and first-use offers all keep full accounting. Install the
build before requesting the matching window on a memory-constrained node.
To disable the saving, start Skulk with `SKULK_DISABLE_FILE_RESERVATIONS=1`.
Remove active discounted placements before downgrading a reader.

Before conversion the runner verifies the package, hashes the complete local
selection, checks temporary disk space and rechecks available unified memory
and the GPU working-set ceiling. Both the worker and the runner require
one host pool with positive load and serving estimates within the signed
limits. They accept the top-level fields or a single host entry in Protocol
2's `pools` array. Unknown, extra or over-budget pools stop the load before
conversion. A changed setting or file requires a new placement.

For a build with an artifact compatibility profile, the worker uses the
conservative reservation outside the authorized load session. The separate
estimate process would lack a verified selection receipt.

For other builds, just before dispatch the worker asks the adapter what this exact
load needs (`engines/estimate.py`, `_engine_package_stated_need` in
`worker/main.py`). It starts a short separate session, with its own state
directory that is removed afterwards, sends `estimate` with the same model and
settings the load will state, and takes the larger of the load-time and steady
figures. The whole exchange has 10 seconds. The worker's fit guard then checks
the larger of the engine's figure and the admitted one. If the load goes ahead
and the engine's figure is new, the worker sends `EnginePackageNeedStated`; the
master keeps it in `State.engine_package_needs` and charges the larger of it
and its own estimate in later reservations, so a placement on that node is not
admitted against memory the engine is about to take. The figure can only raise
a reservation, and it is dropped when the instance is deleted.

The engine reports **need only, never what is free**: availability is the
master's and the worker's to decide, or two engines on one node would overbook
it. Under Control Protocol 1 the response names one pool (`gpu` or `host`).
Under Control Protocol 2 the response may report multiple `pools` (host RAM and
one or more GPU pools) and flag unified shared-memory aliases
(`shared_with_host: true`). Normalization (`normalize_engine_estimate` in
`engines/estimate.py`) accounts for both host RAM and discrete GPU VRAM, counts
unified/shared-memory aliases (`shared_with_host: true` or Apple `metal`) once
into the unified host pool instead of twice, and applies explicit conservative
overhead whenever a pool figure is `null` (unknown never means zero). See
[placement and memory](./placement-and-memory.md#5-reservations-memory-telemetry-cannot-show-yet).

### Install on first use

When placement resolves a shard to a tag the node only offers, the shard is
stamped with the build the node's index offered. The worker's planner then
emits an `InstallEngine` task beside the model download (`_engine_needs_install`
in `worker/plan.py`), and `LoadModel` waits for it. The runner process is
started first, told its package is on its way, so the model downloads
meanwhile; it reads the package only at load.

The install (`install_engine_package_on_demand`):

1. loads the engine trust, online, and the index;
2. finds the entry with exactly the stamped build identity and tag, or fails
   with "no longer published";
3. fetches that build's `manifest.json` (no redirects), verifies it, and
   requires its identity, tag, engine ID and overhead to match the entry;
4. checks the host fit again (`check_engine_host`);
5. installs the generation and makes it active.

One job per engine and build serves every instance waiting on it. A failure
gives each waiting instance up with `engine_install_failed` and the step that
failed. The same gates that stop a built-in engine installing on demand stop a
package: the node is offline, `SKULK_NO_ENGINE_AUTOPROVISION=1`, the node does
not run models, or packages are turned off.

### On disk

A verified manifest and its files become a **generation**
(`provisioning/engine_install.py`): a directory under
`SKULK_ENGINES_DIR/packages/<engine id>/<lane>/` named by the build identity,
holding the unpacked engine, the adapter, the requirements, the signed manifest
and `installed.json`, an inventory of every file with its size and digest.

- Every fetched file is checked against its signed size and digest. Package
  files come from the build's store directory; a requirement from the exact
  address its manifest signs. File downloads may follow redirects, since the
  digest, not the address, decides; the index and manifest fetches do not.
- The install first checks free space for the downloads, the unpacked engine
  and requirements, and a 1 GiB reserve.
- The generation is built under a `.staging-` name and renamed into place only
  when complete. A damaged generation with the same name is set aside, not
  written into, because a running engine may still have its files open.
  Leftovers from an interrupted install or removal are swept under the lane's
  install lock.
- Generations of one lane sit side by side. `active.json` names the one new
  launches use and the previous one, kept for rollback. Changing it touches no
  generation and needs no restart.
- An installed generation is checked against its inventory, never against
  trust or a clock, so it keeps working offline and after its manifest expires.
  The quick check compares names, sizes, links and executable bits; activating
  or rolling back hashes every file first.

A placement keeps the build it was stamped with. The runner looks the stamped
identity up among every generation of the lane (`installed_engine_for_backend`),
so activating another build later never moves a running or repaired placement
onto a build it was not admitted for. If the stamped generation is gone or
damaged, the runner fails as a missing engine and the worker does not relaunch
it.

### The runner and the adapter

```mermaid
sequenceDiagram
  participant R as Package runner
  participant A as Adapter
  participant E as Engine (loopback HTTP)
  R->>A: hello (versions offered)
  A-->>R: hello (version chosen)
  R->>A: load (model, settings)
  A-->>R: load (port, applied settings)
  R->>E: POST /v1/chat/completions (stream)
  E-->>R: SSE deltas ... usage, [DONE]
  R->>A: health (idle poll)
  R->>A: cancel (request id)
  R->>A: unload, stop
```

**One generic runner serves every package** (`worker/runner/engine_package/`).
It holds no engine name and serves single-node text generation only; any other
placement is refused before an adapter starts.

**Launch** (`engines/launch.py`). The adapter starts in its own process group
with an environment built from nothing: the package's own locations and
identity (`SKULK_ENGINE_ID`, `SKULK_ENGINE_LANE`, `SKULK_ENGINE_BUILD_DIGEST`,
`SKULK_ENGINE_GENERATION`, `SKULK_ENGINE_EXECUTABLE`, `SKULK_ENGINE_STATE`, and
`SKULK_ENGINE_REQUIREMENTS` when it pins any), a private home, cache and
temporary directory, `LC_ALL=C` and `PATH=/usr/bin:/bin`. No library search
path or host variable is inherited; an adapter that needs more sets it for its
engine itself. A Python adapter runs under the node's interpreter with `-I -B`
(isolated, no bytecode written); a native one runs directly. The working
directory is a per-instance state directory under
`SKULK_ENGINES_DIR/package-state/<build identity>/instances/`; the generation
is never written. Standard error goes to a private log capped at 8 MiB.

**Control protocol, versions 1 and 2** (`engines/protocol.py`,
`engines/adapter.py`). Host and adapter speak framed messages over the
adapter's standard input and output: a four-byte big-endian length, then a
UTF-8 JSON object of at most 64 KiB. Every message carries its `type`, a
`sequence` the response echoes, and the `build_digest` it belongs to. Version
negotiation picks the highest version both sides support (`PROTOCOL_VERSIONS_SUPPORTED = (1, 2)`). When version 1 is negotiated, the host emits and accepts strict Protocol 1 frames with no Protocol 2 fields. The requests are:

| Request | Protocol | Purpose |
|---|---|---|
| `hello` | 1, 2 | Offer the protocol versions both this Skulk and the manifest speak; the adapter picks one |
| `describe` | 1, 2 | Engine version and the model families it claims (a claim, not a load promise) |
| `probe` | 1, 2 | Whether the package runs here; never readiness |
| `inspect` | 2 | Metadata-only three-valued compatibility check (`compatible`, `unknown`, `incompatible`); timeout degrades to `unknown` |
| `prepare` | 2 | Bounded load-time derived artifact preparation inside a host-owned cache directory outside the immutable model directory |
| `estimate` | 1, 2 | Memory one exact load needs: single `pool` in v1, or multi-pool `pools` with `shared_with_host` in v2; unknown is null, never zero |
| `load` | 1, 2 | Load a model with stated settings (plus resolved `options` and `options_digest` in v2); answer the loopback port and applied settings |
| `health` | 1, 2 | Whether a loaded instance still serves |
| `cancel` | 1, 2 | Cancel one in-flight request; answered only after the engine acknowledges |
| `unload` | 1, 2 | Release an instance's memory |
| `stop` | 1, 2 | Stop the engine and exit |

Any request may instead be answered with a typed `error` (`load_refused`,
`unsupported_model`, `engine_failed`, `busy`, `unknown_instance`,
`invalid_request`, `internal`, plus `settings_invalid`, `prepare_failed` and
`feature_unsupported` in Protocol 2) and the engine's own bounded reason; that leaves
the session usable. Unknown fields and unknown message types are refused. Any
failure of the channel itself (a missed deadline, early exit, an oversized,
malformed or mismatched frame, an answer for another sequence or build) ends
the session and terminates the adapter's whole process group. Calls are
serialized and never replayed after an uncertain outcome. Deadlines: 30
seconds to start and for quick calls, 10 seconds default (60 s max) for
`inspect`, 300 seconds default (1,800 s max) for `prepare`, and 900 seconds for
a load; the runner uses 10 seconds for health and cancel and 20 for unload. The
exact limits are in the
[reference](../architecture-reference.md#engine-packages-add-on-engines).

## Author reference: Schema 2 and Protocol 2

Package authors targeting Skulk `>=2.5.0,<3` publish **Manifest Schema 2**
(`schema_version: 2`) paired with **Control Protocol 2**
(`control_protocol: {"minimum": 2, "maximum": 2}`, or `{"minimum": 1, "maximum": 2}`
for dual-protocol adapters). Frozen JSON Schemas live in
`src/skulk/engines/schemas/manifest-v2.schema.json` and
`src/skulk/engines/schemas/descriptor-v2.schema.json`.

### Coexistence with v1 packages and `index-v1.json`

- **Manifest Schema 1 stays valid.** Existing signed `schema_version: 1`
  packages keep their exact SHA-256 build identities, install unchanged with
  `installed.descriptor = None`, and receive strict Protocol 1 frames without
  `options`, `options_digest`, or `pools`.
- **`index-v1.json` keeps one wire shape.** The store index schema is unchanged
  so v1 hosts continue parsing `index-v1.json` without error. An index may list
  a Schema 1 / Protocol 1 build (`skulk_versions: ">=2.0.3,<3"`,
  `control_protocol: {"minimum": 1, "maximum": 1}`) beside a Schema 2 /
  Protocol 2 build (`skulk_versions: ">=2.5.0,<3"`,
  `control_protocol: {"minimum": 2, "maximum": 2}`); each host selects the
  highest generation whose `skulk_versions` and `control_protocol` fit it.

### Manifest Schema 2 and signed `descriptor.json`

A `schema_version: 2` manifest adds one required claim, `descriptor`
(`EngineDescriptorPin`):

```json
{
  "filename": "descriptor.json",
  "size": 1482,
  "sha256": "<64-hex sha256>"
}
```

- `filename` must end in `.json`; `size` must be between `1` and `262144` bytes
  (256 KiB, `MAX_ENGINE_DESCRIPTOR_BYTES`).
- Because `descriptor` is part of the signed canonical claims, the package's
  Ed25519 signature and its build identity cover every byte of `descriptor.json`,
  and `descriptor.sha256` is checked against `trust.revoked_artifacts`.
- At installation (`install_engine_package` and `install_engine_package_on_demand`),
  the host verifies the file's exact signed size and SHA-256, parses and
  validates it with `parse_engine_descriptor` **before** committing the
  generation (`descriptor_invalid` on violation), retains it as `descriptor.json`
  beside `manifest.json` (and passes its path in `SKULK_ENGINE_DESCRIPTOR`),
  re-verifies its size and SHA-256 on every `verify_installed_engine` check, and
  exposes `installed.descriptor`.

### Operations and feature negotiation

`descriptor.json` (`EnginePackageDescriptor`, `schema_version: 2`) declares the
operations the build serves in `operations` (1 to 16 entries):

- Each `OperationDescriptor` declares `interface_version` (default `2`),
  `features` (for `chat`: drawn from `CHAT_OPERATION_FEATURES` — `text`,
  `usage`, `reasoning`, `tools`, `images`, `logprobs`, `multi_stream` — plus
  optional namespaced extension features), `required_features` (default empty),
  optional `max_parallel_streams` (`1..256`), and optional namespaced
  `extensions`.
- The host runner advertises the full `CHAT_OPERATION_FEATURES` vocabulary
  (`text`, `usage`, `reasoning`, `tools`, `images`, `logprobs`, `multi_stream`)
  with no fixed single-stream ceiling in `DEFAULT_HOST_OPERATIONS["chat"]`
  (`max_parallel_streams = None`, bounded per build by the descriptor's
  `max_parallel_streams`, optional host limits, and `256`). Protocol 1 /
  Schema 1 packages remain single-stream text, reasoning, and usage only.
  Listing an unknown or unimplemented feature in optional `features` records it
  in `ignored_features`, whereas listing one in `required_features` refuses
  `chat` cleanly with `feature_unsupported`.
- Extension keys on an operation or on the top-level descriptor must be
  namespaced (`^[a-z0-9_]+\.[a-z0-9_.-]+$`) and bounded to 16 KiB canonical
  JSON. Unknown optional features and unknown namespaced extensions are ignored
  outside the reserved `foxlight.compatibility_` namespace.
- An unknown entry in `required_features` marks **only that operation**
  unsupported with refusal code `feature_unsupported`. Other operations on the
  same package remain usable; the package as a whole becomes unusable on a host
  only when the requested operation is unsupported or zero supported operations
  remain.

### Broad compatibility rules (`Compatible`, `Unknown`, `Incompatible`)

Descriptors describe **reusable implementation capabilities**, never model-repo
allowlists or per-repository qualification gates:

- **Declared properties (`EnginePackageDescriptor`):**
  - `artifact_formats`: required non-empty tuple of container formats (such as
    `safetensors`, `gguf`).
  - `architectures`: model architecture identifiers (such as `llama`, `qwen2`,
    `qwen3`, `gemma3`), plus `allow_unlisted_architectures: bool`. Repository
    paths (`org/model`) and single-card pins (`unknown:<id>`) are rejected by
    the schema, and extra allowlist fields (`allowed_models`, `repositories`,
    `model_ids`) are forbidden.
  - `encodings` and `excluded_encodings`: disjoint weight/quantization encoding
    sets (empty `encodings` admits any encoding not in `excluded_encodings`).
  - `structural_requirements`, `excluded_structural_features`,
    `required_components`, and `runtime_requirements` (`min_driver_version`,
    `instruction_sets`, `min_device_memory_bytes`, `requires_unified_memory`).
- **Three-valued static classification (`classify_model_compatibility`):**
  - `compatible`: the requested operation is supported, `artifact_format`
    matches, `encoding` is permitted, `architecture` is listed, and all required
    components and structural tags are satisfied. Derivatives, fine-tunes,
    merges, and re-quantizations sharing a declared `architecture` match
    automatically without per-repository listing.
  - `incompatible`: the operation, artifact format, encoding, required
    component, or excluded structural feature mismatches, or `architecture` is a
    known unlisted family on a family-specific build
    (`allow_unlisted_architectures: false`).
  - `unknown`: the container format is compatible (or unstated) and metadata is
    incomplete (`architecture` uncurated, or components/structural tags
    unverified), **or** `architecture` is unlisted on a general format loader
    (`allow_unlisted_architectures: true`), so the host can consult `inspect` or
    attempt a load instead of falsely blocking new families.

### Artifact compatibility profiles

This optional reader is **off by default**. For controlled testing,
`SKULK_ENGINE_PROFILE_VERSION` must equal the installed final release on
every participant. It accepts exact `x.y.z` versions starting at `2.6.1`
and below `3.0.0`. A package must also set a `skulk_versions` lower bound
that excludes earlier hosts, for example `>=2.6.1`. The version check alone
cannot enable a profiled placement.

A Schema 2 package can require technical predicates in the signed
`operations.chat` object. The host consumes the matching requirement and
extension before negotiating chat features. This example shows the relevant
fields of one operation.

```json
{
  "required_features": ["foxlight.compatibility_v1"],
  "extensions": {
    "foxlight.compatibility_v1": {
      "schema_version": 1,
      "profiles": [
        {"all": [{"field": "hidden_size", "op": "eq", "value": 2048}]}
      ],
      "requires_inspection": true
    }
  }
}
```

The marker must occur once in `required_features` and once in that
operation's `extensions`. Optional placement of the marker, a descriptor-level
marker, an unknown version or malformed rules disable the operation.
`requires_inspection` can be omitted. If present it must be `true` and the
descriptor must declare `inspect.supported` as `true`.

Each of 1–16 alternatives contains 1–32 distinct tests, within the 16 KiB
extension limit. Use `eq` for one value or `in` for 1–16 distinct values.
Reordering an `in` set does not make a predicate distinct. Only integer
fields also accept `gte` and `lte`.

| Type | Fields |
| --- | --- |
| Positive 32-bit signed integer | `hidden_size`, `layers`, `attention_heads`, `kv_heads`, `bits`, `group_size`, `experts`, `gate_rows`, `gate_cols`, `gate_bits`, `gate_group_size` |
| Case-sensitive ASCII identifier | `format`, `container`, `architecture`, `model_type`, `scheme`, `gate_dtype` |
| Boolean | `tie_word_embeddings` |
| `present` or `absent` | `config`, `tokenizer` |

`model_type` comes only from the root of `config.json`. A nested text
configuration may differ. The `gate_*` fields describe the first layer's
physical MLP router weight and its own quantization. A global bit depth
cannot establish those values.

One complete alternative satisfies the profile. A conflict eliminates that
alternative even if another field is missing. If every alternative conflicts,
the build is incompatible for this operation. Otherwise incomplete evidence
remains `unknown`. A complete match with required inspection also remains
`unknown` (`profile_inspection_required`). Ordinary format, runtime and
capacity checks still apply.

**From preview to load**

1. Every participant, including the master and observers, must advertise
   `host:compatibility-v1` with a unique installation and current boot in
   the elected session. Workers must also report matching installation and
   version information and current memory. Evidence expires after 60 seconds.
   After a timeout, a surviving process renews its registration without
   restarting. Duplicate delivery of the same timeout cannot withdraw the
   new registration. An election requires fresh reports in the new session.
2. The current verified catalog must bind the card and source revision to
   an exact file list. Bundles supply their own list. Other cards require
   matching `artifact_selection` and `artifact_facts` in the same signed
   catalog target. Missing technical facts can leave a selection eligible.
   Missing authorization for the files blocks profiled placement.
3. For single-worker chat, the master stamps `engineProfile` with the
   selected node, conditions, pin revision, overhead and a digest covering
   the build, descriptor, selection, facts, resolved settings and memory
   policy. Legacy shards omit this field. The worker compares the stamp
   to its current evidence before activation and load. A prior identity's
   unresolved pin requires an [explicit pin or clear](../api-guide.md#refresh-discovery-stage-update-cancel-and-pin-engine-packages)
   and acknowledgement from the replacement worker.
4. The host verifies every selected file, including companions outside
   the weight map. Links and unexpected files fail verification. Skulk's
   own revision and installed-card sidecars cannot authorize files.
   The staging cache may touch its regular `.last_used` file at the
   model root during verification. This marker stays outside the selection.
   Each new adapter session gets a private `SKULK_ENGINE_STATE/selection-v1.json`
   receipt of at most 4 MiB. Estimates outside an authorized session use
   conservative accounting.
5. A required Protocol 2 inspection must finish on the live session before
   load. A genuine `unknown` response permits the adapter's guarded load.
   An explicit contradiction vetoes it. A failed or timed-out exchange
   blocks the attempt without recording a technical incompatibility.

For rollback, select a verified earlier build, reconcile any explicit pin
and wait for the worker's current report. Running instances retain their
original build. Unset the opt-in before restarting participants to withdraw
profile support.

### Declarative options schema subset and placement stamping

A Schema 2 package may expose engine-specific configuration through
`options_schema` and `option_defaults`:

- **Bounds and subset:** `options_schema` must serialize to at most **16 KiB**
  (`16384` canonical bytes) with container nesting depth at most **4**, rooted
  at `{"type": "object", "additionalProperties": false, ...}`. Only the
  declarative JSON Schema subset is admitted: `type` (`object`, `boolean`,
  `integer`, `number`, `string`, `array`), `properties` (at most 64 per object),
  `required`, `additionalProperties: false` (mandatory on every `object`),
  `items` (primitive item types only, with optional `minItems` / `maxItems` up
  to 256), `enum` (up to 64 distinct values), `minimum`, `maximum`, `minLength`,
  `maxLength`, `default`, `description`, and `title`.
- **Forbidden constructs:** `$ref`, `$dynamicRef`, `$id`, `$defs`, `pattern`
  regexes, schema combinators (`anyOf`, `oneOf`, `allOf`, `not`), `http://` or
  `https://` URLs anywhere in schema strings/enums/defaults, and UI or
  executable hooks are rejected at parse time.
- **Resolution and stamping (`resolve_engine_options`):** merges
  `schema property defaults -> descriptor.option_defaults -> per-model options -> per-launch overrides`
  (deep-merging nested `object` maps), validates strictly (booleans and integers
  never coerce), enforces the 16 KiB and depth-4 bounds on the merged value, and
  computes a deterministic SHA-256 `options_digest` over `canonical_json`.
  Invalid or unknown options raise `EngineOptionsError` (`code="settings_invalid"`).
- **End-to-end drift guard:** placement stamps `engine_options` and
  `engine_options_digest` onto `ShardMetadata` (`stamp_shard_engine_options`).
  Both `estimate` and `load` derive `LoadSettings` from that stamp
  (`package_load_request` + `bind_descriptor_load_settings`), rejecting any
  digest mismatch before starting the engine and failing with `settings_changed`
  if `LoadResponse.applied` differs in host settings, `options`, or
  `options_digest`.

### Optional `inspect` and `prepare` lifecycle

- **`inspect` (`descriptor.inspect`):** metadata-only local checkpoint check
  over Control Protocol 2 (`InspectRequest` -> `InspectResponse` with
  `result: "compatible" | "unknown" | "incompatible"`, optional `reason_code`,
  and bounded `detail`). `AdapterSession.inspect` caps the call at
  `timeout_seconds` (1..60 s, default 10 s); if the adapter times out, the
  session terminates the hung process group and returns `result: "unknown"`
  (`reason_code: "inspect_timeout"`), never fabricating `"incompatible"`.
- **`prepare` (`descriptor.prepare`):** bounded load-time cache preparation
  (`PrepareRequest` with deterministic `prepare_key` from `prepare_cache_key`,
  host-owned `cache_directory`, `max_bytes`, `options`, and `options_digest` ->
  `PrepareResponse` with `prepared_directory`, `bytes_used`, and `reused`).
  `AdapterSession.prepare` snapshots `model.directory` before and after the
  exchange (refusing and cleaning up with `prepare_failed` if the immutable
  model directory was touched), rejects any path or symlink escaping
  `cache_directory`, enforces `max_bytes` against actual disk usage, and
  supports cooperative cancellation (`stop` event) and bounded timeouts
  (1..1,800 s) with full process-group termination.

### Multi-pool `estimate` and shared-memory aliasing

Protocol 2 `EstimateResponse` may return `pools`: a tuple of
`ResourcePoolEstimate` entries (`pool: "host" | "gpu"`, optional
`device_index`, `load_bytes`, `steady_bytes`, and `shared_with_host: bool`).
`normalize_engine_estimate` normalizes both Protocol 1 single-`pool` and
Protocol 2 multi-pool responses into `NormalizedEngineEstimate`:

- Discrete GPU builds account `host_bytes` (system RAM) and `gpu_bytes`
  (dedicated VRAM, plus `gpu_bytes_by_device`) separately (`total_bytes = host_bytes + gpu_bytes`).
  Before dispatching a load, the worker's fit guard checks **every** reported
  physical pool — both `gpu_bytes` against live usable GPU VRAM and `host_bytes`
  against live available system RAM — refusing cleanly before load if either
  physical pool is insufficient.
- Unified/shared-memory GPU entries (`shared_with_host: true`, unified-memory
  hosts, or Apple `metal` lanes) alias system RAM and are folded into
  `host_bytes` via `max` **once** (`gpu_bytes = 0`,
  `unified_memory_aliased = True`), preventing double-counting.
- `null` (`None`) figures mean unknown, never zero: missing primary-pool figures
  fall back to `weight_bytes + conservative_overhead_bytes`, and missing
  declared secondary-pool figures fall back to `conservative_overhead_bytes`.

**Load.** A load states its settings outright
(`worker/runner/engine_package/request.py`): the stamped context window,
`parallel_streams` (`1` for Protocol 1 / Schema 1 or single-stream builds, or
up to the descriptor's `max_parallel_streams`, host limit
`SKULK_ENGINE_PACKAGE_MAX_PARALLEL_STREAMS`, and `256` when a Protocol 2 build
declares `multi_stream`), the engine's default cache precision, resolved
Schema 2 `options` and `options_digest`, and drafting on only when the
installed build's signed manifest says `drafting: true`. Whether drafting helps
is a property of an engine build, so the build's publisher states it and no
setting in Skulk does. With it on, the engine drafts with what the model's own
files bring and checks each drafted token. The engine must not size itself from
free memory: a load that reports applied settings different from those stated
fails as `settings_changed`.

**Data path.** Tokens never travel the control channel. A successful load
returns a loopback port serving OpenAI-compatible chat completions
(`POST /v1/chat/completions`, streamed with `stream_options.include_usage`, or
non-streamed JSON responses under Protocol 2). Protocol 1 builds keep the
frozen v1 text, reasoning, and usage dialect; Protocol 2 builds additionally
carry the features their signed descriptor declares: `tools` (`tools`,
`tool_choice`, `parallel_tool_calls`, accumulating streamed or non-streamed
`tool_calls` into `ToolCallChunk`), vision `images` (transferred over
`VISION_MEDIA` and spliced locally into OpenAI `image_url` data URIs without
entering `State` or the event log), per-token `logprobs` (`logprob` and
`top_logprobs` on `TokenChunk`), `reasoning` (`reasoning_content` / `reasoning`
and `reasoning_tokens`), and final `usage`. A 400 whose error names
`context_length_exceeded` becomes the API's context-overflow error, and an
error event inside an open stream is a refusal, never an empty reply.

**Queueing and multi-slot concurrency.** The runner uses the shared dispatch
loop with its own bounded admission queue (`ServedConcurrentDispatch` with
`queue_admitted=True`, up to `MAX_WAITING_REQUESTS` = 256 waiting requests; one
past that fails at once). Protocol 1 and single-stream builds run one active
stream at a time; Protocol 2 builds declaring `multi_stream` and
`max_parallel_streams` above `1` run up to their admitted `parallel_streams`
concurrently with independent per-request streams, errors, and cancellations.
Because the loop keeps reading while slots are occupied, the worker's planning
loop never stalls behind a busy runner, and a cancel for any queued request
drops it promptly before it reaches the engine. See
[workers and runners](./workers-and-runners.md#the-shared-dispatch-loop).

**Cancellation and settlement.** Each active generation owns asynchronous HTTP
reads and an independent cancellation observer that polls every 50
milliseconds. On cancellation it sends one `cancel` for the engine's response
ID over the serialized control channel, then interrupts the read, which may be
silent for a long time: no generation read timeout is imposed. If no response ID
has arrived yet, or the engine does not confirm, the runner withdraws its
loopback endpoint and closes the adapter before the generation's permit can be
reused; the next health check then fails and the supervisor replaces the
runner. A successful stream needs both a finish event and `[DONE]`. An early end
of stream is an incomplete response: the runner settles the engine request the
same way before the permit is reused and fails the task. Settlement is shielded
from the observer's own shutdown and attempted once. A refusal the engine
declared (an HTTP error or an error event) is already a terminal outcome and
needs no settlement.

**Health and teardown.** While idle, and before each task, the loop asks the
adapter for `health`; a dead engine ends the runner rather than leaving it
advertised as ready. Teardown unloads, then closes the adapter's process group
in a `finally`, so even a signal that interrupts the unload cannot leave the
engine behind, and removes the instance's state directory. The supervisor gives
package runners 45 seconds to finish that cleanup before SIGTERM, then 10 more
before SIGKILL ([workers and runners](./workers-and-runners.md#shutting-a-runner-down)).

### When an engine refuses a model

An engine's typed refusal of a load is not a crash, and loading again on the
same build would repeat it. The runner fails with the `engine-load-refused`
marker and the engine's code; the worker does not relaunch, and sends
`RefuseInstancePlacement` with `engine_refusal_code`. The master
(`_replace_engine_refused_instance` in `master/main.py`):

1. deletes the instance and records `InstanceFailureRecorded`
   (`placement_failed`) carrying the engine's code;
2. places the model again at the same width with the refusing build, and every
   build that refused earlier in the same chain, off offer
   (`without_engine_builds`, `_engine_refusal_lineage`), so the engine order
   picks the next engine and the chain ends;
3. tries the refused instance's own nodes first, because the model's files are
   already there, and searches the rest of the cluster only when that fails;
4. when no other engine can take the model, tears it down and the failure
   record says so.

The node stays eligible for other models. The handling is a call made from the
`RefuseInstancePlacement` case, not a branch of its own, because one more branch
in the master's command match is past what the type checker can follow.

**One refusal is remembered: `unsupported_model`.** That answer depends only on
the build and the model, so the node keeps it per build and model
(`engines/load_results.py`, at most 32 per tag) and reports it as
`NodeEnginePackage.unsupported_models`. Placement then takes that build off
offer for that model **on every node** that holds or could install it
(`engine_builds_unsupporting`), for launches, repairs and previews alike. A
different build of the same engine has not answered and is still tried. The
node forgets the answer when a later load of that model on that build succeeds,
when the build leaves the node, or when the node restarts. A model whose only
engines are such builds is refused at launch, before anything downloads. An
exact placement shard that names its engine explicitly keeps it.

Other refusal codes are not remembered, because they can depend on settings or
on memory at the time. Each build's last load result (`loaded`, `refused` with
its code, or `failed`) is kept the same way, in process memory, for the engines
report only.

### Requests the dialect cannot carry

Each engine package build serves only the chat features its signed descriptor
declares (`engines/dialect.py`; Protocol 1 / Schema 1 builds keep the pinned v1
set of `text`, `usage`, and `reasoning` with no tools, images, or logprobs).
The API's shared text dispatch point (`_send_text_generation_with_images` in
`api/main.py`) reads each candidate build's negotiated `chat` features from
node resources and answers HTTP 400 **before** dispatch and before any
`VISION_MEDIA` staging when every candidate instance runs wholly on engine
packages that do not declare a requested feature (`engine_package_refusal`). It
must refuse there: a refusal from the runner arrives after the HTTP 200 stream
status is committed, and a client that checks only the status would take it for
an answer. Pure text requests continue working whenever `text` is supported,
and when at least one candidate instance is a built-in engine or a Protocol 2
build declaring the requested features, the request is dispatched normally. The
runner enforces the exact same feature set as the final guard.

### Changing what a node holds

A person can make another build on a node's disk the one new launches use
(**activate**), return to the earlier build (**rollback**; the two swap, so a
second rollback undoes the first), or **remove** one build or the whole
package, from the dashboard (Settings, Add-on engines), from `skulk engines`
(`engines/cli.py`, which calls the node's own API), or through
`POST /v1/engines/{engine_id}/{activate,rollback,remove}`.

Only the node that holds the package can change it, because only its worker
knows what is running there:

1. The API checks that the node reports the package, sends
   `ChangeEnginePackage`, and waits up to 100 seconds.
2. The master orders `EnginePackageChangeRequested` with a 120-second expiry,
   or answers at once that the node is not a live member.
3. The target worker makes the change (`change_engine_package` in
   `engines/actions.py`), re-reads its facts, publishes fresh resources, and
   answers `EnginePackageChangeCompleted` carrying those resources.
4. The master applies those resources to its view before the answer is
   broadcast, so a launch sent straight after the answer is stamped with the
   build that is now active even if telemetry lags.

A build something on the node runs on is never removed (`generation_in_use`),
and a runner with no stamped build counts as using every build of its lane. The
active build cannot be removed alone. Activation and rollback refuse a build
that is damaged or that this Skulk cannot run. Nothing is downloaded and model
files are never touched.

`skulk doctor` reports a held package that cannot be used. With `--fix` it
switches new launches to another intact build on disk, hashing each candidate
first; it deletes nothing, because only the running node knows which build a
model uses. The check itself stays hash-free, since the same checks run inside
node diagnostics.

### Turning them off

Two cluster settings in the `engines` section of `skulk.yaml` govern packages
(`EnginesConfig` in `store/config.py`). They are settings and not launch
switches because a packaged Skulk has no launch environment a person can
change:

- `packages_enabled` (on by default). Turned off, every node reads no package
  from disk, offers none, installs none and loads no model on one. Packages on
  disk stay there and come back when it is turned on again; a model already
  running keeps running until it is stopped.
- `package_channel` (`stable` by default, or `candidate`), whether nodes also
  install builds still being tested. A package a node already holds is never
  replaced by this setting.

A worker re-reads both about once a minute, with no network access, and
publishes fresh facts when the answer changes. `SKULK_ENGINE_PACKAGES_DISABLE=1`
turns packages off on one node at launch, whatever the setting says.

## Where the code is

Paths are under `src/skulk/`.

| Module | What it does |
|---|---|
| `provisioning/engine_packages.py` | The manifest contract, signature check, host fit (`engine_host_refusal`, `check_engine_host`), file digest check, reading a retained manifest |
| `provisioning/engine_trust.py` | The engine publisher trust client, bound to `v1/engine-trust.json` only |
| `provisioning/engine_index.py` | The signed package index, its kept copy and revision floor, choosing what fits a node, `ENGINE_STORE_URL` |
| `provisioning/engine_install.py` | Install, activate, roll back and remove generations; directory and HTTPS file sources; the inventory check |
| `engines/inventory.py` | What a node holds, quick-checked; unusable and ambiguous lanes; finding a stamped build |
| `engines/on_demand.py` | What a node could install, refreshing trust and index, installing the exact stamped build |
| `engines/offer_store.py`, `engines/verified_offers.py` | Retained manifest and descriptor verification for first use |
| `engines/artifact_facts.py`, `engines/compatibility_profiles.py` | Exact catalog selections, typed technical evidence and operation requirements |
| `shared/profile_readers.py`, `engines/profile_authority.py` | Reader registration, pin acknowledgement and shard authorization |
| `engines/selection_receipt.py`, `engines/worker_observation.py` | Local byte verification, per-session receipts and private operator snapshots |
| `engines/launch.py` | The launch contract: command, environment built from nothing, state directory, log |
| `engines/descriptor.py` | Schema 2 `descriptor.json` contract, feature negotiation, broad compatibility classifier, declarative options subset & resolver, frozen JSON Schema generators |
| `engines/schemas/` | Frozen `manifest-v2.schema.json` and `descriptor-v2.schema.json` |
| `engines/protocol.py` | Control protocol versions 1 and 2: frames, strict v1 wire compatibility, `inspect`, `prepare`, multi-pool `estimate`, and options-bearing `LoadSettings` |
| `engines/adapter.py` | One adapter session: start, handshake, deadlines, `inspect` timeout degradation, `prepare` model-dir protection & budget checks, process-group close |
| `engines/estimate.py` | Asking an adapter what one exact load needs and normalizing single-pool (v1) and multi-pool (v2) estimates with unified-memory alias deduplication |
| `engines/dialect.py` | What the chat dialect cannot carry, shared by the API and the runner |
| `engines/actions.py` | Activate, roll back and remove on the node that holds the package |
| `engines/load_results.py` | Last load result per build and the remembered `unsupported_model` answers |
| `engines/order_record.py` | Each node's saved copy of the person-set engine orders |
| `engines/cli.py` | `skulk engines` (list, activate, rollback, remove), through the node's own API |
| `worker/runner/engine_package/runner.py` | The generic package runner: load, health, proxying, cancellation, teardown |
| `worker/runner/engine_package/request.py` | The exact load settings, shared by the estimate and the load |
| `worker/main.py` | `InstallEngine` for packages, the stated-need check, package changes, the minute-by-minute refresh |
| `master/placement.py` | Eligibility (`_card_platform_backends`), `without_engine_packages`, `without_engine_builds`, `engine_builds_unsupporting`, stamping the build |
| `master/main.py` | `_replace_engine_refused_instance`, `_engine_refusal_lineage`, ordering package changes |
| `api/engines.py` | The `GET /v1/engines` report and change responses |
| `shared/types/engine_packages.py` | `NodeEnginePackage`, `NodeEngineLoadResult` and their bounds |
| `shared/backends.py` | `package_engine_of` (what counts as a package tag), the off switch and settings reading, the refusal marker |
| `doctor/checks.py` | The `engine-packages` check and its fix |

## What it stores

| What | Where | Owner |
|---|---|---|
| Installed generations | `SKULK_ENGINES_DIR/packages/<engine id>/<lane>/<build identity>/` | Each node's installer |
| Active and rollback build per lane | `active.json` in the lane directory, beside `install.lock` | Each node's installer |
| Running packages' writable state | `SKULK_ENGINES_DIR/package-state/<build identity>/instances/<instance>/` (removed at teardown) and `.../estimates/<instance>/` (removed after the estimate) | The runner and the worker |
| Engine publisher trust | `SKULK_DATA_HOME/engine-trust/` (TUF metadata and the retained document) | Each node |
| Package index | `SKULK_DATA_HOME/engine-index/last-known-good-index.json` | Each node |
| Verified offer documents | `SKULK_DATA_HOME/engine-index/offers/<digest>` | Each node |
| Current reader registrations and retired boots | Local telemetry view, with fresh registrations required after election | Each participant |
| Profiled launch authorization | Optional `engineProfile` in shard metadata | Master, rechecked by the worker |
| Local selection receipt | `SKULK_ENGINE_STATE/selection-v1.json` | Runner for the current adapter session |
| Person-set engine orders | `State.model_engine_orders`, mirrored in `SKULK_DATA_HOME/engine-orders/model-engine-orders.json` | Master orders it; every node keeps the file |
| Engine-stated memory need per runner | `State.engine_package_needs` | Master, from `EnginePackageNeedStated` |
| Held and offered builds, overhead, per-lane report | `NodeResources` on the telemetry plane | Each node |
| Last load results and `unsupported_model` answers | Worker process memory (`PROCESS_ENGINE_LOAD_RESULTS`), survives worker replacement, lost on restart | Each node |
| Builds that refused in one repair chain | Master memory (`_engine_refusal_lineage`, at most 256 chains) | Master |

## How it connects

| Kind | Name | Role |
|---|---|---|
| Command | `ChangeEnginePackage` | API asks for an activate, rollback or remove on one node |
| Command | `RefuseInstancePlacement` (with `engine_refusal_code`) | Worker reports a refused load; the master places the model on the next engine |
| Command | `SetModelEngineOrder`, `PlaceInstance.engine_order` | A person's order for a model, or for one launch ([placement](./placement-and-memory.md)) |
| Event | `EnginePackageChangeRequested`, `EnginePackageChangeCompleted` | The ordered change and the node's answer with fresh resources |
| Event | `EnginePackageNeedStated` | An engine's own figure for one placed load |
| Event | `ModelEngineOrderChanged` | A person's order changed ([state and events](./state-and-events.md)) |
| Event | `InstanceFailureRecorded` | Records a refused load before the instance is replaced |
| Task | `InstallEngine` | Install and activate the exact stamped build before `LoadModel` ([workers and runners](./workers-and-runners.md)) |
| Telemetry | `NodeResources` | Held and offered tags and builds, overheads, the per-lane report |
| Endpoint | `GET /v1/engines` | Every package each node holds or is offered |
| Endpoint | `POST /v1/engines/{engine_id}/activate`, `/rollback`, `/remove` | Changes on one node |
| Endpoint | `GET /models/engine-orders`, `PUT` and `DELETE /models/engine-order` | Person-set orders |
| External | `skulkapps.foxlight.ai` | Signs `v1/engine-trust.json` ([extensions](./extensions.md)) |
| External | `engines.foxlight.ai` | Serves the index, manifests and package files |

Related parts:

- [Placement and memory](./placement-and-memory.md): engine order, admission,
  reservations, refusal repair.
- [Workers and runners](./workers-and-runners.md): runner lifecycle, the
  dispatch loop, shutdown grace.
- [Built-in engines](./engines.md): the engines Skulk names itself.
- [Model catalog](./model-catalog.md): cards and the registry's engine-support
  list.
- [Node facts and doctor](./node-facts.md): how facts and backends are
  derived, and the doctor.
- [Text inference](./text-inference.md): the request path that reaches the
  runner.
- [Dashboard](./dashboard.md): Settings, Add-on engines.
- [API guide](../api-guide.md#engine-packages-across-the-cluster): the routes.

## Rules it keeps

- **Core holds no engine name.** An engine reaches a node only through a
  signed manifest, so adding or updating one never needs a Skulk release.
- **A node with no package and none offered is byte-for-byte unchanged,
  telemetry included.** `NodeResources.engine_packages` is left off the wire
  when empty, so a cluster that uses no add-on engine sees nothing new.
- **Engine trust and capability trust never share a key or a client.** They
  are separate signed targets with separate retained copies, and engine
  signatures carry their own domain prefix.
- **The index never causes or authorizes an installation.** Only a verified
  manifest with exactly the stamped identity is installed.
- **Trust is read at install only.** A store outage or an expired trust
  document never stops a node serving with what it holds.
- **A placement keeps the build it was stamped with.** Activating another
  build changes only new launches; a running model never moves.
- **Nothing a model runs on is removed.**
- **An order only ranks.** It can never make a model impossible to launch, and
  packages rank after built-in engines unless someone chose them.
- **A system placement never runs on a package.** The steward needs tools,
  which a Protocol 1 build does not carry; placement keeps system roles off
  every package, including Protocol 2 builds that declare `tools`.
- **Only `unsupported_model` is remembered.** Other refusals can depend on
  settings or memory at the time, so remembering them would wrongly withhold a
  build.
- **An engine reports need, never what is free.** Two engines judging free
  memory for themselves would overbook a node.
- **A dialect refusal is a 400 before dispatch.** A runner's refusal would
  arrive after a 200.
- **Use the queueing dispatch loop.** The queue-less form at one slot would
  stall the worker's planning loop and deliver cancels too late.
- **Drafting is a property of the build.** Only the signed manifest turns it
  on; never add a Skulk-wide or per-engine switch.
- **Calls on the control channel are never replayed.** An uncertain outcome is
  settled by cancellation or by retiring the adapter.

## Limits

- A package serves **text generation on one node** only: no splitting across
  nodes, and no embeddings, images, speech, music, video or source separation.
  Its manifest has no way yet to declare another operation.
- A package engine is loaded for **one stream** (`PARALLEL_STREAMS`); further
  requests queue, up to 256.
- Cache precision is always the engine's `default`; no card or setting chooses
  another yet.
- Peak memory in generation stats is reported as zero (unmeasured), because the
  weights live in the engine process, which the adapter owns.
- A **packaged Skulk** (frozen application) cannot run a Python adapter, so it
  is neither offered nor able to run such a build.
- A node that cannot reach the engine store installs nothing new; builds
  already installed keep working.
- Load results and `unsupported_model` answers live in memory and are lost on
  restart; the engine is then asked again.
- The installer has a directory source for carrying a package to an
  air-gapped cluster as files (`DirectoryPackageSource`), but no command or
  route uses it yet, and no command imports the engine trust document from a
  file. On-demand install also needs the network. An air-gapped cluster
  therefore has no supported way to install a package today.
- Knobs: `engines.packages_enabled`, `engines.package_channel`,
  `SKULK_ENGINE_PACKAGES_DISABLE=1`, and the general on-demand gates
  (`SKULK_NO_ENGINE_AUTOPROVISION=1`, `SKULK_NODE_PARTICIPATION`). Lookup
  detail for every bound and field is in the
  [reference](../architecture-reference.md#engine-packages-add-on-engines).
