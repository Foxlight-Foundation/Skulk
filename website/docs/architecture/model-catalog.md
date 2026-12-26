---
id: model-catalog
title: Model catalog
---

<!-- Copyright 2025 Foxlight Foundation -->

The model catalog is how Skulk knows which models exist and what each one can
do. Every model is described by a **model card**: a declarative record of the
exact files to download, the model's shape and size, the tasks it serves and
the engines that can run it. The catalog collects cards from three sources (a
signed registry, the cards recorded beside installed models, and cards an
operator added) and every other part of Skulk (placement, downloads, the
runners, the API) reads model truth from it rather than guessing.

Skulk ships no model cards. A card arrives with the model: from the signed
registry when the model is downloaded, then from the model's own installed
record. Curated cards are written and reviewed in the separate model registry
repository (`foxlight-model-registry`, under `seed/cards/`), never in Skulk.
The field-by-field card reference for authors is
[Model cards](../model-cards.md).

## How it works

### What a card says

A card (`ModelCard` in `shared/models/model_cards.py`) is strict: unknown
fields are refused, which is one reason every node in a cluster must run the
same build. It holds:

- **Identity.** `model_id` is the selectable alias, the name the store,
  placement and the API use. `source_repository` is the Hugging Face
  repository the bytes come from, when it differs from the alias. Splitting the
  two lets one repository publish several exact cards, one per quant or
  selected file.
- **The exact artifact.** `source_revision` pins a full 40-character Hugging
  Face commit. Every metadata probe, download, store entry and staged copy
  carries that revision, so an upstream change cannot alter what runs.
  `gguf_file` selects one GGUF file, and `artifact_bundle` (below) can list
  every required file exactly.
- **Shape and size.** `storage_size`, `n_layers`, `hidden_size`, KV heads and
  head width, `context_length`, and for hybrid GGUF models a
  `gguf_cache_geometry`. Placement sizes memory from these; see
  [placement and memory](./placement-and-memory.md).
- **Tasks.** `TextGeneration`, `TextEmbedding`, image, speech, music,
  separation and video tasks. The task list selects the runner.
- **Capability sections.** Optional `reasoning`, `modalities`, `tooling`,
  `runtime`, `vision`, `audio`, `music`, `separation`, `video`, `image` and
  `license` sections refine what the model does. `runtime` also names
  companion artifacts (MTP sidecars, assistant and draft models).
- **Placement truth.** `placement.compatible_backends` (the engines that can
  serve the artifact), `placement.backend_preference` (a default order) and
  `placement.max_pipeline_split_layer` (an architecture's hard split limit).
- **A version floor.** `min_skulk_version`, when the card depends on engine
  or runner behavior a particular release added.
- **Registry stamps** on signed cards: `registry_card_id`,
  `registry_snapshot_id`, provenance, architecture, artifact format, signed
  capability claims and GGUF header evidence. These are filled in by Skulk
  from the signed envelope, not written by card authors.

### Model truth and platform truth

A card states what the model **is**: its intrinsic capabilities and the
engines that implement its architecture. It does not list the hardware
Foxlight has tested, and it does not shrink to match what Skulk's runners can
do today. What a runner cannot do yet is kept in code
(`platform_compatible_backends` in `shared/backends.py`) and subtracted at
placement time, so when a runner gains an operation the code gate is lifted
and no card changes. Qualification (evidence that an exact artifact, engine
build and machine worked together) is kept separately in the registry and
informs confidence; it never removes a compatible engine or machine. The full
contract is [Model and engine compatibility](../engine-compatibility.md).

### Building the catalog

The catalog is an in-memory map from alias to effective card, rebuilt in one
pass (`_refresh_card_cache`). The order of the pass is the precedence:

```mermaid
flowchart TB
  I1["1. Installed cards<br/><sub>.skulk/installed-card.json,<br/>before any network work</sub>"]
  R["2. Signed registry<br/><sub>TUF-verified catalog,<br/>or its 30-day cache</sub>"]
  O["2b. If the registry failed:<br/>last verified catalog, any age<br/><sub>for associating old installs only</sub>"]
  I2["3. Installed cards again<br/><sub>an installed generation stays active;<br/>the store's generation wins</sub>"]
  C["4. Custom cards<br/><sub>final operator override</sub>"]
  I1 --> R
  R -- "unavailable" --> O
  R --> I2
  O --> I2
  I2 --> C
```

1. **Installed cards first.** Complete installed models carry their card in a
   `.skulk/installed-card.json` sidecar. These load before any registry work,
   so an air-gapped restart never depends on the registry. How sidecars are
   written, verified and discovered is on the
   [model store](./model-store.md) page.
2. **The signed registry.** The registry client (next section) returns a
   verified catalog. Its cards replace every non-custom entry.
3. **Installed cards again.** An installed generation remains the active card
   for its alias even when the registry now publishes a newer card for it: the
   newer card is reported as an update and becomes active only after its new
   generation has been completely staged. When the installed card is the same
   signed card (same `registry_card_id`), the registry's current copy is kept,
   so descriptive metadata can advance without a new download.
4. **The cluster's store.** In a cluster with a model store, the generation the
   store holds is the cluster's installed truth. Every node reads the store's
   registry on each artifact-inventory pass (about once a minute) and whenever
   its API lists models (`record_store_installed_cards`), and makes the store's
   card active for every alias the store holds, whether or not the node has its
   own copy, and whatever generation its own copy is. Nodes that disagreed
   about a card could not launch the model through each other, because the
   master compares the card in a placement with its own.
5. **Custom cards last.** TOML files in the custom-card directory override
   everything for their alias, except a machine-generated card stamped with
   an older `generator_revision`: that one is treated as a stale cache of
   Hugging Face metadata and yields to a signed or installed card, with a
   warning.

The rebuild runs when a read finds it due: at most once per 60 seconds for the
registry (`SKULK_MODEL_REGISTRY_REFRESH_SECONDS`), immediately after a local
change marks the catalog dirty (an artifact deleted, the store's generation
changed), and once on first use. Refreshes are serialized. Lookups by
immutable card ID (`get_registry_card_by_id`) may force one extra refresh on a
miss, throttled to once a second, so a store host can verify a card ID a
worker just learned about.

When the catalog ends up empty (no registry ever reached, nothing installed,
no custom card), Skulk logs one warning naming the remedies: reach the
registry once, copy a model directory together with its
`.skulk/installed-card.json`, or add a custom card.

### The signed registry client

`TufRegistryClient` (`shared/models/registry.py`) reads the registry at
`https://registry.foxlight.ai/` with python-tuf (through
`foxlight_model_preservation.tuf_client.TufUpdater`, which writes the trusted
root as a copy rather than a symbolic link so Windows accounts can use it).

- **Trust anchor.** The client starts from the newest public TUF root shipped
  inside the package (`shared/models/model_registry_root.json`, root version
  2, whose root key is held offline) on every refresh, and replays its verified
  local root history, so legitimate key rotations are kept but an arbitrary
  cached root is ignored. Starting from the newest root means a retired root
  key cannot vouch for an alternative successor on a fresh install. Root
  version 1 (`model_registry_root_v1.json`) still ships: preservation proofs
  are anchored at it so that releases embedding only version 1 can verify
  them, and every later shipped root travels in a proof's root chain, held to
  the shipped bytes (`check_root_chain_against_shipped`).
- **The catalog target.** It downloads the complete `v1/catalog.json` target.
  TUF verifies the whole file, so a fault inside one card is a publisher bug
  or a newer format, not tampering. Only two things refuse a snapshot: a
  target that fails TUF verification, and a file that is not a catalog at all
  (not an object, no card list, no metadata object, an invalid header). A
  top-level field this build does not know is ignored.
- **Every card stands alone.** Each card is checked on its own
  (`parse_signed_catalog`, the streaming refresh, `registry_model_cards`): its
  envelope must parse, it must have provenance metadata, its ID and alias must
  not repeat an earlier card's, and its envelope's revision, selected file,
  quantization and bundle must agree with the card body. A card that fails is
  left out with one warning per process, and every other card loads. Leaving a
  card out is the safe direction; refusing the snapshot would take every model
  away from every node. A card that fails only because it carries a section,
  field or task this build does not know is skipped the same way. The bundle
  agreement check runs on the raw card body first, so a skipped card cannot
  hide a mismatched bundle.
- **Nothing readable keeps the old catalog.** A new snapshot whose cards this
  build can read none of means the feed and this release no longer share a
  format. The client refuses it (`_refuse_unreadable_snapshot`) and keeps its
  last-known-good catalog rather than replacing it with an empty one.
- **The version floor.** A card whose `min_skulk_version` is above the running
  release is treated as absent and logged once (`card_requires_newer_skulk`).
  A pre-release or development build counts as its release, and a build whose
  own version cannot be read refuses the card. The same rule applies to
  installed records and custom files, and the exact-card add endpoint refuses
  such a card outright. Releases older than the field skip it as unknown
  vocabulary, so the registry can publish a card as soon as one release can
  serve it without breaking older releases. The floor never caps newer
  releases.
- **Forced non-custom.** Signed cards are always loaded with `is_custom` false,
  so signed content can never claim the operator-override semantics that would
  let it survive revocation or replacement.
- **The last-known-good cache.** After a successful refresh, the client writes
  the verified bytes and a record of their SHA-256, snapshot ID and time
  (`last-known-good-catalog.json`, `last-known-good.json`). When the registry
  cannot be reached, that copy is accepted for up to 30 days
  (`SKULK_MODEL_REGISTRY_MAX_STALE_DAYS`; 0 disables the fallback), and only if
  its hash and snapshot ID still match.
- **Beyond 30 days.** If neither the network nor a fresh cache answers, signed
  cards leave the catalog and it holds installed and custom cards only. The
  last verified catalog is still read without its age limit, but only to
  associate installed models that predate card records with the signed card
  they were downloaded with (`get_association_cards`). Such cards are never
  listed or placed from; an artifact they match gains its own installed record
  and from then on is listed like any installed model.
- **Without internet access.** A node that cannot reach the registry fails its
  refresh like any other outage: signed cards come from the last-known-good
  cache for up to 30 days, and after that the catalog is installed plus custom
  cards. The last verified engine-support list stays in use without expiry
  (`_cached_engine_support_claims`), so an installed model that an installed
  add-on engine serves keeps launching. Skulk has no offline switch; the retired `--offline` flag and
  `SKULK_OFFLINE` are accepted but change nothing.

The same refresh also reads three auxiliary signed targets:

| Target | What it holds | If absent or unavailable |
|---|---|---|
| `v2/gguf-metadata.json`, then `v1/gguf-metadata.json` | Header facts read from each signed GGUF file (below) | Absent or unreadable: cards load without header evidence. Listed but failing TUF verification: the refresh fails (see below) |
| `v1/engine-support.json` | The engine-support matrix: which engines implement which architecture and artifact format, plus qualification records | Its own 30-day cache; placement falls back to card-declared engines |
| `v1/advisories.json` | Warn-only security notices | An empty list; the previous notices stay in memory |

Each has its own hash-bound cache. The support matrix and the GGUF metadata
must carry the same version as the signed `targets` role that delivered them,
so a stale file cannot be paired with newer metadata.

The GGUF metadata is fetched inside the catalog refresh. A listed target whose
bytes fail TUF verification is a transport or signing fault and fails the
refresh, so the node keeps its last-known-good catalog. Anything else costs
only evidence: a verified target this build cannot interpret, or whose version
does not match the signed `targets` role, falls back from `v2` to `v1` and then
to no evidence, and an entry this build cannot read or that names another
artifact is dropped alone. A card without header evidence loads with its own
declared geometry, and memory admission treats anything still unknown
conservatively.

### GGUF header evidence

A hybrid GGUF model's base configuration can miscount its layers (it can omit
an embedded multi-token-prediction block, for example), and placement needs
the real attention and recurrent layer counts. The registry therefore
publishes a separate header-facts target (`RegistryGgufMetadata` in
`shared/models/registry_gguf_metadata.py`) holding a bounded set of integer
header fields read from each signed GGUF file, with a digest and the size of
the header area.

- **Two addresses.** `v2/gguf-metadata.json` carries every entry.
  `v1/gguf-metadata.json` stays at its original address for releases that
  predate the v2 reader. Those releases cap the recorded header size at
  16 MiB and refuse the whole catalog over one larger entry, so the registry
  leaves such entries out of `v1`; those releases list the card without its
  header facts. The size is descriptive evidence Skulk never allocates from,
  so the v2 reader has no cap: large vocabularies put real headers well past
  16 MiB.

- **Bound to one exact artifact.** Before the facts are used, the target's
  snapshot ID must equal the catalog's, and each entry's card ID, repository,
  revision and selected file must match a GGUF card in that catalog
  (`RegistryCatalog.with_gguf_metadata`).
- **Applied as a runtime projection.** For an architecture with a known
  mapping (`gguf_cache_geometry_from_header`), the header facts set the card's
  `gguf_cache_geometry`, `n_layers`, `hidden_size` and KV head count. The
  canonical card bytes and their content-derived ID are unchanged, so older
  readers can ignore the target.
- **Kept on the card.** The evidence travels on the runtime card as
  `registry_gguf_metadata`, and a validator refuses a card whose geometry
  disagrees with it. Because the evidence is a card field, it is part of the
  full-card comparison and digest: changed geometry cannot reuse a placement
  or approval made for a different memory contract.
- **Qwen 4 declares its own.** Its layout needs a layer vector and indexer
  width this evidence format cannot carry, so a signed Qwen 4 card declares
  `gguf_cache_geometry` and unresolvable evidence never erases it.
- **Survives outages.** The evidence is cached beside the catalog, bound to
  the same snapshot ID and hash and aging with it; a mismatched or corrupted
  pair is rejected.

How the geometry turns into memory is on the
[placement and memory](./placement-and-memory.md) page.

### Artifact bundles and content-derived identity

Registry envelopes come in two schema versions. Version 1 names a repository,
revision, optional selected file, format and quantization; the downloader
fetches the repository's weights at that revision. Version 2 adds an exact
**artifact bundle** (`ArtifactBundleConfig`), which must be present exactly
when the envelope is version 2:

- a repository-relative loader `root` the engine treats as the model
  directory,
- every required file with its exact size and, optionally, its SHA-256 or Git
  object ID,
- the total `download_size`, which must equal the sum of the file sizes,
- a `bundle_id` derived from the normalized file list.

Direct and store downloads fetch only the listed files, keep their layout, and
fail on a path, size or object mismatch. Bundle identity is part of installed
generations and store keys, so two aliases sharing one repository and revision
cannot collide. Paths must be canonical and relative, and a card with a bundle
must also pin `source_revision` and include its selected GGUF.

Each signed card has a `registry_card_id` derived by the registry from the
complete immutable card content. Skulk checks its form and relies on the TUF
signature for its integrity; it does not recompute it. Catalog provenance
(`foxlight`, `agent` or `community`), licence and architecture are signed
**metadata** kept outside the card, so they can change without changing the
card's identity. Signed aliases must be path-safe repository identifiers,
because they become directory names.

### Repository code authorization

Some models run Python from their own repository (custom modelling code, a
vision processor). Skulk's rule is that **entering the catalog is the
authorization**, with no second approval step:

- **Signed publication** authorizes the exact repository revision and files a
  signed card selects, whatever its provenance class. Provenance is evidence
  about how the card was made, not permission.
- **Explicit addition** (`POST /models/add` or `POST /models/add-card`) is the
  operator's decision for a custom card. When the caller gives no revision,
  Skulk resolves `main` once to a full commit before reading any metadata
  (`_resolve_hf_source_revision`) and pins it on the card.
- **An installed card without a registry identity** was recorded from a card
  an earlier Skulk release shipped, and stays authorized as that release
  authorized it.
- **Lookup never authorizes.** `ModelCard.load`, used by every read and launch
  path, may refresh the registry but never fetches an unknown Hugging Face
  repository or saves a card. Only the add endpoints cross that line;
  `load_or_fetch_from_hf` is reserved for trusted local tools.
- **Vision does not need its own prompt.** The MLX vision processor path may
  enable repository code internally; a vision section alone creates no extra
  permission step.

What is still checked, before download and again before load
(`require_remote_code_approval` in `shared/models/remote_code_approval.py`, run
in the downloader and the runner bootstrap):

- An executable custom card, or an executable installed card with no registry
  identity, must pin `source_revision`. Older custom cards with no revision are
  refused until an operator adds the model again, which pins current truth.
- Every separately hosted **companion** (vision weights or processor, MTP
  sidecar, assistant model, served or vLLM draft, a video card's external
  packs) must carry its own full revision. A companion in the base repository
  inherits `source_revision`. Signed cards are validated for this when they
  load (`require_immutable_external_companions`).
- A signed executable card must still carry its snapshot ID and revision.
- Just before a runner loads a signed card, the worker checks that the
  installed sidecar, repository, revision marker, selected file, bundle and
  manifest all identify that exact card
  (`require_registry_installed_artifact`).

A failure carries the `model_trust_denied` marker. It is deterministic, so the
worker fails the instance rather than restarting the same runner. Authorization
never affects which nodes a model is placed on.

The historical `model_trust` configuration, its approval endpoints
(`/models/remote-code-approvals*`) and the related commands and state are
inert compatibility surfaces: they are read and answered but never consulted.

### Exact-card comparison

Wherever a request carries a card (a placement, an exact instance, an explicit
download), Skulk compares it field by field with the catalog's card
(`same_authorized_model_card`). The only field ignored is
`registry_snapshot_id`, because the same immutable card can appear in many
snapshots. Matching an alias or copying a card ID onto altered content is not
enough.

- `POST /download/start` refuses a shard whose embedded card differs from the
  catalog card.
- An exact instance (`POST /instance`) must carry the catalog card on every
  shard.
- The master repeats the comparison for both quick and exact placements in its
  serialized command order, against its own ordered view of the catalog
  (`_require_ordered_place_instance_card`,
  `_require_ordered_create_instance_card` in `master/main.py`), so a card
  replaced or deleted a moment earlier wins over a stale launch.

`authorized_model_card_digest` turns the same comparison into a SHA-256 over
the card's JSON form, for clients that need to bind a decision to exact card
content.

### Custom cards

Custom cards are TOML files in `custom_model_cards` under Skulk's data
directory (on Linux `~/.local/share/skulk/custom_model_cards`; on macOS and
Windows `~/.skulk/custom_model_cards`; under the `SKULK_HOME` folder when that
is set). The folder is derived from the data directory, not separately
configurable. They load last and are the final
operator-owned override for their alias. Deleting one rebuilds the catalog:
the signed or installed card for that alias takes its place, or the model
leaves the catalog.

A custom card is a cluster-wide change, ordered by the master:

```mermaid
sequenceDiagram
  participant Caller
  participant API
  participant Master
  participant Nodes as Every worker and API-only node
  Caller->>API: POST /models/add
  API->>API: resolve main, build card from Hub metadata
  API->>Master: AddCustomModelCard
  Master->>Master: check storage key and ownership<br/>in its ordered card view
  Master-->>Nodes: CustomModelCardAdded (indexed event)
  Nodes->>Nodes: write TOML, update cache,<br/>record command ID applied
  API-->>Caller: success once this node applied that command
```

- **`POST /models/add`** builds a card from Hugging Face metadata
  (`ModelCard.fetch_from_hf`). Skulk resolves a commit and supplies a file
  inventory and bounded reads to the shared compiler. Scout and Sovereign use
  the same compiler for file grouping, variant names, and card validation.
  An optional `gguf_file` pins one exact quant. The returned alias can differ
  from the repository name. A Sovereign owner signature covers the archived
  copy. Only independently verified registry evidence conveys publication.
  A generated card keeps the
  curated `max_pipeline_split_layer` of the signed card for the same
  repository (the exact alias, else the strictest signed alias of that
  repository), on every reload. Generated cards are stamped with
  `generator_revision`.
- **`POST /models/add-card`** accepts a complete, already compiled card. It
  keeps its bundle and artifact pins, strips registry identity and provenance,
  and stores it as custom truth. It requires a full revision and immutable
  companion revisions, and refuses a card above the version floor.
- **Search feeds both.** `GET /models/search` searches Hugging Face. Because
  the Hub indexes repository metadata, not files, a query shaped like a GGUF
  filename gets a bounded fallback (`api/model_search.py`): Skulk broadens the
  name prefix, inspects up to 100 candidate repositories' file lists, keeps
  only those containing that exact file, and returns the path. Adding such a
  result pins that file, and the pin is honored by the store and by staging.
- **Acknowledged only after it applies.** Both add endpoints wait (up to 15
  seconds) until this node has persisted and cached the event carrying their
  own command ID (`custom_card_mutation_applied`). An identical card already
  present cannot acknowledge a retry, and a caller cannot race a download or
  placement against a card that is not yet committed. If a different card wins
  the ordering, the answer is 409.
- **The master's ordered view.** Custom-card events change nothing in `State`;
  they are passed through so each node writes the file. To decide ownership
  races the master keeps `_ordered_model_cards`, updated when it orders a
  command, never from echoed events (an older echo could arrive after a newer
  decision). A newly elected master seeds it lazily from its own converged
  catalog. Registry refreshes do not travel as events, so the view pulls newer
  signed truth in for aliases that are not custom overrides.
- **Storage keys.** Two aliases that normalize to the same file name cannot
  both be custom cards; the second is refused.
- **Sidecars do not resurrect.** A custom model's installed sidecar records its
  bytes, but only the custom TOML makes an unsigned card selectable. A
  deleted custom card cannot come back from retained model files.
- **Adopting the signed card.** Requesting a store download of a signed card
  for an alias a custom card overrides retires the override once the store has
  installed that exact signed card, by ordering a deletion that names the exact
  custom card; a card changed in the meantime stays.

**Who may change custom cards.**

| Endpoint | Accepted callers |
|---|---|
| `POST /models/add` | Direct loopback; a direct private-LAN or CGNAT peer with no forwarding headers and an Origin on those networks or naming this node's own hostname; or the authenticated operator gateway |
| `POST /models/add-card`, `DELETE /models/custom/{id}` | Direct loopback; the authenticated operator gateway; or the registry qualification token |

A request authenticated by the operator gateway is marked in the internal ASGI
scope, never by a header a caller could set.

**Registry qualification.** Registry automation checks a candidate card on a
real cluster before publishing it. It authenticates with one
`SKULK_EXACT_CARD_QUALIFICATION_TOKEN` (at least 32 characters, compared in
constant time) that grants exactly two things: installing an exact card, and
deleting a card it installed. Cards it installs are marked
`qualification_only`; only service-authenticated installs get the marker. It
cannot replace any existing card that lacks the marker, and its cleanup must
send the complete card it expects to delete, which the master compares with
its ordered view, so an older job cannot delete a newer replacement under the
same alias. A signed card for the alias always supersedes a temporary one.
Downloaded qualification artifacts stay on disk and self-describing, but
their sidecars are not listed once the temporary card is removed.

### Resolved capability profiles

Inference code does not read optional card sections directly. It asks for a
**resolved capability profile** (`resolve_model_capability_profile` in
`shared/models/capabilities.py`): one flat record of what this model does for
this request, such as whether it thinks and how its reasoning is delimited,
its reasoning effort levels, whether it takes images or audio, its tool-call
format, prompt renderer and output parser, and its video modes. It is built
in layers:

1. **Broad support from the card**: tasks, the legacy `capabilities` tags, and
   the presence of `vision`, `audio`, `reasoning` and `tooling` sections, plus
   what the loaded tokenizer reports.
2. **Family defaults** for families whose behavior is known (Gemma 4, DeepSeek
   V3.2, GPT-OSS, Muse Glimmer, Qwen 4, Qwen 3 thinking models). A Qwen card
   that lists capabilities without `thinking` is taken at its word and gets no
   thinking default.
3. **Explicit card sections** override the defaults field by field:
   `reasoning`, `modalities`, `tooling`, `runtime`.
4. **Request adjustments**: a Gemma 4 request with tools falls back to the
   tokenizer's prompt renderer.

Resolution is conservative: anything a card does not declare and no family
default supplies resolves to generic behavior. How each field is used is on the
[text inference](./text-inference.md) page and in
[Model capabilities](../model-capabilities.md).

### What the API shows

`GET /models` and `GET /v1/models` (`get_models_route` and `_model_list_entry`
in `api/main.py`) project the effective catalog, plus any card the store holds
that this node's catalog lacks. Each entry carries:

- the card's facts and each capability section, plus `resolved_capabilities`
  for the default tool-free request;
- `catalog_source`: `registry`, `installed` or `custom` (and `bundled` for
  the steward and capability-provided models, which are not cards);
- installed state: whether it is installed, the active installed identity and
  its verification, the current signed identity, and `update_available` when
  they differ;
- signed capability claims and matching engine-support records;
- active advisories for both the installed and the current signed card;
- inert compatibility fields for the retired remote-code approval flow.

The store's projection is cached for 5 seconds, and a failed store read keeps
the last answer. Image and video cards are hidden on a node where
`SKULK_ENABLE_IMAGE_MODELS` or `SKULK_ENABLE_VIDEO_MODELS` is false.

### Advisory model requirements

`GET /models/requirements` lets an external planner ask what a model needs
without placing it (`get_model_requirements`). It resolves the alias with the
same catalog, installed and store precedence as the model list, and returns:

- `card_digest`: `authorized_model_card_digest` of the effective card;
- the storage bytes (plus a GGUF vision projector) and, for a text model with
  known KV geometry, a whole-model memory estimate at the requested context
  from the same `estimate_shard_footprint` placement uses. Unknown KV geometry,
  and any non-text model, return a null estimate rather than a weight-only
  figure that would read as a fit. A context above the card's limit is a 422;
- the declared compatible backends, the GPU working-set fractions placement
  applies, matching engine-support records, and `incomplete_capabilities`;
- `required_capabilities`, from the same `get_model_required_capabilities`
  used by signed engine admission: every positively claimed capability that
  is not marked incomplete for the artifact. An external planner must cover
  the whole set with an exact engine build and hardware.

It performs no download, placement, reservation or provider action. Launchable
placement previews (`GET /instance/previews`) expose the same `card_digest`, so
a controller can bind an approved requirement to the instance it submits; the
API and master card checks and the resource-derived context ceiling still
apply. Because an exact instance does not revalidate topology or engine
support atomically, a controller must check live node support before and
after submitting. The contract is in the
[API guide](../api-guide.md#read-model-capacity-requirements).

### Advisories

`v1/advisories.json` carries signed security notices for card IDs or aliases.
The schema only allows `enforcement: "warn"`. Active notices appear on
`/models`, `/v1/models` and `GET /store/registry`. They never block a download,
a placement, a running instance or any workload.

## Where the code is

| Module | What it does |
|---|---|
| `shared/models/model_cards.py` | `ModelCard` and its sections; the catalog cache and its rebuild (`_refresh_card_cache`); registry conversion (`registry_model_cards`); the version floor; installed and store precedence (`record_store_installed_cards`); exact-card comparison and digest; Hugging Face card generation (`fetch_from_hf`); custom-card persistence and deletion; engine-support and capability-claim lookups |
| `shared/models/registry.py` | `TufRegistryClient`, the signed catalog, bundle, metadata, advisory and engine-support schemas, and the hash-bound last-known-good caches |
| `shared/models/registry_gguf_metadata.py` | The signed GGUF header evidence contract |
| `shared/models/model_registry_root.json` | The newest embedded TUF root, where every refresh starts |
| `shared/models/model_registry_root_v1.json` | Root version 1, the anchor of preservation registry proofs |
| `shared/models/gguf_memory.py` | Turns header facts into `GgufCacheGeometry` |
| `shared/models/remote_code_approval.py` | Repository-code authorization and immutable-identity checks; the trusted-fabric and loopback request rules; the inert legacy approval helpers |
| `shared/models/capabilities.py` | `ResolvedCapabilityProfile` and `resolve_model_capability_profile` |
| `store/installed_cards.py` | Installed-card sidecars, their discovery and verification, and the load-time signed identity check (`require_registry_installed_artifact`); details on [model store](./model-store.md) |
| `api/main.py` | `/models`, `/v1/models`, `/models/requirements`, `/models/add`, `/models/add-card`, `/models/custom/{id}`, `/models/search`, the deprecated approval routes, the request guards, and custom-override retirement |
| `api/model_search.py` | Hugging Face search and the GGUF filename fallback |
| `master/main.py` | Ordering custom-card commands and the ordered card view; the card check before every placement |
| `master/placement.py` | `require_instance_model_card_identity` for exact instances |
| `worker/main.py` | Writing custom cards from indexed events; the trust-failure teardown |
| `main.py` | Reading the store's generations on each inventory pass |

## What it stores

| What | Where | Owner |
|---|---|---|
| The effective catalog | `_card_cache` in each process (`model_cards.py`) | Rebuilt by `_refresh_card_cache`; not replicated |
| Current signed cards, advisories, engine-support claims | Process memory beside the catalog | Registry refresh |
| The store's card for each alias | `_store_installed_cards` | Node inventory pass and the API's model list |
| Last verified catalog for offline association | `_offline_catalog_cards` | Filled only while the registry is unavailable |
| TUF metadata, downloaded targets, last-known-good catalog, GGUF evidence, advisories and support matrix, each with a hash record | `SKULK_CACHE_HOME/model_registry` (`SKULK_MODEL_REGISTRY_CACHE_DIR`) | `TufRegistryClient`, behind a file lock |
| Custom cards | TOML files in `SKULK_DATA_HOME/custom_model_cards`, one per alias | Written by every node when it applies `CustomModelCardAdded` |
| Installed cards | `.skulk/installed-card.json` beside each artifact, or a detached record in `SKULK_DATA_HOME/installed_card_records` for read-only roots | Downloader and store; see [model store](./model-store.md) |
| The master's ordered card view | `_ordered_model_cards` in master memory | Master; reseeded lazily after failover |
| Applied card-mutation command IDs (last 4,096) | Process memory | Node that applied the event, read by the add endpoints |
| Legacy remote-code approvals | `model_trust` in `skulk.yaml` | Inert; kept for compatibility |

Cards themselves are not in `State`. The custom-card events pass through the
event log so every node that applies them writes the same file. Because cards
are not in the state snapshot, a node that joins later receives a custom card
only if its event is still in the retained tail the node replays.

## How it connects

- **Commands and events:** `AddCustomModelCard` and `DeleteCustomModelCard` on
  `COMMANDS`; `CustomModelCardAdded` and `CustomModelCardDeleted` on
  `GLOBAL_EVENTS`, applied by workers and by API-only nodes. See
  [state and events](./state-and-events.md).
- **Endpoints:** `GET /models`, `GET /v1/models`, `GET /models/requirements`,
  `POST /models/add`, `POST /models/add-card`,
  `DELETE /models/custom/{model_id}`, `GET /models/search`,
  `GET /models/card-summary`, `GET /models/gguf-quants`, and the deprecated
  `/models/remote-code-approvals*`. All are in the
  [API guide](../api-guide.md).
- **[Placement and memory](./placement-and-memory.md)** reads
  `compatible_backends`, `backend_preference`, `max_pipeline_split_layer`, the
  size and cache geometry, and the signed engine-support mappings
  (`registry_compatible_backends_for_node`); the master rechecks the card
  before placing.
- **[Model store and downloads](./model-store.md)** fetch exactly what a card
  pins, write the installed sidecars, and verify a signed card ID against the
  store host's own catalog before fetching bytes.
- **[Workers and runners](./workers-and-runners.md)** check code
  authorization and installed identity before loading, and pick the runner
  from the card's tasks.
- **[Engines](./engines.md)** and **[add-on engines](./add-on-engines.md)**
  read runtime fields; engine packages also match the signed engine-support
  list.
- **[Text inference](./text-inference.md)** uses the resolved capability
  profile for reasoning, tools, prompt rendering and parsing.
- **[Media](./media.md)** reads the `image`, `audio` and `video` sections,
  and **[Music and source separation](./music-and-separation.md)** the `music` and `separation` sections.
- **[Dashboard](./dashboard.md)** shows the model list, updates and
  advisories, and adds models.
- **[Model preservation](./preservation.md)** keeps original signed cards with
  archived models.
- **Settings convergence.** A Hugging Face token entered in any node's
  Settings is carried across the encrypted fabric (Settings broadcasts, store
  formation, join-time bootstrap) so the nodes that download can use it. An
  absent or blank incoming token never erases a local one, an `HF_TOKEN`
  exported at launch outranks the converged value, the config file is
  replaced atomically with owner-only permissions, and `GET /config` never
  returns the token.

## Rules it keeps

- **Skulk ships no model cards.** Curated cards live in the model registry
  repository; a card reaches a node with its model, from the signed registry or
  the model's own record. A card in Skulk would be a second, unsigned source of
  truth.
- **Custom cards override; signed cards cannot pretend to be custom.** Signed
  content is always loaded as non-custom, so revocation and replacement apply
  to it.
- **An installed generation stays active until its replacement is fully
  staged.** A newer signed card is an update to offer, not permission to
  reinterpret bytes already on disk.
- **The store's generation is the cluster's installed truth.** Every node uses
  the store's card for an alias the store holds, so nodes cannot disagree
  about a model's card and refuse each other's launches.
- **Catalog integrity is per card.** TUF authenticates the snapshot; a card
  whose envelope and body disagree, that fails validation, or that uses
  vocabulary this build does not know is skipped alone, so one bad entry or a
  new kind of model never takes the catalog away from any node.
- **Everything executable is pinned.** Base artifacts and every separately
  hosted companion carry full revisions, so authorizing a card authorizes
  exact bytes, not whatever a repository serves later.
- **Entering the catalog is the authorization; looking a card up never is.**
  Signed publication or explicit addition authorizes code; reads and launches
  cannot add a model.
- **Cards are compared whole.** Every field except the publication snapshot
  must match, so a copied ID or alias cannot carry altered content into a
  launch or download.
- **A card mutation is acknowledged only after it applied here.** The add
  endpoints wait for their own command's event, so success means the card is
  usable on that node.
- **Model truth stays on the card; platform truth stays in code.** Cards are
  never narrowed to today's runners or to tested hardware.
- **Advisories warn and never block.** The schema itself allows nothing but
  warnings.
- **Installed models outlive the registry.** Installed cards load before any
  network work and never expire; only signed cards not yet installed depend
  on the registry's freshness.

## Limits

- **Signed cards not yet installed disappear after 30 days without the registry.**
  Installed and custom models keep working; the old catalog is used only to
  associate old installs.
- **The catalog is per process and refreshed on read.** It is rebuilt at most
  once a minute for the registry, so a newly published card can take up to a
  minute (plus the store read) to appear.
- **Custom cards are not part of the state snapshot.** A node that joins after
  a custom card's event has left the retained log does not receive that card
  through state sync.
- **Custom-card deletion by an operator is not awaited.** The endpoint returns
  once the command is sent; only the qualification cleanup waits for the
  event.
- **Card ID integrity rests on the signature.** Skulk checks the form of
  `registry_card_id` and the envelope-to-card agreement but does not recompute
  the content-derived ID.
- **GGUF header evidence covers a fixed set of integer fields.** Architectures
  whose layout needs more (Qwen 4 today) declare their geometry on the card.
- **The requirements estimate is text-only and whole-model.** It is not a
  placement decision and does not cover engine-specific workspace for other
  model kinds.
- **Knobs worth knowing:** `SKULK_MODEL_REGISTRY_ENABLED`, `SKULK_MODEL_REGISTRY_URL`,
  `SKULK_MODEL_REGISTRY_REFRESH_SECONDS` (60), `SKULK_MODEL_REGISTRY_TIMEOUT_SECONDS`
  (5), `SKULK_MODEL_REGISTRY_MAX_STALE_DAYS` (30), `SKULK_MODEL_REGISTRY_CACHE_DIR`,
  `SKULK_ENABLE_IMAGE_MODELS`, `SKULK_ENABLE_VIDEO_MODELS` and
  `SKULK_EXACT_CARD_QUALIFICATION_TOKEN`. The card fields are in
  [Model cards](../model-cards.md); the card and capability-profile types are
  in the [architecture reference](../architecture-reference.md#model-card).
