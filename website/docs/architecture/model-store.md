---
id: model-store
title: Model store and downloads
---

<!-- Copyright 2025 Foxlight Foundation -->

A model has to be on disk on every machine that runs it. This part gets it
there. One node, the **store host**, keeps the cluster's canonical copy of each
model: it downloads from Hugging Face once and serves the files to the other
nodes, which copy them into a local **staging** folder before loading. Every
node also has a **download coordinator** that carries out download commands,
reports progress, and decides whether bytes come from the store or straight
from Hugging Face. Each complete copy carries a small record of exactly which
model card and files it holds, so a node can still serve its models when it
cannot reach the internet.

## How it works

### Where model files live

A node can hold model files in four kinds of place:

| Place | Default | What goes there |
|---|---|---|
| **Model cache** | `SKULK_MODELS_DIR`, which is `models/` in the Skulk data folder (`~/.local/share/skulk/models` on Linux, `~/.skulk/models` on macOS and Windows) | Models downloaded straight from Hugging Face |
| **Staging folder** | `~/.skulk/staging`, or `staging/` inside a home moved with `SKULK_HOME` (`default_node_cache_path`) | Copies staged from the model store |
| **Canonical store** | `store_path` on the store host; a fresh node uses `model-store/` in its data folder | The cluster's one authoritative copy of each model |
| **Read-only roots** | `SKULK_MODELS_PATH`, a colon-separated list | Models someone placed there by hand; Skulk never writes them |

`SKULK_HOME` moves the whole data folder and `SKULK_MODELS_DIR` moves the model
cache. Two nodes on one machine share the model cache and staging folder unless
`SKULK_HOME` gives one of them its own home. A model's folder is named from its
ID with `/` replaced by `--` (`mlx-community--Qwen3-30B-A3B-4bit`). At startup
the node adds its staging folder, and on the store host the store root too, to
the model search path, so engines find staged files like any other local model
(`_configure_model_store_runtime` in `main.py`).

### The model store and its host

The store is configured in the `model_store` section of `skulk.yaml`. The node
whose hostname or node ID matches `store_host` is the store host
(`node_matches_store_host`; hostname matching accepts the short name and the
`.local` form). It builds a `ModelStore` over `store_path` and runs a
`ModelStoreServer`, a small aiohttp file server on port 12415. Every node with
the store enabled, the store host included, gets a `ModelStoreClient` pointed
at `store_http_host` (or `store_host`) and wraps its downloader in a
`ModelStoreDownloader`, which tries the store first.

A fresh node needs no setup to have a store. A node that starts without
`skulk.yaml` writes one naming itself as the store host, with the store in its
data folder and `store_http_host` set to loopback
(`write_bootstrap_config_if_absent`). `install.sh` writes the same file for
source installs, so packaged and source installs start alike.
Turning the store on in Settings fills a blank host and path with the same
defaults (`fill_model_store_defaults`). An enabled store with a blank host or
path in a hand-edited file is refused at startup, because it matches no node.
With the store turned off, `POST /store/models/{id}/download` downloads the
model onto the node that answered instead and reports `destination: node`.

When several such nodes form a cluster, each would otherwise keep its own
store, and every node would download every model from Hugging Face. Instead the
cluster converges on one store. After an election, each follower fetches the
elected master's `skulk.yaml`, in which the store host has replaced
`store_http_host` with a routable IPv4 address of its own, and the store host
also broadcasts its file to every node as `SyncConfig`. Applying the new file,
a node rebuilds its store client, stops a store server the new file no longer
names, and hands the new client to the API and the worker's downloader
together (`_apply_authoritative_cluster_config`). The exact rules for these
settings paths are on [Cluster membership](./cluster.md#settings-convergence).
Setting the same explicit `store_host` on every node overrides the choice.

### Getting a model onto a node

When the worker needs a model it sends `StartDownload` on `DOWNLOAD_COMMANDS`
to its own node's download coordinator (see
[Workers and runners](./workers-and-runners.md#downloads-at-the-worker)). The
coordinator (`download/coordinator.py`) first looks for a complete local copy
of exactly this card, in the model cache, staging folder and read-only roots,
with every declared companion present. If it finds one it reports the download
complete without transferring anything; if only the installed card is older
but the files are proven identical, it refreshes the record in place
(`_resolve_or_refresh_complete_artifact`). Otherwise the coordinator starts a
task that calls the downloader's `ensure_shard`.

```mermaid
flowchart TD
  A["ensure_shard"] --> B{"Staging<br/>enabled?"}
  B -- no --> B1["Store host: load the<br/>canonical copy in place<br/>Other node: direct download"]
  B -- yes --> C{"Complete staged copy<br/>of this card?"}
  C -- yes --> Done["Use it"]
  C -- no --> D{"Store has it?<br/><sub>GET /models/{id}/files</sub>"}
  D -- "no answer" --> F["Direct download from<br/>Hugging Face (logged loudly)"]
  D -- yes --> E["Make the store hold this exact<br/>selection, then stage from it"]
  D -- no --> G{"allow_hf_fallback?"}
  G -- yes --> H["Store host downloads<br/>from Hugging Face"] --> E
  G -- no --> X["Fail: not in store"]
  E --> Done
```

The `ModelStoreDownloader` (`store/model_store_client.py`) resolves the base
model in this order:

1. **Already staged.** A staged folder that looks complete, carries the
   requested revision and holds a record for this exact card is used without
   asking the store, so inference keeps working while the store is briefly
   unreachable.
2. **Ask the store.** `is_model_available` asks the store for the model's file
   list at the card's revision. This probe retries only three times, because
   its answer decides between the store and the fallback.
3. **The store has it.** If the card pins a revision, a GGUF file or a draft in
   the same repository, the node first asks the store to make sure it holds that
   exact selection (an idempotent store download), then stages it.
4. **The store does not have it.** With `allow_hf_fallback` on (the default),
   the node asks the store host to download it from Hugging Face, waits, then
   stages from the store. Workers never fetch a missing model from Hugging Face
   themselves while the store answers: the store stays the one source of truth.
5. **The store does not answer.** A failure where the store never answered
   (`StoreUnreachableError`: connection errors, timeouts, a transfer cut off
   mid-body) sends the node to the direct Hugging Face downloader, with the
   card's revision and GGUF pins intact, and a warning naming the cause. This
   is the expected path for a remote member with no route to the home store;
   on a node that should reach the store, the warning is the cue to fix the
   route. An answer that is merely wrong (a bad body, an error status) is a
   store fault and never triggers the fallback.

Staging over HTTP copies each file to `<name>.partial` and resumes it with a
`Range` request after an interruption. On the store host, staging hardlinks the
canonical files into the staging folder instead: registered store files are
never changed and staged files are never written in place, so a model staged on
the same filesystem costs no extra disk. Where a link fails, it copies.

**Companions.** A model can need files from other repositories: split vision
weights, an MTP sidecar, an assistant model, a served draft, image components,
native music sources, or a video card's preprocessor weights.
`companion_download_specs` (`download/download_utils.py`) lists them, each
marked required or best-effort, and `ensure_shard` fetches each one through the
same store-first path after the base model. Vision weights, image components,
native music sources and video companions are required: a failure fails the
whole download. MTP sidecars, assistants and served drafts are best-effort: a
failure logs a warning and the model runs without speculative decoding. An MTP
sidecar is fetched only when the card also declares `mtp_heads`, because the
runner loads it only then.

**Completion comes last.** The installed-card record is written and the
`DownloadCompleted` event sent only after the base and every companion have
finished, so the planner never loads a model whose companion is still arriving.
Progress callbacks that report "complete" are ignored for that reason.

### Download commands and attempts

The coordinator owns one task per model being fetched, tracked in memory
(`download_status`, `active_downloads`), and handles these commands from
`DOWNLOAD_COMMANDS`. Targeted commands are ignored by every node but the
target.

| Command | Sent by | Effect |
|---|---|---|
| `StartDownload` | The worker's planner, for every request of a placement after its first | Start, or re-report what is already known |
| `RetryDownload` | The worker's planner, for the first request of each placement; `POST /download/start` | Like `StartDownload`, but may clear a failure |
| `CancelDownload` | The master: for a download no instance needs any more, and for an approved steward cancel (naming the attempt) | Cancel the task and report pending |
| `DeleteDownload` | `DELETE /download/{node_id}/{model_id}` | Cancel, delete the node's copy, report pending |
| `PurgeStagingCache` | `POST /store/purge-staging`, to every node | Delete staged and downloaded copies (see [Limits](#limits)) |
| `SyncConfig`, `RestartNode` | Store host, Settings, admin | Settings and restart; see [Cluster](./cluster.md) |

**Each attempt has an identity.** Every attempt gets a fresh
`DownloadAttemptId`, carried by both its progress readings and its terminal
event, so a late reading from an old attempt can never overwrite a newer
outcome. Progress is split by how much it matters
(`DownloadCoordinator._emit_status`):

- **In progress** (`DownloadOngoing`) goes on the telemetry plane only, thinned
  to about every 5% of progress, at most once a second, and at least every 30
  seconds. Losing a reading costs nothing, because only the latest one matters.
- **Pending, completed and failed** are decisions, so they go into the event log
  as `NodeDownloadProgress` (pending also goes on telemetry). `State.downloads`
  keeps only these; readers overlay live progress on top
  (`TelemetryView.effective_downloads`, see
  [State and events](./state-and-events.md)).

**A failure stays failed for the placement that met it.** A plain
`StartDownload` for a model whose last attempt failed just reports the failure
again, so a planner that keeps asking cannot start a download loop. Only
`RetryDownload` consumes the failure, and only for the same artifact. Two
things send it. A worker sends it for the first download request of each
placement (`download_start_command` in `worker/main.py`), so launching the
model again tries the download again once the cause is gone (disk freed, token
added, network back); every later request of the same placement is a plain
`StartDownload`. And `POST /download/start` first checks that the card in the
request is exactly the catalog's card, then sends `RetryDownload`. The retry
clears the old attempt's progress throttle and runs through the normal path:
local check, then capacity check. Active and completed downloads stay
idempotent under a retry.

**Handoffs are ordered.** A cancelled or failing task can still be cleaning up
when the next command arrives. The coordinator then holds the new start
(`_pending_download_starts`) and launches it from the old task's cleanup, so
two tasks never own one model. Deleting or purging a model is different: it
cancels the active download and starts removing files without waiting for that
task to finish.
A retry that arrives while a failure is still being published suppresses the
old task's remaining readings and waits for the same handoff. One admission
lock (`_download_admission_lock`) orders that whole handoff with every start,
cancel, delete and purge, so a second request cannot create a competing owner.
A cancel without an attempt ID also withdraws a queued start; a cancel naming
an old attempt is ignored and cannot withdraw a newer retry.

Once a minute the coordinator also scans the model search path and reports any
model it finds complete there that it has no status for, so a model copied in
by hand becomes available without a download.

### Store-side downloads

A store download (`ModelStore.request_download`, behind
`POST /models/{id}/download` on the store server) fetches exactly what the card
selects: the files of a signed artifact bundle, one GGUF quant's shard group
plus `config.json` and any projector, an image or native music card's declared
files, or a video companion's files. The request carries the immutable card ID,
and the store host checks it against its own verified catalog before
downloading; a request without one selects the current card for that alias. A
second request for the same model joins the running download, or is refused if
it asks for a different selection.

The store folder for a download is named from the alias plus its identity:
`--revision-<commit>` for a pinned revision, `--source-<digest>` when the bytes
come from a repository other than the alias, and `--bundle-<id>` for a signed
bundle. Different quants in one repository and revision therefore never
collide, and pinned bytes never sit in the folder used for mutable `main`.

Canonical transfers run one at a time under one transfer lock, which is also
the lock for imports, deletion and preservation. Under it, the store:

1. **Reuses shared files.** Signed bundles at the same repository and revision
   often share files. Before counting free space, the store hardlinks each
   member whose path, size and signed SHA-256 match a file it already holds,
   after hashing that file (`_reuse_verified_bundle_files`). A link that fails
   gets no space credit and the file is downloaded normally. Each bundle keeps
   its own installed record, and deleting one alias removes only its own links.
2. **Checks capacity.** It counts the bytes still to arrive (crediting partial
   files and hardlinked members) and refuses before writing if the store volume
   would keep less than 10 GiB free (`ModelStoreCapacityError`). The canonical
   store is never evicted to make room.
3. **Downloads** each file, checking exact sizes and object identities where the
   card declares them, and refuses to register an incomplete result (a vision
   GGUF without its projector, a requested draft that did not arrive).
4. **Publishes.** It writes the installed-card record and the revision marker,
   registers the entry in `registry.json`, clears any deletion tombstone for the
   alias, and only then deletes the previous generation's folder.

`DELETE /store/models/{id}/download` cancels a store transfer and keeps its
partial files for a later resume. A node waiting on the store polls every five
seconds and gives up only after two hours without progress; time spent queued
behind another transfer does not count, and twelve unanswered polls in a row
count as the store being unreachable.

### Pinned revisions and generations

A card can pin its artifact to a Hugging Face commit with `source_revision`.
The repository and the pin are the artifact's identity, not download hints:
metadata probes and byte downloads read exactly that commit, the store registry
records both, and every staged copy carries a `.skulk-source-revision` marker. A
staged or canonical folder with a different source identity is the wrong
artifact and is replaced, never reused, and the replacement lands only after
the new artifact has fully arrived, so a failed fetch never destroys the old
copy. On a worker, a replacement generation is staged under
`.skulk/replacement-generations/` and swapped into place when complete.

### Installed-card records

Every complete canonical and staged copy carries a sidecar,
`.skulk/installed-card.json` (`InstalledCardRecord`, `store/installed_cards.py`).
It holds the full model card, the artifact's role (base, or one of the
companion roles with its owning model and card), the repository, revision, file
and bundle it came from, a list of every file with its size and SHA-256, and a
**verification** state: `registry_verified` when the bytes are proven to be the
signed card's pinned artifact, `local_legacy`, `custom`, or `unresolved`. Its
installed identity is the signed card ID when verified, and otherwise a digest
of the card and file manifest. For a read-only root, where the sidecar cannot be
written, the same record is kept under `installed_card_records/` in the Skulk
data folder, keyed by path and manifest (`write_installed_card_with_fallback`).

The sidecars are the durable truth; the store's `registry.json` is an index the
store rebuilds from them when it is lost or damaged
(`_rebuild_registry_from_sidecars`). Because a node reads its installed cards
before it contacts the signed registry, a node with no network keeps serving
every complete model it holds, indefinitely. A model downloaded before these
records existed gets one only when it is already complete and a known card
matches it (`associate_installed_artifacts`, run by every node on each inventory
pass). Every path that removes a copy (eviction, purge, delete, replacement)
also drops its record from the node's live catalog.

With a store, **the store's generation is the cluster's installed truth.** Each
node reads the store registry on every inventory pass and whenever its API
lists models, and makes the card of the generation the store holds the active
card for that alias (`record_store_installed_cards`), whether the node has its
own copy of another generation or no copy at all. Without this, nodes would
disagree about a model's card and the master would refuse their placements. A
newer signed card the store has not taken yet stays an available update; a
custom card keeps its precedence; a store that cannot be read leaves the last
answer in place. Because a node can read the store up to a minute late, a launch
just after an update can still name the old card, so the store refuses a base
request naming another signed card while it holds the current one
(`_refuse_a_card_the_store_has_moved_past`, HTTP 409), and the launch succeeds
once the node has read the store again. How cards themselves are chosen is on
[Model catalog](./model-catalog.md).

### Staging, eviction and the 10 GiB reserve

Staged copies are a cache, and two mechanisms keep it from filling the disk
(`store/staging_eviction.py`, driven by the worker).

**The recent-use budget.** With `cleanup_on_deactivate` on (the default), a
staged model becomes an eviction candidate when nothing on the node needs it:
no live runner uses it, no instance placed on the node will load it, no
download is writing it, and it is no companion of any of those. An RPC donor
needs nothing, because a donor never reads the model. Candidates are kept
newest first, by the `.last_used` marker, up to `staging_keep_recent_gb`
(40 GiB by default), and the rest are deleted. The pass runs when an instance
is torn down and at node startup. At startup no runner exists and the node ID is
new, so the worker instead keeps any copy used in the last 30 minutes whatever
its size (`STARTUP_RECENT_USE_GRACE_SECONDS`); a running worker refreshes the
marker of every model in use once a minute so a restart or an election does not
re-copy the models it was serving.

**The capacity check.** Before every store-backed staging transfer, the worker
counts only the bytes the transfer will add (partial files are credited,
same-filesystem hardlinks add nothing) and evicts the least recently used idle
copies until that plus 10 GiB of headroom fits (`prepare_staging_transfer`).
Capacity checks and transfers are serialized, so two launches cannot spend the
same free bytes. This check overrides the recent-use budget and runs even with
`cleanup_on_deactivate` off. If it cannot make room after evicting every idle
copy, the download fails before writing anything. The direct Hugging Face
downloader refuses on the same 10 GiB reserve against the model cache's
filesystem, but evicts nothing.

On the store host, eviction never touches the canonical store: the worker
skips eviction entirely if the staging folder is the store folder. Other nodes
have no local store root to compare against, so a node whose staging folder is
a writable mount of the store can evict canonical copies. After evicting a model it had
reported as downloaded, the worker sends a pending download event for it so the
planner re-stages it instead of loading deleted files.

**Store deletion reaches every node.** `DELETE /store/models/{id}` removes the
canonical copy and then sends `EvictStagedModel` to the master, which records
`StagedModelEvicted`; every worker then deletes its staged copy, and applying
the event drops the model's download records from `State`.

### Reconciling node caches into the store

A node that fell back to Hugging Face, or staged a model the store has since
lost, holds a copy the store does not. The store host's API runs a reconciler
(`_run_store_reconciliation` in `api/main.py`) ten seconds after startup and
then every `reconciliation.interval_seconds` (300 by default). During that
first delay it already reports `scanning`, so clients keep polling.

1. **Inventory.** It reads `GET /store/storage` from every reachable peer API
   and from itself. Each node reports the complete copies in its staging
   folder, model cache and read-only roots, with installed identity and
   manifest digest.
2. **Adopt sidecars first.** It asks the store to adopt complete sidecars
   beside existing canonical entries under the transfer lock, so a store never
   imports its own model back into itself after an upgrade.
3. **Select.** It groups copies by installed identity and manifest digest,
   skips any alias with a deletion tombstone, and keeps the generations whose
   card is current. Inventory-only mode stops here.
4. **Import.** For each missing generation it asks a holder (itself first, then
   registry-verified copies) for an export grant at
   `POST /store/internal/exports`. The grant is a random token valid for 15
   minutes, bound to one manifest, the store node's addresses and the manifest's
   total bytes. It then asks its own store server to import over loopback
   (`POST /imports`).
5. **Verify and publish.** The store pulls each file through the holder's
   range-capable export into `.imports/<identity>.partial`, resuming partial
   files, hashes every file and the manifest, and only then renames the folder
   into place, registers it and removes any previous generation. The holder's
   copy is never touched. A peer that claims `registry_verified` is checked
   against the store host's own verified card for the same ID and artifact
   identity, and an import can never replace a verified canonical copy with a
   weaker one.

`/imports` changes the canonical store, so it accepts only a direct loopback
socket and refuses proxy-forwarding and browser headers. The import dials only
loopback or trusted-fabric addresses (private, link-local or CGNAT), pins the
resolved address, and follows no redirects.

**Deletion tombstones.** A node can miss the eviction broadcast and keep
advertising its copy. So before deleting, the store records the alias in
`.skulk/reconciliation-tombstones.json` in the store root, under the same lock.
Reconciliation and imports then refuse that alias and its owned companions,
while the stale copy stays visible to operators. Only a successful explicit
download clears the tombstone. A tombstone file that cannot be read stops
imports altogether, because losing deletion intent is worse than pausing.

### What the cluster can see: inventory telemetry and `GET /store/registry`

Every node, with or without an API, publishes a `NodeArtifactInventory`
reading on the telemetry plane at startup, two seconds after any change to its
files, and every 60 seconds (`_artifact_inventory_loop` in `main.py`). With a
store enabled it lists up to 2,048 node-cache copies (otherwise none) with model
ID, installed identity, size, last use,
whether a runner uses it and whether every manifest file is present; the store
host's canonical copies are left out and the reading instead says the node is
the store host. Card bodies and file lists never ride telemetry. Read-only
detached records are hashed once per unchanged set of file stats, so the
periodic scan does not keep rehashing model weights.

`GET /store/registry` joins three things: the store's own index with each
entry's installed record, where copies live across the fleet (from those
telemetry readings, plus a `store_local` location for the store host), and
whether a newer signed card exists. It reports fleet coverage as `syncing`,
`current`, `degraded` (a reading is older than two minutes or truncated) or
`unavailable`. Signed registry advisories are attached as warnings only; they
never block a download, a placement or a running model. This view is lossy and
for operators: reconciliation always reads `/store/storage` directly before it
transfers anything.

### Without internet access

Skulk has no offline mode. A node that cannot reach the internet behaves like
any other: downloads from Hugging Face and registry refreshes fail, and every
model already complete on disk keeps working, with its installed card. The
retired `--offline` flag and `SKULK_OFFLINE` variable are still accepted so
old launch configurations start, but they change nothing and log a warning. A
cluster-wide setting that keeps the cluster off the internet, enforced on every
path, is planned.

`download.allow_hf_fallback` only decides whether a node may go to Hugging Face
itself when the store does not have a model or cannot be reached. It does not
cover every outbound path: a vLLM card with a separate speculator model
(`runtime.vllm_spec_draft_repo`) hands vLLM the speculator's repository name,
so vLLM can fetch it from Hugging Face when the engine starts.

### The event log on disk

The master writes every indexed event to `event_log/master/events.bin` in the
Skulk data folder, with snapshots beside it, and each API keeps a diagnostic
copy under `event_log/api/`. A leftover file from an earlier session is
compressed into a zstd archive at startup; at most five archives, 1 GiB in all,
are kept. The log can never be what fills a disk: below 2 GiB free (checked
every 1,024 appends), or on any write failure, it stops writing and only counts,
so event indices stay coherent. How the log, snapshots and compaction work is on
[State and events](./state-and-events.md#the-event-log-snapshots-and-compaction).

## Where the code is

| Module | What it does |
|---|---|
| `store/config.py` | The `skulk.yaml` schema (`ModelStoreConfig`, staging, download and reconciliation policy), store-host matching, the bootstrap store, default staging folder, atomic config writes |
| `store/model_store.py` | `ModelStore`: the canonical registry, store-side downloads, file selection, bundle reuse, capacity admission, peer imports, deletion and tombstones |
| `store/model_store_server.py` | `ModelStoreServer`: the store's HTTP file server and its download, cancel, delete and import routes |
| `store/model_store_client.py` | `ModelStoreClient` (talks to the store, stages files) and `ModelStoreDownloader` (store-first resolution, companions, direct fallback) |
| `store/installed_cards.py` | `InstalledCardRecord` sidecars: building, writing, reading, verifying, legacy association, detached records |
| `store/staging_eviction.py` | The recent-use budget, capacity eviction, `.last_used` markers, the 10 GiB reserve constant |
| `store/artifact_inventory.py` | Finding complete copies across every local root, for telemetry and `/store/storage` |
| `store/peer_exports.py` | `ArtifactExportManager`: short-lived, target-bound export grants for reconciliation |
| `store/model_optimizer.py` | Optional OptiQ mixed-precision conversion of a stored MLX model |
| `download/coordinator.py` | `DownloadCoordinator`: commands, attempts, progress routing, retries, cancel, delete, purge, `SyncConfig` |
| `download/impl_shard_downloader.py` | The direct Hugging Face downloader, its capacity check, and the wrapper that joins concurrent requests |
| `download/download_utils.py` | File transfer with resume and identity checks, file lists, revision markers, `companion_download_specs`, locating models on disk |
| `download/huggingface_utils.py` | Hugging Face endpoint, token resolution and file filtering |
| `worker/main.py` | Staging eviction triggers, the capacity callback, eviction after a store delete, stale download resets |
| `api/main.py` | The `/store/*` and `/download/*` endpoints, the reconciler, export routes, the fleet cache projection |
| `main.py` | Store wiring at startup and after elections, the store-host broadcast, the inventory publisher and store registry reads |
| `utils/disk_event_log.py` | The on-disk event log |

## What it stores

| What | Where | Owner |
|---|---|---|
| Canonical model copies | `<store_path>/<folder>/` on the store host | `ModelStore` |
| Store index | `<store_path>/registry.json` (rebuildable from sidecars) | `ModelStore` |
| Deletion tombstones | `<store_path>/.skulk/reconciliation-tombstones.json` | `ModelStore` |
| Imports in progress | `<store_path>/.imports/<identity>.partial/` | `ModelStore` |
| Store download status | `ModelStore._active_downloads`, in memory; failed entries stay listed until a retry or restart | `ModelStore` |
| Staged copies | Staging folder, one `<org>--<name>/` per alias, with `.last_used` and `.skulk-source-revision` markers | `ModelStoreDownloader`, worker eviction |
| Direct downloads | Model cache | Direct downloader |
| Installed-card records | `.skulk/installed-card.json` beside each copy, or `installed_card_records/` in the data folder for read-only roots | Whoever completed the copy |
| Live installed catalog and the store's held cards | In memory per process (`register_installed_card_record`, `record_store_installed_cards`) | Model catalog |
| Download status and attempt IDs per model | `DownloadCoordinator.download_status`, in memory | Coordinator |
| Download outcomes | `State.downloads`: pending, completed, failed | Master, from `NodeDownloadProgress` |
| Live download progress | Telemetry view, overlaid on `State.downloads` | Coordinator |
| Fleet copy locations | `NodeArtifactInventory` readings in the telemetry view | Each node's inventory publisher |
| Reconciliation status | `API._reconciliation_status`, in memory on the store host | Store host API |
| Export grants | `ArtifactExportManager`, in memory, 15 minutes | Each API |
| Store settings | `model_store` in `skulk.yaml` | Every node, converged |
| Event log and snapshots | `event_log/` in the data folder | Master, each API |

## How it connects

| Kind | Name | Direction and purpose |
|---|---|---|
| Topic | `DOWNLOAD_COMMANDS` | In: `StartDownload`, `RetryDownload`, `CancelDownload`, `DeleteDownload`, `PurgeStagingCache`, `SyncConfig`, `RestartNode` |
| Topic | `LOCAL_EVENTS` | Out: `NodeDownloadProgress` (pending, completed, failed) |
| Topic | `TELEMETRY` | Out: `DownloadOngoing`, `DownloadPending`, `NodeArtifactInventory` |
| Command | `EvictStagedModel` | API to master after a store delete; becomes the `StagedModelEvicted` event every worker acts on |
| Store port 12415 | `GET /health`, `/registry`, `/models`, `/models/{id}/files`, `/models/{id}/{path}`, `/downloads`, `/models/{id}/download/status` | Reads and range-capable file serving |
| Store port 12415 | `POST` and `DELETE /models/{id}/download`, `DELETE /models/{id}`, `POST /imports` (loopback only) | Store mutations; refuse browser and proxy headers |
| Endpoint | `GET /store/health`, `/store/registry`, `/store/downloads`, `/store/models/{id}/download/status` | The store as the dashboard sees it |
| Endpoint | `POST` and `DELETE /store/models/{id}/download`, `DELETE /store/models/{id}`, `POST /store/purge-staging` | Store downloads, cancellation, deletion, purge |
| Endpoint | `GET /store/storage` | This node's copies, event-log size and disk space; reconciliation reads it |
| Endpoint | `GET /store/reconciliation`, `POST /store/reconciliation/rescan` (loopback only) | Reconciliation status and an immediate pass |
| Endpoint | `POST /store/internal/exports`, `GET /store/internal/exports/{token}/{path}` | Export grants and range reads for reconciliation |
| Endpoint | `POST /store/models/{id}/optimize` and its `/status` | OptiQ conversion of a stored model |
| Endpoint | `POST /download/start`, `DELETE /download/{node_id}/{model_id}` | Explicit retry; delete a node's copy |

Every endpoint is described in the [API guide](../api-guide.md) and listed in
the [reference](../architecture-reference.md#api-endpoints).

Related parts:

- [Workers and runners](./workers-and-runners.md): when the worker asks for a
  download, and the checks at load.
- [State and events](./state-and-events.md): how download outcomes and live
  progress are split, and the event log.
- [Cluster membership](./cluster.md): how `skulk.yaml`, and with it the store
  address, converges.
- [Model catalog](./model-catalog.md): cards, the signed registry, and how
  installed and store-held cards enter the catalog.
- [Model preservation](./preservation.md): private archives, recovery kits and
  mirrors, built on the store host and sharing its transfer lock.
- [Networking](./networking.md): the trusted fabric the store and exports run
  on.

## Rules it keeps

- **The store is the source of truth while it answers.** A worker that can
  reach the store never downloads a missing model from Hugging Face itself; it
  asks the store host to. One download per model serves the whole cluster.
- **An unreachable store does not starve a node.** Only a store that never
  answered sends a node to Hugging Face directly, with the same pins, and
  loudly. A store that answered badly is a fault to fix, not a route problem.
- **A download is complete only when everything is installed.** The completed
  event follows the base, every companion and the installed record, so nothing
  loads a half-arrived model.
- **A pinned artifact is its identity.** Bytes from another revision, source or
  bundle are never reused for it, and a replacement lands only after it has
  fully arrived.
- **A failure is retried once per placement.** The planner cannot loop on a
  failing download: only `RetryDownload` for the same artifact clears it, and a
  placement sends it once, with its first request.
- **One owner per model download.** Starts, cancels, deletes and purges pass
  one admission lock, and a new start waits for the old task's cleanup.
- **The canonical store is never cleared or evicted.** Store downloads fail
  rather than free space. Staging purges and staging eviction both keep any
  folder that is the store, lies inside it, or holds its `registry.json`
  index (`holds_model_store`), so a node whose staging folder is a store
  mount, or the store host itself, never deletes canonical copies. A purge
  logs what it kept; an eviction that cannot make room fails the download
  before it writes.
- **Every transfer leaves 10 GiB free.** Store downloads, staging, imports and
  direct downloads all refuse before writing if the volume would drop below
  that reserve.
- **Disk safety beats warm caches.** The capacity check evicts idle staged
  copies past the recent-use budget, but never a copy anything on the node
  needs.
- **The store's held generation is the cluster's card.** Every node places an
  alias with the card the store holds, and the store refuses to be moved back
  to an older signed card by a node that read it late.
- **Deletion intent survives.** A tombstone is written before the bytes go and
  blocks reconciliation from bringing the model back until someone downloads it
  again on purpose.
- **Imported bytes are verified before they are visible.** Every file and the
  manifest are hashed in a private folder before one rename publishes them.
- **Inventory is an observation.** Copy locations ride telemetry and never
  enter `State`; reconciliation and exports re-read and re-verify on disk.

## Limits

- **The store server has no authentication.** It is meant for the trusted LAN
  or fabric. Its mutating routes refuse browser and proxy headers, and imports
  require loopback, but anything that can reach port 12415 can read models and
  ask for downloads.
- **Canonical downloads are serialized.** The store runs one transfer at a time;
  others wait as `pending`, which does not count against a waiting node's
  two-hour stall budget.
- **One staged generation per alias.** A staging folder holds one copy per
  model ID; switching generations replaces it.
- **Some nodes bypass the store.** A node with staging disabled that is not the
  store host downloads straight from Hugging Face.
- **With `allow_hf_fallback` off,** a model missing from the store, or an
  unreachable store, is a failure. That is the air-gapped setting.
- **vLLM speculators are fetched by vLLM.** A card naming a separate speculator
  (`runtime.vllm_spec_draft_repo`) can make vLLM download it from Hugging Face
  at engine start, even with `allow_hf_fallback` off.
- **Reconciliation needs APIs.** It runs in the store host's API and reads
  peers through their APIs, so a store host started with `--no-api` never
  reconciles, and a node without an API is never inventoried or imported from.
- **Purge clears more than staging.** `POST /store/purge-staging` clears the
  staging folder's model folders and the node's own models folder and
  file-list cache on every node, keeping only what belongs to a model store.
- **Resetting a record in `State` does not clear the coordinator's memory of a
  failure.** A pending event written by the worker, for example after an
  eviction, or by the master after it tore a placement down, changes the
  cluster's view but not the coordinator's own status; only `RetryDownload`
  clears a remembered failure, which the next placement of the model sends.
- **A failed record still in `State` costs the next launch one attempt.** When
  a download failed with no placement left for the master to tear down (an
  explicit `POST /download/start`, or a placement deleted within seconds of
  the failure), the record stays. The next launch is torn down by it once,
  which resets the record; the launch after that downloads.
- **Store download status is in memory.** Failed store downloads stay listed
  until a retry replaces them or the store host restarts.
- **Inventory telemetry is bounded.** A node reports at most 2,048 copies; more
  marks the reading truncated and the coverage `degraded`.
- **Knobs worth knowing:** `model_store.store_host`, `store_http_host`,
  `store_path`, `store_port`; `download.allow_hf_fallback`;
  `staging.enabled`, `node_cache_path`, `cleanup_on_deactivate`,
  `staging_keep_recent_gb`, and per-node `node_overrides`;
  `reconciliation.enabled`, `inventory_only`, `interval_seconds`;
  `SKULK_HOME`, `SKULK_MODELS_DIR`, `SKULK_MODELS_PATH`, `--no-downloads`. Setup steps are in the
  [Model Store guide](../model-store.md); the full list is in the
  [reference](../architecture-reference.md#configuration-knobs).
