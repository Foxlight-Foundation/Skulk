---
id: preservation
title: Model preservation
---

<!-- Copyright 2025 Foxlight Foundation -->

Model preservation keeps a model you already have safe and portable, beyond
the life of one machine or one upstream repository. It makes signed private
copies of installed models, checks them later, packs them into recovery kits
that can rebuild a model on a new node, publishes and receives public copies,
and shares those public copies over HTTP, BitTorrent and IPFS. All of it runs
on the node that holds the [model store](./model-store.md), as long-running jobs
that survive a closed browser and never replay themselves after a restart. The
step-by-step operator guide is [Preserve and recover models](../model-preservation.md);
this page explains how the machinery works.

A few terms used throughout:

- **Copy**: one signed, content-addressed snapshot of a model and its
  companions (vision weights, projectors, drafters and so on) in an archive.
  A **private** copy is a backup; a **public** copy is one prepared for
  redistribution under its members' licences.
- **Manifest**: the signed document that names every file of a copy by size
  and SHA-256. Its digest is the copy's identity.
- **PMF**: the Portable Model Format, the archive format new private copies
  are written in (draft version 0.1). Older copies use the original
  `preservation-v1` format; both stay readable.
- **Kit** (`.foxkit`): one file holding a complete copy, for carrying to
  another machine.
- **Handoff** (`.foxhandoff`): one small file holding a signed reference to a
  public copy plus hints for where to fetch it.
- **Library**: the page of the separately installed Model Preservation
  capability, which drives the routes described here. Core does not need it;
  any operator client can use the same API.

## How it works

### One owner, on the Library's computer

```mermaid
flowchart TB
  subgraph Holder["The Library's computer"]
    Library["LibraryHost<br/><sub>drives, claim, lifetime</sub>"]
    Host["PreservationHost<br/><sub>journal, byte queue,<br/>two serving slots</sub>"]
    Peers["PeerHost<br/><sub>IPFS runtime and setup</sub>"]
    Mirror["MirrorHost<br/><sub>persistent public mirror</sub>"]
    Discovery["DiscoveryHost<br/><sub>followed sources</sub>"]
    Library --> Host
    Host --> Peers
    Host --> Mirror
    Host --> Discovery
  end
  subgraph StoreHost["The Model Store's computer, often another one"]
    Store["ModelStore<br/><sub>the one writer</sub>"]
  end
  Host --> Worker["Known worker processes<br/><sub>_preservation-worker</sub>"]
  Mirror --> Worker
  Discovery --> Worker
  Peers --> Worker
  Host <-- "save and restore" --> Store
  Other["Any other node's API"] -- "/preservation, forwarded" --> Holder
```

The operator chooses which computer holds the Library and which drive it uses.
`LibraryHost` (`store/library_host.py`) exists on every node with an API, so any
of them can list its drives and become the holder, but it opens a
`PreservationHost` rooted at `SKULK_DATA_HOME/preservation` only on the current
holder.

**The holder owns the choice.** It keeps a `LibraryRecord` (library ID, stable
installation ID, name and revision) in `SKULK_DATA_HOME/library-host.json` and
announces it as `NodeLibrary` on the telemetry plane. Every node remembers the
newest record it has seen, so a Library whose computer is off reads as
unreachable, never as unset. A new choice takes the next revision and wins. Two
different Libraries at the same revision are a conflict that the operator
settles; no node guesses. The choice is deliberately not part of the shared
cluster settings, where a node returning with old settings could move it. Changing
the Model Store never moves the Library, and the reverse.

**Updating keeps an existing Library.** Earlier versions kept it on the Model
Store's computer without recording that. On first start only that computer
claims it, and only if it was used.

**Browsing needs no Library.** Until one exists, `store/library_browse.py`
answers Find on the node being used and keeps source choices and public search
caches in `SKULK_DATA_HOME/library-browse`. It cannot save. Create copies those
files to the chosen computer, and every node deletes its own folder once the
cluster has a Library. Keys, jobs and accounts are never copied.

**Model Store on the same computer.** There is never a second store writer: when
preservation must read installed model bytes without them changing underneath
it, it takes the store's own transfer lock through
`ModelStore.preservation_lease()`, the same lock that orders downloads, imports
and eviction.

**Model Store on another computer** (`store/library_store.py`,
`api/library_store.py`). The holder reads the store's index and installed records
from `GET /store/internal/library-store` and plans against that.

- *Save:* the exact files are staged to `.incoming/<job>` on the Library's own
  drive through the ordinary store client, checked against the reviewed record,
  and moved into the copy. This needs room for the model twice while it runs.
  A restored model's original signed evidence comes along
  (`GET /store/internal/library-evidence`), so saving it again keeps its proof.
- *Restore:* the holder prepares and verifies the recovered home, then asks the
  store's computer to fetch it (`POST /store/internal/library-restores`). That
  computer verifies the files again and publishes them itself under its own
  lease. Losing either computer before publication ends the restore and removes
  its files; once publication starts it finishes. What a crash left is removed
  before the store's computer next reports its free space.

The host owns three sub-owners that share its journal and storage pool:
`PeerHost` (the optional IPFS runtime), `MirrorHost` (the persistent public
mirror) and `DiscoveryHost` (followed model sources). Every one of them does
its real work in a child process started from one known entry point (see
[The worker](#the-worker)).

On any other node, the ASGI middleware in `api/preservation_forwarding.py` sends
every `/preservation` request to the holder's API, so the Library page works
from whichever node you opened it on. It checks the caller against the local
operator boundary first, then sends a direct, Origin-less request over the
fabric to an address the holder's own boundary admits (a private LAN or CGNAT
address). No cookie, credential or browser Origin is passed on. The forwarded
request carries `x-skulk-preservation-hop`, and a request that has it is always
handled locally, so two nodes cannot bounce it between them. Bodies are capped at
one kit chunk plus 64 KiB; responses, including multi-gigabyte kit downloads,
stream through with range headers intact.

### Plans and jobs

Every effect follows the same two steps, which keeps a browser that loses its
connection from doing anything twice.

1. **Plan.** `POST /preservation/plans` names exact opaque handles: a model,
   a copy, an enrolled location, an upload. The host checks them without
   writing any bytes and returns a plan that binds the exact installed
   generation (or copy manifest) and the storage location. A plan lists what
   the operator must explicitly accept: the copy's capture keys, repository
   code permission, restoring models that were deliberately deleted, public
   participation, and member licence terms. Plans expire after ten minutes.
2. **Start.** `POST /preservation/jobs` names the plan plus an `owner_id` and
   `operation_id`. `PreservationJournal.reserve` turns that pair into a
   permanent job identity in one SQLite transaction. Sending the same request
   again returns the same job; sending a different request under the same pair
   is refused (`request_changed`). The job then runs on the host, whatever
   happens to the client.

Job kinds are `preserve`, `check`, `kit_export`, `recover`, `publish`,
`receive`, `mirror_import`, `http_share`, `torrent_share` and `peer_share`.
Byte jobs run one at a time through the host's single queue; the three sharing
kinds run in a separate pool of two serving slots, so a long-running share
never blocks a backup. Job states are `queued`, `running`, `cancelling`,
`succeeded`, `failed`, `cancelled` and `interrupted`.

```mermaid
sequenceDiagram
  participant C as Operator client
  participant H as PreservationHost
  participant J as Journal
  participant W as Byte worker
  C->>H: POST /preservation/plans
  H-->>C: plan (expires in 10 min)
  C->>H: POST /preservation/jobs (owner_id, operation_id)
  H->>J: reserve (idempotent)
  H->>H: open and pin archive directory
  H->>W: start, passing the directory descriptor
  W-->>H: progress ...
  W-->>H: expected manifest id
  H->>J: record expected_manifest_id
  H->>W: publish:<id>
  W-->>H: result
  H->>J: record copy, job succeeded
```

### The worker

`preservation_worker_command` starts one known program: `python -m
skulk.store.preservation_worker` from source, or `skulk _preservation-worker`
in a frozen build. It takes one private request file (at most 8 MiB), and
`preservation_worker.main` dispatches it to one of five request families: the
byte worker itself, the discovery worker, the peer worker, the peer software
installer and the mirror worker. No caller ever chooses an executable, module
or path.

For a byte job the host opens the archive directory, checks its device and
inode against what was enrolled, and passes the open descriptor to the child.
The worker checks the identity again and makes that descriptor its working
directory, so a mount that is swapped or replaced cannot redirect the writes.
Snapshot staging lives in a private work directory outside the archive.
Before writing, the capture checks free space on both the snapshot and archive
filesystems, and adds the two needs together when they are the same device.

The worker talks to the host over pipes. It emits bounded JSON observations on
standard output (each line at most 16 KiB): progress, sharing status, an error
code, the expected outcome and the final result. Before it publishes anything
it sends the manifest identity it is about to create and waits; the host
records that `expected_manifest_id` durably and only then writes
`publish:<id>` back. Standard input also carries `cancel`. When standard input
closes, meaning the host has gone, the worker exits at once (`os._exit(75)`),
so nothing keeps copying, serving or publishing without its owner.

Each attempt has a deadline: 24 hours, or the receive plan's own deadline for
a `receive`. Cancellation persists `cancelling` in the journal first, asks the
worker to stop, then escalates to terminate and kill. Only a stopped process
confirms the job as cancelled.

### Where copies are stored

`PreservationIO` (`store/preservation_io.py`) runs every filesystem operation
off the event loop, because archives often sit on network or removable
mounts that can stall. It has two effect slots, used for writes and cleanup,
and a separate pool of up to seventeen probe threads for availability checks.
A probe for a location is reused while it is still running and answers
"unavailable" after 250 ms rather than queueing behind a stalled mount. A
caller that is cancelled still waits for its operation to finish, and directory
handles stay leased until they are actually closed, so the journal's owner lock
is never released while filesystem work is still running.

Storage comes in three kinds, all enrolled explicitly:

- **This device.** `setup_device` creates `device-archive/` and a protected
  capture key at `custody/capture.pem`. It never overwrites a key it did not
  record.
- **A chosen folder.** Folder setup (`store/preservation_folders.py`) is the
  only control that accepts a host path. A review looks at one existing
  private folder, or one new leaf under a parent that is already mounted, and
  refuses the preservation root, the model store and the custom-card folder.
  The review is valid for ten minutes and is bound to the device and inode of
  the parent and the folder. Confirmation never creates parent directories and
  has no fallback. The folder receives only `archive-trust.json`, the public
  verification keys; the signing key stays in Core's custody. Byte work
  refuses a folder whose trust snapshot is missing or wrong
  (`storage_setup_incomplete`) until setup is repeated on the same folder. Up
  to 16 private locations can be enrolled. One is the default for new copies;
  existing copies, plans and jobs keep the location they were made with.
- **Public publishing.** `setup_publisher` creates a separate identity,
  `custody/publisher.pem`, and the `public-copies/` parent that every public
  copy lands under. It is never the private capture key.

### Private Preserve and Check

`preserve` snapshots an exact installed model. The plan records the
installed generation (`preservation_generation` in
`store/preservation_export.py`), and both host and worker refuse if it has
changed. `preservation_export.py` resolves the base model and every companion
its card declares from the installed records, and the job holds the store's
preservation lease for its whole run so no download, import or eviction can
change those bytes. The worker copies and verifies every file into the
archive, signs the copy, and then verifies the published copy again with a
fresh pass. The result is a private copy in the journal.

`check` re-verifies every object of an existing copy against its signed
manifest. A successful check also closes an uncertain earlier job: if a job
was `interrupted` after recording its expected manifest, a later check that
proves the same copy, location and manifest exist marks it reconciled
(`confirm_outcome`) without repeating the capture. Once 256 jobs are waiting
in `interrupted`, every new job except a Check is refused
(`uncertain_history_needs_reconciliation`), so checking is always the way out.

### PMF and signing

New private copies are written as PMF 0.1 (`store/preservation_pmf.py`). The
PMF manifest carries, as a signed document, the exact original preservation
capture with its original model cards. Both the outer PMF signature and the
inner capture signature must verify against the location's enrolled keys.
Reading a copy (`read_capture`) authenticates the metadata and projects the
original capture without hashing weights; restoring always uses those
independently verified source cards for runtime admission, never anything the
PMF layer adds. A PMF without the lossless preservation profile signed by the
enrolled keys is refused as `unsupported_pmf_profile`, which is what keeps a
converter's key from standing in for the original owner's.

Public copies stay in the `preservation-v1` format. Publishing a private PMF
copy converts it back to its original selection in private staging first, then
applies publication. Copies, kits and readers of either format remain valid;
the standalone tools in the pinned `foxlight-model-preservation` package can
inspect, verify and restore PMF kits without Skulk.

### Recovery kits and restore

`kit_export` writes a complete copy into one owned file,
`kits/<job>.foxkit`, downloadable from `GET /preservation/kits/{job_id}` once
the job succeeds and the kit's manifest still matches.

Restoring goes the other way, possibly on a brand-new node with no archive set
up. The kit is uploaded through `/preservation/kit-uploads` in resumable
chunks of 4 MiB (`store/preservation_uploads.py`). Uploads are binary and
separate from the JSON controls; at most eight can exist at once, and each is
admitted only if the disk has room for it plus every other unfinished upload
and 16 MiB. The same upload path carries small metadata with its own purposes
(`invitation`, `publication` at up to 8 MiB, `source` at up to 256 KiB).

A `recover` plan reviews the whole closure: every member, the capture keys
(which are candidates, not proof of who made the copy), whether repository
code permission is needed, and any alias that was deliberately deleted from
the store. The worker imports the kit into private staging, verifies every
object, and builds a complete isolated home in `<store>/.recovery-work/<job>`,
then waits for the host's acknowledgement. The host, still holding the store's
lease, calls `publish_recovered_home` (`store/preservation_live.py`), and the
real `ModelStore` commits the whole closure as one nested generation in one
index update (`publish_recovery_generation`). Only after that does the
receiver admit any custom cards. Existing aliases and deletion tombstones are
protected: restoring a deleted model needs explicit consent in the plan, and
no existing bytes are replaced. A retry of an interrupted restore verifies an
already committed exact closure and finishes admission rather than writing it
again.

`preservation_provenance.py` keeps any matching original registry evidence the
kit carried, checked offline against the packaged registry root, and reuses
the recovered original cards without rewriting signed bytes. Ordinary model
loading then finds the recovered model: the base, companion and sidecar path
resolvers consult the committed recovery index (`indexed_recovery_artifact` in
`store/installed_cards.py`) before the legacy directory names, and verify the
indexed installed record. Unindexed staging left by a crash is never a loader
candidate; `POST /preservation/jobs/{job_id}/reclaim` frees it explicitly under
the store's lease.

The offline command `skulk-preservation` (also `skulk preservation`,
`store/preservation_cli.py`) covers the same ground without a running node:
`plan`, `preserve`, `inspect` and `recover`. Its recovery creates a new Skulk
home in one directory rename (`store/preservation.py`); it never writes into
a live store.

### Public copies: publish and receive

`store/preservation_delivery.py` adds two jobs that make or take in public
copies. Neither starts any serving or admits a model to the runtime.

- **Publish** turns a kept private copy into a public one. The plan reads the
  signed member and terms metadata without hashing weights, and binds every
  member's terms and notices, the exact public metadata and the distinct
  publisher key. The worker rechecks every byte, waits for the host's durable
  acknowledgement, then publishes the copy atomically under `public-copies/`,
  whose parent device and inode were recorded and are checked again. The new
  copy carries `bundle-trust.json` so it stays verifiable without Core's
  journal.
- **Receive** downloads a public copy from an **invitation**: the original
  signed public manifest, candidate keys and up to 16 HTTP(S) mirror hints.
  Inspecting an invitation is offline and enrolls nothing. The plan requires
  the operator to choose the keys and threshold, a cumulative byte allowance
  that counts failed attempts, a deadline of at most 24 hours, and separate
  permission for plain HTTP and for private addresses. Before any download,
  each member's licence is listed (`member_terms`); licences with use
  restrictions, conditions to pass on, or unknown terms need explicit
  acceptance of exactly those terms, which is recorded
  (`store/preservation_terms.py`).

A receive stopped by a restart is not restarted automatically. The explicit
`POST /preservation/jobs/{job_id}/resume` action, after a fresh review of the
unchanged inputs, continues the same job with its original plan, staging
directory and cumulative allowance; an ordinary Start cannot consume a resume
plan. If every object already arrived, completion verifies them offline.
Accounting and partial files stay in private work, never in the public copy.

`GET /preservation/public-copies/{copy_id}/review` authenticates an enrolled
public copy offline and returns every member's signed terms and notices,
including notice-only companions; for a PMF it authenticates both the outer
archive and the original source profile. The response is all or nothing,
capped at 48,000 JSON bytes, reads no weights and no network, and does not
update the copy's last-checked time. It describes licences; it does not grant
redistribution rights or say the files are healthy now.

### Sharing public copies

Three finite sharing jobs serve a public copy for a bounded time (one hour by
default, at most 24) and a bounded upload allowance. All require explicit
public participation, and `preservation_sharing.py` refuses any copy that
contains a private member. The worker rehashes every file before binding a
listener, and binds to loopback unless the plan chose the public network.

- `http_share` serves the copy over HTTP.
- `torrent_share` exports standard torrent metadata
  (`GET /preservation/torrents/{job_id}`, hash-checked against the worker's
  receipt) and seeds it.
- `peer_share` seeds over IPFS from a fresh job-owned mirror repository under
  `PeerHost`, and writes a `.foxhandoff` file. A separate peer worker keeps
  watching upload usage while the byte worker verifies and pins the closure.

The public listener serves only that copy's files: no control route and no
private archive is reachable through it. Torrent metadata and public keys are
downloaded through the operator-gated API, not the public listener.

`mirror_import` adds a public kit to the public archives without serving it.

Handoffs come from `POST /preservation/public-copies/{copy_id}/handoff`: either
a wrapped HTTP invitation, or the exact hash-checked file a `peer_share` job
wrote. The host records only the handoff's hash and aggregate wire counters.
Importing a handoff unwraps the unchanged signed reference and returns contact
suggestions; it enrolls no settings, trust, registry authority or code
permission. Public verification keys for a copy are at
`GET /preservation/public-copies/{copy_id}/trust`.

Stopped `receive`, `publish`, `mirror_import` and sharing jobs keep their
temporary work for a possible resume. `GET .../temporary-files` and
`POST .../reclaim-work` (`store/preservation_work.py`) inspect and remove it
explicitly. Removal refuses while the job is queued or has a process, checks
the recorded device and inode, moves the exact directory to `work-trash/`
before a symlink-safe delete, and can be retried after a crash. Archives,
installed models, keys, kits, handoffs and torrent files are never touched.
A job's history entry is kept until its work is gone.

### Followed sources and search

`DiscoveryHost` (`store/discovery_host.py`, routes in `api/discovery.py`)
follows model sources: published, TUF-authenticated catalogs of public copies.
Following starts from an uploaded source file that is reviewed offline;
trusting it on first contact authorizes discovery only. Source roots, history
and last-good listings stay in `discovery-cache/`. Search runs locally, off the
event loop, and never sends a query or your inventory to a supplier.

Network work happens in `refresh` and `model_metadata` jobs, kept in their own
journal table with up to four queued or running at once and executed one at a
time. Each runs the discovery worker under a 150-second host deadline. It
carries no archive, signing key or store access. Stopping drains the worker
and its local I/O before the journal owner is released; a job's result is
published only after cleanup and the source lock are done, so removing a
source right after it completes is safe. A restart records the job as
interrupted and does not repeat it.

Selecting an exact source entry and accepting that source's model-reference
keys can produce a metadata-only invitation upload. From there the ordinary
receive and restore paths do the real work: weight verification, complete
companions, original cards, registry checks and code consent. Source listings
never become runtime model cards and are never replicated on cluster topics.

### Peer and I2P receiving

Receiving can use three transports, chosen in the plan's `ReceivingPolicy`:

- **HTTP(S)** from the invitation's mirror hints.
- **Peer**: IPFS through Kubo, the reference IPFS daemon. `PeerHost`
  (`store/peer_host.py`) runs a finite, receive-only session for one reviewed
  job, with explicit public participation. Private-address and public scopes
  keep separate caches under `peer-cache/`; neither serves blocks. The
  session is a native process group that is drained before the job ends.
  Kubo is either an existing install that passes qualification or one Core
  acquires: `RuntimeSetupHost` (`store/peer_install_host.py`) runs a
  separately consented install job that downloads pinned bytes, verifies them
  and installs a private generation in `peer-runtime/`, with no administrator
  rights or PATH change. Installing grants no peer access. This IPFS use is
  entirely separate from Skulk's own fabric.
- **I2P** through a local HTTP proxy. The proxy must be a numeric loopback
  address (`127.0.0.1` or `::1`) and every mirror must be an I2P address;
  I2P cannot be combined with HTTP, private-address or peer permissions, and
  there is no fallback to another transport. For followed sources, an
  `I2PSourcePolicy` binds the proxy and I2P-only locators to the source
  identity before membership, and each job checks it again. Core starts no
  I2P router; the proxy software is trusted by the operator.

Network locations are always unsigned hints. Trust comes from the signed
manifest and the keys the operator accepted.

### The persistent public mirror

`MirrorHost` (`store/mirror_host.py`, routes under `/preservation/mirror` in
`api/mirrors.py`, contracts in `store/mirror_contracts.py`) runs one long-lived
public mirror, unlike the finite sharing jobs. Its decisions are `MirrorKind`
jobs: `configure`, `retain`, `run`, `grant_resume`, `revoke_resume`, `model`
(pin, block, withhold and so on), `prune`, `prepare_kit`, `recover` and
`intake`. They have their own journal table: at most two active at once (a
controller plus one model control or kit preparation) and 4,096 retained in
all. Reaching the limit never stops anyone from observing or stopping work.
Every decision names the policy it was reviewed against and fails if the
policy has changed. Byte budgets, original evidence and the reservation
history survive restarts, so a reboot or retry cannot reset them. Deleting a
model from the mirror (`prune`) must repeat the exact manifest as confirmation
and runs only while no other mirror job is active, so the controller is
stopped; the public core's journaled prune applies the rest of its rules
(the model must be blocked and unpinned). Selection and review reads
(`/preservation/mirror/models/{manifest_id}` and `.../review`) use the
mirror's own signed records, read no weight bytes, and do not depend on the
original import records.

The mirror worker (`store/mirror_worker.py`) reuses the public core's ledger,
retention, HTTP and native controller, expiring grants, pin and block, and
journaled prune. It holds the mirror's service lock while it runs. IPFS uses
the qualified runtime and reviewed peer settings, but in the mirror's own
storage, never the receive-only cache. The worker calls the public core's
`serve_peer` directly, so daemons and helpers stay in its own process group.
`store/mirror_process.py` reads its bounded observations without reaping the
group leader, and uses one dedicated stop thread per worker so stopping public
sharing never waits behind the two storage slots. It signals and drains the
whole group, and only then releases descriptors, request files and the job's
final state. If the drain times out, ownership is kept for a retry.

Retaining a public copy (`retain`) pins the copy's archive descriptor and
accepted keys through the worker's whole run, and verifies every member's
terms and companions through the public core's verifier, without parsing a
runtime card.

**Sharing choices.** The mirror holds the owner's sharing policy: optional
upload caps, and a standing intake policy (share every eligible copy or only
chosen ones, accepted licences, withheld copies). When a `publish`, `receive`
or `mirror_import` keeps a new public copy, `offer_public_copy` considers it:
if the mirror is running under a valid resume grant and the policy covers the
copy, Core stops the controller, retains the copy (recorded as
`admitted_by: intake`) and resumes under the same grant. It never consents on
its own: nothing is admitted while the mirror is paused, left or stopped, or
for a private, PMF, withheld or removed copy, and an operator Stop at any point
ends the admission. Announcing a public address requires a recorded
disclosure (`announce_disclosure`); `POST /preservation/mirror/check-address`
tests from this host whether the address answers with this mirror's card.
Catalog withdrawals are advisory unless the operator turns on
`follow_withdrawals`.

**Mirror kits.** `prepare_kit` can run beside the controller and writes a kit
through an enrolled directory. Core records the kit's digest and file
fingerprint (`store/mirror_kits.py`) before offering it, and
`api/mirror_kits.py` serves resumable ranges of at most 1 MiB from a pinned
descriptor, checking the fingerprint on each read rather than hashing the kit
again. Recipients still verify every signature and object. Nothing deletes a
kit except an explicit removal naming the exact stopped job.

**Recover.** The `recover` kind completes one already selected copy whose
intake or receipt was cut short by a crash, offline. It needs the controller
stopped, clears the mirror's restart intent before touching bytes, verifies
original authority and every object, and keeps pins, blocks and accounting.
It never fetches, re-admits a removed copy, starts sharing or deletes partial
bytes.

**Restart.** Only `LibraryHost.resume()` at node start resumes a mirror, and only when a
previous run intent, the exact policy and an unexpired standing grant all
match (`resume_at_startup`). It waits up to 20 seconds for a worker left over
from a dead parent to finish draining, and refuses to run beside it.
Constructing the host, reading its state, finite runs and a saved grant alone
start nothing. An operator Stop clears the intent before signalling the
worker, and records the paused state on disk only after the drain, so a
stalled disk write cannot delay withdrawing from the network.

### Shutdown and restart

`PreservationHost.close` runs as an owned, shielded task: a caller cancelled
halfway cannot abandon it, and a failed close can be retried. It starts
cancelling every finite job and closing the mirror, discovery and peer owners
all at once, then collects every outcome before raising a failure, so one
stalled owner cannot keep another sharing. Only after all of them drain does
it close the storage pool and release the journal. Within the mirror, every
worker's withdrawal also starts together, and unrelated cancelled cleanup is
awaited only after public controllers have stopped. The node lifetime calls
`store_server.stop()` inside a shielded scope after its task group exits, so a
signal or parent cancellation still drains sharing before the event loop
ends.

On restart the journal decides what each unfinished job means
(`PreservationJournal.interrupt_active`): a sharing job becomes `failed` with
`host_restart_stopped_sharing`; a byte job that had recorded its expected
manifest becomes `interrupted`, awaiting an explicit Check; anything else
becomes `failed` or `cancelled`. Mirror and discovery jobs are marked
interrupted the same way. Nothing is replayed.

## Where the code is

Paths are under `src/skulk/`.

| Module | What it does |
|---|---|
| `store/preservation_host.py` | `PreservationHost`: the owner. Locations, plans, the byte queue and serving slots, job execution, close. |
| `store/preservation_journal.py` | Private SQLite journal with an exclusive owner lock: plans, jobs, permanent request reservations, copies, discovery and mirror jobs, restart interruption. |
| `store/preservation_contracts.py` | Strict request and response models for the `/preservation` API: job kinds, plans, receiving and sharing policies. |
| `store/preservation_worker.py` | The known worker entry and the byte worker; dispatches the five worker families. |
| `store/preservation_io.py` | `PreservationIO`: two effect slots, bounded probes, cancellation draining, directory leases. |
| `store/preservation_folders.py` | Reviewing and confirming operator-chosen folders. |
| `store/preservation_export.py` | Resolving installed records and capturing a private copy. |
| `store/preservation_closure.py` | Mapping a signed closure to the runtime's artifact identities. |
| `store/preservation_compatibility.py` | Reusing an already installed owned companion after exact review. |
| `store/preservation_pmf.py` | PMF reading, packing and restore; source-profile checks. |
| `store/preservation_uploads.py` | Resumable binary uploads for kits and metadata. |
| `store/preservation_live.py` | Committing a recovered closure through the live `ModelStore`. |
| `store/preservation_provenance.py` | Keeping original registry evidence found in a copy, offline. |
| `store/preservation_admissions.py` | Local restore consent receipts (never read from a bundle). |
| `store/preservation_reclaim.py` | Freeing unindexed recovery work under the store lease. |
| `store/preservation_delivery.py` | Public publication and receiving workers. |
| `store/preservation_references.py` | Reading HTTP and peer references, accepting their keys, I2P hints. |
| `store/preservation_terms.py` | Member licence review and recorded acceptance before a receive. |
| `store/preservation_sharing.py` | Public-only HTTP, BitTorrent and IPFS serving and public kit import. |
| `store/preservation_work.py` | Inspecting and clearing stopped jobs' temporary work. |
| `store/preservation.py`, `store/preservation_cli.py` | Offline inspect and recovery into a new home; `skulk-preservation`. |
| `store/discovery_host.py`, `discovery_worker.py`, `discovery_contracts.py` | Followed sources, local search, metadata jobs, I2P source policy. |
| `store/peer_host.py`, `peer_worker.py`, `peer_contracts.py` | IPFS settings and finite native sessions. |
| `store/peer_install_host.py`, `peer_install_worker.py`, `peer_install_contracts.py` | Consented acquisition of the IPFS runtime. |
| `store/mirror_host.py`, `mirror_worker.py`, `mirror_process.py`, `mirror_contracts.py` | The persistent public mirror and its worker supervision. |
| `store/mirror_kits.py` | Prepared mirror kit seals and explicit removal. |
| `store/library_host.py`, `library_choice.py`, `library_drives.py`, `library_browse.py` | Which computer holds the Library, its drives, the host's lifetime, and Find before a Library exists. |
| `store/library_store.py`, `api/library_store.py` | Saving from and restoring to a Model Store on another computer. |
| `api/library_host.py` | `/store/sovereign/host` routes and the cluster's shared view of the choice. |
| `api/preservation.py` | `/preservation` routes; mounts discovery and mirror routes on the same router. |
| `api/preservation_forwarding.py` | Forwarding `/preservation` from other nodes to the Library's computer. |
| `api/discovery.py`, `api/mirrors.py`, `api/mirror_kits.py` | Discovery, mirror and mirror-kit routes. |

`store/peer_exports.py` belongs to the [model store](./model-store.md) (node
cache exports), not to preservation's peers.

## What it stores

Everything lives under `SKULK_DATA_HOME/preservation` on the Library's
computer, owned by `PreservationHost` unless noted. Only the record of which
computer holds the Library is announced on telemetry; nothing enters `State` or
the event log.

| Item | Where | Owner and purpose |
|---|---|---|
| The choice | `SKULK_DATA_HOME/library-host.json` | This node's own claim, if any, and the newest one it has seen. On every node. |
| Find before a Library | `SKULK_DATA_HOME/library-browse/` | Source choices and search caches, deleted once a Library exists. |
| Remote store index | `store-view/` | Installed records of a Model Store on another computer. No model bytes. |
| Owner lock | `owner.lock` | An exclusive `flock` taken by the journal; a second owner refuses to start. |
| Journal | `journal.sqlite3` | Settings (enrolled locations, defaults, mirror intent), plans, jobs, permanent request reservations, copies, discovery jobs, mirror jobs. Finished job history is trimmed past 256 entries; request reservations are never trimmed. |
| Signing keys | `custody/capture.pem`, `custody/publisher.pem` | Private capture and publishing identities. Never leave Core. |
| Built-in archive | `device-archive/` | Private copies on this device. |
| Enrolled folders | Operator-chosen | Private copies, plus `archive-trust.json` with public keys only. |
| Public copies | `public-copies/` | One directory per public copy, each with `bundle-trust.json`. |
| Kits, torrents, handoffs | `kits/`, `torrents/`, `handoffs/` | Owned outputs of finished jobs, served by exact job handle. |
| Temporary work | `work/<job>`, `work-trash/<job>` | Snapshot staging and retry state; removed only by explicit cleanup. |
| Recovery staging | `<store>/.recovery-work/<job>` | The isolated home a restore builds before commit. |
| Uploads | `uploads/` | Unfinished and finished kit and metadata uploads. |
| Discovery cache | `discovery-cache/` | Followed sources' roots, history and last-good listings. |
| Peer state | `peer-cache/{public,private}`, `peer-runtime/` | IPFS receive caches and the managed Kubo install. |
| Mirror | `managed-mirror/`, `mirror-kits/`, `mirror-requests/` | The persistent mirror's ledger and keys, prepared kits, worker requests. |

In memory, the host keeps its running tasks and worker processes; a recovered
model's committed generation is ordinary [model store](./model-store.md)
state.

## How it connects

- **[Model store](./model-store.md).** Preservation
  shares the store's transfer lock when both are on one computer, and always
  commits restores through the store's own index and writer. It adds no
  route to the store's unauthenticated file listener.
- **[Model catalog](./model-catalog.md).** Restore writes installed-card
  records and custom-card admission; the catalog then reads them as usual.
  Registry evidence is checked against the same packaged TUF root.
- **API.** All controls are under `/preservation` on the Core API (library,
  setup, plans, jobs, uploads, kits, torrents, public copies, discovery,
  mirror), every route behind the operator mutation boundary
  (`require_preservation_operator`), reads included. The full list is in the
  [API guide](../api-guide.md#model-preservation-jobs).
- **[Cluster](./cluster.md) and telemetry.** Other nodes find the Library's
  computer through its `NodeLibrary` telemetry reading, and forward to it over the [fabric](./networking.md).
- **[Extensions](./extensions.md).** Library is a separately installed
  capability that calls these routes; closing it owns and stops nothing.
- **[Operator identity](./operator-identity.md).** The operator boundary that
  gates every route.
- **Outside networks.** Public HTTP(S) mirrors, BitTorrent, IPFS through Kubo,
  and an I2P proxy, each only for an explicitly reviewed job.

Preservation uses no pub/sub topic, event or command; it is local to the store
host.

## Rules it keeps

- **There is one store writer.** Preservation never opens a second
  `ModelStore`; it borrows the live one's lock and commits through its index,
  because two writers over the same files would corrupt it.
- **No request runs twice.** Every job is reserved under `owner_id` and
  `operation_id` before any effect, and the reservation is permanent, so a
  retried or replayed request only observes the first.
- **Nothing replays after a restart.** Byte work, sharing, discovery and
  mirror runs all stop and are recorded as interrupted or failed; only an
  explicit action continues them, because a restart is not consent.
- **A copy is published only after Core has recorded what it will be.** The
  worker waits for the host to persist the expected manifest, so a crash
  leaves either nothing or a known outcome that a Check can confirm.
- **A worker never outlives its owner.** End of input on its control pipe
  ends it, and sharing, peer and mirror groups are drained before Core reports
  them stopped, so no orphan keeps serving data publicly.
- **Callers never choose paths, executables or signers.** Controls take opaque
  handles; only folder setup takes a path, and it is reviewed and bound to a
  device and inode, because a path in a request is a way to read or write
  anywhere.
- **Signing keys stay in Core.** Enrolled folders and public copies carry only
  public keys, so losing a drive never leaks a signing identity.
- **Trust comes from signatures, not locations.** Mirror hints, handoff
  contacts, I2P locators and peer addresses are unsigned hints; only accepted
  keys and signed manifests decide what is genuine.
- **Preservation grants no runtime authority.** Publishing, receiving,
  sharing and discovery never admit a model card or run repository code;
  restore asks separately for code permission and checks registry evidence on
  its own, because a backup is not a statement that a model is safe to run.
- **Shutdown withdraws everything before waiting on anything.** All owners
  start stopping together, so a stalled mount cannot keep public sharing up.
- **Licence terms are accepted before bytes arrive.** Restricted or unknown
  member licences need explicit, recorded acceptance in the receive plan.

## Limits

- **One holder.** The owner runs only on the computer the operator chose for
  the Library, which need not host the Model Store. Other nodes forward to it and
  answer `library_host_unreachable` when they cannot reach it. Moving saved
  copies to another computer is not automated.
- **POSIX only.** The journal's owner lock uses `fcntl.flock`, and the worker
  relies on descriptor-relative directories.
- **No public PMF transport.** Public copies are `preservation-v1`; the
  persistent mirror refuses a PMF copy (`public_mirror_pmf_transport_unavailable`).
  Automatic restore supports only the lossless preservation profile signed by
  the enrolled source keys.
- **Bounded by design.** Plans expire after ten minutes; a byte attempt has 24
  hours; up to 16 private locations; eight uploads; four discovery jobs; two
  active mirror jobs and two serving slots; the public-copy review is capped at
  48,000 JSON bytes.
- **Not an anonymity or availability claim.** I2P and IPFS support make no
  anonymity guarantee, a mirror's activity count is not a count of reachable
  replicas, and an address check only shows the address answers from this
  host.
- **`torrent_export` is declared but not available.** The job kind exists in
  the contract, and planning it is refused with
  `operation_not_available_in_this_host_version`.
- **Lookup detail** (every route, field and error code) is in the
  [API guide](../api-guide.md#model-preservation-jobs) and the
  [architecture reference](../architecture-reference.md#model-preservation-host-jobs),
  which also covers
  [recovery kits](../architecture-reference.md#library-recovery-kits),
  [public data workers](../architecture-reference.md#preservation-public-data-workers),
  [the peer owner](../architecture-reference.md#optional-preservation-peer-owner),
  [handoff sharing](../architecture-reference.md#portable-handoff-sharing) and
  [the persistent mirror](../architecture-reference.md#persistent-public-mirror-owner).
