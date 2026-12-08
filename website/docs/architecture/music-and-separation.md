---
id: music-and-separation
title: Music and source separation
---

<!-- Copyright 2025 Foxlight Foundation -->

This part of Skulk turns text into music, edits an existing recording (add a
part, repaint a range, continue it), and splits a song into drums, bass, other
and vocals. It runs three engines: the audio.cpp server for GGUF music models,
and two **native engines** (ACE-Step for music and editing, Demucs for
separation) that run model code in a sealed Python package Skulk ships but does
not import. Most of the machinery here exists for one reason: audio jobs are
long, hold large files on disk, and must never lose, duplicate or silently
replay a user's recording, even when a node or a process dies mid-job.

How each engine is installed and launched is on [Engines](./engines.md#audiocpp-audio_cpp)
and [Engines: native ACE-Step and Demucs](./engines.md#native-ace-step-and-demucs-ace_step-demucs).
Image, video and speech, and the media transport these jobs share, are on
[Media](./media.md). Per-field and per-limit lookup detail is in the
[architecture reference](../architecture-reference.md#native-ace-music-metadata).

## How it works

### Three engines, three jobs

| Job | Endpoint | Engine | Card shape | Output |
|---|---|---|---|---|
| Text to music | `/v1/music` | audio.cpp (`audio_cpp-*` lanes) | GGUF card with a `[music]` section | One WAV |
| Text to music | `/v1/music` | Native ACE-Step (`ace_step-*` lanes) | Card with `[music.native]` | PCM24 stereo 48 kHz WAV |
| Music editing | `/v1/music/edits` | Native ACE-Step | Card with `[music.native]` and the `MusicEditing` task | PCM24 stereo 48 kHz WAV |
| Source separation | `/v1/audio/separations` | Native Demucs (`demucs-*` lanes) | Card with a `[separation]` section | Four PCM24 stereo 44.1 kHz stems |

All three run on **one node, one runner, one job at a time**. None of them can
be split across machines: the master refuses RPC-shaped or multi-runner
instances of these models. Audio bytes never enter the cluster's shared
`State` or the event log; only metadata (sizes, digests, sample geometry) does.

### Model cards

A music card's `[music]` section is separate from speech's `[audio]` section.
`TextToMusic` is the sole task on an audio.cpp card. The section declares the
duration range, whether lyrics are required, allowed or refused, and the model
family, which selects typed engine options.

A native ACE-Step card keeps `TextToMusic` and adds `MusicEditing` as an
intrinsic task. Its `[music.native]` profile (`NativeAceMusicConfig` in
`shared/models/model_cards.py`) pins three artifact groups: the primary
safetensors, config and latent files, a Qwen text encoder and tokenizer, and an
audio autoencoder. Each group has exact identities, sizes and a loader root.
The profile also lists the editing modes (`add_part`, `repaint`, `continue`)
and the part classes Add a part accepts, and may carry optional
`tensor_layouts` describing the exact serialized tensors. Python from the model
repository is never run; the native package owns the implementation.
`/v1/models` reports the variant, edit modes, part classes and native audio
geometry.

A separator card pairs the `AudioSeparation` task with a `[separation]` section
(`shared/models/separation.py`): one exact safetensors object, ordered native
stems, real transformer geometry and a finite trained window. A card cannot
mix separation with speech or music. `shared/models/separation_runtime.py`
matches the implemented model by artifact identity (weight digest and size),
not by repository name, so a mirror with identical weights is compatible.

Card truth is model truth. Which engine can serve it is decided separately:
`platform_compatible_backends` keeps GGUF music on audio.cpp, keeps native ACE
cards off every other runner, and admits native ACE only on its four lanes
(`ace_step-cpu`, `-metal`, `-cuda`, `-rocm`; there is no native Vulkan lane).

### Native model bytes

A native ACE card's three groups often live in different repositories.
`ModelCard.native_music_artifact_sources()` groups the complete file set by
exact repository and revision. Groups in the primary repository join the base
download; each external group downloads once as a required `music_component`
under a data-only alias, `skulk-native/<digest>`, derived from the repository,
revision and complete file selection. The store, staging, in-flight
deduplication, peer transfer and preservation all key on that alias, so two
cards that need byte-identical encoder files share one copy, while different
selections can never share a task or mix files in one generation. A base
download completes only after every required group is verified. Deleting one
model keeps a shared source available to the others; deleting the source alias
itself blocks it from coming back automatically. Download mechanics are on
[Model store](./model-store.md).

### Getting an engine ready

An engine package that could be installed is never treated as ready. Each
engine has an ordered **preparation barrier**: the API that accepted the mount
asks one chosen worker to verify the exact package and device, the worker
publishes fresh `NodeResources`, and the master orders that snapshot before
placement may use it.

```mermaid
sequenceDiagram
  participant API as Accepting API
  participant M as Master
  participant W as Chosen worker
  API->>M: PrepareAudioCpp / PrepareAceStep / PrepareDemucs
  M->>W: ...PreparationRequested (with deadline)
  W->>W: verify package bytes, probe device off the event loop
  W->>M: ...PreparationCompleted (success + fresh NodeResources, or a bounded error)
  M->>M: apply resources to the live view
  M-->>API: completion (ordered event)
  API->>M: PlaceInstance or CreateInstance, carrying the verified snapshot
  M->>M: overlay that snapshot while placing, constrain to that node
```

**audio.cpp.** `API._prepare_music_engine_for_mount` picks candidate nodes from
live architecture, platform, participation and memory, and ranks package
variants: CUDA first, then Vulkan, then CPU (a ready CPU preparation that
exposes a CUDA or ROCm operator binary ranks highest). A variant is a
candidate when the card's declared engine requirements, or a signed registry
engine-support entry, name its lane (`registry_compatible_backends_for_node`).
CUDA also needs the wheel's actual compiled architecture to match exactly one
observed NVIDIA device of that class. If one variant fails, the next candidate
is tried, so a CPU package remains a fallback. The API sends `PrepareAudioCpp`
even when the package already looks ready, waits up to five minutes, and the
master records `AudioCppPreparationRequested` and `AudioCppPreparationCompleted`.
Exact instance creation prepares only the shard's requested lane.

**Native ACE-Step.** `AceStepMountPreparer` (`api/ace_step_preparation.py`)
chooses fixed packages by genuine OS, CPU and generic device requirements
(Apple for Metal, NVIDIA for CUDA, AMD for ROCm), never by a list of tested
GPUs. At most four preparations wait per API, under one absolute thirty-minute
deadline that covers every candidate, send, queue and verification; the master
refuses an expired or unknown-profile request and never renews a deadline.
`PrepareAceStep` names the complete package digest and device. On the worker,
`AceStepRuntimeManager` verifies the cached interpreter and import tree, then
runs the package's weights-free `--probe` mode, which executes real library
math and returns a `NativeMusicLibraryProbe` (actual payload, device and
precision; CUDA uses BF16 from compute capability 8 and FP16 before it) plus a
timestamped `NativeMusicMemoryCapacity`. The success event must carry that
probe for the requested lane. The API then runs the full memory assessment
below before forwarding placement.

**Native Demucs.** `DemucsMountPreparer` (`api/demucs_preparation.py`) follows
the same pattern with `PrepareDemucs`, `DemucsPreparationRequested` and
`DemucsPreparationCompleted`. The fixed inventory
(`provisioning/demucs_inventory.py`) has CPU packages for macOS arm64 and Linux
x86_64 and aarch64; the Mac package can also probe Apple MPS. There is no
CUDA or ROCm separator package.

Both native engines share one bounded asynchronous preparation lifetime
(`worker/native_runtime_preparation.py`): queue time spends the original
deadline, cancellation joins the native thread, and a failed drain stays owned
for retry. A known disk-reserve refusal becomes a path-free message asking the
operator to free worker storage; a later request can retry on the same owner.

### Placement and memory admission

**audio.cpp** uses the shared estimator (`estimate_shard_footprint` with
`estimate_music_workspace` in `shared/models/memory_estimate.py`). On top of
weights and runtime overhead it reserves measured transient workspace: 10 GiB
for ACE-Step on CPU, CUDA or Vulkan, 2 GiB for MiniMax on CUDA or Vulkan, and
5 GiB for MiniMax on Metal. API preflight, ordinary and exact placement,
committed-capacity accounting and the worker's load guard all use the same
figure. GPU lanes (CUDA, ROCm, Vulkan) are charged to accelerator memory; Metal
and CPU to system RAM under the working-set ceiling. Exact music mounts use
this backend-specific check instead of the generic RAM-only precheck. Placement
stamps the chosen lane's build (`audio.cpp@sha256:...`) on the shard, and the
runner rehashes and probes that executable before every server start. How the
pools themselves are measured (including GB10 and AMD unified-memory parts) is
on [Placement and memory](./placement-and-memory.md#3-memory-pools).

**Native ACE-Step** uses a phase budget instead of one number
(`shared/models/native_music_memory.py`, `memory_policy_version = 1`). It
computes separate **loading** and **forward** peaks for host memory, the one
selected device and, on unified memory, the shared physical pool. The budget
counts all three components at their actual precision, temporary FP32 encoder
and VAE copies during loading, native libraries, bounded source and result
buffers, and upstream's temporary CPU VAE decode fallback. The forward
workspace allowance is a conservative, unqualified policy: at least 2 GiB,
growing to 8 GiB at the 120-second ceiling. On unified memory the phases are
combined as simultaneous allocations and the larger phase wins; independently
timed host and device maxima are never added together.

`assess_native_music_placement` (`shared/models/native_music_admission.py`)
applies that budget to a fresh capacity observation:

- **Freshness.** The observation must be at most two minutes old and at most
  thirty seconds ahead of the local clock.
- **One device.** CUDA and HIP report the native runtime's device zero and its
  driver topology; another GPU's capacity can never fund the model. MPS reports
  its working-set limit and the single host pool.
- **Headroom once.** Pressure headroom is reserved once, before any
  commitments: up to 512 MiB of host and shared memory and 256 MiB of device
  memory, each capped at 5% of a small pool.
- **Every commitment.** Pending, steward and indexed placements are charged.
  A loaded native model keeps its full future forward workspace even while
  idle, because loaded is not the same as allocated. Only verified exclusive
  allocations inside the same capacity snapshot earn credit; RSS never does.
- **No borrowing.** A CPU target cannot borrow VRAM, a GPU target must also fit
  its host staging, and a CPU-only target on a shared-memory GPU is charged the
  GPU's physical peak.

Ordinary and exact master placement both run this assessment against raw
native observations, so the generic reserved RAM and VRAM inputs never charge
the native workload twice. Exact callers cannot supply a smaller policy or a
partial shard. Other models placed beside native music are charged its full
phase costs; a restored instance missing its policy closes the affected pools.
Placement stamps `native_music_policy` on the shard, binding the exact data
identity (`native_music_runtime.py`: all three repositories, revisions, roots
and file pins), the library probe, component precisions, two CPU threads and
the duration ceiling.

**Native Demucs** uses a fixed workload estimate (`separation_runtime.py`):
FP32, two threads, the trained 7.8-second window, sources up to 120 seconds,
decoded and canonical sources, native workspace, four result buffers and
verification, rounded up with a 3 GiB floor. A CPU lane is charged to host RAM
even on a node with a discrete GPU, and the native assignment bypasses the
proportional layer split used for text. Placement stamps `separation_policy`
alongside the build; the worker refuses a missing or changed policy.

**Task admission is fail-fast.** For native generation, editing and
separation the master creates a task only on a complete, single-host,
rank-zero instance whose runner is `RunnerReady`, whose node still advertises
the exact stamped build, and which no other generation, edit or separation
already occupies (`_native_music_ready`, `music_editing_instances`,
`separation_generation_instances` in `master/main.py`). Pending `TaskCreated`
events in the same batch count as occupancy, so one master batch cannot admit
two jobs to one idle model. Otherwise the task fails at once with
`music_model_unavailable`, `music_edit_unavailable` or
`audio_separation_unavailable`. audio.cpp generation instead ranks instances by readiness and load
and lets the runner queue.

### Running a generation (`/v1/music`)

```mermaid
flowchart LR
  C[Client] -->|POST /v1/music| A[Accepting API]
  A -->|MusicGeneration| M[Master]
  M -->|TaskCreated| W[Worker + runner]
  W -->|MusicChunk on DATA| A
  W -->|WAV on OUTPUT_MEDIA, purpose music| A
  A -->|accepted ACK| W
  A -->|job completed| C
```

The API validates seconds and lyrics against the card, records a job in
`api/music_jobs.py`, and sends `MusicGeneration`. The audio.cpp runner keeps
one loopback server per mounted model, runs one generation at a time, and
emits only a terminal `MusicChunk` manifest on DATA; the bounded WAV travels on
`OUTPUT_MEDIA` with purpose `music`. The job completes only when both the
manifest and the verified WAV have arrived. If the ordered task ends but no
terminal `MusicChunk` follows, a 45-second grace deadline fails the job and
frees its slot. If a request fails at the transport, the runner restores its
server before admitting queued work. A session reset closes in-flight streams
and a create request waiting on that session fails instead of dispatching into
the new session. Generic `POST /v1/cancel/{command_id}` routes to the music
job's own cleanup.

A native ACE instance serves the same endpoint; the worker's native media
owner journals a result before dispatch and delivers the WAV with the same
purpose (see custody below).

### Running an edit or a separation

Edits and separations add an uploaded original, which makes the flow longer:

```mermaid
sequenceDiagram
  participant C as Client
  participant A as Accepting API
  participant M as Master
  participant W as Worker
  participant N as Native process
  C->>A: multipart: request JSON + original WAV
  A->>A: spool, verify, persist job (seed resolved once for edits)
  A->>M: MusicEditing / AudioSeparation (metadata only)
  M->>W: TaskCreated (idle ready instance)
  W->>A: VISION_MEDIA "requested" (music_edit_source / separation_source)
  A->>W: original WAV frames
  W->>W: verify bytes and live task, then ACK
  W->>N: run on journaled workspace
  N-->>W: complete result files
  W->>A: OUTPUT_MEDIA result (music_edit, or separation_drums/bass/other/vocals)
  A->>W: accepted ACK per role
  A->>C: job completed, content downloadable
```

**Upload.** `api/audio_uploads.py` parses strict multipart (one request JSON,
one WAV), bounds the original to 64 MiB and one to 120 seconds, and gives the
whole upload three minutes; a disconnect removes the spool. Edits accept mono
or stereo PCM or float WAV.

**Edit resolution.** `shared/types/music_edits.py` defines closed Add a part,
Repaint and Continue requests. Ranges are given in the original WAV's own
sample clock; integer arithmetic floors starts and ceils ends onto the native
48 kHz grid. Continue extends past the end of the source; in-place edits keep
its exact duration. The card's modes, part classes, lyric rule and the
120-second ceiling constrain the request. The API resolves one seed and
persists it before dispatch, so a restart never re-randomizes accepted work.

**Source on demand.** The worker does not assume the original and the task
arrive in the same order on different planes. After it sees the
authoritative local task, it asks the owning API for the WAV over
`VISION_MEDIA` with a `requested` frame (a frame kind only these two roles
may use), retrying every two seconds until the transfer opens, within 180
seconds. A packet can never choose the owner, model or path: an unknown,
terminal, non-local or ambiguous task admits nothing. The worker verifies the
complete WAV and rechecks the live task before acknowledging, and planning
waits for that acknowledgement, not for a file to exist
(`worker/separation_input.py`, shared by edits through
`worker/audio_source_types.py`).

**Results.** The native result is verified on the worker (digest, geometry,
peak) and then on the API, which writes it under a private root, syncs it and
checks PCM24, stereo, the right sample rate, size, digest and peak. Separation
sends its four roles one at a time: each role's ACK admits the next. A job
completes only when the render has finished, every result file is verified
and synced, and every return ACK has drained. Partial separation results never
become downloadable, even when all transfers have finished.

**Deadlines.** Edit placement must happen within 45 seconds, the placed render
within two hours (`NATIVE_MUSIC_RENDER_SECONDS`, also passed to the native
process as its own cooperative timeout and used as the runner's hard
deadline), and delivery within five minutes after the render. Separation uses
45 seconds, 40 minutes and five minutes. Expiry cancels the same task, drains
partial media and keeps the failed record; nothing is replayed.

**Ending tasks safely.** The metadata consumer for an edit or separation keeps
the native task alive until the verified output ACKs drain. Render metadata
closes only its own receiver; it cannot publish `TaskFinished` while the
worker still owns delivery. Failure and cancellation submit `TaskCancelled`
before the stream is finalized, so deleting the task cannot race a producer
still running. The runner supervisor holds a native failure's public error
until the final failed status, then forwards one `TaskFailed` with the
diagnostic capped at 1,024 characters, so the API can settle the failure even
when ordered control arrives before DATA.

### The native process boundary

A native engine runs in its own isolated interpreter (`-I -B`, plus
`PYTHONDONTWRITEBYTECODE=1` so a dependency's helper that re-launches Python
cannot write bytecode into the verified tree). It is long-lived: one process
holds one loaded model and serves many requests.

**Workspace (ACE-Step).** Before admitting any native write, Core journals the
inodes of `workspace/`, `workspace/requests` and `workspace/loader`
(`worker/runner/ace_step/workspace.py`). The loader directory holds the
model's private file copies; each request gets a Core-created, empty, journaled
result directory with its own receipt. The child refuses anything else: it
never infers ownership from a plausible path. Loader recovery deletes only the
known file set (fourteen data files, three reviewed code copies and bounded
private caches, including the service's exact progress-timing file) and
refuses on any unexpected name, replaced inode or link. Result directories are
never touched by loader cleanup.

**Fences.** A **fence** here is an OS file lock whose descriptor the native
process inherits. The worker's service fence and source-reader fence pass to
the native process group, so a lock is released only when every process that
could still read or write has exited, not when the worker or runner dies.
ACE-Step's CLI also starts a detached **custody guardian** before importing
Torch: it keeps those locks even if Core and the native leader both die, holds
an unreaped anchor in the original process group so the group's number cannot
be reused, and exits only after every member has drained. Core waits for EOF
on the guardian's drain pipe before recovering files. A stalled or uncertain
drain keeps the files and locks for a later retry. Demucs uses the same
inherited-fence scheme (`worker/runner/demucs/source_fence.py`).

**Resident supervisor.** `ace_step/resident.py` and `demucs/resident.py` start
one dedicated native session, check that the ready frame reports the exact
payload, weights, device and thread policy Core admitted, then admit one call
at a time with contiguous sequence numbers. Control writes are non-blocking
under an absolute deadline; progress is coalesced and kept separate from a
non-dropping terminal slot. Cancellation or any failure retires the model,
drains the whole process group, joins both pipe readers, then removes only
the current partial result and temporary loader copies. Earlier completed
results survive, because delivery custody owns their removal.

**Live resource guard (ACE-Step).** The admitted `NativeMusicMemoryBudget` is
bound into the native process. A sample must pass before loading starts, and
then every half second while loading, generating or idle it measures the
leader's RSS, the device allocation (CUDA Torch reserved memory, MPS driver
allocation, or ROCm process-owned DRM buffers matched to device zero by PCI
address) and raw free capacity. It enforces allocation ceilings and pressure
floors; it does not charge the whole future workspace against free memory on
every poll. Missing or ambiguous sensing fails closed and retires the process
group. Core keeps the latest frame, refuses readiness before the first one,
and treats a frame older than five seconds as stale. Validated frames also
flow to the supervisor through a bounded local channel, where the worker may
use the latest one to refresh native capacity only while the same instance,
library and physical totals are unchanged. Outside the process,
`NativeMusicHostGuard` (`ace_step/resources.py`) independently checks child,
host and RSS on each poll without touching worker state.

**Inside the ACE-Step process.** It verifies all three data components before
importing constructors, observes each component's loaded device and
precision, and binds that resident's source encoder to windows of at most 15
seconds (10 on ROCm) and its decoder to at most 256 latent frames (10.24
seconds), so a model's workspace cannot grow with global free GPU memory.
Conditioning pads only a zero tail onto the codec's 1,920-sample grid and
records it; the original samples and the requested ranges are never altered.
Results are PCM24 WAVs and metadata written exclusively and synced before
completion; media never travels in control frames.

**Runner adapters.** `ace_step/runner.py` and `demucs/runner.py` plug the
resident into the shared bounded dispatcher (one active job, four waiting;
generation and editing share the slot). Load and warmup happen before
`RunnerReady`. After a cancellation or native failure, the runner drains the
retired model and a factory creates a fresh unloaded lifetime for the same
placement; if that reload fails, readiness is withdrawn after the current
task's terminal event, and a completed render already in delivery stays
successful. The runner checks each result's correlation, operation, seed and
model and payload identity before publishing typed metadata.

**Load context.** `NativeMusicRunnerContext` (`ace_step/context.py`) and
`SeparationRunnerContext` (`demucs/context.py`) carry the prepared package,
private roots and inherited fences into the spawned runner. Model sources are
resolved only at `LoadModel`, after the normal download, and must match the
exact card; source resolution and native loading share one deadline. The
worker's load preflight uses the same resolver off the event loop and refuses
dispatch when the primary installed record is missing or stale. A separator
may load straight from the canonical model store when staging is disabled; an
index lookup cannot admit a deleted alias, a different installed card or a
path outside the store root.

### Source and result custody on the worker

Custody means: who may delete this file, and when. The worker owns three
bounded custody stores:

- **Native music media** (`worker/native_music_media.py`). On authoritative
  `TaskCreated` it reserves a durable journal entry before dispatch, even for
  a generation with no uploaded original. Edits wait for the verified source.
  Four slots are shared by sources and results.
- **Separation sources** (`worker/separation_sources.py`, journal in
  `separation_custody.py`). Up to four private originals, including verified
  ones waiting to run. Unknown entries left by a previous worker keep consuming
  slots until startup proves ownership and reader drain; an overfull root
  refuses with a bounded scan.
- **Result delivery** (`worker/native_music_output.py`,
  `worker/separation_output.py`). Up to four result sets each, five minutes
  for all delivery and ACKs, five-second sends. Only an ACK matching owner,
  model, role and an emitted terminal releases a file; even a same-node ACK
  cannot delete before the sender returns. Removing a finished task from
  `State` does not cancel delivery that is still in progress; explicit
  failure, cancellation and verified reverse control do.

Result directories get inode receipts before any inference request
(`result_custody.py` in each runner package). After a crash, recovery first
takes the inherited reader fence, then reclaims only that exact inode and its
known files; changed inodes, symlinks and foreign content keep their slot. A
source is released only after the runner reports ready or drained or the
reader fence proves exit, never on `State` alone. Failed deletion always keeps
the slot for retry.

### The API's job stores

| Store | Module | Active / retained | Content | Expiry |
|---|---|---|---|---|
| Music jobs | `api/music_jobs.py` + a `VideoStore` root | 32 / 256 | One WAV, 64 MiB, 2 GiB total | 24 hours |
| Music edits | `api/music_edit_jobs.py`, `api/music_edit_media.py` | 4 / 64 | One WAV, 64 MiB, 2 GiB total | 24 hours |
| Separations | `api/separation_jobs.py`, `api/separation_media.py` | 4 / 64 | Four stems, 64 MiB each, 2 GiB total | 24 hours |

The edit and separation indexes share `api/media_job_storage.py`: an exclusive
lifetime lock and synced atomic replacement. A transition becomes visible only
after its write is durable. If a write's outcome is uncertain, the index
refuses further reads and writes until reopened; the service then cancels the
accepted work it still knows, stops its sweeper and answers 503 with an
actionable message, while unrelated API work keeps running. A separate cleanup
actor that does not read the index keeps ownership of originals and partial
results until both stores drain, so file retries continue after the index is
fenced. Deleting a job whose files are still being removed returns 503 and
keeps its record.

Separation media admission charges outstanding unwritten bytes against a
shared free-space reserve, without counting already written bytes twice.
Downloads acquire their file descriptor under the owner lock before sending
headers (at most eight at once), so a concurrent delete cannot truncate an
open download.

### Restart

- **API restart.** Every index fails its non-terminal jobs ("restarted while in
  flight") and nothing is replayed. Completed jobs are kept only if all their
  files are independently re-verified and adopted; a separation adopts all
  four stems or none. Unknown files are purged.
- **Worker restart.** A replacement worker fails uncertain native jobs rather
  than repeating an edit. Old originals and results remain until their
  inherited reader fence drains.
- **Cached engines.** At startup one background task rechecks retained ACE-Step
  and Demucs packages, offline, with a 120-second budget per engine. It reads
  only exact fixed-inventory archive paths, never trusts a completion receipt,
  and never downloads; a clean install stays engine-free. When CPU and Metal
  share an archive, CPU is checked last so a failed Metal probe cannot remove
  the CPU fallback. Verified cached audio.cpp packages are likewise restored
  before initial node facts, without contacting the package channel.
- **Preparation during restart.** Cached restoration, explicit preparation
  and runner creation share one worker scope that admits at most four owners.
  An owner holds it from library verification through resource publication
  and, for runner creation, through reader acquisition and supervisor
  registration, so another preparation cannot withdraw the library in
  between. Withdrawal of the placement or a replacement snapshot cancels a
  queued creation; a snapshot that keeps the placement keeps its owner.
- **Restart recovery.** While the master waits for missing native library
  information, it reconciles surviving operator placements again, counting
  accepted placements not yet replicated and crediting each instance once
  (including ones recovery itself created). A dying instance does not count.
  See [Restart recovery](./restart-recovery.md).

## Where the code is

| Module | What it does |
|---|---|
| `api/main.py` (`_prepare_music_engine_for_mount`, `create_music`) | audio.cpp mount preparation and the `/v1/music` routes |
| `api/music_jobs.py` | Music job index |
| `api/ace_step_preparation.py`, `api/demucs_preparation.py` | Native mount preparers on the accepting API |
| `api/music_edit_api.py`, `music_edit_jobs.py`, `music_edit_media.py` | `/v1/music/edits` routes, index and result storage |
| `api/separation_api.py`, `separation_jobs.py`, `separation_media.py` | `/v1/audio/separations` routes, index and four-stem storage |
| `api/audio_uploads.py`, `api/audio_source_delivery.py` | Bounded multipart parsing and hashed original delivery |
| `api/media_job_storage.py` | Shared exclusive index ownership and uncertain-write fencing |
| `master/main.py` (`music_generation_events`, `music_editing_events`, `separation_generation_instances`) | Fail-fast task admission |
| `master/placement.py` (`_assess_native_music_node`) | Native and separation placement and stamping |
| `shared/models/memory_estimate.py` (`estimate_music_workspace`) | audio.cpp workspace reserves |
| `shared/models/native_music_memory.py`, `native_music_admission.py` | Native phase budgets and admission |
| `shared/models/native_music_runtime.py`, `native_music_layout.py` | Native data identity, execution policy, tensor layouts |
| `shared/models/separation.py`, `separation_runtime.py` | Separator card contract and workload estimate |
| `shared/types/music.py`, `music_edits.py`, `native_music.py`, `audio_separation.py` | Request, task and private native protocol types |
| `provisioning/audio_cpp.py` | audio.cpp package cache |
| `provisioning/ace_step_inventory.py`, `ace_step_runtime.py`, `ace_step_manager.py` | ACE-Step fixed inventory, cache and preparation |
| `provisioning/demucs_inventory.py`, `demucs_runtime.py`, `demucs_manager.py`, `demucs_package.py` | Demucs inventory, sealed cache, preparation, package contract |
| `provisioning/native_runtime_manager.py` | Shared native library observation lifetime |
| `provisioning/native_install_process.py`, `_native_install_guard.py` | Supervised install commands and their guardian |
| `worker/main.py` | Preparation handlers, creation, native resource publication |
| `worker/ace_step_preparation.py`, `demucs_preparation.py`, `native_runtime_preparation.py` | Bounded worker preparation controllers |
| `worker/native_music_media.py`, `native_music_output.py` | Native music source/result custody and delivery |
| `worker/separation_input.py`, `separation_sources.py`, `separation_custody.py`, `separation_output.py` | Separation source handshake, custody and delivery |
| `worker/runner/audio_cpp/` | audio.cpp server runner |
| `worker/runner/ace_step/` | Native music context, workspace, artifacts, model, resident, resources, runner |
| `worker/runner/demucs/` | Native separator context, model, resident, process, runner, fences |
| `packaging/skulk-ace-step/`, `packaging/skulk-demucs/` (repo root) | The sealed native packages and their adapters |

## What it stores

| What | Where | Owner |
|---|---|---|
| Native preparation and completion events | Event log, not `State` fields | Master orders; API preparers wait on them |
| Task and command metadata (geometry, digests, seed, extent) | `State.tasks`, event log | Master |
| `native_music_policy`, `separation_policy`, `resolved_engine_build` | Stamped on the shard | Master placement |
| `NodeResources.native_music_probes`, `engine_builds` | Telemetry (empty probes omitted) | Worker |
| Job indexes | `SKULK_MUSIC_STORE_DIR`, `SKULK_MUSIC_EDIT_STORE_DIR`, `SKULK_SEPARATION_STORE_DIR` | Accepting API |
| Originals | `SKULK_SEPARATION_INPUT_DIR`, `SKULK_NATIVE_MUSIC_INPUT_DIR` | Worker custody stores |
| Native results and receipts | `SKULK_SEPARATION_OUTPUT_DIR`, `SKULK_NATIVE_MUSIC_OUTPUT_DIR`, ACE `workspace/requests` | Worker until ACKed |
| Native packages | `SKULK_ENGINES_DIR/ace-step`, `/demucs`, with `published/<uuid>` markers | Native runtime caches |
| Latest native memory frame | Supervisor memory only | Runner supervisor |

Published package generations are never deleted while selection moves, so
cache repair cannot remove a mounted interpreter.

## How it connects

- **Commands:** `MusicGeneration`, `MusicEditing`, `AudioSeparation`,
  `PrepareAudioCpp`, `PrepareAceStep`, `PrepareDemucs`, plus ordinary
  `PlaceInstance` and `CreateInstance`. See [State and events](./state-and-events.md).
- **Events:** `AudioCppPreparationRequested`/`Completed`,
  `AceStepPreparationRequested`/`Completed`,
  `DemucsPreparationRequested`/`Completed`, and the ordinary task events.
- **DATA:** `MusicChunk`, `MusicEditingChunk` and `SeparationChunk` carry
  path-free terminal manifests.
- **VISION_MEDIA:** payloads `separation_source` and `music_edit_source` carry
  originals, the only roles allowed the `requested` frame.
- **OUTPUT_MEDIA:** purposes `music`, `music_edit` and
  `separation_drums`/`bass`/`other`/`vocals`. Role filters let only APIs take
  WAV frames and only workers take `accepted`/`cancelled` controls, so an
  unrelated receiver cannot block the other side's zero-buffer delivery.
  Video and thumbnail handling is unchanged. See [Media](./media.md) and
  [Networking](./networking.md).
- **Endpoints:** six routes each under `/v1/music`, `/v1/music/edits`
  (registered before the dynamic music ID route) and `/v1/audio/separations`;
  generic `/v1/cancel/{command_id}` covers all three. The host's
  authentication applies, and the operator gateway requires inference scope
  for the edit routes. See the [API guide](../api-guide.md).
- **Other parts:** [Placement and memory](./placement-and-memory.md),
  [Workers and runners](./workers-and-runners.md) (dispatcher, supervisor),
  [Engines](./engines.md), [Model store](./model-store.md),
  [Model catalog](./model-catalog.md), [Restart recovery](./restart-recovery.md),
  [Node facts](./node-facts.md).

## Rules it keeps

- **An installable package is never a ready backend.** Only a worker's
  verified bytes and executed device probe, ordered through a preparation
  event, can make a lane placeable; otherwise placement would launch on code
  nobody has checked.
- **Qualification is evidence, not permission.** Engine eligibility comes from
  declared engine requirements, upstream-compatibility support entries and
  actual package requirements (OS, CPU, compiled GPU target), never from a
  list of tested GPUs.
- **Audio bytes and paths never enter `State` or the event log.** Replicated
  records carry only geometry and digests, so the ordered plane stays small
  and no packet can choose a local file.
- **Nothing is deleted while a reader might still run.** Cleanup waits for the
  inherited fence or a proven group drain, never for parent death or a
  terminal task in `State`, because a native process can outlive both.
- **Accepted work is never replayed.** Restarts and uncertainty fail jobs;
  seeds are resolved once and persisted, so an edit cannot silently come back
  different.
- **A job is complete only when everything agrees.** Render finished, every
  file independently verified and synced on the API, every ACK drained; a
  partial set is never content.
- **One model, one job.** The master admits native work only to an idle ready
  instance and counts same-batch pending tasks, so two jobs cannot share a
  native model.
- **Memory fit uses the same policy everywhere.** API preparation, master
  placement, the worker's creation recheck and the native process's live guard
  run the same budget and fit functions, so they cannot disagree.
- **A loaded model still owes its workspace.** Idle native models keep their
  full forward workspace reserved, because the next job will allocate it.

## Limits

- No RPC or multi-node music or separation; one node, one runner.
- Demucs has CPU packages only (plus MPS on macOS); there is no CUDA or ROCm
  separator. Native ACE-Step has no Vulkan lane; GGUF music stays on audio.cpp.
- audio.cpp CUDA is refused on hosts with mixed GPU vendors, an unknown
  compute class or several NVIDIA devices, because the server cannot yet be
  bound to one physical device. With a dedicated CUDA cache present, an
  operator binary also needs `SKULK_AUDIO_CPP_CUDA_BIN`, or startup prefers
  the managed build. CUDA 12 runtime, cuBLAS, NCCL and the driver must be on
  the loader path.
- CPU music inference on audio.cpp uses at most eight threads and leaves one
  core free; accelerator lanes use one.
- The native forward-workspace allowance (2 to 8 GiB) and the encode and
  decode window bounds are conservative policy, not measured qualification.
- `/v1/music` passes the caller's seed through unchanged; a native ACE-Step
  instance refuses a generation with no seed (`worker/runner/ace_step/model.py`),
  unlike `/v1/music/edits`, which resolves one.
- Native task admission does not queue at the master: a busy instance fails
  the request at once.
- Bounds are lookup detail; see the
  [reference](../architecture-reference.md#native-music-edit-contracts-and-custody)
  for full limits, the package build and promotion workflow
  ([separator promotion](../architecture-reference.md#native-separator-fixed-inventory-promotion)),
  and [preparation and restart overlap](../architecture-reference.md#native-music-preparation-and-restart-overlap).
